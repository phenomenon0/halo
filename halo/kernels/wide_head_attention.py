"""Native-GQA wide-head (head_dim=512) Triton FlashAttention + sync-free interval extraction.

Designed for Gemma 4 26B-A4B global attention layers (H_q=16, H_kv=2, D=512, scaling=1.0,
attention_k_eq_v=True) on Hopper/Blackwell (SM90/SM100/SM120) and Ampere/Ada (SM80/SM86/SM89).

Key design properties:
- Split-D (2 x 256) tiling: keeps [BLOCK_M, 256] x 2 FP32 accumulators in registers without
  spilling and bounds SMEM well under 99 KiB (SM86/89/120) and 228 KiB (SM90/100).
- Native GQA: zero repeat_interleave K/V copies; backward dK/dV loops over all G query heads
  per KV head CTA, reading K/V once per KV block.
- K_EQ_V fast path: when K and V share storage (Gemma 4 attention_k_eq_v=True), cuts K/V HBM
  reads by 50% in forward and backward; when ``key is value``, fuses dK+dV accumulation into a
  single register accumulator pair and single HBM write.
- Atomic-free deterministic 2-pass backward (dK/dV pass + dQ pass): passes full_determinism.
- Strict FP32 accumulation for QK^T, online softmax (base-2 exp2), P@V, Delta, dP, dS, dQ, dK, dV.
- Contiguous interval masking (first[B, Q], last[B, Q]) + async doc_end bounds: supports packed
  causal documents and arbitrary contiguous masks with zero cu_seqlens / zero .item() host syncs.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_LOG2E: tl.constexpr = tl.constexpr(1.4426950408889634)  # 1 / ln(2)
_WIDE_HEAD_DIM = 512
_D_HALF = 256


def _smem_per_block_bytes(device: torch.device | int | None = None) -> int:
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.get_device_properties(device).shared_memory_per_block_optin)


def _select_fwd_config(k_eq_v: bool, device: torch.device) -> tuple[int, int, int, int]:
    """Return (BLOCK_M, BLOCK_N, num_warps, num_stages) tuned for the device's SMEM budget."""
    smem = _smem_per_block_bytes(device)
    if smem >= 160 * 1024:  # SM80 (164 KiB), SM90 (228 KiB), SM100 (228 KiB)
        if k_eq_v:
            return (64, 64, 8, 2)
        return (64, 32, 8, 2)
    # Compact SMEM: SM86 / SM89 / SM120 (99 KiB)
    if k_eq_v:
        return (32, 32, 4, 2)
    return (32, 32, 4, 1)


def _select_bwd_dkv_config(fuse_dkv: bool, k_eq_v: bool, device: torch.device) -> tuple[int, int, int, int]:
    """Return (BLOCK_M, BLOCK_N, num_warps, num_stages) for dK/dV backward.

    On SM90/SM100 (>=160 KiB SMEM), BLOCK_M=64 unlocks native Hopper WGMMA (128-152 wgmma
    instructions/CTA vs 0 at BLOCK_M=32) and Blackwell tcgen05 while staying <=201 KiB with 0B spills.
    """
    smem = _smem_per_block_bytes(device)
    if smem >= 160 * 1024:  # SM80 / SM90 / SM100
        if fuse_dkv and k_eq_v:
            return (64, 64, 8, 1)
        return (64, 32, 8, 2)
    # Compact SMEM: SM86 / SM89 / SM120 (99 KiB)
    if fuse_dkv and k_eq_v:
        return (32, 32, 4, 2)
    return (32, 16, 4, 1)


def _select_bwd_dq_config(k_eq_v: bool, device: torch.device) -> tuple[int, int, int, int]:
    """Return (BLOCK_M, BLOCK_N, num_warps, num_stages) for dQ backward.

    On SM90/SM100 (>=160 KiB SMEM), (64, 32, 8, 1) for K!=V uses 180 KiB SMEM (52 KiB below the
    232 KiB limit) and emits 132 native WGMMA instructions (0 mma.sync fallback, 0B local spills).
    """
    smem = _smem_per_block_bytes(device)
    if smem >= 160 * 1024:  # SM80 / SM90 / SM100
        if k_eq_v:
            return (64, 32, 8, 2)
        return (64, 32, 8, 1)
    # Compact SMEM: SM86 / SM89 / SM120 (99 KiB)
    return (32, 16, 4, 1)


# ---------------------------------------------------------------------------
# Sync-free Triton key_intervals kernel (Tier 2 fallback for arbitrary 4D masks)
# ---------------------------------------------------------------------------


@triton.jit
def _key_intervals_kernel(
    Mask,
    First,
    Last,
    NonContig,
    stride_mq,
    stride_mk,
    Q_LEN: tl.constexpr,
    KV_LEN,
    BLOCK_K: tl.constexpr,
):
    """Single-pass per-query interval extractor.

    For each query row ``q``, computes ``first[q]`` (first True key, or ``KV_LEN`` if empty),
    ``last[q]`` (last True key, or ``-1`` if empty), and sets ``NonContig[0] = 1`` if any row
    has more than one contiguous run of True values.
    """
    q = tl.program_id(0)
    if q >= Q_LEN:
        return

    row_ptr = Mask + q * stride_mq
    first_val = KV_LEN
    last_val = -1
    runs = 0
    prev_last = 0  # bool (0/1) value of the last element of the previous chunk

    offs_k = tl.arange(0, BLOCK_K)
    for start_k in range(0, KV_LEN, BLOCK_K):
        k_idx = start_k + offs_k
        in_bounds = k_idx < KV_LEN
        vals = tl.load(row_ptr + k_idx * stride_mk, mask=in_bounds, other=0).to(tl.int32)
        vals = tl.where(vals != 0, 1, 0)

        # Count 0->1 transitions within this chunk + boundary from previous chunk.
        # Shift right by 1 using a scalar prefix + shifted load (avoids cross-lane shuffle).
        prev_idx = k_idx - 1
        prev_in = (prev_idx >= 0) & in_bounds
        prev_vals = tl.load(row_ptr + prev_idx * stride_mk, mask=prev_in, other=0).to(tl.int32)
        prev_vals = tl.where(prev_vals != 0, 1, 0)
        # At k_idx == 0, prev_vals is 0 so vals == 1 counts as a run start.
        starts = tl.where((vals == 1) & (prev_vals == 0), 1, 0)
        runs += tl.sum(starts, axis=0)

        # Track min and max True index in this chunk
        any_true = tl.sum(vals, axis=0) > 0
        if any_true:
            chunk_min = tl.min(tl.where(vals == 1, k_idx, KV_LEN), axis=0)
            chunk_max = tl.max(tl.where(vals == 1, k_idx, -1), axis=0)
            first_val = tl.minimum(first_val, chunk_min)
            last_val = tl.maximum(last_val, chunk_max)

    tl.store(First + q, first_val)
    tl.store(Last + q, last_val)
    if runs > 1:
        tl.atomic_max(NonContig, 1)


def key_intervals_async(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(first, last, non_contiguous_flag)`` on GPU with ZERO host sync.

    ``allowed`` is a 2D boolean (or uint8) tensor of shape ``[Q, K]`` on CUDA.
    ``non_contiguous_flag`` is a 0-D/1-element int32 CUDA tensor (0 if all rows are contiguous,
    1 if any row has >1 contiguous run of True keys).
    """
    assert allowed.ndim == 2 and allowed.is_cuda
    q_len, kv_len = allowed.shape
    mask_u8 = allowed.view(torch.uint8) if allowed.dtype == torch.bool else allowed.to(torch.uint8)
    first = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    last = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    non_contig = torch.zeros(1, dtype=torch.int32, device=allowed.device)
    if q_len == 0:
        return first, last, non_contig
    block_k = 1024 if kv_len >= 1024 else max(64, triton.next_power_of_2(kv_len))
    _key_intervals_kernel[(q_len,)](
        mask_u8,
        first,
        last,
        non_contig,
        mask_u8.stride(0),
        mask_u8.stride(1),
        Q_LEN=q_len,
        KV_LEN=kv_len,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return first, last, non_contig


def packed_doc_intervals_from_position_ids(
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive ``(doc_start, last, doc_end)`` int32 ``[B, S]`` tensors from ``position_ids`` in O(B*S)
    async GPU ops with ZERO host syncs.

    A new packed document starts at token 0 and wherever ``position_ids[:, t] <= position_ids[:, t-1]``.
    """
    pos = position_ids.to(torch.int32)
    batch, seq = pos.shape
    device = pos.device
    idx = torch.arange(seq, device=device, dtype=torch.int32)
    begins = torch.zeros((batch, seq), device=device, dtype=torch.bool)
    if seq > 0:
        begins[:, 0] = True
    if seq > 1:
        begins[:, 1:] = pos[:, 1:] <= pos[:, :-1]
    doc_start = torch.where(begins, idx, 0).cummax(dim=-1).values
    is_end = torch.zeros((batch, seq), device=device, dtype=torch.bool)
    if seq > 0:
        is_end[:, -1] = True
    if seq > 1:
        is_end[:, :-1] = begins[:, 1:]
    doc_end = torch.where(is_end, idx, seq - 1).flip(-1).cummin(dim=-1).values.flip(-1)
    last = idx.unsqueeze(0).expand(batch, seq).contiguous()
    return doc_start.contiguous(), last, doc_end.contiguous()


# ---------------------------------------------------------------------------
# Forward Triton Kernel: Split-D (2 x 256), Native GQA, K_EQ_V specialization
# ---------------------------------------------------------------------------


@triton.jit
def _wide_attn_fwd_kernel(
    Q,
    K,
    V,
    Out,
    Lse,
    QFirst,
    QLast,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_om,
    stride_oh,
    stride_od,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_fb,
    stride_fm,
    stride_lab,
    stride_lam,
    Q_LEN,
    KV_LEN,
    H_Q: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    D_HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    HAS_INTERVALS: tl.constexpr,
    K_EQ_V: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H_Q).to(tl.int64)
    h_q = (pid_bh % H_Q).to(tl.int64)
    h_kv = h_q // GQA_GROUP

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d0 = tl.arange(0, D_HALF)
    offs_d1 = D_HALF + offs_d0
    m_mask = offs_m < Q_LEN

    # Load Q split into two [BLOCK_M, 256] halves
    q_base = Q + b * stride_qb + h_q * stride_qh
    q0 = tl.load(
        q_base + offs_m[:, None] * stride_qm + offs_d0[None, :] * stride_qd,
        mask=m_mask[:, None],
        other=0.0,
    )
    q1 = tl.load(
        q_base + offs_m[:, None] * stride_qm + offs_d1[None, :] * stride_qd,
        mask=m_mask[:, None],
        other=0.0,
    )

    # Determine KV loop bounds and per-row interval bounds
    if HAS_INTERVALS:
        q_first = tl.load(QFirst + b * stride_fb + offs_m * stride_fm, mask=m_mask, other=KV_LEN)
        q_last = tl.load(QLast + b * stride_lab + offs_m * stride_lam, mask=m_mask, other=-1)
        kv_lo = tl.maximum(tl.min(q_first, axis=0), 0)
        kv_hi = tl.minimum(tl.max(q_last, axis=0) + 1, KV_LEN)
        kv_lo = (kv_lo // BLOCK_N) * BLOCK_N
        full_lo = tl.max(tl.where(m_mask, q_first, 0), axis=0)
        full_hi = tl.min(tl.where(m_mask, q_last, KV_LEN - 1), axis=0)
    else:
        kv_lo = 0
        if IS_CAUSAL:
            kv_hi = tl.minimum(q_start + BLOCK_M, KV_LEN)
        else:
            kv_hi = KV_LEN
        full_lo = 0
        full_hi = KV_LEN - 1

    k_base = K + b * stride_kb + h_kv * stride_kh
    v_base = V + b * stride_vb + h_kv * stride_vh

    qk_scale = sm_scale * _LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, D_HALF], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, D_HALF], dtype=tl.float32)

    if kv_lo < kv_hi:
        for start_n in range(kv_lo, kv_hi, BLOCK_N):
            offs_n = start_n + offs_n_base
            n_mask = offs_n < KV_LEN

            # Split-D QK^T: two 256-wide tensor-core dots into one FP32 score tile
            k0 = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d0[None, :] * stride_kd,
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)

            k1 = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d1[None, :] * stride_kd,
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q1, tl.trans(k1), acc=qk, out_dtype=tl.float32)
            qk = qk * qk_scale

            # Apply mask only when needed
            if HAS_INTERVALS:
                is_full = (start_n >= full_lo) & (start_n + BLOCK_N - 1 <= full_hi) & (start_n + BLOCK_N <= KV_LEN)
                if not is_full:
                    allowed = n_mask[None, :] & (offs_n[None, :] >= q_first[:, None]) & (offs_n[None, :] <= q_last[:, None])
                    qk = tl.where(allowed, qk, float("-inf"))
            elif IS_CAUSAL:
                if (start_n + BLOCK_N > q_start) or (start_n + BLOCK_N > KV_LEN):
                    allowed = n_mask[None, :] & (offs_n[None, :] <= offs_m[:, None])
                    qk = tl.where(allowed, qk, float("-inf"))
            else:
                if start_n + BLOCK_N > KV_LEN:
                    qk = tl.where(n_mask[None, :], qk, float("-inf"))

            # Online softmax (NaN-safe for empty/all-masked query rows)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            m_ij_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_ij_safe))
            p = tl.math.exp2(qk - m_ij_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_ij

            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            p_cast = p.to(q0.dtype)

            # Split-D P @ V (reuse k0/k1 when K_EQ_V)
            if K_EQ_V:
                acc0 = tl.dot(p_cast, k0, acc=acc0, out_dtype=tl.float32)
                acc1 = tl.dot(p_cast, k1, acc=acc1, out_dtype=tl.float32)
            else:
                v0 = tl.load(
                    v_base + offs_n[:, None] * stride_vn + offs_d0[None, :] * stride_vd,
                    mask=n_mask[:, None],
                    other=0.0,
                )
                acc0 = tl.dot(p_cast, v0, acc=acc0, out_dtype=tl.float32)
                v1 = tl.load(
                    v_base + offs_n[:, None] * stride_vn + offs_d1[None, :] * stride_vd,
                    mask=n_mask[:, None],
                    other=0.0,
                )
                acc1 = tl.dot(p_cast, v1, acc=acc1, out_dtype=tl.float32)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    acc0 = acc0 * inv_l[:, None]
    acc1 = acc1 * inv_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), 0.0)

    # Store O directly in [B, Q_len, H_q, D] layout
    o_base = Out + b * stride_ob + h_q * stride_oh
    tl.store(
        o_base + offs_m[:, None] * stride_om + offs_d0[None, :] * stride_od,
        acc0.to(Out.dtype.element_ty),
        mask=m_mask[:, None],
    )
    tl.store(
        o_base + offs_m[:, None] * stride_om + offs_d1[None, :] * stride_od,
        acc1.to(Out.dtype.element_ty),
        mask=m_mask[:, None],
    )
    tl.store(Lse + b * stride_lb + h_q * stride_lh + offs_m * stride_lm, lse, mask=m_mask)


# ---------------------------------------------------------------------------
# Backward Pass 0: Delta[b, h_q, q] = sum_d(O * dO) in FP32
# ---------------------------------------------------------------------------


@triton.jit
def _wide_attn_bwd_preprocess_kernel(
    Out,
    dOut,
    Delta,
    stride_ob,
    stride_om,
    stride_oh,
    stride_od,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_db,
    stride_dh,
    stride_dm,
    Q_LEN,
    H_Q: tl.constexpr,
    D_HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H_Q).to(tl.int64)
    h_q = (pid_bh % H_Q).to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d0 = tl.arange(0, D_HALF)
    offs_d1 = D_HALF + offs_d0
    m_mask = offs_m < Q_LEN

    o_base = Out + b * stride_ob + h_q * stride_oh
    do_base = dOut + b * stride_dob + h_q * stride_doh

    o0 = tl.load(o_base + offs_m[:, None] * stride_om + offs_d0[None, :] * stride_od, mask=m_mask[:, None], other=0.0).to(tl.float32)
    do0 = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d0[None, :] * stride_dod, mask=m_mask[:, None], other=0.0).to(tl.float32)
    delta = tl.sum(o0 * do0, axis=1)

    o1 = tl.load(o_base + offs_m[:, None] * stride_om + offs_d1[None, :] * stride_od, mask=m_mask[:, None], other=0.0).to(tl.float32)
    do1 = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d1[None, :] * stride_dod, mask=m_mask[:, None], other=0.0).to(tl.float32)
    delta += tl.sum(o1 * do1, axis=1)

    tl.store(Delta + b * stride_db + h_q * stride_dh + offs_m * stride_dm, delta, mask=m_mask)


# ---------------------------------------------------------------------------
# Backward Pass 1: Native-GQA Atomic-Free dK & dV (1 CTA per KV block)
# ---------------------------------------------------------------------------


@triton.jit
def _wide_attn_bwd_dkv_kernel(
    Q,
    K,
    V,
    dOut,
    Lse,
    Delta,
    dK,
    dV,
    QFirst,
    QLast,
    KVQLo,
    KVQHi,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_db,
    stride_dh,
    stride_dm,
    stride_dkb,
    stride_dkh,
    stride_dkn,
    stride_dkd,
    stride_dvb,
    stride_dvh,
    stride_dvn,
    stride_dvd,
    stride_fb,
    stride_fm,
    stride_lab,
    stride_lam,
    stride_klob,
    stride_klon,
    stride_khib,
    stride_khin,
    Q_LEN,
    KV_LEN,
    H_KV: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    D_HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    HAS_INTERVALS: tl.constexpr,
    HAS_KV_BOUNDS: tl.constexpr,
    K_EQ_V: tl.constexpr,
    FUSE_DKV: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H_KV).to(tl.int64)
    h_kv = (pid_bh % H_KV).to(tl.int64)

    k_start = pid_n * BLOCK_N
    offs_n = k_start + tl.arange(0, BLOCK_N)
    offs_m_base = tl.arange(0, BLOCK_M)
    offs_d0 = tl.arange(0, D_HALF)
    offs_d1 = D_HALF + offs_d0
    n_mask = offs_n < KV_LEN
    k_end = tl.minimum(k_start + BLOCK_N, KV_LEN)

    # Load K (and V if not K_EQ_V) ONCE for all GQA_GROUP query heads
    k_base = K + b * stride_kb + h_kv * stride_kh
    k0 = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d0[None, :] * stride_kd, mask=n_mask[:, None], other=0.0)
    k1 = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d1[None, :] * stride_kd, mask=n_mask[:, None], other=0.0)
    if not K_EQ_V:
        v_base = V + b * stride_vb + h_kv * stride_vh
        v0 = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d0[None, :] * stride_vd, mask=n_mask[:, None], other=0.0)
        v1 = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d1[None, :] * stride_vd, mask=n_mask[:, None], other=0.0)

    # Determine Q loop bounds
    if HAS_INTERVALS:
        if HAS_KV_BOUNDS:
            kv_lo_v = tl.load(KVQLo + b * stride_klob + offs_n * stride_klon, mask=n_mask, other=Q_LEN)
            kv_hi_v = tl.load(KVQHi + b * stride_khib + offs_n * stride_khin, mask=n_mask, other=-1)
            q_lo = tl.maximum(tl.min(kv_lo_v, axis=0), 0)
            q_hi = tl.minimum(tl.max(kv_hi_v, axis=0) + 1, Q_LEN)
            q_lo = (q_lo // BLOCK_M) * BLOCK_M
        else:
            q_lo = 0
            q_hi = Q_LEN
    elif IS_CAUSAL:
        q_lo = (k_start // BLOCK_M) * BLOCK_M
        q_hi = Q_LEN
    else:
        q_lo = 0
        q_hi = Q_LEN

    qk_scale = sm_scale * _LOG2E
    dk0 = tl.zeros([BLOCK_N, D_HALF], dtype=tl.float32)
    dk1 = tl.zeros([BLOCK_N, D_HALF], dtype=tl.float32)
    if not FUSE_DKV:
        dv0 = tl.zeros([BLOCK_N, D_HALF], dtype=tl.float32)
        dv1 = tl.zeros([BLOCK_N, D_HALF], dtype=tl.float32)

    if q_lo < q_hi:
        for start_m in range(q_lo, q_hi, BLOCK_M):
            offs_m = start_m + offs_m_base
            m_mask = offs_m < Q_LEN

            skip_block = False
            if HAS_INTERVALS:
                q_first = tl.load(QFirst + b * stride_fb + offs_m * stride_fm, mask=m_mask, other=KV_LEN)
                q_last = tl.load(QLast + b * stride_lab + offs_m * stride_lam, mask=m_mask, other=-1)
                if (tl.max(q_last, axis=0) < k_start) or (tl.min(q_first, axis=0) >= k_end):
                    skip_block = True

            if not skip_block:
                for g in range(GQA_GROUP):
                    h_q = h_kv * GQA_GROUP + g
                    q_base = Q + b * stride_qb + h_q * stride_qh
                    do_base = dOut + b * stride_dob + h_q * stride_doh

                    q0 = tl.load(
                        q_base + offs_m[:, None] * stride_qm + offs_d0[None, :] * stride_qd,
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
                    q1 = tl.load(
                        q_base + offs_m[:, None] * stride_qm + offs_d1[None, :] * stride_qd,
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    qk = tl.dot(q1, tl.trans(k1), acc=qk, out_dtype=tl.float32)
                    qk = qk * qk_scale

                    lse = tl.load(Lse + b * stride_lb + h_q * stride_lh + offs_m * stride_lm, mask=m_mask, other=0.0)
                    delta = tl.load(Delta + b * stride_db + h_q * stride_dh + offs_m * stride_dm, mask=m_mask, other=0.0)

                    # Compute masked P = exp2(qk - lse)
                    if HAS_INTERVALS:
                        allowed = (
                            m_mask[:, None]
                            & n_mask[None, :]
                            & (offs_n[None, :] >= q_first[:, None])
                            & (offs_n[None, :] <= q_last[:, None])
                        )
                        p = tl.where(allowed, tl.math.exp2(qk - lse[:, None]), 0.0)
                    elif IS_CAUSAL:
                        allowed = m_mask[:, None] & n_mask[None, :] & (offs_n[None, :] <= offs_m[:, None])
                        p = tl.where(allowed, tl.math.exp2(qk - lse[:, None]), 0.0)
                    else:
                        allowed = m_mask[:, None] & n_mask[None, :]
                        p = tl.where(allowed, tl.math.exp2(qk - lse[:, None]), 0.0)

                    p_cast = p.to(q0.dtype)

                    # Load dO halves, accumulate dV and compute dP = dO @ V^T
                    do0 = tl.load(
                        do_base + offs_m[:, None] * stride_dom + offs_d0[None, :] * stride_dod,
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    if FUSE_DKV:
                        dk0 = tl.dot(tl.trans(p_cast), do0, acc=dk0, out_dtype=tl.float32)
                    else:
                        dv0 = tl.dot(tl.trans(p_cast), do0, acc=dv0, out_dtype=tl.float32)
                    if K_EQ_V:
                        dp = tl.dot(do0, tl.trans(k0), out_dtype=tl.float32)
                    else:
                        dp = tl.dot(do0, tl.trans(v0), out_dtype=tl.float32)

                    do1 = tl.load(
                        do_base + offs_m[:, None] * stride_dom + offs_d1[None, :] * stride_dod,
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    if FUSE_DKV:
                        dk1 = tl.dot(tl.trans(p_cast), do1, acc=dk1, out_dtype=tl.float32)
                    else:
                        dv1 = tl.dot(tl.trans(p_cast), do1, acc=dv1, out_dtype=tl.float32)
                    if K_EQ_V:
                        dp = tl.dot(do1, tl.trans(k1), acc=dp, out_dtype=tl.float32)
                    else:
                        dp = tl.dot(do1, tl.trans(v1), acc=dp, out_dtype=tl.float32)

                    ds = (p * (dp - delta[:, None]) * sm_scale).to(q0.dtype)
                    dk0 = tl.dot(tl.trans(ds), q0, acc=dk0, out_dtype=tl.float32)
                    dk1 = tl.dot(tl.trans(ds), q1, acc=dk1, out_dtype=tl.float32)

    dk_base = dK + b * stride_dkb + h_kv * stride_dkh
    tl.store(dk_base + offs_n[:, None] * stride_dkn + offs_d0[None, :] * stride_dkd, dk0.to(dK.dtype.element_ty), mask=n_mask[:, None])
    tl.store(dk_base + offs_n[:, None] * stride_dkn + offs_d1[None, :] * stride_dkd, dk1.to(dK.dtype.element_ty), mask=n_mask[:, None])
    if not FUSE_DKV:
        dv_base = dV + b * stride_dvb + h_kv * stride_dvh
        tl.store(dv_base + offs_n[:, None] * stride_dvn + offs_d0[None, :] * stride_dvd, dv0.to(dV.dtype.element_ty), mask=n_mask[:, None])
        tl.store(dv_base + offs_n[:, None] * stride_dvn + offs_d1[None, :] * stride_dvd, dv1.to(dV.dtype.element_ty), mask=n_mask[:, None])


# ---------------------------------------------------------------------------
# Backward Pass 2: Atomic-Free Deterministic dQ (1 CTA per Q block)
# ---------------------------------------------------------------------------


@triton.jit
def _wide_attn_bwd_dq_kernel(
    Q,
    K,
    V,
    dOut,
    Lse,
    Delta,
    dQ,
    QFirst,
    QLast,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_db,
    stride_dh,
    stride_dm,
    stride_dqb,
    stride_dqh,
    stride_dqm,
    stride_dqd,
    stride_fb,
    stride_fm,
    stride_lab,
    stride_lam,
    Q_LEN,
    KV_LEN,
    H_Q: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    D_HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    HAS_INTERVALS: tl.constexpr,
    K_EQ_V: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H_Q).to(tl.int64)
    h_q = (pid_bh % H_Q).to(tl.int64)
    h_kv = h_q // GQA_GROUP

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d0 = tl.arange(0, D_HALF)
    offs_d1 = D_HALF + offs_d0
    m_mask = offs_m < Q_LEN

    q_base = Q + b * stride_qb + h_q * stride_qh
    do_base = dOut + b * stride_dob + h_q * stride_doh
    q0 = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d0[None, :] * stride_qd, mask=m_mask[:, None], other=0.0)
    q1 = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d1[None, :] * stride_qd, mask=m_mask[:, None], other=0.0)
    do0 = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d0[None, :] * stride_dod, mask=m_mask[:, None], other=0.0)
    do1 = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d1[None, :] * stride_dod, mask=m_mask[:, None], other=0.0)
    lse = tl.load(Lse + b * stride_lb + h_q * stride_lh + offs_m * stride_lm, mask=m_mask, other=0.0)
    delta = tl.load(Delta + b * stride_db + h_q * stride_dh + offs_m * stride_dm, mask=m_mask, other=0.0)

    if HAS_INTERVALS:
        q_first = tl.load(QFirst + b * stride_fb + offs_m * stride_fm, mask=m_mask, other=KV_LEN)
        q_last = tl.load(QLast + b * stride_lab + offs_m * stride_lam, mask=m_mask, other=-1)
        kv_lo = tl.maximum(tl.min(q_first, axis=0), 0)
        kv_hi = tl.minimum(tl.max(q_last, axis=0) + 1, KV_LEN)
        kv_lo = (kv_lo // BLOCK_N) * BLOCK_N
    else:
        kv_lo = 0
        kv_hi = tl.minimum(q_start + BLOCK_M, KV_LEN) if IS_CAUSAL else KV_LEN

    k_base = K + b * stride_kb + h_kv * stride_kh
    v_base = V + b * stride_vb + h_kv * stride_vh

    qk_scale = sm_scale * _LOG2E
    dq0 = tl.zeros([BLOCK_M, D_HALF], dtype=tl.float32)
    dq1 = tl.zeros([BLOCK_M, D_HALF], dtype=tl.float32)

    if kv_lo < kv_hi:
        for start_n in range(kv_lo, kv_hi, BLOCK_N):
            offs_n = start_n + offs_n_base
            n_mask = offs_n < KV_LEN

            k0 = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d0[None, :] * stride_kd, mask=n_mask[:, None], other=0.0)
            qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
            k1 = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d1[None, :] * stride_kd, mask=n_mask[:, None], other=0.0)
            qk = tl.dot(q1, tl.trans(k1), acc=qk, out_dtype=tl.float32)
            qk = qk * qk_scale

            if HAS_INTERVALS:
                allowed = (
                    m_mask[:, None]
                    & n_mask[None, :]
                    & (offs_n[None, :] >= q_first[:, None])
                    & (offs_n[None, :] <= q_last[:, None])
                )
                p = tl.where(allowed, tl.math.exp2(qk - lse[:, None]), 0.0)
            elif IS_CAUSAL:
                allowed = m_mask[:, None] & n_mask[None, :] & (offs_n[None, :] <= offs_m[:, None])
                p = tl.where(allowed, tl.math.exp2(qk - lse[:, None]), 0.0)
            else:
                allowed = m_mask[:, None] & n_mask[None, :]
                p = tl.where(allowed, tl.math.exp2(qk - lse[:, None]), 0.0)

            if K_EQ_V:
                dp = tl.dot(do0, tl.trans(k0), out_dtype=tl.float32)
                dp = tl.dot(do1, tl.trans(k1), acc=dp, out_dtype=tl.float32)
            else:
                v0 = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d0[None, :] * stride_vd, mask=n_mask[:, None], other=0.0)
                dp = tl.dot(do0, tl.trans(v0), out_dtype=tl.float32)
                v1 = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d1[None, :] * stride_vd, mask=n_mask[:, None], other=0.0)
                dp = tl.dot(do1, tl.trans(v1), acc=dp, out_dtype=tl.float32)

            ds = (p * (dp - delta[:, None]) * sm_scale).to(q0.dtype)
            dq0 = tl.dot(ds, k0, acc=dq0, out_dtype=tl.float32)
            dq1 = tl.dot(ds, k1, acc=dq1, out_dtype=tl.float32)

    dq_base = dQ + b * stride_dqb + h_q * stride_dqh
    tl.store(dq_base + offs_m[:, None] * stride_dqm + offs_d0[None, :] * stride_dqd, dq0.to(dQ.dtype.element_ty), mask=m_mask[:, None])
    tl.store(dq_base + offs_m[:, None] * stride_dqm + offs_d1[None, :] * stride_dqd, dq1.to(dQ.dtype.element_ty), mask=m_mask[:, None])


# ---------------------------------------------------------------------------
# Public Autograd Interface
# ---------------------------------------------------------------------------


def wide_head_supported(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """Return True when ``wide_head_attention`` handles ``(query, key, value)``."""
    return (
        query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and query.ndim == 4
        and key.ndim == 4
        and value.ndim == 4
        and query.shape[-1] == _WIDE_HEAD_DIM
        and key.shape[-1] == _WIDE_HEAD_DIM
        and value.shape[-1] == _WIDE_HEAD_DIM
        and query.shape[1] % key.shape[1] == 0
        and key.shape[1] == value.shape[1]
        and key.shape[2] == value.shape[2]
    )


class _WideHeadAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        q_first: torch.Tensor | None,
        q_last: torch.Tensor | None,
        kv_q_lo: torch.Tensor | None,
        kv_q_hi: torch.Tensor | None,
        scale: float,
        is_causal: bool,
    ) -> torch.Tensor:
        batch, h_q, q_len, dim = query.shape
        _, h_kv, kv_len, _ = key.shape
        gqa_group = h_q // h_kv
        k_is_v = key is value
        k_eq_v = k_is_v or (
            key.data_ptr() == value.data_ptr()
            and key.stride() == value.stride()
            and key.shape == value.shape
        )
        has_intervals = q_first is not None and q_last is not None

        # Output written directly in [B, Q_len, H_q, D] layout (matches Halo's attention interface)
        out = torch.empty((batch, q_len, h_q, dim), device=query.device, dtype=query.dtype)
        lse = torch.empty((batch, h_q, q_len), device=query.device, dtype=torch.float32)

        block_m, block_n, num_warps, num_stages = _select_fwd_config(k_eq_v, query.device)
        grid = (triton.cdiv(q_len, block_m), batch * h_q)

        # Dummy pointers when HAS_INTERVALS=False (never dereferenced)
        qf = q_first if has_intervals else lse
        ql = q_last if has_intervals else lse
        stride_fb = qf.stride(0) if has_intervals else 0
        stride_fm = qf.stride(1) if has_intervals else 0
        stride_lab = ql.stride(0) if has_intervals else 0
        stride_lam = ql.stride(1) if has_intervals else 0

        _wide_attn_fwd_kernel[grid](
            query,
            key,
            value,
            out,
            lse,
            qf,
            ql,
            float(scale),
            query.stride(0),
            query.stride(1),
            query.stride(2),
            query.stride(3),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            key.stride(3),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            value.stride(3),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            stride_fb,
            stride_fm,
            stride_lab,
            stride_lam,
            q_len,
            kv_len,
            H_Q=h_q,
            GQA_GROUP=gqa_group,
            D_HALF=_D_HALF,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            IS_CAUSAL=is_causal and not has_intervals,
            HAS_INTERVALS=has_intervals,
            K_EQ_V=k_eq_v,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(query, key, value, out, lse, q_first, q_last, kv_q_lo, kv_q_hi)
            ctx.scale = float(scale)
            ctx.is_causal = bool(is_causal)
            ctx.k_eq_v = k_eq_v
            ctx.k_is_v = k_is_v
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, out, lse, q_first, q_last, kv_q_lo, kv_q_hi = ctx.saved_tensors
        batch, h_q, q_len, dim = query.shape
        _, h_kv, kv_len, _ = key.shape
        gqa_group = h_q // h_kv
        has_intervals = q_first is not None and q_last is not None
        has_kv_bounds = has_intervals and kv_q_lo is not None and kv_q_hi is not None
        k_eq_v = ctx.k_eq_v
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        fuse_dkv = ctx.k_is_v and need_k and need_v

        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()

        delta = torch.empty((batch, h_q, q_len), device=query.device, dtype=torch.float32)
        pre_block_m = 64
        _wide_attn_bwd_preprocess_kernel[(triton.cdiv(q_len, pre_block_m), batch * h_q)](
            out,
            grad_out,
            delta,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            grad_out.stride(3),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            q_len,
            H_Q=h_q,
            D_HALF=_D_HALF,
            BLOCK_M=pre_block_m,
            num_warps=4,
        )

        qf = q_first if has_intervals else delta
        ql = q_last if has_intervals else delta
        stride_fb = qf.stride(0) if has_intervals else 0
        stride_fm = qf.stride(1) if has_intervals else 0
        stride_lab = ql.stride(0) if has_intervals else 0
        stride_lam = ql.stride(1) if has_intervals else 0

        grad_k = None
        grad_v = None
        if need_k or need_v:
            grad_k = torch.empty_like(key)
            grad_v = grad_k if fuse_dkv else torch.empty_like(value)
            dkv_bm, dkv_bn, dkv_warps, dkv_stages = _select_bwd_dkv_config(fuse_dkv, k_eq_v, query.device)

            klo = kv_q_lo if has_kv_bounds else delta
            khi = kv_q_hi if has_kv_bounds else delta
            stride_klob = klo.stride(0) if has_kv_bounds else 0
            stride_klon = klo.stride(1) if has_kv_bounds else 0
            stride_khib = khi.stride(0) if has_kv_bounds else 0
            stride_khin = khi.stride(1) if has_kv_bounds else 0

            _wide_attn_bwd_dkv_kernel[(triton.cdiv(kv_len, dkv_bn), batch * h_kv)](
                query,
                key,
                value,
                grad_out,
                lse,
                delta,
                grad_k,
                grad_v,
                qf,
                ql,
                klo,
                khi,
                ctx.scale,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                query.stride(3),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                key.stride(3),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                value.stride(3),
                grad_out.stride(0),
                grad_out.stride(1),
                grad_out.stride(2),
                grad_out.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                grad_k.stride(0),
                grad_k.stride(1),
                grad_k.stride(2),
                grad_k.stride(3),
                grad_v.stride(0),
                grad_v.stride(1),
                grad_v.stride(2),
                grad_v.stride(3),
                stride_fb,
                stride_fm,
                stride_lab,
                stride_lam,
                stride_klob,
                stride_klon,
                stride_khib,
                stride_khin,
                q_len,
                kv_len,
                H_KV=h_kv,
                GQA_GROUP=gqa_group,
                D_HALF=_D_HALF,
                BLOCK_M=dkv_bm,
                BLOCK_N=dkv_bn,
                IS_CAUSAL=ctx.is_causal and not has_intervals,
                HAS_INTERVALS=has_intervals,
                HAS_KV_BOUNDS=has_kv_bounds,
                K_EQ_V=k_eq_v,
                FUSE_DKV=fuse_dkv,
                num_warps=dkv_warps,
                num_stages=dkv_stages,
            )
            if fuse_dkv:
                # key is value: return fused dK+dV on key's slot and None on value's slot so
                # PyTorch autograd accumulates dK+dV once without double-counting.
                grad_v = None
            else:
                if not need_k:
                    grad_k = None
                if not need_v:
                    grad_v = None

        grad_q = None
        if need_q:
            grad_q = torch.empty_like(query)
            dq_bm, dq_bn, dq_warps, dq_stages = _select_bwd_dq_config(k_eq_v, query.device)
            _wide_attn_bwd_dq_kernel[(triton.cdiv(q_len, dq_bm), batch * h_q)](
                query,
                key,
                value,
                grad_out,
                lse,
                delta,
                grad_q,
                qf,
                ql,
                ctx.scale,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                query.stride(3),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                key.stride(3),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                value.stride(3),
                grad_out.stride(0),
                grad_out.stride(1),
                grad_out.stride(2),
                grad_out.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                grad_q.stride(0),
                grad_q.stride(1),
                grad_q.stride(2),
                grad_q.stride(3),
                stride_fb,
                stride_fm,
                stride_lab,
                stride_lam,
                q_len,
                kv_len,
                H_Q=h_q,
                GQA_GROUP=gqa_group,
                D_HALF=_D_HALF,
                BLOCK_M=dq_bm,
                BLOCK_N=dq_bn,
                IS_CAUSAL=ctx.is_causal and not has_intervals,
                HAS_INTERVALS=has_intervals,
                K_EQ_V=k_eq_v,
                num_warps=dq_warps,
                num_stages=dq_stages,
            )

        return grad_q, grad_k, grad_v, None, None, None, None, None, None


def wide_head_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    q_first: torch.Tensor | None = None,
    q_last: torch.Tensor | None = None,
    kv_q_lo: torch.Tensor | None = None,
    kv_q_hi: torch.Tensor | None = None,
    scaling: float | None = None,
    is_causal: bool = True,
) -> torch.Tensor:
    """Native-GQA ``head_dim=512`` FlashAttention returning ``[B, Q_len, H_q, D]``."""
    scale = (query.shape[-1] ** -0.5) if scaling is None else float(scaling)
    causal = q_first is None and is_causal and query.shape[-2] > 1
    if causal and key.shape[-2] > query.shape[-2]:
        # Matches PyTorch top-left causal SDPA & _matmul_global_attention: keys past q_len are never attended.
        k_is_v = key is value
        key = key[:, :, : query.shape[-2]]
        value = key if k_is_v else value[:, :, : query.shape[-2]]
    return _WideHeadAttentionFn.apply(query, key, value, q_first, q_last, kv_q_lo, kv_q_hi, scale, causal)
