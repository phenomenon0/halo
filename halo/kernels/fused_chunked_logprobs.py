"""Fast single-GEMM-per-chunk Triton head log-probs (+ optional entropy) for GRPO / offline GRPO.

Replaces ``halo.kernels.head_logprobs``'s dual vocab-tiled ``torch.compile`` loop (30-39 small
``VOCAB_TILE=16384`` GEMMs per sequence chunk + ``torch.compile`` warmup) with:
- Forward: 1 large cuBLAS GEMM ``[C, H] @ [H, V]`` per sequence chunk + 1 fused Triton kernel
  computing ``logit_scale``, ``softcap``, ``inv_t``, online ``log_z``, target log-prob, and
  optional entropy.
- Backward: 1 large cuBLAS GEMM ``[C, H] @ [H, V]`` + 1 fused Triton kernel overwriting
  ``d_raw_logits`` in-place + 1 ``d_hidden`` GEMM + 1 in-place ``dW.addmm_`` GEMM (0 extra
  ``[V, H]`` buffer; skipped completely when ``weight`` is frozen).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh as tl_tanh

from halo.env import env_flag

_TRITON_HEAD_LOGPROBS_ENABLED = env_flag("HALO_TRITON_HEAD_LOGPROBS", True)
_DEFAULT_CHUNK = 1024


def triton_head_logprobs_enabled() -> bool:
    return _TRITON_HEAD_LOGPROBS_ENABLED


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "vocab_size",
        "stride_row",
        "inv_t",
        "logit_scale",
        "softcap",
        "inv_softcap",
    ]
)
def _head_logprobs_fwd_kernel(
    logits_ptr,
    targets_ptr,
    logprobs_ptr,
    log_z_ptr,
    entropy_ptr,
    n_rows,
    vocab_size,
    stride_row,
    inv_t,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_T: tl.constexpr,
    COMPUTE_ENTROPY: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    target = tl.load(targets_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row * stride_row

    m_i = -float("inf")
    l_i = 0.0
    ez_i = 0.0
    target_z = 0.0

    offs_base = tl.arange(0, BLOCK_V)
    for v_start in range(0, vocab_size, BLOCK_V):
        cols = v_start + offs_base
        mask = cols < vocab_size
        raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        z = raw * logit_scale if HAS_LOGIT_SCALE else raw
        if HAS_SOFTCAP:
            z = softcap * tl_tanh(z * inv_softcap)
        if HAS_INV_T:
            z = z * inv_t

        z_masked = tl.where(mask, z, -float("inf"))
        block_max = tl.max(z_masked, axis=0)
        m_new = tl.maximum(m_i, block_max)
        alpha = tl.exp(m_i - m_new)
        p_block = tl.where(mask, tl.exp(z_masked - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p_block, axis=0)
        if COMPUTE_ENTROPY:
            ez_i = ez_i * alpha + tl.sum(p_block * tl.where(mask, z, 0.0), axis=0)
        m_i = m_new

        is_target = mask & (cols.to(tl.int64) == target)
        target_z += tl.sum(tl.where(is_target, z, 0.0), axis=0)

    log_z = m_i + tl.log(l_i)
    tl.store(log_z_ptr + row, log_z)
    tl.store(logprobs_ptr + row, target_z - log_z)
    if COMPUTE_ENTROPY:
        tl.store(entropy_ptr + row, log_z - ez_i / l_i)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "vocab_size",
        "stride_row",
        "inv_t",
        "logit_scale",
        "softcap",
        "inv_softcap",
    ]
)
def _head_logprobs_bwd_kernel(
    logits_ptr,
    targets_ptr,
    log_z_ptr,
    grad_logprobs_ptr,
    n_rows,
    vocab_size,
    stride_row,
    inv_t,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_INV_T: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Overwrites logits_ptr[row, :] in-place with dL/d(raw_logits)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    target = tl.load(targets_ptr + row).to(tl.int64)
    log_z = tl.load(log_z_ptr + row).to(tl.float32)
    g = tl.load(grad_logprobs_ptr + row).to(tl.float32)
    row_ptr = logits_ptr + row * stride_row

    # Fast exit for zero-gradient rows (e.g. masked or zero-advantage tokens).
    offs_base = tl.arange(0, BLOCK_V)
    if g == 0.0:
        for v_start in range(0, vocab_size, BLOCK_V):
            cols = v_start + offs_base
            mask = cols < vocab_size
            tl.store(row_ptr + cols, tl.zeros((BLOCK_V,), dtype=tl.float32), mask=mask)
        return

    g_t = g * inv_t if HAS_INV_T else g
    for v_start in range(0, vocab_size, BLOCK_V):
        cols = v_start + offs_base
        mask = cols < vocab_size
        raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        z_pre = raw * logit_scale if HAS_LOGIT_SCALE else raw
        if HAS_SOFTCAP:
            t = tl_tanh(z_pre * inv_softcap)
            z = softcap * t
        else:
            t = 0.0
            z = z_pre

        z_scaled = z * inv_t if HAS_INV_T else z
        p = tl.exp(z_scaled - log_z)
        is_target = cols.to(tl.int64) == target
        dz = tl.where(is_target, g_t * (1.0 - p), -g_t * p)

        if HAS_SOFTCAP:
            dz = dz * (1.0 - t * t)
        if HAS_LOGIT_SCALE:
            dz = dz * logit_scale

        tl.store(row_ptr + cols, dz, mask=mask)


class _FusedTritonHeadLogprobsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        bias: torch.Tensor | None,
        temperature: float,
        logit_scale: float | None,
        softcap: float | None,
        compute_entropy: bool,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = hidden.device
        h_dtype = hidden.dtype
        n_rows, hidden_size = hidden.shape
        vocab_size = weight.shape[0]

        h_2d = hidden.contiguous()
        t_1d = targets.contiguous()
        w_cast = weight if weight.dtype == h_dtype else weight.to(h_dtype)
        b_cast = None if bias is None else (bias if bias.dtype == h_dtype else bias.to(h_dtype))

        inv_t = 1.0 / float(temperature)
        has_inv_t = inv_t != 1.0
        has_logit_scale = logit_scale is not None and float(logit_scale) != 1.0
        has_softcap = softcap is not None and float(softcap) > 0.0
        l_scale = float(logit_scale) if has_logit_scale else 1.0
        s_cap = float(softcap) if has_softcap else 1.0
        inv_s_cap = 1.0 / s_cap if has_softcap else 1.0

        logprobs = torch.empty((n_rows,), device=device, dtype=torch.float32)
        log_z = torch.empty((n_rows,), device=device, dtype=torch.float32)
        entropy = torch.empty((n_rows,), device=device, dtype=torch.float32) if compute_entropy else logprobs.new_empty(0)

        block_v = 4096 if vocab_size >= 4096 else max(256, triton.next_power_of_2(vocab_size))
        num_warps = 8 if block_v >= 2048 else 4

        with torch.no_grad():
            for start in range(0, n_rows, chunk_size):
                end = min(start + chunk_size, n_rows)
                n_chunk = end - start
                logits = torch.mm(h_2d[start:end], w_cast.t())
                if b_cast is not None:
                    logits.add_(b_cast)
                _head_logprobs_fwd_kernel[(n_chunk,)](
                    logits,
                    t_1d[start:end],
                    logprobs[start:end],
                    log_z[start:end],
                    entropy[start:end] if compute_entropy else log_z[start:end],
                    n_chunk,
                    vocab_size,
                    logits.stride(0),
                    inv_t,
                    l_scale,
                    s_cap,
                    inv_s_cap,
                    HAS_LOGIT_SCALE=has_logit_scale,
                    HAS_SOFTCAP=has_softcap,
                    HAS_INV_T=has_inv_t,
                    COMPUTE_ENTROPY=compute_entropy,
                    BLOCK_V=block_v,
                    num_warps=num_warps,
                )

        ctx.save_for_backward(h_2d, weight, t_1d, bias if bias is not None else h_2d.new_empty(0), log_z)
        ctx.has_bias = bias is not None
        ctx.inv_t = inv_t
        ctx.has_inv_t = has_inv_t
        ctx.has_logit_scale = has_logit_scale
        ctx.has_softcap = has_softcap
        ctx.l_scale = l_scale
        ctx.s_cap = s_cap
        ctx.inv_s_cap = inv_s_cap
        ctx.chunk_size = chunk_size
        ctx.mark_non_differentiable(entropy)
        return logprobs, entropy

    @staticmethod
    def backward(ctx, grad_logprobs: torch.Tensor, _grad_entropy: torch.Tensor):
        h_2d, weight, t_1d, bias_or_empty, log_z = ctx.saved_tensors
        bias = bias_or_empty if ctx.has_bias else None
        device = h_2d.device
        h_dtype = h_2d.dtype
        n_rows, _ = h_2d.shape
        vocab_size = weight.shape[0]

        needs_h, needs_w, _, needs_b = ctx.needs_input_grad[:4]
        w_cast = weight if weight.dtype == h_dtype else weight.to(h_dtype)
        b_cast = None if bias is None else (bias if bias.dtype == h_dtype else bias.to(h_dtype))

        grad_h = torch.empty_like(h_2d) if needs_h else None
        grad_w = torch.zeros(weight.shape, device=device, dtype=torch.float32) if needs_w else None
        grad_b = torch.zeros((vocab_size,), device=device, dtype=torch.float32) if (bias is not None and needs_b) else None

        g_1d = grad_logprobs.contiguous().to(torch.float32)
        block_v = 4096 if vocab_size >= 4096 else max(256, triton.next_power_of_2(vocab_size))
        num_warps = 8 if block_v >= 2048 else 4

        with torch.no_grad():
            for start in range(0, n_rows, ctx.chunk_size):
                end = min(start + ctx.chunk_size, n_rows)
                n_chunk = end - start
                h_chunk = h_2d[start:end]
                logits = torch.mm(h_chunk, w_cast.t())
                if b_cast is not None:
                    logits.add_(b_cast)

                _head_logprobs_bwd_kernel[(n_chunk,)](
                    logits,
                    t_1d[start:end],
                    log_z[start:end],
                    g_1d[start:end],
                    n_chunk,
                    vocab_size,
                    logits.stride(0),
                    ctx.inv_t,
                    ctx.l_scale,
                    ctx.s_cap,
                    ctx.inv_s_cap,
                    HAS_LOGIT_SCALE=ctx.has_logit_scale,
                    HAS_SOFTCAP=ctx.has_softcap,
                    HAS_INV_T=ctx.has_inv_t,
                    BLOCK_V=block_v,
                    num_warps=num_warps,
                )

                # logits now holds d_raw_logits in h_dtype.
                if grad_h is not None:
                    torch.mm(logits, w_cast, out=grad_h[start:end])
                if grad_w is not None:
                    torch.addmm(grad_w, logits.t(), h_chunk, out_dtype=torch.float32, out=grad_w)
                if grad_b is not None:
                    grad_b.add_(logits.sum(dim=0, dtype=torch.float32))

        if grad_w is not None and grad_w.dtype != weight.dtype:
            grad_w = grad_w.to(weight.dtype)
        if grad_b is not None and grad_b.dtype != bias.dtype:
            grad_b = grad_b.to(bias.dtype)
        return grad_h, grad_w, None, grad_b, None, None, None, None, None


def triton_chunked_head_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    temperature: float,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    compute_entropy: bool = False,
    chunk_size: int = _DEFAULT_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drop-in fast CUDA path for single-target, zero-low-rank ``chunked_head_logprobs``."""
    logps, ent = _FusedTritonHeadLogprobsFn.apply(
        hidden.reshape(-1, hidden.shape[-1]),
        weight,
        targets.reshape(-1),
        bias,
        temperature,
        logit_scale,
        softcap,
        compute_entropy,
        chunk_size,
    )
    return logps.reshape(targets.shape), ent.reshape(targets.shape) if compute_entropy else None
