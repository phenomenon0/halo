"""Fused Triton kernels for Muse Glimmer (and compatible Gemma-style centered-RMSNorm models).

Covers every unfused eager elementwise surface across all 52 decoder layers when
``use_liger_kernel: false``:
1. ``fused_rms_norm`` / ``fused_centered_rms_norm`` / ``fused_centered_rms_norm_residual_add``:
   Single-pass Triton kernels for ``(offset + w) * x * rsqrt(mean(x^2) + eps)`` (weighted,
   weightless, and fused residual-add) with 100% deterministic persistent-CTA backward (zero
   fp32 atomics).
2. ``fused_qk_norm_scale_rope``:
   Fuses weightless Q/K RMSNorm + ``qk_scale_factor`` + optional half-split RoPE + ``[B,S,H,D]``
   -> ``[B,H,S,D]`` transpose for BOTH Q and K in a SINGLE kernel launch (14 eager ops -> 1).
3. ``fused_attn_sigmoid_gate``:
   Fuses arbitrary-stride ``attn_output.reshape(...) * sigmoid(gate)`` (eliminating
   ``.contiguous()`` copies and saved sigmoid tensors).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_MUSE_TRITON_ENABLED = env_flag("HALO_MUSE_GLIMMER_TRITON", True)


def muse_triton_enabled() -> bool:
    return _MUSE_TRITON_ENABLED


# ---------------------------------------------------------------------------
# 1. Fused RMSNorm / CenteredRMSNorm (+ optional ResidualAdd)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "n_cols", "stride_x", "stride_out", "stride_res", "eps"])
def _rmsnorm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    inv_rms_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_out,
    stride_res,
    eps,
    OFFSET: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / n_cols
    inv_rms = tl.math.rsqrt(mean_sq + eps)
    tl.store(inv_rms_ptr + row, inv_rms)

    y = x * inv_rms
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * (OFFSET + w)

    if HAS_RESIDUAL:
        res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0)
        # Cast norm output to residual dtype before addition to match stock `residual + norm(x)`.
        out = res + y.to(res.dtype)
        tl.store(out_ptr + row * stride_out + cols, out, mask=mask)
    else:
        tl.store(out_ptr + row * stride_out + cols, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_cols", "stride_x", "stride_dy", "stride_dx"])
def _rmsnorm_bwd_persistent_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    inv_rms_ptr,
    dx_ptr,
    dw_partial_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_dy,
    stride_dx,
    OFFSET: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    NEED_DW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Persistent-CTA backward: deterministic dw accumulation in registers, zero fp32 atomics."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    if HAS_WEIGHT:
        w_eff = OFFSET + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        w_eff = tl.full((BLOCK_N,), 1.0, dtype=tl.float32)

    if NEED_DW:
        dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    row = pid.to(tl.int64)
    while row < n_rows:
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.load(inv_rms_ptr + row).to(tl.float32)

        x_norm = x * inv_rms
        m = dy * w_eff
        c = tl.sum(m * x_norm, axis=0) / n_cols
        dx = inv_rms * (m - x_norm * c)
        tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)

        if NEED_DW:
            dw_acc += dy * x_norm
        row += num_progs

    if NEED_DW:
        tl.store(dw_partial_ptr + pid.to(tl.int64) * n_cols + cols, dw_acc, mask=mask)


def _rmsnorm_launch_config(n_cols: int) -> tuple[int, int]:
    block_n = triton.next_power_of_2(n_cols)
    if block_n < 128:
        block_n = 128
    if block_n >= 4096:
        num_warps = 8
    elif block_n >= 1024:
        num_warps = 4
    else:
        num_warps = 2
    return block_n, num_warps


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        residual: torch.Tensor | None,
        eps: float,
        offset: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        x_2d = x.reshape(-1, n_cols)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        n_rows = x_2d.shape[0]

        has_weight = weight is not None
        has_residual = residual is not None
        if has_residual:
            res_2d = residual.reshape(-1, n_cols)
            if res_2d.stride(-1) != 1:
                res_2d = res_2d.contiguous()
            res_stride = res_2d.stride(0)
        else:
            res_2d = x_2d  # unused dummy pointer
            res_stride = 0

        out = torch.empty((n_rows, n_cols), device=x.device, dtype=x.dtype)
        inv_rms = torch.empty((n_rows,), device=x.device, dtype=torch.float32)

        block_n, num_warps = _rmsnorm_launch_config(n_cols)
        _rmsnorm_fwd_kernel[(n_rows,)](
            x_2d,
            res_2d,
            weight if has_weight else x_2d,
            out,
            inv_rms,
            n_rows,
            n_cols,
            x_2d.stride(0),
            out.stride(0),
            res_stride,
            float(eps),
            OFFSET=float(offset),
            HAS_WEIGHT=has_weight,
            HAS_RESIDUAL=has_residual,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )

        ctx.save_for_backward(x_2d, inv_rms, weight if has_weight else x_2d.new_empty(0))
        ctx.has_weight = has_weight
        ctx.has_residual = has_residual
        ctx.offset = float(offset)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, inv_rms, weight_or_empty = ctx.saved_tensors
        n_rows, n_cols = x_2d.shape
        dy_2d = grad_out.reshape(-1, n_cols)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()

        has_weight = ctx.has_weight
        need_dw = has_weight and ctx.needs_input_grad[1]
        need_dx = ctx.needs_input_grad[0]
        need_dres = ctx.has_residual and ctx.needs_input_grad[2]

        if need_dx or need_dw:
            dx_2d = torch.empty((n_rows, n_cols), device=x_2d.device, dtype=x_2d.dtype)
            block_n, num_warps = _rmsnorm_launch_config(n_cols)
            sm_count = torch.cuda.get_device_properties(x_2d.device).multi_processor_count
            num_progs = min(n_rows, max(1, sm_count * 2))
            dw_partial = (
                torch.empty((num_progs, n_cols), device=x_2d.device, dtype=torch.float32)
                if need_dw
                else x_2d.new_empty(0)
            )
            _rmsnorm_bwd_persistent_kernel[(num_progs,)](
                x_2d,
                weight_or_empty,
                dy_2d,
                inv_rms,
                dx_2d,
                dw_partial,
                n_rows,
                n_cols,
                x_2d.stride(0),
                dy_2d.stride(0),
                dx_2d.stride(0),
                OFFSET=ctx.offset,
                HAS_WEIGHT=has_weight,
                NEED_DW=need_dw,
                BLOCK_N=block_n,
                num_warps=num_warps,
            )
            grad_x = dx_2d.view(ctx.orig_shape) if need_dx else None
            grad_w = dw_partial.sum(dim=0).to(weight_or_empty.dtype) if need_dw else None
        else:
            grad_x = None
            grad_w = None

        # d(residual + norm(x))/d(residual) = I (zero-copy pass-through!).
        grad_res = grad_out if need_dres else None
        return grad_x, grad_w, grad_res, None, None


def _can_use_triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None = None) -> bool:
    if not x.is_cuda or not _MUSE_TRITON_ENABLED or x.shape[-1] > 16384:
        return False
    if weight is not None and hasattr(weight, "to_local"):
        return False
    return True


def fused_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``(1.0 + weight) * x * rsqrt(mean(x^2) + eps)`` (MuseGlimmerTextCenteredRMSNorm)."""
    if not _can_use_triton_rmsnorm(x, weight):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())).type_as(x)
    return _FusedRMSNormFn.apply(x, weight, None, eps, 1.0)


def fused_centered_rms_norm_residual_add(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """``residual + CenteredRMSNorm(x, weight, eps)`` in a single Triton kernel."""
    if not _can_use_triton_rmsnorm(x, weight) or residual.shape != x.shape or residual.dtype != x.dtype:
        return residual + fused_centered_rms_norm(x, weight, eps)
    return _FusedRMSNormFn.apply(x, weight, residual, eps, 1.0)


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) [* weight]`` (MuseGlimmerRMSNorm, weighted or weightless)."""
    if not _can_use_triton_rmsnorm(x, weight):
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        if weight is not None:
            out = out * weight.float()
        return out.type_as(x)
    return _FusedRMSNormFn.apply(x, weight, None, eps, 0.0)


# ---------------------------------------------------------------------------
# 2. Fused Q/K Weightless RMSNorm + qk_scale_factor + RoPE + [B,S,H,D]->[B,H,S,D]
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "num_q_heads",
        "head_dim",
        "half_dim",
        "sq_b",
        "sq_s",
        "sq_h",
        "sk_b",
        "sk_s",
        "sk_h",
        "scos_b",
        "scos_s",
        "cos_b_len",
        "qk_scale",
        "eps",
    ]
)
def _qk_norm_scale_rope_fwd_kernel(
    q_in_ptr,
    k_in_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    inv_rms_ptr,
    seq_len,
    num_q_heads,
    num_kv_heads,
    head_dim,
    half_dim,
    sq_b,
    sq_s,
    sq_h,
    sk_b,
    sk_s,
    sk_h,
    scos_b,
    scos_s,
    cos_b_len,
    qk_scale,
    eps,
    HAS_ROPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    """Single launch over grid (B * S, H_q + H_kv) fusing norm + scale + RoPE + transpose."""
    t = tl.program_id(0).to(tl.int64)
    h_global = tl.program_id(1).to(tl.int64)
    total_heads = num_q_heads + num_kv_heads

    b = t // seq_len
    s = t - b * seq_len
    is_q = h_global < num_q_heads

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < half_dim

    if is_q:
        in_base = q_in_ptr + b * sq_b + s * sq_s + h_global * sq_h
        scale = qk_scale
        out_base = q_out_ptr + ((b * num_q_heads + h_global) * seq_len + s) * head_dim
    else:
        hk = h_global - num_q_heads
        in_base = k_in_ptr + b * sk_b + s * sk_s + hk * sk_h
        scale = 1.0
        out_base = k_out_ptr + ((b * num_kv_heads + hk) * seq_len + s) * head_dim

    x1 = tl.load(in_base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(in_base + half_dim + offs, mask=mask, other=0.0).to(tl.float32)

    mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / head_dim
    inv_rms = tl.math.rsqrt(mean_sq + eps)
    tl.store(inv_rms_ptr + t * total_heads + h_global, inv_rms)

    n1 = x1 * (inv_rms * scale)
    n2 = x2 * (inv_rms * scale)

    if HAS_ROPE:
        cb = b if cos_b_len > 1 else tl.full((), 0, dtype=tl.int64)
        cs_base = cb * scos_b + s * scos_s
        c1 = tl.load(cos_ptr + cs_base + offs, mask=mask, other=1.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_base + half_dim + offs, mask=mask, other=1.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_base + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_base + half_dim + offs, mask=mask, other=0.0).to(tl.float32)
        y1 = n1 * c1 - n2 * s1
        y2 = n2 * c2 + n1 * s2
    else:
        y1 = n1
        y2 = n2

    tl.store(out_base + offs, y1, mask=mask)
    tl.store(out_base + half_dim + offs, y2, mask=mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "num_q_heads",
        "head_dim",
        "half_dim",
        "sq_b",
        "sq_s",
        "sq_h",
        "sk_b",
        "sk_s",
        "sk_h",
        "sdq_b",
        "sdq_h",
        "sdq_s",
        "sdk_b",
        "sdk_h",
        "sdk_s",
        "scos_b",
        "scos_s",
        "cos_b_len",
        "qk_scale",
    ]
)
def _qk_norm_scale_rope_bwd_kernel(
    q_in_ptr,
    k_in_ptr,
    cos_ptr,
    sin_ptr,
    inv_rms_ptr,
    dq_out_ptr,
    dk_out_ptr,
    dq_in_ptr,
    dk_in_ptr,
    seq_len,
    num_q_heads,
    num_kv_heads,
    head_dim,
    half_dim,
    sq_b,
    sq_s,
    sq_h,
    sk_b,
    sk_s,
    sk_h,
    sdq_b,
    sdq_h,
    sdq_s,
    sdk_b,
    sdk_h,
    sdk_s,
    scos_b,
    scos_s,
    cos_b_len,
    qk_scale,
    HAS_ROPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    """Single launch over grid (B * S, H_q + H_kv) fusing inv-RoPE + scale + RMSNorm bwd + un-transpose."""
    t = tl.program_id(0).to(tl.int64)
    h_global = tl.program_id(1).to(tl.int64)
    total_heads = num_q_heads + num_kv_heads

    b = t // seq_len
    s = t - b * seq_len
    is_q = h_global < num_q_heads

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < half_dim

    if is_q:
        x_base = q_in_ptr + b * sq_b + s * sq_s + h_global * sq_h
        dy_base = dq_out_ptr + b * sdq_b + h_global * sdq_h + s * sdq_s
        dx_base = dq_in_ptr + ((b * seq_len + s) * num_q_heads + h_global) * head_dim
        scale = qk_scale
    else:
        hk = h_global - num_q_heads
        x_base = k_in_ptr + b * sk_b + s * sk_s + hk * sk_h
        dy_base = dk_out_ptr + b * sdk_b + hk * sdk_h + s * sdk_s
        dx_base = dk_in_ptr + ((b * seq_len + s) * num_kv_heads + hk) * head_dim
        scale = 1.0

    dy1 = tl.load(dy_base + offs, mask=mask, other=0.0).to(tl.float32)
    dy2 = tl.load(dy_base + half_dim + offs, mask=mask, other=0.0).to(tl.float32)

    if HAS_ROPE:
        cb = b if cos_b_len > 1 else tl.full((), 0, dtype=tl.int64)
        cs_base = cb * scos_b + s * scos_s
        c1 = tl.load(cos_ptr + cs_base + offs, mask=mask, other=1.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cs_base + half_dim + offs, mask=mask, other=1.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_base + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_base + half_dim + offs, mask=mask, other=0.0).to(tl.float32)
        dn1 = dy1 * c1 + dy2 * s2
        dn2 = -dy1 * s1 + dy2 * c2
    else:
        dn1 = dy1
        dn2 = dy2

    m1 = dn1 * scale
    m2 = dn2 * scale

    x1 = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + half_dim + offs, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.load(inv_rms_ptr + t * total_heads + h_global).to(tl.float32)

    xn1 = x1 * inv_rms
    xn2 = x2 * inv_rms
    c = (tl.sum(m1 * xn1, axis=0) + tl.sum(m2 * xn2, axis=0)) / head_dim
    dx1 = inv_rms * (m1 - xn1 * c)
    dx2 = inv_rms * (m2 - xn2 * c)

    tl.store(dx_base + offs, dx1, mask=mask)
    tl.store(dx_base + half_dim + offs, dx2, mask=mask)


class _FusedQKNormScaleRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        qk_scale_factor: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, num_q_heads, head_dim = q_raw.shape
        num_kv_heads = k_raw.shape[2]
        half_dim = head_dim // 2

        if q_raw.stride(-1) != 1:
            q_raw = q_raw.contiguous()
        if k_raw.stride(-1) != 1:
            k_raw = k_raw.contiguous()

        has_rope = cos is not None and sin is not None
        if has_rope:
            if cos.stride(-1) != 1:
                cos = cos.contiguous()
            if sin.stride(-1) != 1:
                sin = sin.contiguous()
            scos_b, scos_s = cos.stride(0), cos.stride(1)
            cos_b_len = cos.shape[0]
        else:
            cos = q_raw.new_empty(0)
            sin = q_raw.new_empty(0)
            scos_b, scos_s, cos_b_len = 0, 0, 0

        q_out = torch.empty((batch, num_q_heads, seq_len, head_dim), device=q_raw.device, dtype=q_raw.dtype)
        k_out = torch.empty((batch, num_kv_heads, seq_len, head_dim), device=k_raw.device, dtype=k_raw.dtype)
        inv_rms = torch.empty((batch * seq_len, num_q_heads + num_kv_heads), device=q_raw.device, dtype=torch.float32)

        block_half = max(32, triton.next_power_of_2(half_dim))
        num_warps = 2 if block_half <= 64 else 4

        _qk_norm_scale_rope_fwd_kernel[(batch * seq_len, num_q_heads + num_kv_heads)](
            q_raw,
            k_raw,
            cos,
            sin,
            q_out,
            k_out,
            inv_rms,
            seq_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            half_dim,
            q_raw.stride(0),
            q_raw.stride(1),
            q_raw.stride(2),
            k_raw.stride(0),
            k_raw.stride(1),
            k_raw.stride(2),
            scos_b,
            scos_s,
            cos_b_len,
            float(qk_scale_factor),
            float(eps),
            HAS_ROPE=has_rope,
            BLOCK_HALF=block_half,
            num_warps=num_warps,
        )

        ctx.save_for_backward(q_raw, k_raw, cos, sin, inv_rms)
        ctx.has_rope = has_rope
        ctx.qk_scale_factor = float(qk_scale_factor)
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        q_raw, k_raw, cos, sin, inv_rms = ctx.saved_tensors
        batch, seq_len, num_q_heads, head_dim = q_raw.shape
        num_kv_heads = k_raw.shape[2]
        half_dim = head_dim // 2

        if dq_out.stride(-1) != 1:
            dq_out = dq_out.contiguous()
        if dk_out.stride(-1) != 1:
            dk_out = dk_out.contiguous()

        dq_in = torch.empty((batch, seq_len, num_q_heads, head_dim), device=q_raw.device, dtype=q_raw.dtype)
        dk_in = torch.empty((batch, seq_len, num_kv_heads, head_dim), device=k_raw.device, dtype=k_raw.dtype)

        has_rope = ctx.has_rope
        scos_b = cos.stride(0) if has_rope else 0
        scos_s = cos.stride(1) if has_rope else 0
        cos_b_len = cos.shape[0] if has_rope else 0

        block_half = max(32, triton.next_power_of_2(half_dim))
        num_warps = 2 if block_half <= 64 else 4

        _qk_norm_scale_rope_bwd_kernel[(batch * seq_len, num_q_heads + num_kv_heads)](
            q_raw,
            k_raw,
            cos,
            sin,
            inv_rms,
            dq_out,
            dk_out,
            dq_in,
            dk_in,
            seq_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            half_dim,
            q_raw.stride(0),
            q_raw.stride(1),
            q_raw.stride(2),
            k_raw.stride(0),
            k_raw.stride(1),
            k_raw.stride(2),
            dq_out.stride(0),
            dq_out.stride(1),
            dq_out.stride(2),
            dk_out.stride(0),
            dk_out.stride(1),
            dk_out.stride(2),
            scos_b,
            scos_s,
            cos_b_len,
            ctx.qk_scale_factor,
            HAS_ROPE=has_rope,
            BLOCK_HALF=block_half,
            num_warps=num_warps,
        )
        return dq_in, dk_in, None, None, None, None


def fused_qk_norm_scale_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    qk_scale_factor: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``q_raw [B,S,Hq,D]``, ``k_raw [B,S,Hkv,D]`` -> ``(q [B,Hq,S,D], k [B,Hkv,S,D])``."""
    head_dim = q_raw.shape[-1]
    if not q_raw.is_cuda or not _MUSE_TRITON_ENABLED or head_dim % 2 != 0 or head_dim > 512:
        q = fused_rms_norm(q_raw.transpose(1, 2), None, eps) * qk_scale_factor
        k = fused_rms_norm(k_raw.transpose(1, 2), None, eps)
        if cos is not None and sin is not None:
            c = cos.unsqueeze(1)
            s = sin.unsqueeze(1)
            h = head_dim // 2
            q = (q * c) + (torch.cat((-q[..., h:], q[..., :h]), dim=-1) * s)
            k = (k * c) + (torch.cat((-k[..., h:], k[..., :h]), dim=-1) * s)
        return q, k
    return _FusedQKNormScaleRopeFn.apply(q_raw, k_raw, cos, sin, qk_scale_factor, eps)


# ---------------------------------------------------------------------------
# 3. Fused Attention Output Sigmoid Gate (arbitrary-stride [B, S, H, D] input)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_tokens", "num_heads", "head_dim", "sa_b", "sa_s", "sa_h", "sg_row", "so_row"])
def _attn_sigmoid_gate_fwd_kernel(
    attn_ptr,
    gate_ptr,
    out_ptr,
    seq_len,
    num_heads,
    head_dim,
    sa_b,
    sa_s,
    sa_h,
    sg_row,
    so_row,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = t // seq_len
    s = t - b * seq_len

    offs = tl.arange(0, BLOCK_D)
    mask = offs < head_dim

    a = tl.load(attn_ptr + b * sa_b + s * sa_s + h * sa_h + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + t * sg_row + h * head_dim + offs, mask=mask, other=0.0).to(tl.float32)
    y = a * tl.sigmoid(g)
    tl.store(out_ptr + t * so_row + h * head_dim + offs, y, mask=mask)


@triton.jit(do_not_specialize=["seq_len", "num_heads", "head_dim", "sa_b", "sa_s", "sa_h", "sg_row", "sdy_row"])
def _attn_sigmoid_gate_bwd_kernel(
    attn_ptr,
    gate_ptr,
    dy_ptr,
    da_ptr,
    dg_ptr,
    seq_len,
    num_heads,
    head_dim,
    sa_b,
    sa_s,
    sa_h,
    sg_row,
    sdy_row,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = t // seq_len
    s = t - b * seq_len

    offs = tl.arange(0, BLOCK_D)
    mask = offs < head_dim

    a = tl.load(attn_ptr + b * sa_b + s * sa_s + h * sa_h + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + t * sg_row + h * head_dim + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + t * sdy_row + h * head_dim + offs, mask=mask, other=0.0).to(tl.float32)

    sig = tl.sigmoid(g)
    da = dy * sig
    dg = dy * a * sig * (1.0 - sig)

    flat_out_off = (t * num_heads + h) * head_dim + offs
    tl.store(da_ptr + flat_out_off, da, mask=mask)
    tl.store(dg_ptr + flat_out_off, dg, mask=mask)


class _FusedAttnSigmoidGateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        # attn_out: [B, S, H, D] (possibly non-contiguous from SDPA/FA transpose), gate: [B, S, H*D].
        batch, seq_len, num_heads, head_dim = attn_out.shape
        if attn_out.stride(-1) != 1:
            attn_out = attn_out.contiguous()
        gate_2d = gate.reshape(batch * seq_len, num_heads * head_dim)
        if gate_2d.stride(-1) != 1:
            gate_2d = gate_2d.contiguous()

        out_2d = torch.empty((batch * seq_len, num_heads * head_dim), device=attn_out.device, dtype=attn_out.dtype)
        block_d = max(32, triton.next_power_of_2(head_dim))
        num_warps = 2 if block_d <= 128 else 4

        _attn_sigmoid_gate_fwd_kernel[(batch * seq_len, num_heads)](
            attn_out,
            gate_2d,
            out_2d,
            seq_len,
            num_heads,
            head_dim,
            attn_out.stride(0),
            attn_out.stride(1),
            attn_out.stride(2),
            gate_2d.stride(0),
            out_2d.stride(0),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )

        ctx.save_for_backward(attn_out, gate_2d)
        ctx.gate_shape = gate.shape
        return out_2d.view(batch, seq_len, num_heads * head_dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        attn_out, gate_2d = ctx.saved_tensors
        batch, seq_len, num_heads, head_dim = attn_out.shape
        dy_2d = grad_out.reshape(batch * seq_len, num_heads * head_dim)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()

        da = torch.empty((batch, seq_len, num_heads, head_dim), device=attn_out.device, dtype=attn_out.dtype)
        dg = torch.empty((batch * seq_len, num_heads * head_dim), device=gate_2d.device, dtype=gate_2d.dtype)

        block_d = max(32, triton.next_power_of_2(head_dim))
        num_warps = 2 if block_d <= 128 else 4

        _attn_sigmoid_gate_bwd_kernel[(batch * seq_len, num_heads)](
            attn_out,
            gate_2d,
            dy_2d,
            da,
            dg,
            seq_len,
            num_heads,
            head_dim,
            attn_out.stride(0),
            attn_out.stride(1),
            attn_out.stride(2),
            gate_2d.stride(0),
            dy_2d.stride(0),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return da, dg.view(ctx.gate_shape)


def fused_attn_sigmoid_gate(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``attn_out.reshape(B, S, -1) * sigmoid(gate)`` without ``.contiguous()`` copy."""
    if not attn_out.is_cuda or not _MUSE_TRITON_ENABLED or attn_out.dim() != 4 or attn_out.shape[-1] > 512:
        return attn_out.reshape(*gate.shape[:-1], -1).contiguous() * torch.sigmoid(gate)
    return _FusedAttnSigmoidGateFn.apply(attn_out, gate)
