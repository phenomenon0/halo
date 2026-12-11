"""Fused GLU combines for MoE expert compute: one row-strided Triton kernel pair serves SiLU, tanh-GELU and the clamped
SwiGLU family. :meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in place and returns its gradient as
one buffer, so the expert path copies on neither side of the activation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

logger = logging.getLogger(__name__)

# ``HALO_FUSED_GLU=0`` runs every combine eagerly on CUDA too, for a GPU where a GLU kernel fails to build.
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)

_SILU = 0
_GELU_TANH = 1
_CLAMPED_SILU = 2  # alpha-scaled SiLU with the clamps of the GptOss/DeepSeek-V4/Step-3.7 family

# torch's tanh-GELU, 0.5*x*(1 + tanh(sqrt(2/pi)*(x + k*x^3))); ``tl.constexpr`` because a ``@triton.jit``
# body reads only constexpr module globals.
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)

# Both saturating tails, both signs, zero and near-zero; it separates every registered ``ACT2FN`` activation.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def _computes_exactly(act_fn: object, reference_fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> bool:
    """Bit for bit over the probe vector; behavioural, as ``ACT2FN["silu"]`` is neither ``nn.SiLU`` nor ``F.silu``.
    Callers latch the result at construction, so an activation whose parameters train away keeps the kernel."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = reference_fn(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def is_silu_activation(act_fn: object) -> bool:
    return _computes_exactly(act_fn, torch.nn.functional.silu, "F.silu")


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Exact (erf) GELU is a different function from the tanh-GELU the kernel hardcodes."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "tanh-GELU")


def silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def gelu_tanh_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def gptoss_glu_eager(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def clamped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """DeepSeek-V4 and GLM-5 Next."""
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def silu_then_clamp_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step-3.7. Saturates at ``limit`` rather than ``silu(limit)``, and its gate gradient vanishes elsewhere."""
    return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


def _glu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """Keyed on the width alone, so the EP layer's small-token warmup compiles the binary a full dispatch runs. Tuned
    on the Gemma 4 and Qwen/GLM expert widths."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit
def _gelu_tanh_terms(gate):
    """tanh-GELU of ``gate``, and the tanh its derivative reuses."""
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit
def _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr):
    up_g = tl.minimum(tl.maximum(up, -limit), limit)
    if UP_PLUS_ONE:
        up_g = up_g + 1.0
    gate_a = gate if CLAMP_ACTIVATED else tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    activated = tl.minimum(glu, limit) if CLAMP_ACTIVATED else glu
    return activated, up_g, gate_a, s, glu


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            out = activated * up
        else:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            out = activated * up_g
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            dglu = s + gate_a * alpha * s * (1.0 - s)
            # As in torch, the bound itself is inside the clamp's pass-through interval.
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * up_g * dglu * gate_in
            dup = dout * activated * up_in
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _kernel_args(combine: GluCombine) -> dict:
    return {
        "alpha": combine.alpha,
        "limit": combine.limit,
        "ACTIVATION": combine.activation,
        "CLAMP_ACTIVATED": combine.clamp_activated,
        "UP_PLUS_ONE": combine.up_plus_one,
    }


def _glu_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    grid, tile = _glu_launch(n_rows, width)
    _glu_fwd_kernel[grid](gate, up, out, n_rows, width, gate.stride(0), up.stride(0), **_kernel_args(combine), **tile)
    return out


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
) -> None:
    n_rows, width = gate.shape
    grid, tile = _glu_launch(n_rows, width)
    _glu_bwd_kernel[grid](
        gate,
        up,
        grad_out.contiguous().view(n_rows, width),
        dgate,
        dup,
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        dgate.stride(0),
        dup.stride(0),
        **_kernel_args(combine),
        **tile,
    )


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.combine, ctx.shape = combine, shape
        return _glu_forward(gate2d, up2d, combine).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], ctx.combine)
        return grad.view(ctx.shape), None


# Iteration 2 Hopper/Blackwell high-occupancy + 128-bit vectorized launch constants.
_PACKED_BIAS_FWD_BLOCK_M = 512
_PACKED_BIAS_FWD_ROWS = 8
_PACKED_BIAS_BWD_BLOCK_M = 512
_PACKED_BIAS_BWD_ROWS_PER_SPLIT = 64
_PACKED_BIAS_BWD_MIN_SPLITS = 32
_PACKED_BIAS_BWD_MAX_SPLITS = 256


def _choose_bias_splits(n_rows: int, num_experts: int) -> int:
    """Host-side split count from Python ints only (zero GPU sync).

    Targets ~64 rows per CTA (e.g. 128 splits * 4 experts * 6 col_blocks = 3,072 CTAs at N=32,768)
    to saturate 132-160 SMs on H100/H200/B200/B300 while capping ``E * num_splits <= 1024`` so
    ``partial_dbias`` stays resident in L2 cache even at ``ep_size=1`` (E=32).
    """
    if n_rows <= 0 or num_experts <= 0:
        return 1
    max_for_mem = max(1, 1024 // num_experts)
    cap = min(_PACKED_BIAS_BWD_MAX_SPLITS, max_for_mem)
    if n_rows <= num_experts * _PACKED_BIAS_BWD_ROWS_PER_SPLIT:
        return max(1, min(_PACKED_BIAS_BWD_MIN_SPLITS, cap, triton.cdiv(n_rows, max(1, num_experts * 8))))
    return max(
        min(_PACKED_BIAS_BWD_MIN_SPLITS, cap),
        min(cap, triton.cdiv(n_rows, num_experts * _PACKED_BIAS_BWD_ROWS_PER_SPLIT)),
    )


def _offs_to_eids_glu(offs: torch.Tensor) -> torch.Tensor:
    starts = torch.cat([offs.new_zeros(1), offs[:-1]])
    counts = (offs - starts).clamp(min=0).to(torch.long)
    return torch.repeat_interleave(torch.arange(offs.shape[0], device=offs.device, dtype=torch.long), counts)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_packed_bias_fwd_kernel(
    gate_up_ptr,
    bias_ptr,
    eids_ptr,
    out_ptr,
    n_rows,
    width,
    stride_row,
    stride_bias_e,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width

    last_row = tl.minimum(row0 + ROWS - 1, n_rows - 1)
    eid0 = tl.load(eids_ptr + row0, mask=row0 < n_rows, other=0).to(tl.int64)
    eid_last = tl.load(eids_ptr + last_row, mask=row0 < n_rows, other=0).to(tl.int64)

    if eid0 == eid_last:
        bias_base = bias_ptr + eid0 * stride_bias_e
        bias_g = tl.load(bias_base + cols, mask=col_mask, other=0.0).to(tl.float32)
        bias_u = tl.load(bias_base + width + cols, mask=col_mask, other=0.0).to(tl.float32)
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            row_ptr = gate_up_ptr + row * stride_row
            gate = (tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32) + bias_g).to(
                gate_up_ptr.dtype.element_ty
            ).to(tl.float32)
            up = (tl.load(row_ptr + width + cols, mask=mask, other=0.0).to(tl.float32) + bias_u).to(
                gate_up_ptr.dtype.element_ty
            ).to(tl.float32)
            if ACTIVATION == 0:
                out = gate * tl.sigmoid(gate) * up
            elif ACTIVATION == 1:
                activated, _ = _gelu_tanh_terms(gate)
                out = activated * up
            else:
                activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
                out = activated * up_g
            tl.store(out_ptr + row * width + cols, out, mask=mask)
    else:
        for r in tl.static_range(ROWS):
            row = row0 + r
            row_valid = row < n_rows
            mask = col_mask & row_valid
            eid = tl.load(eids_ptr + row, mask=row_valid, other=0).to(tl.int64)
            bias_base = bias_ptr + eid * stride_bias_e
            bias_g = tl.load(bias_base + cols, mask=mask, other=0.0).to(tl.float32)
            bias_u = tl.load(bias_base + width + cols, mask=mask, other=0.0).to(tl.float32)
            row_ptr = gate_up_ptr + row * stride_row
            gate = (tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32) + bias_g).to(
                gate_up_ptr.dtype.element_ty
            ).to(tl.float32)
            up = (tl.load(row_ptr + width + cols, mask=mask, other=0.0).to(tl.float32) + bias_u).to(
                gate_up_ptr.dtype.element_ty
            ).to(tl.float32)
            if ACTIVATION == 0:
                out = gate * tl.sigmoid(gate) * up
            elif ACTIVATION == 1:
                activated, _ = _gelu_tanh_terms(gate)
                out = activated * up
            else:
                activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
                out = activated * up_g
            tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["num_splits", "compute_dbias"])
def _glu_packed_bias_bwd_kernel(
    gate_up_ptr,
    bias_ptr,
    offs_ptr,
    dout_ptr,
    dgate_up_ptr,
    partial_dbias_ptr,
    width,
    stride_row,
    stride_bias_e,
    stride_dout,
    stride_drow,
    num_splits,
    compute_dbias,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_e = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)

    cols = pid_c * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width

    start = tl.load(offs_ptr + pid_e - 1, mask=pid_e > 0, other=0).to(tl.int64)
    end = tl.load(offs_ptr + pid_e).to(tl.int64)
    seg_len = end - start

    acc_dg = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_du = tl.zeros((BLOCK_M,), dtype=tl.float32)

    if seg_len > 0:
        chunk = (seg_len + num_splits - 1) // num_splits
        r_begin = start + pid_s * chunk
        r_end = tl.minimum(r_begin + chunk, end)
        if r_begin < r_end:
            bias_base = bias_ptr + pid_e * stride_bias_e
            bias_g = tl.load(bias_base + cols, mask=col_mask, other=0.0).to(tl.float32)
            bias_u = tl.load(bias_base + width + cols, mask=col_mask, other=0.0).to(tl.float32)

            for row in range(r_begin, r_end):
                row_ptr = gate_up_ptr + row * stride_row
                gate = (tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32) + bias_g).to(
                    gate_up_ptr.dtype.element_ty
                ).to(tl.float32)
                up = (tl.load(row_ptr + width + cols, mask=col_mask, other=0.0).to(tl.float32) + bias_u).to(
                    gate_up_ptr.dtype.element_ty
                ).to(tl.float32)
                dout = tl.load(dout_ptr + row * stride_dout + cols, mask=col_mask, other=0.0).to(tl.float32)

                if ACTIVATION == 0:
                    sigmoid = tl.sigmoid(gate)
                    activated = gate * sigmoid
                    dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
                    dup = dout * activated
                elif ACTIVATION == 1:
                    activated, tanh_inner = _gelu_tanh_terms(gate)
                    inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
                    activation_grad = (
                        0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
                    )
                    dgate = dout * up * activation_grad
                    dup = dout * activated
                else:
                    activated, up_g, gate_a, s, glu = _clamped_glu_terms(
                        gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE
                    )
                    dglu = s + gate_a * alpha * s * (1.0 - s)
                    up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
                    gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
                    dgate = dout * up_g * dglu * gate_in
                    dup = dout * activated * up_in

                drow_ptr = dgate_up_ptr + row * stride_drow
                tl.store(drow_ptr + cols, dgate, mask=col_mask)
                tl.store(drow_ptr + width + cols, dup, mask=col_mask)

                if compute_dbias:
                    acc_dg += dgate.to(dgate_up_ptr.dtype.element_ty).to(tl.float32)
                    acc_du += dup.to(dgate_up_ptr.dtype.element_ty).to(tl.float32)

    if compute_dbias:
        out_base = partial_dbias_ptr + (pid_e * num_splits + pid_s) * (2 * width)
        tl.store(out_base + cols, acc_dg, mask=col_mask)
        tl.store(out_base + width + cols, acc_du, mask=col_mask)


class _FusedPackedBiasGLU(torch.autograd.Function):
    """Fused ``GluCombine.packed(gate_up + bias[expert])`` over sorted grouped-GEMM rows: row-parallel 128-bit
    vectorized forward + high-occupancy atomic-free deterministic fp32 split-row ``dbias`` backward."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        bias: torch.Tensor,
        offs: torch.Tensor,
        eids: torch.Tensor | None,
        combine: GluCombine,
    ) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        bias = bias.contiguous()
        offs_i32 = offs.to(torch.int32).contiguous()
        n_rows, two_m = rows2d.shape
        width = two_m // 2
        num_experts = bias.shape[0]
        ctx.save_for_backward(rows2d, bias, offs_i32)
        ctx.combine, ctx.shape = combine, shape

        out = torch.empty((n_rows, width), device=rows2d.device, dtype=rows2d.dtype)
        if n_rows > 0 and num_experts > 0:
            eids_t = _offs_to_eids_glu(offs_i32) if eids is None else eids.contiguous()
            grid = (triton.cdiv(n_rows, _PACKED_BIAS_FWD_ROWS), triton.cdiv(width, _PACKED_BIAS_FWD_BLOCK_M))
            _glu_packed_bias_fwd_kernel[grid](
                rows2d,
                bias,
                eids_t,
                out,
                n_rows,
                width,
                rows2d.stride(0),
                bias.stride(0),
                **_kernel_args(combine),
                BLOCK_M=_PACKED_BIAS_FWD_BLOCK_M,
                ROWS=_PACKED_BIAS_FWD_ROWS,
                num_warps=8,
            )
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows2d, bias, offs_i32 = ctx.saved_tensors
        n_rows, two_m = rows2d.shape
        width = two_m // 2
        num_experts = bias.shape[0]
        need_dbias = ctx.needs_input_grad[1]

        dgate_up = torch.empty((n_rows, two_m), device=rows2d.device, dtype=rows2d.dtype)
        if n_rows == 0 or num_experts == 0:
            dbias = torch.zeros_like(bias) if need_dbias else None
            return dgate_up.view(ctx.shape), dbias, None, None, None

        grad_out_2d = _as_rows(grad_out)
        col_blocks = triton.cdiv(width, _PACKED_BIAS_BWD_BLOCK_M)
        num_splits = _choose_bias_splits(n_rows, num_experts)
        partial_dbias = (
            torch.empty((num_experts, num_splits, two_m), device=rows2d.device, dtype=torch.float32)
            if need_dbias
            else dgate_up
        )
        _glu_packed_bias_bwd_kernel[(num_experts, num_splits, col_blocks)](
            rows2d,
            bias,
            offs_i32,
            grad_out_2d,
            dgate_up,
            partial_dbias,
            width,
            rows2d.stride(0),
            bias.stride(0),
            grad_out_2d.stride(0),
            dgate_up.stride(0),
            num_splits,
            int(need_dbias),
            **_kernel_args(ctx.combine),
            BLOCK_M=_PACKED_BIAS_BWD_BLOCK_M,
            num_warps=8,
        )
        if not need_dbias:
            dbias = None
        elif num_splits == 1:
            dbias = partial_dbias.squeeze(1).to(bias.dtype)
        else:
            dbias = partial_dbias.sum(dim=1).to(bias.dtype)
        return dgate_up.view(ctx.shape), dbias, None, None, None


def fused_glu_enabled() -> bool:
    return _FUSED_GLU_ENABLED


@dataclass(frozen=True)
class GluCombine:
    """``alpha`` and ``limit`` are runtime kernel arguments and the rest ``tl.constexpr``, so every layer with one
    combine shares one compilation."""

    activation: int
    alpha: float = 1.0
    limit: float = 0.0
    clamp_activated: bool = False
    up_plus_one: bool = False

    @classmethod
    def silu(cls) -> GluCombine:
        return cls(_SILU)

    @classmethod
    def gelu_tanh(cls) -> GluCombine:
        return cls(_GELU_TANH)

    @classmethod
    def clamped_silu(cls, limit: float, *, clamp_activated: bool = False) -> GluCombine:
        """The gate clamped before SiLU (DeepSeek-V4, GLM-5 Next) or, with ``clamp_activated``, after (Step-3.7)."""
        return cls(_CLAMPED_SILU, limit=float(limit), clamp_activated=clamp_activated)

    @classmethod
    def gptoss(cls, alpha: float, limit: float) -> GluCombine:
        return cls(_CLAMPED_SILU, alpha=float(alpha), limit=float(limit), up_plus_one=True)

    @property
    def name(self) -> str:
        if self.activation != _CLAMPED_SILU:
            return "silu" if self.activation == _SILU else "gelu_tanh"
        if self.up_plus_one:
            return "gptoss"
        return "silu_then_clamp" if self.clamp_activated else "clamped_silu"

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and fused_glu_enabled():
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def packed(
        self,
        gate_up: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        offs: torch.Tensor | None = None,
        eids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is None:
            if gate_up.is_cuda and fused_glu_enabled():
                return _FusedPackedGLU.apply(gate_up, self)
            return self._eager(*gate_up.chunk(2, dim=-1))
        if gate_up.is_cuda and fused_glu_enabled() and offs is not None:
            return _FusedPackedBiasGLU.apply(gate_up, bias, offs, eids, self)
        if eids is None:
            if offs is None:
                raise ValueError("GluCombine.packed(..., bias=...) requires offs or eids.")
            starts = torch.cat([offs.new_zeros(1), offs[:-1]])
            counts = (offs - starts).clamp(min=0).to(torch.long)
            eids = torch.repeat_interleave(torch.arange(offs.shape[0], device=offs.device, dtype=torch.long), counts)
        gate_up = gate_up + bias.index_select(0, eids).to(gate_up.dtype)
        return self._eager(*gate_up.chunk(2, dim=-1))

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.activation == _SILU:
            return silu_mul_eager(gate, up)
        if self.activation == _GELU_TANH:
            return gelu_tanh_mul_eager(gate, up)
        if self.up_plus_one:
            return gptoss_glu_eager(gate, up, self.alpha, self.limit)
        if self.clamp_activated:
            return silu_then_clamp_mul_eager(gate, up, self.limit)
        return clamped_silu_mul_eager(gate, up, self.limit)


def resolve_fused_glu_mul(act_fn: object) -> GluCombine | None:
    """The fused combine computing ``act_fn(gate) * up``, or None for the eager ``act_fn`` combine."""
    if is_silu_activation(act_fn):
        return GluCombine.silu()
    if is_gelu_tanh_activation(act_fn):
        return GluCombine.gelu_tanh()
    return None


def resolve_clamped_glu_mul(
    act_fn: object, limit: float, *, clamp_activated: bool
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused for a SiLU gate; any other activation runs the same clamps eagerly."""
    if is_silu_activation(act_fn):
        return GluCombine.clamped_silu(limit, clamp_activated=clamp_activated)

    def clamped_glu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        activated = act_fn(gate).clamp(max=limit) if clamp_activated else act_fn(gate.clamp(max=limit))
        return activated * up.clamp(min=-limit, max=limit)

    return clamped_glu_mul_eager
