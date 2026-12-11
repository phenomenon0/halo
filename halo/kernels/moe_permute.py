"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import sys

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.histogram import sync_free_bincount

_BLOCK_H = 1024
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
# Leaving ``grad_out_stride`` specialized lets Triton emit 128-bit vectorized loads on 16-aligned strides
# (both unpadded hidden=2880 and DeepEP-padded stride=3072 share the divisible-by-16 specialization).
@triton.jit(do_not_specialize=["weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    BLOCK_H: tl.constexpr,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    grid = (n_out, triton.cdiv(hidden, _BLOCK_H))
    _gather_reduce_kernel[grid](
        src,
        weight.contiguous() if weight is not None else src,
        inv_map.contiguous(),
        out,
        src.shape[0],
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        BLOCK_H=_BLOCK_H,
    )
    return out


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight)
    return padded_gather_reduce(src, inv_map, weight)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return grad_expert, None, None, None
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            _weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                expert_out if ctx.weight_grad else grad_expert,
                weights,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                hidden,
                grad_out.stride(0),
                int(ctx.weight_grad),
                BLOCK_H=_BLOCK_H,
            )
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None


_SEG_BIAS_FWD_BLOCK_H = 512
_SEG_BIAS_FWD_ROWS = 8
_SEG_BIAS_BWD_BLOCK_H = 512
_SEG_BIAS_BWD_ROWS_PER_SPLIT = 64
_SEG_BIAS_BWD_MIN_SPLITS = 32
_SEG_BIAS_BWD_MAX_SPLITS = 256


def _choose_seg_bias_splits(n_rows: int, num_experts: int) -> int:
    if n_rows <= 0 or num_experts <= 0:
        return 1
    cap = min(_SEG_BIAS_BWD_MAX_SPLITS, max(1, 1024 // num_experts))
    if n_rows <= num_experts * _SEG_BIAS_BWD_ROWS_PER_SPLIT:
        return max(1, min(_SEG_BIAS_BWD_MIN_SPLITS, cap, triton.cdiv(n_rows, max(1, num_experts * 8))))
    return max(
        min(_SEG_BIAS_BWD_MIN_SPLITS, cap),
        min(cap, triton.cdiv(n_rows, num_experts * _SEG_BIAS_BWD_ROWS_PER_SPLIT)),
    )


@triton.jit(do_not_specialize=["n_rows"])
def _segmented_bias_add_fwd_kernel(
    x_ptr,
    bias_ptr,
    eids_ptr,
    out_ptr,
    n_rows,
    hidden,
    stride_x,
    stride_bias_e,
    stride_out,
    BLOCK_H: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden

    last_row = tl.minimum(row0 + ROWS - 1, n_rows - 1)
    eid0 = tl.load(eids_ptr + row0, mask=row0 < n_rows, other=0).to(tl.int64)
    eid_last = tl.load(eids_ptr + last_row, mask=row0 < n_rows, other=0).to(tl.int64)

    if eid0 == eid_last:
        b = tl.load(bias_ptr + eid0 * stride_bias_e + cols, mask=col_mask, other=0.0).to(tl.float32)
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            val = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32) + b
            tl.store(out_ptr + row * stride_out + cols, val, mask=mask)
    else:
        for r in tl.static_range(ROWS):
            row = row0 + r
            row_valid = row < n_rows
            mask = col_mask & row_valid
            eid = tl.load(eids_ptr + row, mask=row_valid, other=0).to(tl.int64)
            b = tl.load(bias_ptr + eid * stride_bias_e + cols, mask=mask, other=0.0).to(tl.float32)
            val = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32) + b
            tl.store(out_ptr + row * stride_out + cols, val, mask=mask)


@triton.jit(do_not_specialize=["num_splits"])
def _segmented_bias_reduce_bwd_kernel(
    grad_out_ptr,
    offs_ptr,
    partial_dbias_ptr,
    hidden,
    stride_g,
    num_splits,
    BLOCK_H: tl.constexpr,
):
    pid_e = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)

    cols = pid_c * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden

    start = tl.load(offs_ptr + pid_e - 1, mask=pid_e > 0, other=0).to(tl.int64)
    end = tl.load(offs_ptr + pid_e).to(tl.int64)
    seg_len = end - start

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if seg_len > 0:
        chunk = (seg_len + num_splits - 1) // num_splits
        r_begin = start + pid_s * chunk
        r_end = tl.minimum(r_begin + chunk, end)
        for row in range(r_begin, r_end):
            acc += tl.load(grad_out_ptr + row * stride_g + cols, mask=col_mask, other=0.0).to(tl.float32)

    tl.store(partial_dbias_ptr + (pid_e * num_splits + pid_s) * hidden + cols, acc, mask=col_mask)


def _offs_to_eids(offs: torch.Tensor) -> torch.Tensor:
    starts = torch.cat([offs.new_zeros(1), offs[:-1]])
    counts = (offs - starts).clamp(min=0).to(torch.long)
    return torch.repeat_interleave(torch.arange(offs.shape[0], device=offs.device, dtype=torch.long), counts)


class MoEExpertBiasAdd(torch.autograd.Function):
    """Fused row-parallel 128-bit vectorized expert bias add ``x + bias[expert]`` with high-occupancy
    atomic-free fp32 segmented-reduce backward, replacing ``out + MoEExpertBiasGather.apply(bias, eids)``."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, bias: torch.Tensor, offs: torch.Tensor, eids: torch.Tensor | None = None
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32).contiguous()
        ctx.save_for_backward(offs_i32)
        ctx.num_experts = bias.shape[0]
        ctx.bias_dtype = bias.dtype

        if not x.is_cuda:
            if x.shape[0] == 0:
                return x.clone()
            eids_t = _offs_to_eids(offs_i32) if eids is None else eids
            return x + bias.index_select(0, eids_t).to(x.dtype)

        if x.stride(-1) != 1:
            x = x.contiguous()
        bias = bias.contiguous()
        n_rows, hidden = x.shape
        out = torch.empty((n_rows, hidden), device=x.device, dtype=x.dtype)
        if n_rows == 0 or bias.shape[0] == 0:
            return out

        eids_t = _offs_to_eids(offs_i32) if eids is None else eids.contiguous()
        grid = (triton.cdiv(n_rows, _SEG_BIAS_FWD_ROWS), triton.cdiv(hidden, _SEG_BIAS_FWD_BLOCK_H))
        _segmented_bias_add_fwd_kernel[grid](
            x,
            bias,
            eids_t,
            out,
            n_rows,
            hidden,
            x.stride(0),
            bias.stride(0),
            out.stride(0),
            BLOCK_H=_SEG_BIAS_FWD_BLOCK_H,
            ROWS=_SEG_BIAS_FWD_ROWS,
            num_warps=8,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (offs_i32,) = ctx.saved_tensors
        grad_x = grad_out if ctx.needs_input_grad[0] else None
        if not ctx.needs_input_grad[1]:
            return grad_x, None, None, None

        n_rows, hidden = grad_out.shape
        num_experts = ctx.num_experts
        if n_rows == 0 or num_experts == 0:
            return grad_x, torch.zeros((num_experts, hidden), device=grad_out.device, dtype=ctx.bias_dtype), None, None

        if not grad_out.is_cuda:
            eids = _offs_to_eids(offs_i32)
            dbias = torch.zeros((num_experts, hidden), device=grad_out.device, dtype=torch.float32)
            dbias.index_add_(0, eids, grad_out.float())
            return grad_x, dbias.to(ctx.bias_dtype), None, None

        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

        col_blocks = triton.cdiv(hidden, _SEG_BIAS_BWD_BLOCK_H)
        num_splits = _choose_seg_bias_splits(n_rows, num_experts)
        partial_dbias = torch.empty((num_experts, num_splits, hidden), device=grad_out.device, dtype=torch.float32)
        _segmented_bias_reduce_bwd_kernel[(num_experts, num_splits, col_blocks)](
            grad_out,
            offs_i32,
            partial_dbias,
            hidden,
            grad_out.stride(0),
            num_splits,
            BLOCK_H=_SEG_BIAS_BWD_BLOCK_H,
            num_warps=8,
        )
        if num_splits == 1:
            dbias = partial_dbias.squeeze(1).to(ctx.bias_dtype)
        else:
            dbias = partial_dbias.sum(dim=1).to(ctx.bias_dtype)
        return grad_x, dbias, None, None


def add_expert_bias_grouped(
    x: torch.Tensor, bias: torch.Tensor, offs: torch.Tensor, *, eids: torch.Tensor | None = None
) -> torch.Tensor:
    """Add per-expert ``bias`` to expert-sorted rows ``x`` using row-parallel Triton bias-add + fp32 segmented-reduce."""
    if x.is_cuda:
        return MoEExpertBiasAdd.apply(x, bias, offs, eids)
    if eids is not None:
        return x + MoEExpertBiasGather.apply(bias, eids).to(x.dtype)
    return MoEExpertBiasAdd.apply(x, bias, offs, eids)


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(num_tokens: int, hidden: int, top_k: int, device: torch.device, dtype: torch.dtype) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))


@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_bias_fwd_kernel(
    src_ptr,
    bias_ptr,
    eids_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    stride_src,
    stride_bias_e,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
        valid = src_row < n_src
        mask = col_mask & valid
        vals = tl.load(src_ptr + src_row * stride_src + cols, mask=mask, other=0.0).to(tl.float32)
        eid = tl.load(eids_ptr + src_row, mask=valid, other=0).to(tl.int64)
        b = tl.load(bias_ptr + eid * stride_bias_e + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        yb = (vals + b).to(src_ptr.dtype.element_ty).to(tl.float32)
        acc += yb * w
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


@triton.jit(do_not_specialize=["num_splits", "weight_grad", "bias_grad"])
def _weighted_bias_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    bias_ptr,
    weight_ptr,
    token_idx_ptr,
    offs_ptr,
    grad_expert_ptr,
    grad_weight_partial_ptr,
    partial_dbias_ptr,
    hidden,
    grad_out_stride,
    stride_expert,
    stride_bias_e,
    num_splits,
    col_blocks,
    weight_grad,
    bias_grad,
    BLOCK_H: tl.constexpr,
):
    pid_e = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)

    cols = pid_c * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden

    start = tl.load(offs_ptr + pid_e - 1, mask=pid_e > 0, other=0).to(tl.int64)
    end = tl.load(offs_ptr + pid_e).to(tl.int64)
    seg_len = end - start

    acc_db = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if seg_len > 0:
        chunk = (seg_len + num_splits - 1) // num_splits
        r_begin = start + pid_s * chunk
        r_end = tl.minimum(r_begin + chunk, end)
        if r_begin < r_end:
            bias_e = tl.load(bias_ptr + pid_e * stride_bias_e + cols, mask=col_mask, other=0.0).to(tl.float32)
            for row in range(r_begin, r_end):
                tok = tl.load(token_idx_ptr + row).to(tl.int64)
                w = tl.load(weight_ptr + row).to(tl.float32)
                g = tl.load(grad_out_ptr + tok * grad_out_stride + cols, mask=col_mask, other=0.0).to(tl.float32)
                ge = g * w
                tl.store(grad_expert_ptr + row * hidden + cols, ge, mask=col_mask)
                if bias_grad:
                    acc_db += ge.to(grad_expert_ptr.dtype.element_ty).to(tl.float32)
                if weight_grad:
                    y = tl.load(expert_out_ptr + row * stride_expert + cols, mask=col_mask, other=0.0).to(tl.float32)
                    yb = (y + bias_e).to(expert_out_ptr.dtype.element_ty).to(tl.float32)
                    partial_dot = tl.sum(g * yb, axis=0)
                    tl.store(grad_weight_partial_ptr + row * col_blocks + pid_c, partial_dot)

    if bias_grad:
        tl.store(partial_dbias_ptr + (pid_e * num_splits + pid_s) * hidden + cols, acc_db, mask=col_mask)


class MoEWeightedBiasUnpermute(torch.autograd.Function):
    """Fused ``out[r] = sum_k w[j] * (expert_out[j] + bias[eid[j]])`` with single-pass tiled backward
    computing ``grad_expert``, ``grad_weights``, and deterministic atomic-free fp32 ``grad_bias``."""

    @staticmethod
    def forward(
        ctx,
        expert_out: torch.Tensor,
        bias: torch.Tensor,
        weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
        eids: torch.Tensor,
    ) -> torch.Tensor:
        if expert_out.stride(-1) != 1:
            expert_out = expert_out.contiguous()
        bias = bias.contiguous()
        weights = weights.contiguous()
        sorted_token_idx = sorted_token_idx.contiguous()
        inv_map = inv_map.contiguous()
        offs_i32 = offs.to(torch.int32).contiguous()
        eids_c = eids.contiguous()

        ctx.weight_grad = ctx.needs_input_grad[2]
        ctx.bias_grad = ctx.needs_input_grad[1]
        ctx.num_experts = bias.shape[0]
        ctx.bias_dtype = bias.dtype
        ctx.save_for_backward(
            expert_out if ctx.weight_grad else None,
            bias,
            weights,
            sorted_token_idx,
            offs_i32,
            eids_c if not expert_out.is_cuda else None,
        )

        n_out, top_k = inv_map.shape
        hidden = expert_out.shape[-1]
        out = torch.empty((n_out, hidden), device=expert_out.device, dtype=expert_out.dtype)
        if n_out == 0:
            return out

        if not expert_out.is_cuda:
            y = expert_out.float() + bias.index_select(0, eids_c).float()
            src = (y * weights.float().unsqueeze(-1)).to(expert_out.dtype)
            pad = src.new_zeros(1, hidden)
            return torch.cat([src, pad], 0)[inv_map].sum(dim=1)

        grid = (n_out, triton.cdiv(hidden, _SEG_BIAS_FWD_BLOCK_H))
        _gather_reduce_bias_fwd_kernel[grid](
            expert_out,
            bias,
            eids_c,
            weights,
            inv_map,
            out,
            expert_out.shape[0],
            hidden,
            expert_out.stride(0),
            bias.stride(0),
            TOP_K=top_k,
            BLOCK_H=_SEG_BIAS_FWD_BLOCK_H,
            num_warps=8,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        expert_out, bias, weights, sorted_token_idx, offs_i32, eids_cpu = ctx.saved_tensors
        n_sorted = sorted_token_idx.shape[0]
        hidden = grad_out.shape[-1]
        num_experts = ctx.num_experts

        if not grad_out.is_cuda:
            if n_sorted == 0:
                ge = torch.empty((0, hidden), device=grad_out.device, dtype=grad_out.dtype)
                gb = (
                    torch.zeros((num_experts, hidden), device=grad_out.device, dtype=ctx.bias_dtype)
                    if ctx.bias_grad
                    else None
                )
                gw = torch.empty(0, device=grad_out.device, dtype=weights.dtype) if ctx.weight_grad else None
                return ge, gb, gw, None, None, None, None
            gathered = grad_out.index_select(0, sorted_token_idx)
            ge_fp32 = gathered.float() * weights.float().unsqueeze(-1)
            grad_expert = ge_fp32.to(grad_out.dtype)
            grad_bias = None
            if ctx.bias_grad:
                db = torch.zeros((num_experts, hidden), device=grad_out.device, dtype=torch.float32)
                db.index_add_(0, eids_cpu, ge_fp32)
                grad_bias = db.to(ctx.bias_dtype)
            grad_weights = None
            if ctx.weight_grad:
                y = expert_out.float() + bias.index_select(0, eids_cpu).float()
                grad_weights = (gathered.float() * y).sum(-1).to(weights.dtype)
            return grad_expert, grad_bias, grad_weights, None, None, None, None

        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        if n_sorted == 0 or num_experts == 0:
            grad_bias = (
                torch.zeros((num_experts, hidden), device=grad_out.device, dtype=ctx.bias_dtype)
                if ctx.bias_grad
                else None
            )
            grad_weights = torch.empty(0, device=grad_out.device, dtype=weights.dtype) if ctx.weight_grad else None
            return grad_expert, grad_bias, grad_weights, None, None, None, None

        col_blocks = triton.cdiv(hidden, _SEG_BIAS_BWD_BLOCK_H)
        num_splits = _choose_seg_bias_splits(n_sorted, num_experts)
        grad_weight_partial = (
            torch.empty((n_sorted, col_blocks), device=grad_out.device, dtype=torch.float32)
            if ctx.weight_grad
            else grad_expert
        )
        partial_dbias = (
            torch.empty((num_experts, num_splits, hidden), device=grad_out.device, dtype=torch.float32)
            if ctx.bias_grad
            else grad_expert
        )
        _weighted_bias_unpermute_bwd_kernel[(num_experts, num_splits, col_blocks)](
            grad_out,
            expert_out if ctx.weight_grad else grad_expert,
            bias,
            weights,
            sorted_token_idx,
            offs_i32,
            grad_expert,
            grad_weight_partial,
            partial_dbias,
            hidden,
            grad_out.stride(0),
            expert_out.stride(0) if ctx.weight_grad else hidden,
            bias.stride(0),
            num_splits,
            col_blocks,
            int(ctx.weight_grad),
            int(ctx.bias_grad),
            BLOCK_H=_SEG_BIAS_BWD_BLOCK_H,
            num_warps=8,
        )
        grad_bias = None
        if ctx.bias_grad:
            grad_bias = (
                partial_dbias.squeeze(1).to(ctx.bias_dtype)
                if num_splits == 1
                else partial_dbias.sum(dim=1).to(ctx.bias_dtype)
            )
        grad_weights = grad_weight_partial.sum(dim=-1).to(weights.dtype) if ctx.weight_grad else None
        return grad_expert, grad_bias, grad_weights, None, None, None, None


def warm_weighted_bias_unpermute_kernels(
    num_tokens: int,
    hidden: int,
    top_k: int,
    num_experts: int,
    device: torch.device,
    dtype: torch.dtype,
    bias_dtype: torch.dtype,
) -> None:
    """Compile :class:`MoEWeightedBiasUnpermute` forward and backward before the first EP dispatch."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    eids = torch.arange(n_sorted, device=device, dtype=torch.long) % max(1, num_experts)
    eids, _ = torch.sort(eids)
    counts = sync_free_bincount(eids, max(1, num_experts), dtype=torch.int32)
    offs = counts.cumsum(0, dtype=torch.int32)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    bias = torch.zeros((max(1, num_experts), hidden), device=device, dtype=bias_dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    out = MoEWeightedBiasUnpermute.apply(expert_out, bias, weights, sorted_token_idx, inv_map, offs, eids)
    torch.autograd.grad(out.sum(), (expert_out, bias, weights))


@triton.jit(do_not_specialize=["n_rows"])
def _aux_loss_fwd_kernel(
    logits_ptr,
    mask_ptr,
    partial_prob_ptr,
    partial_tok_ptr,
    n_rows,
    num_experts,
    stride_l,
    stride_n,
    n_blocks,
    HAS_MASK: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    E_PAD: tl.constexpr,
):
    pid_l = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1).to(tl.int64)

    rows = pid_b * BLOCK_N + tl.arange(0, BLOCK_N)
    e = tl.arange(0, E_PAD)
    row_valid = rows < n_rows
    e_valid = e < num_experts
    tile_mask = row_valid[:, None] & e_valid[None, :]

    ptrs = logits_ptr + pid_l * stride_l + rows[:, None] * stride_n + e[None, :]
    x = tl.load(ptrs, mask=tile_mask, other=-float("inf")).to(tl.float32)

    x_max = tl.where(row_valid, tl.max(x, axis=1), 0.0)
    ex = tl.exp(tl.where(tile_mask, x - x_max[:, None], -float("inf")))
    denom = tl.sum(ex, axis=1)
    probs = tl.where(tile_mask, ex / tl.where(row_valid, denom, 1.0)[:, None], 0.0)

    work = tl.where(tile_mask, probs, -1.0)
    sel = tl.zeros((BLOCK_N, E_PAD), dtype=tl.float32)
    for _ in tl.static_range(TOP_K):
        idx = tl.argmax(work, axis=1)
        hit = (e[None, :] == idx[:, None]) & tile_mask
        sel += tl.where(hit, 1.0, 0.0)
        work = tl.where(hit, -1.0, work)

    if HAS_MASK:
        m = tl.load(mask_ptr + rows, mask=row_valid, other=0.0).to(tl.float32)
    else:
        m = tl.where(row_valid, 1.0, 0.0).to(tl.float32)

    prob_sum = tl.sum(probs * m[:, None], axis=0)
    tok_sum = tl.sum(sel * m[:, None], axis=0)

    out_off = (pid_l * n_blocks + pid_b) * num_experts + e
    tl.store(partial_prob_ptr + out_off, prob_sum, mask=e_valid)
    tl.store(partial_tok_ptr + out_off, tok_sum, mask=e_valid)


@triton.jit(do_not_specialize=["n_rows"])
def _aux_loss_bwd_kernel(
    logits_ptr,
    mask_ptr,
    tok_per_expert_ptr,
    grad_loss_ptr,
    total_rows_ptr,
    grad_logits_ptr,
    n_rows,
    num_experts,
    stride_l,
    stride_n,
    HAS_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    E_PAD: tl.constexpr,
):
    pid_l = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1).to(tl.int64)

    rows = pid_b * BLOCK_N + tl.arange(0, BLOCK_N)
    e = tl.arange(0, E_PAD)
    row_valid = rows < n_rows
    e_valid = e < num_experts
    tile_mask = row_valid[:, None] & e_valid[None, :]

    ptrs = logits_ptr + pid_l * stride_l + rows[:, None] * stride_n + e[None, :]
    x = tl.load(ptrs, mask=tile_mask, other=-float("inf")).to(tl.float32)

    x_max = tl.where(row_valid, tl.max(x, axis=1), 0.0)
    ex = tl.exp(tl.where(tile_mask, x - x_max[:, None], -float("inf")))
    denom = tl.sum(ex, axis=1)
    probs = tl.where(tile_mask, ex / tl.where(row_valid, denom, 1.0)[:, None], 0.0)

    t = tl.load(tok_per_expert_ptr + e, mask=e_valid, other=0.0).to(tl.float32)
    grad_loss = tl.load(grad_loss_ptr).to(tl.float32)
    total_rows = tl.load(total_rows_ptr).to(tl.float32)
    scale = grad_loss * num_experts / total_rows

    if HAS_MASK:
        m = tl.load(mask_ptr + rows, mask=row_valid, other=0.0).to(tl.float32)
    else:
        m = tl.where(row_valid, 1.0, 0.0).to(tl.float32)

    dot = tl.sum(probs * t[None, :], axis=1)
    grad_x = (scale * m)[:, None] * probs * (t[None, :] - dot[:, None])
    tl.store(grad_logits_ptr + pid_l * stride_l + rows[:, None] * stride_n + e[None, :], grad_x, mask=tile_mask)


class FusedLoadBalancingLoss(torch.autograd.Function):
    """Fused batched router load-balancing aux loss over ``[L, N, E]`` stacked gate logits with fp32 softmax."""

    @staticmethod
    def forward(
        ctx,
        stacked_logits: torch.Tensor,
        num_experts: int,
        top_k: int,
        flat_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        stacked_logits = stacked_logits.contiguous()
        n_layers, n_rows, _ = stacked_logits.shape
        device = stacked_logits.device
        e_pad = max(16, triton.next_power_of_2(num_experts))
        block_n = 128 if e_pad <= 64 else 64
        n_blocks = triton.cdiv(n_rows, block_n)

        has_mask = flat_mask is not None
        mask_t = flat_mask.contiguous() if has_mask else stacked_logits
        partial_prob = torch.empty((n_layers * n_blocks, num_experts), device=device, dtype=torch.float32)
        partial_tok = torch.empty((n_layers * n_blocks, num_experts), device=device, dtype=torch.float32)

        _aux_loss_fwd_kernel[(n_layers, n_blocks)](
            stacked_logits,
            mask_t,
            partial_prob,
            partial_tok,
            n_rows,
            num_experts,
            stacked_logits.stride(0),
            stacked_logits.stride(1),
            n_blocks,
            HAS_MASK=has_mask,
            TOP_K=top_k,
            BLOCK_N=block_n,
            E_PAD=e_pad,
            num_warps=4,
        )
        router_prob_sum = partial_prob.sum(dim=0)
        tokens_per_expert_sum = partial_tok.sum(dim=0)
        if has_mask:
            total_rows = flat_mask.sum(dtype=torch.float32) * float(n_layers)
        else:
            total_rows = torch.tensor(float(n_rows * n_layers), device=device, dtype=torch.float32)

        tokens_per_expert = tokens_per_expert_sum / total_rows
        router_prob_per_expert = router_prob_sum / total_rows
        overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert) * num_experts

        ctx.save_for_backward(
            stacked_logits,
            tokens_per_expert,
            total_rows,
            flat_mask if has_mask else None,
        )
        ctx.meta = (num_experts, block_n, e_pad)
        return overall_loss

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        stacked_logits, tokens_per_expert, total_rows, flat_mask = ctx.saved_tensors
        num_experts, block_n, e_pad = ctx.meta
        n_layers, n_rows, _ = stacked_logits.shape
        n_blocks = triton.cdiv(n_rows, block_n)
        has_mask = flat_mask is not None
        mask_t = flat_mask if has_mask else stacked_logits
        grad_logits = torch.empty_like(stacked_logits)
        _aux_loss_bwd_kernel[(n_layers, n_blocks)](
            stacked_logits,
            mask_t,
            tokens_per_expert,
            grad_loss.reshape(()).contiguous(),
            total_rows,
            grad_logits,
            n_rows,
            num_experts,
            stacked_logits.stride(0),
            stacked_logits.stride(1),
            HAS_MASK=has_mask,
            BLOCK_N=block_n,
            E_PAD=e_pad,
            num_warps=4,
        )
        return grad_logits, None, None, None


_ORIG_GPTOSS_AUX_LOSS = None
_FUSED_AUX_LOSS_ENABLED = env_flag("HALO_FUSED_AUX_LOSS", True)


def fused_load_balancing_loss_func(
    gate_logits: torch.Tensor | tuple[torch.Tensor, ...] | None,
    num_experts: int | None = None,
    top_k: int = 2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    """Drop-in fused Triton replacement for GPT-OSS ``load_balancing_loss_func``."""
    if gate_logits is None or not isinstance(gate_logits, tuple) or len(gate_logits) == 0:
        return 0
    first = gate_logits[0]
    if (
        not _FUSED_AUX_LOSS_ENABLED
        or not isinstance(first, torch.Tensor)
        or not first.is_cuda
        or num_experts is None
        or num_experts <= 0
        or num_experts > 256
        or first.ndim != 2
        or first.shape[0] == 0
        or any(
            not isinstance(g, torch.Tensor) or g.device != first.device or g.shape != first.shape or g.dtype != first.dtype
            for g in gate_logits
        )
    ):
        if _ORIG_GPTOSS_AUX_LOSS is not None:
            return _ORIG_GPTOSS_AUX_LOSS(gate_logits, num_experts=num_experts, top_k=top_k, attention_mask=attention_mask)
        compute_device = first.device
        histc_dtype = torch.float32 if compute_device.type in ("cpu", "mps") else torch.int32
        tokens_per_expert_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
        router_prob_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
        total_rows = 0.0
        flat_mask = (
            attention_mask.reshape(-1).to(device=compute_device, dtype=torch.float32)
            if attention_mask is not None
            else None
        )
        for layer_gate in gate_logits:
            routing_weights = torch.nn.functional.softmax(layer_gate.to(compute_device), dim=-1)
            _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
            if flat_mask is None:
                tokens_per_expert_sum = tokens_per_expert_sum + torch.histc(
                    selected_experts.reshape(-1).to(histc_dtype), bins=num_experts, min=0, max=num_experts
                )
                router_prob_sum = router_prob_sum + routing_weights.float().sum(dim=0)
                total_rows = total_rows + routing_weights.shape[0]
            else:
                tokens_per_expert_sum = tokens_per_expert_sum + torch.zeros(
                    num_experts, dtype=torch.float32, device=compute_device
                ).scatter_add_(0, selected_experts.reshape(-1), flat_mask.repeat_interleave(top_k))
                router_prob_sum = router_prob_sum + (routing_weights.float() * flat_mask.unsqueeze(-1)).sum(dim=0)
                total_rows = total_rows + flat_mask.sum()
        return torch.sum((tokens_per_expert_sum / total_rows) * (router_prob_sum / total_rows).unsqueeze(0)) * num_experts

    flat_mask = None
    if attention_mask is not None:
        if attention_mask.numel() != first.shape[0]:
            if _ORIG_GPTOSS_AUX_LOSS is not None:
                return _ORIG_GPTOSS_AUX_LOSS(
                    gate_logits, num_experts=num_experts, top_k=top_k, attention_mask=attention_mask
                )
        flat_mask = attention_mask.reshape(-1).to(device=first.device, dtype=torch.float32)
    stacked = torch.stack(gate_logits, dim=0)
    return FusedLoadBalancingLoss.apply(stacked, num_experts, top_k, flat_mask)


def install_fused_gptoss_aux_loss() -> None:
    """Install :func:`fused_load_balancing_loss_func` on GPT-OSS modeling and Liger modules (idempotent)."""
    global _ORIG_GPTOSS_AUX_LOSS
    if not _FUSED_AUX_LOSS_ENABLED:
        return
    for mod_name in (
        "transformers.models.gpt_oss.modeling_gpt_oss",
        "liger_kernel.transformers.model.gpt_oss",
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            try:
                __import__(mod_name)
                mod = sys.modules.get(mod_name)
            except Exception:
                continue
        if mod is not None and hasattr(mod, "load_balancing_loss_func"):
            current = getattr(mod, "load_balancing_loss_func")
            if current is not fused_load_balancing_loss_func:
                if _ORIG_GPTOSS_AUX_LOSS is None:
                    _ORIG_GPTOSS_AUX_LOSS = current
                setattr(mod, "load_balancing_loss_func", fused_load_balancing_loss_func)
