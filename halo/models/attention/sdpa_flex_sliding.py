"""The ``sdpa_flex_sliding`` attention: masked causal layers on compiled FlexAttention, wide-head global layers on
matmul attention or, on packed rows past its budget, mem-efficient attention per document; the rest on ``sdpa``."""

from __future__ import annotations

import logging

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.hardware import is_hopper_gpu
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.kernels.gemma4_fused_head import install_gemma4_runtime_optimizations
from halo.kernels.wide_head_attention import (
    key_intervals_async,
    wide_head_attention,
    wide_head_supported,
)
from halo.log import warn_once
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import AttentionCall, attention_call, attention_calls, has_sliding_window_layers
from halo.models.introspection.config_access import get_config_field
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    declared_model_class,
    effective_attn_implementation,
    flash_attention_deterministic,
    flash_kernel,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
)

logger = logging.getLogger(__name__)

SDPA_FLEX_SLIDING = "sdpa_flex_sliding"

# A call carrying any of these keeps SDPA.
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")

# Saved for backward per score: the fp32 softmax output and the 16-bit weights.
_SAVED_BYTES_PER_SCORE = 6
# 16 heads at 4,096 tokens per row; past it a global layer moves to mem-efficient SDPA.
MATMUL_GLOBAL_BUDGET_BYTES = 2 * 2**30

# Tuned on Gemma 4's head_dim-256 sliding layers on SM100 (compute capability 10.x). A length-dependent choice would be
# a guard the compiled kernel recompiles on.
_SM100_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 2,
}
# The 99 KiB of shared memory per block of compute capability 8.6, 8.9 and 12.x, which neither SM100's tiles nor
# FlexAttention's defaults fit at head_dim 256; these do: torch's own SM120 forward tiles and a 32-wide backward.
_COMPACT_SHARED_MEMORY_BYTES = 99 * 1024
_COMPACT_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 32,
    "BLOCK_N": 64,
    "fwd_num_warps": 4,
    "fwd_num_stages": 2,
    "BLOCK_M1": 32,
    "BLOCK_N1": 32,
    "BLOCK_M2": 32,
    "BLOCK_N2": 32,
    "bwd_num_warps": 8,
    "bwd_num_stages": 2,
}
_TUNED_HEAD_DIM = 256

# FlexAttention's block-sparsity tile.
_TILE = 128
# The narrowest query/key or value head Inductor's FlexAttention kernel takes (``tl.dot``'s minimum); a narrower
# one keeps SDPA, as a head wider than FLASH_MAX_HEAD_DIM does.
FLEX_MIN_HEAD_DIM = 16
# Query rows of a dense mask reduced to key runs per pass, to bound the temporaries.
_INTERVAL_ROWS = 256

# On the dense mask (empty for a mask SDPA serves), so every layer of a forward shares them and they are freed with it.
_BLOCK_MASKS_ATTR = "_flex_sliding_block_masks"
_DOCUMENTS_ATTR = "_flex_sliding_documents"
_KNOWN_CONTIGUOUS_ATTR = "_flex_sliding_known_contiguous"
_PACKED_INTERVALS_ATTR = "_flex_sliding_packed_intervals"
_WIDE_INTERVALS_ATTR = "_flex_sliding_wide_intervals"
_PLAIN_SLIDING_WINDOW_ATTR = "_flex_sliding_plain_window"
_PLAIN_SLIDING_SENTINEL_ATTR = "_flex_sliding_plain_sentinel"
_fa3_sliding_cached: object = False  # False = unprobed, None = unavailable, else callable
# ``custom_mask_type`` of the mem-efficient kernel: causal from each document's first query and key.
_CAUSAL_FROM_TOP_LEFT = 1

# Every call has one shape family per attention signature (one padded row, a block mask, autocast off, all
# inputs requiring grad or none), so it compiles twice, a training and a forward-only graph, both at warm-up.
_compiled_flex = torch.compile(flex_attention, dynamic=True)

# The deterministic-algorithms mode the warm-up compiled under, ``None`` in a process that ran none.
_warmed_deterministic: bool | None = None

_warned_unwarmed_calls: set[tuple] = set()


def _pad_to_tile(length: int) -> int:
    return -length % _TILE


def key_intervals(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per query, the first and last key of a boolean ``[Q, K]`` mask as int32 ``[Q]`` tensors (an empty row gets
    ``first = K``, ``last = -1``), or ``None`` when some query's keys are not one contiguous run."""
    if allowed.is_cuda:
        first, last, non_contig = key_intervals_async(allowed)
        if non_contig.item():
            return None
        return first, last
    q_len, kv_len = allowed.shape
    first = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    contiguous = torch.ones((), dtype=torch.bool, device=allowed.device)
    for start in range(0, q_len, _INTERVAL_ROWS):
        rows = allowed[start : start + _INTERVAL_ROWS]
        count = rows.sum(dim=-1, dtype=torch.int32)
        lo = rows.view(torch.uint8).argmax(dim=-1)  # the first allowed key (0 for an empty row)
        runs = rows[:, 0].to(torch.int32) + (rows[:, 1:] & ~rows[:, :-1]).sum(dim=-1, dtype=torch.int32)
        contiguous &= (runs <= 1).all()
        empty = count == 0
        first[start : start + rows.shape[0]] = torch.where(empty, kv_len, lo)
        last[start : start + rows.shape[0]] = torch.where(empty, -1, lo + count - 1)
    if not contiguous.item():  # one host sync per mask, which every sliding layer of a forward shares
        return None
    return first, last


def _key_intervals_no_sync(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Async GPU interval extraction without a host sync, for masks already known contiguous."""
    first, last, _ = key_intervals_async(allowed)
    return first, last


def interval_block_mask(first: torch.Tensor, last: torch.Tensor, kv_len: int) -> BlockMask:
    """Both sides padded to whole tiles. The mask function compares against the two ``[Q]`` bounds, as a ``[Q, K]``
    grid's flattened offset outgrows int32 past about 46k tokens."""
    q_len = first.shape[0]
    q_pad, kv_pad = q_len + _pad_to_tile(q_len), kv_len + _pad_to_tile(kv_len)
    first = torch.nn.functional.pad(first, (0, q_pad - q_len), value=kv_pad)
    last = torch.nn.functional.pad(last, (0, q_pad - q_len), value=-1)
    tile_first, tile_last = first.view(-1, _TILE), last.view(-1, _TILE)
    starts = torch.arange(0, kv_pad, _TILE, device=first.device, dtype=torch.int32)
    ends = starts + _TILE - 1
    full = (tile_first.amax(dim=1)[:, None] <= starts) & (tile_last.amin(dim=1)[:, None] >= ends)
    reached = (tile_first.amin(dim=1)[:, None] <= ends) & (tile_last.amax(dim=1)[:, None] >= starts)
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= first[q_idx]) & (kv_idx <= last[q_idx])

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=_TILE, mask_mod=mask_mod, seq_lengths=(q_pad, kv_pad)
    )


def row_block_masks(attention_mask: torch.Tensor) -> list[BlockMask] | None:
    """``None`` when a row allows some query a non-contiguous set of keys, left to SDPA. Built once per mask."""
    masks = getattr(attention_mask, _BLOCK_MASKS_ATTR, None)
    if masks is not None:
        return masks or None
    kv_len = attention_mask.shape[-1]
    known_contiguous = bool(getattr(attention_mask, _KNOWN_CONTIGUOUS_ATTR, False)) and attention_mask.is_cuda
    masks = []
    for row in attention_mask.to(torch.bool):
        intervals = _key_intervals_no_sync(row[0]) if known_contiguous else key_intervals(row[0])
        if intervals is None:
            masks = []
            break
        masks.append(interval_block_mask(*intervals, kv_len))
    setattr(attention_mask, _BLOCK_MASKS_ATTR, masks)
    return masks or None


def _wide_head_intervals(
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None:
    """Per-batch ``(q_first, q_last, kv_q_lo, kv_q_hi)`` int32 ``[B, Q]`` interval tensors for wide-head Triton
    attention, cached on ``attention_mask`` and freed with it. Zero host syncs when the mask carries
    ``_PACKED_INTERVALS_ATTR`` or ``_KNOWN_CONTIGUOUS_ATTR``."""
    if hasattr(attention_mask, _WIDE_INTERVALS_ATTR):
        return getattr(attention_mask, _WIDE_INTERVALS_ATTR)
    packed = getattr(attention_mask, _PACKED_INTERVALS_ATTR, None)
    if packed is not None:
        doc_start, last, doc_end = packed
        batch, seq = doc_start.shape
        kv_q_lo = torch.arange(seq, device=doc_start.device, dtype=torch.int32).unsqueeze(0).expand(batch, seq).contiguous()
        result = (doc_start, last, kv_q_lo, doc_end)
        setattr(attention_mask, _WIDE_INTERVALS_ATTR, result)
        return result
    known_contiguous = bool(getattr(attention_mask, _KNOWN_CONTIGUOUS_ATTR, False)) and attention_mask.is_cuda
    firsts, lasts = [], []
    result = None
    for row in attention_mask.to(torch.bool):
        intervals = _key_intervals_no_sync(row[0]) if known_contiguous else key_intervals(row[0])
        if intervals is None:
            break
        firsts.append(intervals[0])
        lasts.append(intervals[1])
    else:
        result = (torch.stack(firsts).contiguous(), torch.stack(lasts).contiguous(), None, None)
    setattr(attention_mask, _WIDE_INTERVALS_ATTR, result)
    return result


def causal_documents(attention_mask: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """``(cu_seqlens, max_len)`` when each query attends exactly its own document, from the document's first token up
    to itself; ``None`` for any other mask, which SDPA then serves. Built once per mask tensor."""
    if hasattr(attention_mask, _DOCUMENTS_ATTR):
        return getattr(attention_mask, _DOCUMENTS_ATTR)
    batch, _, seq, _ = attention_mask.shape
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    causal = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    starts, documents = [], None
    for row in attention_mask:
        intervals = key_intervals(row[0])
        if intervals is None:
            break
        first, last = intervals
        begins = first == positions
        document_start = torch.where(begins, positions, 0).cummax(dim=0).values
        causal &= ((last == positions) & (first == document_start)).all()
        starts.append(positions[begins] + len(starts) * seq)
    else:
        if causal.item():
            cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
            documents = cu_seqlens, int(cu_seqlens.diff().max())
    setattr(attention_mask, _DOCUMENTS_ATTR, documents)
    return documents


def _padded_rows(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Each batch row of ``[B, H, S, D]`` as a contiguous ``[1, H, S', D]``, ``S'`` padded to whole tiles."""
    padding = _pad_to_tile(tensor.shape[-2])
    return [
        torch.nn.functional.pad(row, (0, 0, 0, padding)) if padding else row.contiguous() for row in tensor.split(1)
    ]


def _resolve_sliding_kernel_options(query: torch.Tensor) -> dict | None:
    """The tiles of a 16-bit head_dim-256 call on this process's GPU, ``None`` for FlexAttention's defaults, which fit
    above 99 KiB of shared memory per block (SM80, SM90). Raises ``RuntimeError`` on a GPU with less than 99 KiB."""
    if (
        query.dtype not in (torch.bfloat16, torch.float16)
        or query.shape[-1] != _TUNED_HEAD_DIM
        or not torch.cuda.is_available()
    ):
        return None
    if torch.cuda.get_device_capability()[0] == 10:
        return _SM100_SLIDING_KERNEL_OPTIONS
    shared_memory = torch.cuda.get_device_properties().shared_memory_per_block_optin
    if shared_memory > _COMPACT_SHARED_MEMORY_BYTES:
        return None
    if shared_memory < _COMPACT_SHARED_MEMORY_BYTES:
        raise RuntimeError(
            f"{SDPA_FLEX_SLIDING}: this GPU allows {shared_memory} B of shared memory per block, under the "
            f"{_COMPACT_SHARED_MEMORY_BYTES} B its smallest FlexAttention tiles at head_dim {_TUNED_HEAD_DIM} are "
            "sized for. Set HALO_FLEX_SLIDING=0 to run these layers on plain SDPA."
        )
    return _COMPACT_SLIDING_KERNEL_OPTIONS


def _block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_masks: list[BlockMask],
    scaling: float | None,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]``."""
    q_len = query.shape[-2]
    # fp32 rotary output beside 16-bit values would otherwise be a graph the warm-up never compiled.
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    kernel_options = _resolve_sliding_kernel_options(query)
    rows = zip(_padded_rows(query), _padded_rows(key), _padded_rows(value), block_masks, strict=True)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out = torch.cat(
            [
                _compiled_flex(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    scale=scaling,
                    enable_gqa=query.shape[1] != key.shape[1],
                    kernel_options=kernel_options,
                )
                for q, k, v, block_mask in rows
            ]
        )
    return out[:, :, :q_len].transpose(1, 2).contiguous()


class _Fp32ScoreMatmul(torch.autograd.Function):
    """In at least fp32 at 16-bit GEMM speed (upcast inputs would run an fp32 GEMM, ~18x slower at Gemma 4's shapes).
    :func:`bmm_fp32` has no derivative on that path, hence the explicit backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(query, key_t)
        return bmm_fp32(query, key_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query, key_t = ctx.saved_tensors
        grad = grad.to(query.dtype)
        grad_query = torch.bmm(grad, key_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_key_t = torch.bmm(query.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
        return grad_query, grad_key_t


def _matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    is_causal: bool,
) -> torch.Tensor:
    """Two matmuls and a softmax over fp32 logits, as mem-efficient SDPA keeps them. Each KV group's query heads stack
    on the sequence axis, so no KV copy is made; masked scores take the dtype minimum, so no row softmaxes to NaN."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    causal = attention_mask is None and is_causal and q_len > 1
    if causal:
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    kv_len = key.shape[-2]
    q = query.reshape(batch * kv_heads, group * q_len, dim)
    k = key.reshape(batch * kv_heads, kv_len, dim)
    q, k = to_autocast_dtype(q, k)  # bmm's out_dtype form falls through autocast
    scores = _Fp32ScoreMatmul.apply(q, k.transpose(1, 2))
    if scaling != 1.0:
        scores.mul_(scaling)
    scores = scores.view(batch, kv_heads, group, q_len, kv_len)
    if causal:
        allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).tril()
    elif attention_mask is not None:
        allowed = (
            attention_mask[:, :, None]
            if attention_mask.shape[1] == 1
            else attention_mask.view(batch, kv_heads, group, q_len, kv_len)
        )
    else:
        allowed = None
    if allowed is not None:
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
    scores = torch.softmax(scores, dim=-1)
    out = torch.matmul(scores.to(query.dtype).view(batch, kv_heads, group * q_len, kv_len), value)
    return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()


class _VarlenCausalAttention(torch.autograd.Function):
    """The kernel SDPA runs these heads on, causal within each ``cu_seqlens`` document, over their own tiles."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens: torch.Tensor, max_len: int, scale: float) -> torch.Tensor:
        records_grad = any(ctx.needs_input_grad[:3])
        out, logsumexp, seed, offset, *_ = torch.ops.aten._efficient_attention_forward(
            query,
            key,
            value,
            None,
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            0.0,
            _CAUSAL_FROM_TOP_LEFT,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        if records_grad:
            ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens, seed, offset)
            ctx.max_len, ctx.scale = max_len, scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, out, logsumexp, cu_seqlens, seed, offset = ctx.saved_tensors
        grad_query, grad_key, grad_value, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(),
            query,
            key,
            value,
            None,
            out,
            cu_seqlens,
            cu_seqlens,
            ctx.max_len,
            ctx.max_len,
            logsumexp,
            0.0,
            seed,
            offset,
            _CAUSAL_FROM_TOP_LEFT,
            False,
            scale=ctx.scale,
        )
        return grad_query, grad_key, grad_value, None, None, None


def _varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float,
) -> torch.Tensor:
    """The KV heads repeat per query group as SDPA repeats them. Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)

    def tokens(tensor: torch.Tensor) -> torch.Tensor:
        tokens_first, group = tensor.transpose(1, 2), heads // tensor.shape[1]
        if group > 1:
            tokens_first = tokens_first.repeat_interleave(group, dim=2)
        return tokens_first.reshape(1, batch * seq, heads, dim)

    with torch.autocast(query.device.type, enabled=False):
        out = _VarlenCausalAttention.apply(tokens(query), tokens(key), tokens(value), *documents, scaling)
    return out.view(batch, seq, heads, dim)


def _flex_widths(head_dim: int, v_head_dim: int) -> bool:
    return min(head_dim, v_head_dim) >= FLEX_MIN_HEAD_DIM and head_dim <= FLASH_MAX_HEAD_DIM


def _flex_runs(call: AttentionCall) -> bool:
    return _flex_widths(call.head_dim, call.v_head_dim) and call.softcap is None


def _flex_call(module: torch.nn.Module) -> AttentionCall | None:
    call = attention_call(module)
    return call if call is not None and _flex_runs(call) else None


def _flex_serves(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
    scaling: float | None,
) -> bool:
    """Whether FlexAttention takes a masked call: more queries than the window and one tile (a single-tile row gives
    the block mask size-1 dims, which Dynamo specializes on), and the heads, widths and scaling of the call the warm-up
    compiles for the module, so no call compiles mid-run."""
    if not (
        attention_mask is not None
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and _flex_widths(query.shape[-1], value.shape[-1])
        and query.shape[-2] > max(window or 0, _TILE)
    ):
        return False
    call = _flex_call(module)
    expected = None if call is None else (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    if made == expected:
        return True
    warn_once(
        logger,
        _warned_unwarmed_calls,
        (type(module).__name__, made),
        "%s: a %s call (query / KV heads, query / value widths, scaling) %s is not the call the FlexAttention "
        "warm-up compiles for its module, %s, so it runs SDPA",
        SDPA_FLEX_SLIDING,
        type(module).__name__,
        made,
        expected,
    )
    return False


def _varlen_serves(query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    return (
        attention_mask is not None
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
    )


def _fa3_sliding_fn():
    """Return Hopper FlashAttention-3 dense kernel (``flash_attn_interface.flash_attn_func``) when available and
    enabled, else ``None``. Supports ``head_dim<=256``, GQA, ``softmax_scale=1.0``, and ``window_size=(W-1, 0)``
    in a single batched WGMMA+TMA launch across all batch rows."""
    global _fa3_sliding_cached
    if not env_flag("HALO_FA3_SLIDING", False):
        return None
    if _fa3_sliding_cached is False:
        if is_hopper_gpu():
            try:
                _fa3_sliding_cached = flash_kernel("flash_attention_3", varlen=False)
            except Exception:
                _fa3_sliding_cached = None
        else:
            _fa3_sliding_cached = None
    return _fa3_sliding_cached


def _materialize_plain_sliding_mask(meta: tuple[int, int, int, int], device: torch.device) -> torch.Tensor:
    """Lazy fallback materialization for a plain causal sliding-window sentinel mask."""
    batch_size, q_len, kv_len, window = meta
    q_pos = torch.arange(q_len, device=device)
    kv_pos = torch.arange(kv_len, device=device)
    mask = (kv_pos[None, :] <= q_pos[:, None]) & ((q_pos[:, None] - kv_pos[None, :]) < window)
    out = mask[None, None].expand(batch_size, 1, q_len, kv_len).contiguous()
    setattr(out, _KNOWN_CONTIGUOUS_ATTR, True)
    setattr(out, _PLAIN_SLIDING_WINDOW_ATTR, window)
    return out


def flex_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Mem-efficient-only causal global calls within the budget on matmul attention, masked causal calls on
    FlexAttention, wide-head ones past the budget on mem-efficient attention per document, the rest on ``sdpa``."""
    sentinel_meta = getattr(attention_mask, _PLAIN_SLIDING_SENTINEL_ATTR, None) if attention_mask is not None else None
    plain_window = (
        sentinel_meta[3]
        if sentinel_meta is not None
        else (getattr(attention_mask, _PLAIN_SLIDING_WINDOW_ATTR, None) if attention_mask is not None else None)
    )
    boolean_mask = attention_mask is None or attention_mask.dtype == torch.bool
    eligible = (
        query.is_cuda
        and not dropout
        and not kwargs.get("output_attentions", False)
        and boolean_mask
        and getattr(module, "is_causal", False)
        and all(kwargs.get(name) is None for name in _SDPA_ONLY_KWARGS)
    )
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling

    # Hopper FlashAttention-3 native sliding-window fast path (all 25 Gemma 4 sliding layers, head_dim<=256).
    if (
        eligible
        and sliding_window is not None
        and plain_window == sliding_window
        and query.shape[-2] == key.shape[-2]
        and query.shape[-1] <= FLASH_MAX_HEAD_DIM
        and query.shape[-1] == value.shape[-1]
        and (fa3_fn := _fa3_sliding_fn()) is not None
    ):
        q_c, k_c, v_c = to_autocast_dtype(query, key, value)
        if q_c.dtype in (torch.bfloat16, torch.float16):
            # Gemma 4 produces q/k/v via transpose(1,2) from [B, S, H, D], so transpose(1,2) is zero-copy contiguous.
            q_bshd = q_c.transpose(1, 2)
            k_bshd = k_c.transpose(1, 2)
            v_bshd = v_c.transpose(1, 2)
            if not q_bshd.is_contiguous():
                q_bshd = q_bshd.contiguous()
            if not k_bshd.is_contiguous():
                k_bshd = k_bshd.contiguous()
            if not v_bshd.is_contiguous():
                v_bshd = v_bshd.contiguous()
            out = fa3_fn(
                q_bshd,
                k_bshd,
                v_bshd,
                softmax_scale=scale,
                causal=True,
                window_size=(sliding_window - 1, 0),
                deterministic=flash_attention_deterministic(),
            )
            if isinstance(out, tuple):
                out = out[0]
            return out, None

    # If a sentinel mask was not consumed by FA3 (e.g., fp32, dropout, output_attentions), materialize lazily.
    if sentinel_meta is not None:
        attention_mask = _materialize_plain_sliding_mask(sentinel_meta, query.device)

    mem_efficient_only = (
        eligible
        and sliding_window is None
        and query.shape[-1] == value.shape[-1]
        # SDPA would run this head on its mem-efficient kernel alone.
        and (query.shape[-1] > FLASH_MAX_HEAD_DIM or not torch.backends.cuda.flash_sdp_enabled())
    )
    if mem_efficient_only and env_flag("HALO_WIDE_HEAD_TRITON", False):
        q_c, k_c, v_c = to_autocast_dtype(query, key, value)
        if wide_head_supported(q_c, k_c, v_c):
            if attention_mask is None:
                causal = module.is_causal if is_causal is None else is_causal
                return wide_head_attention(q_c, k_c, v_c, scaling=scale, is_causal=causal), None
            if attention_mask.shape == (q_c.shape[0], 1, q_c.shape[-2], k_c.shape[-2]):
                intervals = _wide_head_intervals(attention_mask)
                if intervals is not None:
                    q_first, q_last, kv_q_lo, kv_q_hi = intervals
                    return (
                        wide_head_attention(
                            q_c,
                            k_c,
                            v_c,
                            q_first=q_first,
                            q_last=q_last,
                            kv_q_lo=kv_q_lo,
                            kv_q_hi=kv_q_hi,
                            scaling=scale,
                            is_causal=False,
                        ),
                        None,
                    )
    if (
        mem_efficient_only
        and query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE <= MATMUL_GLOBAL_BUDGET_BYTES
    ):
        causal = module.is_causal if is_causal is None else is_causal
        return _matmul_global_attention(query, key, value, attention_mask, scale, causal), None
    if eligible and _flex_serves(module, query, key, value, attention_mask, sliding_window, scaling):
        block_masks = row_block_masks(attention_mask)
        if block_masks is not None:
            return _block_sparse_attention(query, key, value, block_masks, scaling), None
    if mem_efficient_only and _varlen_serves(query, key, attention_mask):
        documents = causal_documents(attention_mask)
        if documents is not None:
            return _varlen_causal_attention(query, key, value, documents, scale), None
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


def _is_unpadded_2d_mask(attention_mask: torch.Tensor | None, kv_length: int, kv_offset: int) -> bool:
    """True when ``attention_mask`` is None or an all-nonzero 2D mask covering ``kv_length``."""
    if attention_mask is None:
        return True
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
        return False
    if kv_offset != 0 or attention_mask.shape[-1] < kv_length:
        return False
    if torch.compiler.is_compiling():
        return False
    view = attention_mask[:, :kv_length]
    return bool((view.bool().sum() == view.numel()).item())


def _sliding_head_dim_ok(config) -> bool:
    """True when sliding-window layers fit FlashAttention's head_dim limit (heterogeneous-config safe)."""
    if config is None:
        return False
    per_layer = getattr(config, "per_layer_config", None)
    if per_layer:
        sliding_dims = [
            getattr(lc, "head_dim", 0) or 0
            for lc in per_layer
            if getattr(lc, "layer_type", None) == "sliding_attention"
            or getattr(lc, "sliding_window", None) is not None
        ]
        if sliding_dims:
            return max(sliding_dims) <= FLASH_MAX_HEAD_DIM
    return get_config_field(config, "head_dim", 0, per_layer_reduce=min) <= FLASH_MAX_HEAD_DIM


def _flex_sliding_sdpa_mask(*args, **kwargs):
    """Thin wrapper over transformers' ``sdpa_mask`` that:
    1. On Hopper with FA3 available, returns a zero-overhead sentinel for plain causal sliding-window masks
       (both ``attention_mask=None`` and all-ones 2D ``attention_mask`` as passed by SFT collators),
       avoiding allocating a [B, 1, S, S] boolean mask — up to 1.0 GiB at 32k — and routing all 25 sliding
       layers directly to Hopper FlashAttention-3.
    2. Tags verified-unpadded causal/sliding masks with ``_KNOWN_CONTIGUOUS_ATTR`` to eliminate per-row
       ``.item()`` host syncs in ``row_block_masks`` / ``_wide_head_intervals``."""
    local_size = kwargs.get("local_size")
    device = kwargs.get("device")
    dtype = kwargs.get("dtype")
    config = kwargs.get("config")
    q_length = kwargs.get("q_length")
    kv_length = kwargs.get("kv_length")
    batch_size = kwargs.get("batch_size")
    q_offset = kwargs.get("q_offset", 0)
    kv_offset = kwargs.get("kv_offset", 0)
    allow_skip = kwargs.get("allow_is_causal_skip", False) is True
    use_vmap = bool(kwargs.get("use_vmap", False))
    raw_mask = kwargs.get("attention_mask")

    plain_shape_ok = (
        allow_skip
        and not use_vmap
        and q_offset == 0
        and kv_offset == 0
        and isinstance(q_length, int)
        and q_length == kv_length
        and isinstance(batch_size, int)
        and device is not None
        and torch.device(device).type == "cuda"
    )
    no_padding = plain_shape_ok and _is_unpadded_2d_mask(raw_mask, kv_length, kv_offset)
    is_plain_sliding = local_size is not None and no_padding
    if (
        is_plain_sliding
        and dtype in (torch.bfloat16, torch.float16)
        and _fa3_sliding_fn() is not None
        and get_config_field(config, "num_kv_shared_layers", 0, per_layer_reduce=max) == 0
        and get_config_field(config, "attention_dropout", 0.0, per_layer_reduce=max) == 0.0
        and _sliding_head_dim_ok(config)
    ):
        sentinel = torch.empty((0,), dtype=torch.bool, device=device)
        setattr(sentinel, _PLAIN_SLIDING_SENTINEL_ATTR, (batch_size, q_length, kv_length, int(local_size)))
        return sentinel

    mask = sdpa_mask(*args, **kwargs)
    if (
        isinstance(mask, torch.Tensor)
        and mask.is_cuda
        and mask.dtype == torch.bool
        and mask.ndim == 4
        and mask.shape[1] == 1
        and no_padding
    ):
        setattr(mask, _KNOWN_CONTIGUOUS_ATTR, True)
        if is_plain_sliding:
            setattr(mask, _PLAIN_SLIDING_WINDOW_ATTR, int(local_size))
    return mask


def register_flex_sliding_attention() -> str:
    install_gemma4_runtime_optimizations()
    if SDPA_FLEX_SLIDING not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, _flex_sliding_sdpa_mask)
        logger.info(
            f"Registered attention '{SDPA_FLEX_SLIDING}': masked causal layers (sliding windows, packed "
            "documents) on compiled block-sparse FlexAttention, mem-efficient-only global layers on matmul "
            "attention or, on packed rows past its budget, per-document mem-efficient attention, the rest on SDPA."
        )
    return SDPA_FLEX_SLIDING


def flex_sliding_enabled() -> bool:
    return env_flag("HALO_FLEX_SLIDING", True)


def resolve_flex_sliding_attn_implementation(model_config, attn_implementation: str) -> str:
    """Taken where the run resolved to ``sdpa`` on CUDA for a model with sliding-window layers or a head wider than
    flash runs. Plain SDPA stays for a model whose every call carries what these kernels are not given (GptOss's sinks,
    Gemma 2's softcap), a class transformers does not declare backend-compatible (Inkling, whose calls carry a dense
    relative bias) and remote code, whose attention need not dispatch through the registry."""
    if (
        attn_implementation != "sdpa"
        or not torch.cuda.is_available()
        or not flex_sliding_enabled()
        or uses_gpt_oss_sinks(model_config)
        or has_attention_logit_softcap(model_config)
    ):
        return attn_implementation
    model_class = declared_model_class(model_config)
    if (
        model_class is None
        or not model_class.is_backend_compatible()
        or not (has_sliding_window_layers(model_config) or has_head_dim_beyond_flash(model_config))
    ):
        return attn_implementation
    return register_flex_sliding_attention()


def flex_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The call arguments the compiled kernel's guards key on."""
    return {call for call in attention_calls(model) if _flex_runs(call)}


def warm_flex_sliding_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs of each masked call, so no rank compiles one mid-run, and record
    the deterministic mode they compiled under. Rank-local; the caller fences it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    calls = flex_attention_calls(model)
    if not calls:  # no graph for a later mode to miss
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.window or 0, _TILE)
        seq = 2 * span + 3  # past the window and a tile, off the tile edge (the padded path)
        positions = torch.arange(seq, device=device)
        document = positions >= span  # two documents
        mask = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
        if call.window:
            mask &= positions[:, None] - positions[None] < call.window
        block_masks = row_block_masks(mask[None, None])
        q_shape, k_shape = (1, call.heads, seq, call.head_dim), (1, call.kv_heads, seq, call.head_dim)
        v_shape = (1, call.kv_heads, seq, call.v_head_dim)
        for records_grad in (True, False):
            q = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=records_grad)
            k = torch.zeros(k_shape, device=device, dtype=dtype, requires_grad=records_grad)
            v = torch.zeros(v_shape, device=device, dtype=dtype, requires_grad=records_grad)
            out = _block_sparse_attention(q, k, v, block_masks, call.scaling)
            if records_grad:
                out.sum().backward()
    _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
    logger.info(
        f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) (training and forward-only)"
    )


def reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    """Call before ``Trainer.__init__`` turns it on. Dynamo guards on the mode, so each rank would recompile at its own
    first long masked call while its peers wait in the next collective."""
    if full_determinism and _warmed_deterministic is False:
        raise ValueError(
            f"full_determinism: true cannot run with the {SDPA_FLEX_SLIDING} attention this model was built with: "
            "its FlexAttention graphs were compiled at load without deterministic mode, which full_determinism "
            "turns on afterwards, so each rank would recompile them at its own first long masked call while its "
            "peers wait in the next collective (a DeepEP dispatch times out). Set HALO_FLEX_SLIDING=0 to build "
            "the model on plain SDPA, or drop full_determinism."
        )
