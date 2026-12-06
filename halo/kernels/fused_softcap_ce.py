"""Active-token-filtered, chunked forward+backward Triton Softcapped Linear Cross-Entropy.

Eliminates full ``[B, S, V]`` logits materialization for models whose output head applies a
``logit_scale`` (e.g. Muse Glimmer's ``output_multiplier``), a ``tanh`` logit softcap
(``cap * tanh(z / cap)`` — Muse Glimmer, Muse Spark, Inkling 2, Gemma), and/or vocabulary
truncation, while returning exact ``loss`` and ``token_accuracy`` matching ``ForCausalLMLoss``.

Key optimizations:
1. Compacts to active supervised tokens (``shift_labels != ignore_index``) BEFORE ``lm_head``
   projection, saving 35-50% of LM-head GEMM FLOPs under ``train_on_completions_only``.
2. Fuses ``logit_scale``, ``tanh`` softcap, online-softmax logsumexp, CE loss, exact argmax
   (``token_accuracy``), and in-place ``d_raw_logits`` into a single Triton kernel per chunk.
3. Computes ``d_hidden`` (and ``d_weight`` only when ``weight.requires_grad``) during the chunked
   sweep so backward NEVER recomputes the forward ``hidden @ weight.T`` GEMM and LoRA runs skip
   the ``d_weight`` GEMM completely.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh as tl_tanh

from halo.env import env_flag

_FUSED_SOFTCAP_CE_ENABLED = env_flag("HALO_FUSED_SOFTCAP_CE", True)

# Chunk size bounds the temporary [CHUNK, V] bf16 buffer to ~414 MiB even at V=202,048 while hitting peak GEMM throughput.
_DEFAULT_SEQ_CHUNK = 1024


def fused_softcap_ce_enabled() -> bool:
    return _FUSED_SOFTCAP_CE_ENABLED


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "stride_row", "logit_scale", "softcap", "inv_softcap"])
def _softcap_ce_chunk_fwd_bwd_kernel(
    logits_ptr,
    targets_ptr,
    loss_out_ptr,
    correct_out_ptr,
    n_rows,
    vocab_size,
    stride_row,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """One program per active token row:
    Pass 1: online max/sum_exp + target logit + argmax (token_accuracy).
    Pass 2 (when COMPUTE_GRAD): overwrites logits_ptr[row, :] in-place with unscaled
    d(row_loss)/d(raw_logits) (``inv_denom`` is applied in autograd backward so fp16/bf16
    never underflows even when ``num_items_in_batch`` is very large).
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    target = tl.load(targets_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row * stride_row

    m_i = -float("inf")
    l_i = 0.0
    target_z = 0.0
    best_val = -float("inf")
    best_idx = tl.full((), -1, dtype=tl.int64)

    offs_base = tl.arange(0, BLOCK_V)
    for v_start in range(0, vocab_size, BLOCK_V):
        cols = v_start + offs_base
        mask = cols < vocab_size
        raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        z = raw * logit_scale if HAS_LOGIT_SCALE else raw
        if HAS_SOFTCAP:
            z = softcap * tl_tanh(z * inv_softcap)

        z_masked = tl.where(mask, z, -float("inf"))
        block_max = tl.max(z_masked, axis=0)
        m_new = tl.maximum(m_i, block_max)
        # Guard against -inf - (-inf) on all-masked edge blocks (impossible when vocab_size > 0).
        alpha = tl.exp(m_i - m_new)
        p_block = tl.where(mask, tl.exp(z_masked - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p_block, axis=0)
        m_i = m_new

        # Exact target logit (strictly one column matches).
        is_target = mask & (cols.to(tl.int64) == target)
        target_z += tl.sum(tl.where(is_target, z, 0.0), axis=0)

        # Argmax tracking (tie-breaks toward smallest index, matching torch.argmax).
        if block_max > best_val:
            best_val = block_max
            # Smallest index inside block attaining block_max.
            is_best = mask & (z_masked == block_max)
            best_local = tl.min(tl.where(is_best, cols.to(tl.int64), vocab_size), axis=0)
            best_idx = best_local

    lse = m_i + tl.log(l_i)
    row_loss = lse - target_z
    tl.store(loss_out_ptr + row, row_loss)
    tl.store(correct_out_ptr + row, (best_idx == target).to(tl.int32))

    if COMPUTE_GRAD:
        for v_start in range(0, vocab_size, BLOCK_V):
            cols = v_start + offs_base
            mask = cols < vocab_size
            raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)

            z = raw * logit_scale if HAS_LOGIT_SCALE else raw
            if HAS_SOFTCAP:
                t = tl_tanh(z * inv_softcap)
                z_cap = softcap * t
                p = tl.exp(z_cap - lse)
                is_target = cols.to(tl.int64) == target
                dz = tl.where(is_target, p - 1.0, p)
                dz = dz * (1.0 - t * t)
            else:
                p = tl.exp(z - lse)
                is_target = cols.to(tl.int64) == target
                dz = tl.where(is_target, p - 1.0, p)

            if HAS_LOGIT_SCALE:
                dz = dz * logit_scale
            tl.store(row_ptr + cols, dz, mask=mask)


class _FusedSoftcapLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        labels: torch.Tensor,
        shift_labels: torch.Tensor | None,
        num_items_in_batch: torch.Tensor | int | None,
        ignore_index: int,
        logit_scale: float | None,
        softcap: float | None,
        vocab_cut: int | None,
        seq_chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = hidden_states.device
        input_dtype = hidden_states.dtype
        orig_shape = hidden_states.shape
        hidden_size = orig_shape[-1]

        # Align hidden_states and shifted labels identically to transformers' ForCausalLMLoss.
        if shift_labels is None:
            # Position t predicts labels[..., t + 1]; last position's shifted label is ignore_index.
            flat_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_size)
            flat_labels = labels[..., 1:].reshape(-1)
            dropped_last = True
        else:
            flat_hidden = hidden_states.reshape(-1, hidden_size)
            flat_labels = shift_labels.reshape(-1)
            dropped_last = False

        if flat_labels.device != device:
            flat_labels = flat_labels.to(device, non_blocking=True)

        w_eff = weight if vocab_cut is None else weight[:vocab_cut]
        b_eff = None if bias is None else (bias if vocab_cut is None else bias[:vocab_cut])
        vocab_size = w_eff.shape[0]
        w_eff_cast = w_eff if w_eff.dtype == input_dtype else w_eff.to(input_dtype)

        # Compact to active supervised tokens only (skips masked prompt tokens completely).
        valid_mask = flat_labels != ignore_index
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.numel())

        needs_hidden_grad = ctx.needs_input_grad[0]
        needs_weight_grad = ctx.needs_input_grad[1]
        needs_bias_grad = bias is not None and ctx.needs_input_grad[2]
        compute_grad = needs_hidden_grad or needs_weight_grad or needs_bias_grad

        if n_valid == 0:
            zero_loss = hidden_states.new_zeros((), dtype=torch.float32)
            zero_acc = hidden_states.new_zeros((), dtype=torch.float32)
            ctx.save_for_backward()
            ctx.empty = True
            ctx.orig_shape = orig_shape
            ctx.input_dtype = input_dtype
            ctx.weight_shape = weight.shape
            ctx.weight_dtype = weight.dtype
            ctx.bias_shape = None if bias is None else bias.shape
            ctx.bias_dtype = None if bias is None else bias.dtype
            ctx.device = device
            ctx.mark_non_differentiable(zero_acc)
            return zero_loss, zero_acc

        if num_items_in_batch is not None:
            if torch.is_tensor(num_items_in_batch):
                denom = num_items_in_batch.to(device=device, dtype=torch.float32).reshape(())
            else:
                denom = torch.tensor(float(num_items_in_batch), device=device, dtype=torch.float32)
        else:
            denom = torch.tensor(float(n_valid), device=device, dtype=torch.float32)
        inv_denom = torch.reciprocal(denom.clamp(min=1.0))

        active_hidden = flat_hidden.index_select(0, valid_idx)
        active_targets = flat_labels.index_select(0, valid_idx)

        grad_active_hidden = (
            torch.empty((n_valid, hidden_size), device=device, dtype=input_dtype) if needs_hidden_grad else None
        )
        grad_weight_eff = (
            torch.zeros(w_eff.shape, device=device, dtype=torch.float32) if needs_weight_grad else None
        )
        grad_bias_eff = (
            torch.zeros((vocab_size,), device=device, dtype=torch.float32) if needs_bias_grad else None
        )

        has_logit_scale = logit_scale is not None and float(logit_scale) != 1.0
        has_softcap = softcap is not None and float(softcap) > 0.0
        l_scale = float(logit_scale) if has_logit_scale else 1.0
        s_cap = float(softcap) if has_softcap else 1.0
        inv_s_cap = 1.0 / s_cap if has_softcap else 1.0

        # Pick vocab block size: 4096 gives optimal coalesced 128-bit loads across SM86/SM90/SM100/SM120.
        block_v = 4096 if vocab_size >= 4096 else max(256, triton.next_power_of_2(vocab_size))
        num_warps = 8 if block_v >= 2048 else 4

        loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        correct_accum = torch.zeros((), device=device, dtype=torch.int64)

        for start in range(0, n_valid, seq_chunk_size):
            end = min(start + seq_chunk_size, n_valid)
            n_chunk = end - start
            h_chunk = active_hidden[start:end]
            t_chunk = active_targets[start:end]

            # Forward GEMM in input_dtype (matches stock bf16 lm_head).
            logits_chunk = torch.mm(h_chunk, w_eff_cast.t())
            if b_eff is not None:
                logits_chunk.add_(b_eff.to(input_dtype))

            loss_chunk = torch.empty((n_chunk,), device=device, dtype=torch.float32)
            correct_chunk = torch.empty((n_chunk,), device=device, dtype=torch.int32)

            _softcap_ce_chunk_fwd_bwd_kernel[(n_chunk,)](
                logits_chunk,
                t_chunk,
                loss_chunk,
                correct_chunk,
                n_chunk,
                vocab_size,
                logits_chunk.stride(0),
                l_scale,
                s_cap,
                inv_s_cap,
                HAS_LOGIT_SCALE=has_logit_scale,
                HAS_SOFTCAP=has_softcap,
                COMPUTE_GRAD=compute_grad,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )

            loss_accum.add_(loss_chunk.sum())
            correct_accum.add_(correct_chunk.sum(dtype=torch.int64))

            # logits_chunk now holds unscaled d(row_loss)/d(raw_logits) in input_dtype.
            if grad_active_hidden is not None:
                torch.mm(logits_chunk, w_eff_cast, out=grad_active_hidden[start:end])
            if grad_weight_eff is not None:
                # In-place cuBLAS fp32 accumulation across chunks with 0 extra [V, H] buffer.
                torch.addmm(
                    grad_weight_eff,
                    logits_chunk.t(),
                    h_chunk,
                    out_dtype=torch.float32,
                    out=grad_weight_eff,
                )
            if grad_bias_eff is not None:
                grad_bias_eff.add_(logits_chunk.sum(dim=0, dtype=torch.float32))

        total_loss = loss_accum * inv_denom
        token_accuracy = correct_accum.to(torch.float32) / float(n_valid)

        # Scatter active gradients back into full hidden shape (zero extra copy; handle non-contiguous [..., :-1, :]).
        if grad_active_hidden is not None:
            grad_hidden = torch.zeros(orig_shape, device=device, dtype=input_dtype)
            if dropped_last:
                seq_m1 = orig_shape[-2] - 1
                full_idx = valid_idx + torch.div(valid_idx, seq_m1, rounding_mode="floor")
                grad_hidden.view(-1, hidden_size).index_copy_(0, full_idx, grad_active_hidden)
            else:
                grad_hidden.view(-1, hidden_size).index_copy_(0, valid_idx, grad_active_hidden)
        else:
            grad_hidden = None

        if grad_weight_eff is not None:
            if vocab_cut is not None and vocab_cut < weight.shape[0]:
                grad_weight = torch.zeros(weight.shape, device=device, dtype=torch.float32)
                grad_weight[:vocab_cut].copy_(grad_weight_eff)
            else:
                grad_weight = grad_weight_eff
        else:
            grad_weight = None

        if grad_bias_eff is not None:
            if vocab_cut is not None and vocab_cut < bias.shape[0]:
                grad_bias = torch.zeros(bias.shape, device=device, dtype=torch.float32)
                grad_bias[:vocab_cut].copy_(grad_bias_eff)
            else:
                grad_bias = grad_bias_eff
        else:
            grad_bias = None

        ctx.empty = False
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.save_for_backward(
            inv_denom,
            grad_hidden if grad_hidden is not None else torch.empty(0, device=device),
            grad_weight if grad_weight is not None else torch.empty(0, device=device),
            grad_bias if grad_bias is not None else torch.empty(0, device=device),
        )
        ctx.has_grad_hidden = grad_hidden is not None
        ctx.has_grad_weight = grad_weight is not None
        ctx.has_grad_bias = grad_bias is not None
        ctx.mark_non_differentiable(token_accuracy)
        return total_loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor):
        if ctx.empty:
            gh = torch.zeros(ctx.orig_shape, device=ctx.device, dtype=ctx.input_dtype) if ctx.needs_input_grad[0] else None
            gw = torch.zeros(ctx.weight_shape, device=ctx.device, dtype=ctx.weight_dtype) if ctx.needs_input_grad[1] else None
            gb = (
                torch.zeros(ctx.bias_shape, device=ctx.device, dtype=ctx.bias_dtype)
                if ctx.bias_shape is not None and ctx.needs_input_grad[2]
                else None
            )
            return gh, gw, gb, None, None, None, None, None, None, None, None

        inv_denom, grad_hidden, grad_weight, grad_bias = ctx.saved_tensors
        scale = grad_loss.to(torch.float32) * inv_denom
        gh = (grad_hidden.to(torch.float32) * scale).to(grad_hidden.dtype) if ctx.has_grad_hidden else None
        gw = (grad_weight * scale).to(ctx.weight_dtype) if ctx.has_grad_weight else None
        gb = (grad_bias * scale).to(ctx.bias_dtype) if ctx.has_grad_bias else None
        return gh, gw, gb, None, None, None, None, None, None, None, None


def fused_softcap_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = -100,
    logit_scale: float | None = None,
    softcap: float | None = None,
    vocab_cut: int | None = None,
    seq_chunk_size: int = _DEFAULT_SEQ_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(loss, token_accuracy)`` for ``softcap(logit_scale * (hidden @ weight.T + bias))``
    without materializing ``[B, S, V]`` logits. Falls back to eager PyTorch off CUDA.
    """
    if not hidden_states.is_cuda or not fused_softcap_ce_enabled():
        w = weight if vocab_cut is None else weight[:vocab_cut]
        b = None if bias is None else (bias if vocab_cut is None else bias[:vocab_cut])
        logits = F.linear(hidden_states, w, b).float()
        if logit_scale is not None:
            logits = logits * float(logit_scale)
        if softcap is not None and float(softcap) > 0.0:
            logits = torch.tanh(logits / float(softcap)) * float(softcap)
        if shift_labels is None:
            shift_logits = logits[..., :-1, :].contiguous()
            s_labels = labels[..., 1:].contiguous()
        else:
            shift_logits = logits
            s_labels = shift_labels
        flat_logits = shift_logits.view(-1, shift_logits.shape[-1])
        flat_labels = s_labels.view(-1).to(flat_logits.device)
        if num_items_in_batch is not None:
            loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=ignore_index, reduction="sum")
            denom = num_items_in_batch.to(loss.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
            loss = loss / denom
        else:
            loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=ignore_index, reduction="mean")
        with torch.no_grad():
            valid = flat_labels != ignore_index
            acc = ((flat_logits.argmax(dim=-1) == flat_labels) & valid).sum().float() / valid.sum().clamp(min=1).float()
        return loss, acc

    return _FusedSoftcapLinearCE.apply(
        hidden_states,
        weight,
        bias,
        labels,
        shift_labels,
        num_items_in_batch,
        ignore_index,
        logit_scale,
        softcap,
        vocab_cut,
        seq_chunk_size,
    )
