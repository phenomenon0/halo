"""Fused chunked softcapped linear cross-entropy, fused Triton RoPE, and parallel MLP/EP overlap for Gemma 4 26B-A4B.

Addresses three major bottlenecks in Gemma 4 EP training:
1. 262,144-vocab softcapped head (`Gemma4ForConditionalGeneration.forward`):
   Liger FLCE is disabled for multimodal wrappers (`wrapper_head=True`), causing base Halo to materialize
   [B, S, 262144] logits + 3 softcap copies + fp32 CE + TRL entropy_from_logits (~32 GiB at 8k×1,
   OOM-capping max batch). `fused_softcap_linear_cross_entropy` runs in 1024-token chunks with an
   in-place Triton softcap+CE fwd+bwd kernel, exact FP32 dW accumulation via
   `torch.addmm(..., out_dtype=torch.float32)`, zero [B, S, V] materialization, and zero host syncs.
2. Unfused eager RoPE (`modeling_gemma4.apply_rotary_pos_emb`, all 30 layers):
   Liger leaves Gemma 4's rotary unfused, causing 60×6 eager ops and ~6.5 GiB of wasted saved Q/K
   activations at 8k×1 (~26 GiB at 32k×1). `fused_gemma4_apply_rotary_pos_emb` runs a single Triton
   kernel per Q/K tensor (loading cos/sin once per token across all heads) and saves only (cos, sin).
3. Parallel Dense-MLP + DeepEP MoE side-stream overlap (`Gemma4TextDecoderLayer.forward`, all 30 layers):
   In every Gemma 4 decoder layer, `self.mlp` (dense GeGLU) and `self.experts` (DeepEP EP8) read the
   same `residual` independently but execute serially. Running `self.mlp` on a side CUDA stream hides
   30 dense GeGLU MLPs + 60 RMSNorms behind DeepEP's 14-SM All-to-All, with an explicit backward-exit
   stream sync so FSDP2's post-backward reduce-scatter never races side-stream weight gradients.
"""

from __future__ import annotations

import functools
import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_IGNORE_INDEX = -100
_DEFAULT_CHUNK_SIZE = 1024
_mlp_overlap_streams: dict[int, torch.cuda.Stream] = {}


def _env_flag(name: str, default: bool = True) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "no", "off", "")


# ---------------------------------------------------------------------------
# 1. Fused Softcapped Cross-Entropy Forward + In-Place Backward Triton Kernel
# ---------------------------------------------------------------------------


@triton.jit
def _fp32_tanh(x):
    """Full-precision FP32 tanh safe across (-inf, +inf) without libdevice/version dependencies."""
    abs_x = tl.abs(x)
    em2x = tl.exp(-2.0 * abs_x)
    t_large = (1.0 - em2x) / (1.0 + em2x)
    t_small = abs_x * (1.0 - abs_x * abs_x * 0.3333333333333333)
    t_abs = tl.where(abs_x >= 1e-3, t_large, t_small)
    return tl.where(x >= 0.0, t_abs, -t_abs)


@triton.jit
def _softcap_ce_fwd_bwd_kernel(
    Logits,
    Targets,
    LossOut,
    CorrectOut,
    stride_ln,
    stride_lv,
    V,
    softcap,
    HAS_SOFTCAP: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Single-CTA-per-row online softcapped cross-entropy + argmax + in-place unscaled d_raw writeback.

    Computes exact FP32:
        t = tanh(raw / softcap),  z = softcap * t
        loss_row = logsumexp(z) - z[target]
        d_raw = (softmax(z) - onehot(target)) * (1 - t^2)   # unscaled, in [-1, 1] (zero FP16 underflow)
    and overwrites ``Logits[row, :]`` in-place with ``d_raw`` cast to ``Logits.dtype``.
    Ignored rows (`target == IGNORE_INDEX`) short-circuit without any transcendental math.
    """
    row = tl.program_id(0).to(tl.int64)
    target = tl.load(Targets + row)
    row_ptr = Logits + row * stride_ln
    offs_base = tl.arange(0, BLOCK_V)

    if target == IGNORE_INDEX:
        tl.store(LossOut + row, 0.0)
        tl.store(CorrectOut + row, 0)
        if COMPUTE_GRAD:
            zeros = tl.zeros([BLOCK_V], dtype=Logits.dtype.element_ty)
            for start_v in range(0, V, BLOCK_V):
                offs_v = start_v + offs_base
                tl.store(row_ptr + offs_v * stride_lv, zeros, mask=offs_v < V)
        return

    inv_cap = 1.0 / softcap if HAS_SOFTCAP else 1.0

    # O(1) direct load of target logit (avoids per-block equality reduction inside loop)
    valid_t = (target >= 0) & (target < V)
    raw_t = tl.load(row_ptr + target.to(tl.int64) * stride_lv, mask=valid_t, other=0.0).to(tl.float32)
    target_z = _fp32_tanh(raw_t * inv_cap) * softcap if HAS_SOFTCAP else raw_t

    # Pass 1: online max, sum_exp, and exact argmax in FP32
    m_i = float("-inf")
    l_i = 0.0
    best_val = float("-inf")
    best_idx = 0

    for start_v in range(0, V, BLOCK_V):
        offs_v = start_v + offs_base
        v_mask = offs_v < V
        raw = tl.load(row_ptr + offs_v * stride_lv, mask=v_mask, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            z = _fp32_tanh(raw * inv_cap) * softcap
        else:
            z = raw
        z_masked = tl.where(v_mask, z, float("-inf"))

        blk_max = tl.max(z_masked, axis=0)
        if blk_max > best_val:
            blk_idx = tl.min(tl.where(z_masked == blk_max, offs_v, V), axis=0)
            best_val = blk_max
            best_idx = blk_idx

        m_new = tl.maximum(m_i, blk_max)
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(z_masked - m_new), axis=0)
        m_i = m_new

    lse = m_i + tl.log(l_i)
    tl.store(LossOut + row, lse - target_z)
    tl.store(CorrectOut + row, tl.where(best_idx == target, 1, 0))

    # Pass 2: write exact unscaled d_raw = (softmax(z) - onehot(target)) * (1 - t^2) in-place
    if COMPUTE_GRAD:
        for start_v in range(0, V, BLOCK_V):
            offs_v = start_v + offs_base
            v_mask = offs_v < V
            raw = tl.load(row_ptr + offs_v * stride_lv, mask=v_mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                t = _fp32_tanh(raw * inv_cap)
                z = t * softcap
                p = tl.exp(z - lse)
                dz = p - tl.where(offs_v == target, 1.0, 0.0)
                d_raw = dz * (1.0 - t * t)
            else:
                p = tl.exp(raw - lse)
                d_raw = p - tl.where(offs_v == target, 1.0, 0.0)
            tl.store(row_ptr + offs_v * stride_lv, d_raw.to(Logits.dtype.element_ty), mask=v_mask)


class _ChunkedSoftcapLinearCEFn(torch.autograd.Function):
    """Chunked [N, H] @ [V, H]^T + softcap + CE with in-place unscaled gradient computation.

    Peak transient memory is O(chunk_size * V) instead of O(N * V) (~512 MiB vs ~32 GiB at 8k
    for V=262,144). Zero CUDA->CPU host syncs. Accumulates dW in FP32 via Tensor Core
    `torch.addmm(..., out_dtype=torch.float32)` to avoid multi-chunk BF16 rounding drift.
    """

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        softcap: float | None,
        num_items_in_batch: torch.Tensor | int | float | None,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows, h_dim = hidden.shape
        vocab_size = weight.shape[0]
        device = hidden.device
        dtype = hidden.dtype

        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_b = bias is not None and ctx.needs_input_grad[2]
        compute_grad = need_h or need_w or need_b

        valid_count = (targets != _IGNORE_INDEX).sum().to(torch.float32)
        if num_items_in_batch is not None:
            if torch.is_tensor(num_items_in_batch):
                denom = num_items_in_batch.to(device=device, dtype=torch.float32).reshape(())
            else:
                denom = torch.tensor(float(num_items_in_batch), device=device, dtype=torch.float32)
        else:
            denom = valid_count
        inv_denom = torch.where(denom > 0.0, 1.0 / denom.clamp(min=1.0), torch.zeros_like(denom))

        grad_h = torch.empty_like(hidden) if need_h else None
        # Accumulate dW in FP32 to prevent multi-chunk BF16 rounding drift; scale and cast once at the end.
        use_fp32_dw_accum = need_w and dtype in (torch.bfloat16, torch.float16)
        grad_w_accum = (
            torch.zeros((vocab_size, h_dim), device=device, dtype=torch.float32)
            if use_fp32_dw_accum
            else (torch.zeros_like(weight) if need_w else None)
        )
        grad_b_accum = torch.zeros((vocab_size,), device=device, dtype=torch.float32) if need_b else None

        loss_buf = torch.empty((n_rows,), device=device, dtype=torch.float32)
        correct_buf = torch.empty((n_rows,), device=device, dtype=torch.int32)

        has_softcap = softcap is not None and float(softcap) > 0.0
        softcap_f = float(softcap) if has_softcap else 1.0
        block_v = 4096 if vocab_size >= 4096 else max(256, triton.next_power_of_2(vocab_size))

        w_compute = weight if weight.dtype == dtype else weight.to(dtype)
        b_compute = None if bias is None else (bias if bias.dtype == dtype else bias.to(dtype))

        with torch.no_grad():
            for start in range(0, n_rows, chunk_size):
                end = min(start + chunk_size, n_rows)
                c_len = end - start
                h_c = hidden[start:end].contiguous()
                t_c = targets[start:end].contiguous()

                # [c_len, V] transient logits buffer (overwritten in-place with unscaled d_raw)
                logits_c = F.linear(h_c, w_compute, b_compute)

                _softcap_ce_fwd_bwd_kernel[(c_len,)](
                    logits_c,
                    t_c,
                    loss_buf[start:end],
                    correct_buf[start:end],
                    logits_c.stride(0),
                    logits_c.stride(1),
                    vocab_size,
                    softcap_f,
                    HAS_SOFTCAP=has_softcap,
                    COMPUTE_GRAD=compute_grad,
                    IGNORE_INDEX=_IGNORE_INDEX,
                    BLOCK_V=block_v,
                    num_warps=8,
                )

                if compute_grad:
                    # logits_c now holds unscaled d_raw [c_len, V] in dtype
                    if need_h:
                        torch.mm(logits_c, w_compute, out=grad_h[start:end])
                    if need_w:
                        if use_fp32_dw_accum:
                            torch.addmm(
                                grad_w_accum,
                                logits_c.t(),
                                h_c,
                                out_dtype=torch.float32,
                                out=grad_w_accum,
                            )
                        else:
                            grad_w_accum.addmm_(logits_c.t(), h_c)
                    if need_b:
                        grad_b_accum.add_(logits_c.sum(dim=0, dtype=torch.float32))

            total_loss = loss_buf.sum() * inv_denom
            token_accuracy = correct_buf.sum().to(torch.float32) / valid_count.clamp(min=1.0)

            if need_w:
                grad_w_accum.mul_(inv_denom.to(grad_w_accum.dtype))
                grad_w_final = grad_w_accum.to(weight.dtype) if grad_w_accum.dtype != weight.dtype else grad_w_accum
            else:
                grad_w_final = None

            if need_b:
                grad_b_accum.mul_(inv_denom)
                grad_b_final = grad_b_accum.to(bias.dtype) if grad_b_accum.dtype != bias.dtype else grad_b_accum
            else:
                grad_b_final = None

        ctx.mark_non_differentiable(token_accuracy)
        if compute_grad:
            ctx.save_for_backward(grad_h, grad_w_final, grad_b_final, inv_denom)
        return total_loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        grad_h, grad_w, grad_b, inv_denom = ctx.saved_tensors
        # Multiply by upstream grad_loss (0-D GPU tensor, zero host sync)
        if grad_h is not None:
            grad_h = grad_h * (grad_loss.to(torch.float32) * inv_denom).to(grad_h.dtype)
        if grad_w is not None:
            grad_w = grad_w * grad_loss.to(grad_w.dtype)
        if grad_b is not None:
            grad_b = grad_b * grad_loss.to(grad_b.dtype)
        return grad_h, grad_w, grad_b, None, None, None, None


def fused_softcap_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    labels: torch.Tensor,
    *,
    softcap: float | None = None,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shifted causal-LM chunked softcapped linear cross-entropy returning ``(loss, token_accuracy)``.

    Matches HuggingFace ``ForCausalLMLoss`` semantics (including ``num_items_in_batch`` normalization
    under ``average_tokens_across_devices=True``) without materializing ``[B, S, V]`` logits.
    """
    if shift_labels is not None:
        h_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        t_flat = shift_labels.reshape(-1)
    else:
        # Standard causal shift: hidden[:, :-1] predicts labels[:, 1:]
        h_flat = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        t_flat = labels[:, 1:].reshape(-1)
    if t_flat.dtype != torch.long:
        t_flat = t_flat.long()
    return _ChunkedSoftcapLinearCEFn.apply(h_flat, weight, bias, t_flat, softcap, num_items_in_batch, chunk_size)


# ---------------------------------------------------------------------------
# 2. Fused Triton RoPE for Gemma 4 (Zero Saved Q/K Activations)
# ---------------------------------------------------------------------------


@triton.jit
def _gemma4_rope_kernel(
    X,
    Cos,
    Sin,
    Out,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_xd,
    stride_cb,
    stride_cs,
    stride_cd,
    stride_sb,
    stride_ss,
    stride_sd,
    stride_ob,
    stride_os,
    stride_oh,
    stride_od,
    S,
    H: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    COS_BCAST_B: tl.constexpr,
    IS_BACKWARD: tl.constexpr,
):
    """Single-CTA-per-(b, s) fused RoPE loading cos/sin ONCE and applying across all H heads.

    Forward:  out1 = x1 * cos1 - x2 * sin1,  out2 = x2 * cos2 + x1 * sin2
    Backward: dx1  = dy1 * cos1 + dy2 * sin2, dx2  = dy2 * cos2 - dy1 * sin1
    """
    bs = tl.program_id(0).to(tl.int64)
    b = bs // S
    s = bs - b * S
    b_cs = 0 if COS_BCAST_B else b

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF
    offs_hi = offs + HALF

    c_base = Cos + b_cs * stride_cb + s * stride_cs
    s_base = Sin + b_cs * stride_sb + s * stride_ss
    c1 = tl.load(c_base + offs * stride_cd, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(c_base + offs_hi * stride_cd, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + offs * stride_sd, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + offs_hi * stride_sd, mask=mask, other=0.0).to(tl.float32)

    x_base = X + b * stride_xb + s * stride_xs
    o_base = Out + b * stride_ob + s * stride_os
    out_dtype = Out.dtype.element_ty

    for h in range(H):
        xh = x_base + h * stride_xh
        oh = o_base + h * stride_oh
        x1 = tl.load(xh + offs * stride_xd, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(xh + offs_hi * stride_xd, mask=mask, other=0.0).to(tl.float32)
        if IS_BACKWARD:
            y1 = x1 * c1 + x2 * s2
            y2 = x2 * c2 - x1 * s1
        else:
            y1 = x1 * c1 - x2 * s1
            y2 = x2 * c2 + x1 * s2
        tl.store(oh + offs * stride_od, y1.to(out_dtype), mask=mask)
        tl.store(oh + offs_hi * stride_od, y2.to(out_dtype), mask=mask)


def _launch_gemma4_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int,
    *,
    is_backward: bool,
) -> torch.Tensor:
    out = torch.empty_like(x)
    if unsqueeze_dim == 2:
        # x: [B, S, H, D]
        B, S, H, D = x.shape
        s_xb, s_xs, s_xh, s_xd = x.stride()
        s_ob, s_os, s_oh, s_od = out.stride()
    else:
        # x: [B, H, S, D]
        B, H, S, D = x.shape
        s_xb, s_xh, s_xs, s_xd = x.stride()
        s_ob, s_oh, s_os, s_od = out.stride()

    half = D // 2
    block_half = triton.next_power_of_2(half)
    num_warps = 4 if block_half <= 256 else 8
    _gemma4_rope_kernel[(B * S,)](
        x,
        cos,
        sin,
        out,
        s_xb,
        s_xs,
        s_xh,
        s_xd,
        cos.stride(0),
        cos.stride(1),
        cos.stride(2),
        sin.stride(0),
        sin.stride(1),
        sin.stride(2),
        s_ob,
        s_os,
        s_oh,
        s_od,
        S,
        H=H,
        HALF=half,
        BLOCK_HALF=block_half,
        COS_BCAST_B=(cos.shape[0] == 1 and B > 1),
        IS_BACKWARD=is_backward,
        num_warps=num_warps,
    )
    return out


class _FusedGemma4RoPEFn(torch.autograd.Function):
    """Fused Triton RoPE saving only (cos, sin) — zero saved [B, S, H, D] activations."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
        out = _launch_gemma4_rope(x, cos, sin, unsqueeze_dim, is_backward=False)
        ctx.save_for_backward(cos, sin)
        ctx.unsqueeze_dim = unsqueeze_dim
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        grad_x = _launch_gemma4_rope(grad_out, cos, sin, ctx.unsqueeze_dim, is_backward=True)
        return grad_x, None, None, None


def fused_gemma4_apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """Drop-in fused Triton replacement for ``modeling_gemma4.apply_rotary_pos_emb``."""
    return _FusedGemma4RoPEFn.apply(x, cos, sin, unsqueeze_dim)


# ---------------------------------------------------------------------------
# 3. Side-Stream Backward Synchronization Helper for FSDP2 Safety
# ---------------------------------------------------------------------------


class _SyncSideStreamOnExitBackward(torch.autograd.Function):
    """Zero-cost forward identity that joins ``side`` into ``current`` at layer backward exit.

    Ensures every side-stream dense-MLP weight-gradient kernel (`dW`) has completed on GPU before
    FSDP2's `post_backward` launches `reduce_scatter` on its communication stream.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, side: torch.cuda.Stream) -> torch.Tensor:
        ctx.side = side
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        torch.cuda.current_stream(grad_out.device).wait_stream(ctx.side)
        return grad_out, None


# ---------------------------------------------------------------------------
# 4. Runtime Patchers for Gemma 4 26B-A4B (Head Fusion + Fused RoPE + MLP/EP Overlap)
# ---------------------------------------------------------------------------

_GEMMA4_HEAD_PATCHED_ATTR = "_halo_gemma4_fused_head_patched"
_GEMMA4_ROPE_PATCHED_ATTR = "_halo_gemma4_fused_rope_patched"
_GEMMA4_LAYER_PATCHED_ATTR = "_halo_gemma4_mlp_overlap_patched"


def _is_dtensor(tensor: torch.Tensor) -> bool:
    try:
        from torch.distributed.tensor import DTensor

        return isinstance(tensor, DTensor)
    except ImportError:
        return False


def install_gemma4_runtime_optimizations() -> None:
    """Idempotently install Gemma 4 fused softcap head, fused Triton RoPE, and parallel MLP/EP overlap."""
    try:
        from transformers.models.gemma4 import modeling_gemma4 as gm
    except ImportError:
        return

    # 1. Fused chunked softcapped linear cross-entropy on Gemma4ForConditionalGeneration.forward
    cls_cg = getattr(gm, "Gemma4ForConditionalGeneration", None)
    if cls_cg is not None and not getattr(cls_cg.forward, _GEMMA4_HEAD_PATCHED_ATTR, False):
        orig_cg_forward = cls_cg.forward

        @functools.wraps(orig_cg_forward)
        def _fused_gemma4_cg_forward(
            self,
            input_ids=None,
            pixel_values=None,
            pixel_values_videos=None,
            input_features=None,
            attention_mask=None,
            input_features_mask=None,
            position_ids=None,
            image_position_ids=None,
            video_position_ids=None,
            num_frames_per_video=None,
            cache=None,
            mm_token_type_ids=None,
            inputs_embeds=None,
            labels=None,
            use_cache=None,
            logits_to_keep=0,
            per_layer_inputs=None,
            mm_encoder_outputs=None,
            **kwargs,
        ):
            shift_labels = kwargs.get("shift_labels")
            has_labels = labels is not None or shift_labels is not None
            skip_logits = kwargs.get("skip_logits", True)
            can_fuse = (
                self.training
                and has_labels
                and skip_logits is not False
                and kwargs.get("return_dict", True) is not False
                and not kwargs.get("output_router_logits", False)
                and not kwargs.get("use_token_scaling", False)
                and kwargs.get("ignore_index", _IGNORE_INDEX) == _IGNORE_INDEX
                and (isinstance(logits_to_keep, int) and logits_to_keep == 0)
                and isinstance(self.lm_head, nn.Linear)
                and not hasattr(self.lm_head, "lora_A")
                and not hasattr(self.lm_head, "base_layer")
                and self.lm_head.weight.is_cuda
                and not _is_dtensor(self.lm_head.weight)
                and _env_flag("HALO_GEMMA4_FUSED_HEAD", True)
            )
            if not can_fuse:
                return orig_cg_forward(
                    self,
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos,
                    input_features=input_features,
                    attention_mask=attention_mask,
                    input_features_mask=input_features_mask,
                    position_ids=position_ids,
                    image_position_ids=image_position_ids,
                    video_position_ids=video_position_ids,
                    num_frames_per_video=num_frames_per_video,
                    cache=cache,
                    mm_token_type_ids=mm_token_type_ids,
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    use_cache=use_cache,
                    logits_to_keep=logits_to_keep,
                    per_layer_inputs=per_layer_inputs,
                    mm_encoder_outputs=mm_encoder_outputs,
                    **kwargs,
                )

            num_items_in_batch = kwargs.pop("num_items_in_batch", None)
            kwargs.pop("skip_logits", None)
            kwargs.pop("return_token_accuracy", None)
            kwargs.pop("use_token_scaling", None)
            kwargs.pop("ignore_index", None)
            shift_labels = kwargs.pop("shift_labels", None)

            outputs = self.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                input_features=input_features,
                attention_mask=attention_mask,
                input_features_mask=input_features_mask,
                position_ids=position_ids,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
                inputs_embeds=inputs_embeds,
                per_layer_inputs=per_layer_inputs,
                labels=labels,
                use_cache=use_cache,
                image_position_ids=image_position_ids,
                video_position_ids=video_position_ids,
                num_frames_per_video=num_frames_per_video,
                mm_encoder_outputs=mm_encoder_outputs,
                logits_to_keep=logits_to_keep,
                return_dict=True,
                **kwargs,
            )

            hidden_states = outputs.last_hidden_state
            softcap = self.config.get_text_config().final_logit_softcapping
            loss, token_accuracy = fused_softcap_linear_cross_entropy(
                hidden_states,
                self.lm_head.weight,
                self.lm_head.bias,
                labels,
                softcap=softcap,
                shift_labels=shift_labels,
                num_items_in_batch=num_items_in_batch,
            )

            out = gm.Gemma4CausalLMOutputWithPast(
                loss=loss,
                logits=None,
                cache=outputs.cache,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_outputs=outputs.image_outputs,
                shared_kv_states=outputs.shared_kv_states,
                router_logits=outputs.router_logits,
            )
            # DistributedSFTTrainer._record_loss_metrics reads token_accuracy when logits is None.
            out.token_accuracy = token_accuracy
            return out

        setattr(_fused_gemma4_cg_forward, _GEMMA4_HEAD_PATCHED_ATTR, True)
        cls_cg.forward = _fused_gemma4_cg_forward

    # 2. Fused Triton RoPE on modeling_gemma4.apply_rotary_pos_emb
    orig_rope = getattr(gm, "apply_rotary_pos_emb", None)
    if orig_rope is not None and not getattr(orig_rope, _GEMMA4_ROPE_PATCHED_ATTR, False):

        @functools.wraps(orig_rope)
        def _patched_gemma4_rope(
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            unsqueeze_dim: int = 1,
        ) -> torch.Tensor:
            if (
                x.is_cuda
                and cos.is_cuda
                and sin.is_cuda
                and x.ndim == 4
                and cos.ndim == 3
                and sin.ndim == 3
                and unsqueeze_dim in (1, 2)
                and x.shape[-1] == cos.shape[-1] == sin.shape[-1]
                and x.shape[-1] % 2 == 0
                and 2 <= x.shape[-1] <= 1024
                and cos.shape[0] in (1, x.shape[0])
                and sin.shape[0] == cos.shape[0]
                and cos.shape[1] == sin.shape[1] == (x.shape[1] if unsqueeze_dim == 2 else x.shape[2])
                and not cos.requires_grad
                and not sin.requires_grad
                and _env_flag("HALO_GEMMA4_FUSED_ROPE", False)
            ):
                return fused_gemma4_apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
            return orig_rope(x, cos, sin, unsqueeze_dim=unsqueeze_dim)

        setattr(_patched_gemma4_rope, _GEMMA4_ROPE_PATCHED_ATTR, True)
        gm.apply_rotary_pos_emb = _patched_gemma4_rope

    # 3. Parallel Dense-MLP + DeepEP MoE side-stream overlap on Gemma4TextDecoderLayer.forward
    cls_layer = getattr(gm, "Gemma4TextDecoderLayer", None)
    if cls_layer is not None and not getattr(cls_layer, _GEMMA4_LAYER_PATCHED_ATTR, False):
        from halo.models.gradient_checkpointing import patch_layer_forward

        orig_layer_forward = cls_layer.forward

        @functools.wraps(orig_layer_forward)
        def _overlapped_gemma4_layer_forward(
            self,
            hidden_states,
            per_layer_input=None,
            shared_kv_states=None,
            position_embeddings=None,
            attention_mask=None,
            position_ids=None,
            cache=None,
            **kwargs,
        ):
            if not (
                self.enable_moe_block
                and hidden_states.is_cuda
                and hasattr(self.experts, "dispatcher")  # EPGemma4MoELayer (DeepEP)
                and _env_flag("HALO_GEMMA4_MLP_OVERLAP", True)
            ):
                return orig_layer_forward(
                    self,
                    hidden_states,
                    per_layer_input=per_layer_input,
                    shared_kv_states=shared_kv_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )

            dev_idx = (
                hidden_states.device.index if hidden_states.device.index is not None else torch.cuda.current_device()
            )
            side = _mlp_overlap_streams.get(dev_idx)
            if side is None:
                side = torch.cuda.Stream(device=dev_idx)
                _mlp_overlap_streams[dev_idx] = side

            # Ensure side-stream MLP dW kernels finish before FSDP2 post_backward reduce-scatter.
            if hidden_states.requires_grad and torch.is_grad_enabled():
                hidden_states = _SyncSideStreamOnExitBackward.apply(hidden_states, side)

            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                shared_kv_states=shared_kv_states,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = residual + hidden_states

            residual = hidden_states
            hidden_states_flat = residual.reshape(-1, residual.shape[-1])

            # Overlap dense MLP branch on side stream with DeepEP routed experts on main stream.
            current = torch.cuda.current_stream(dev_idx)
            side.wait_stream(current)
            residual.record_stream(side)

            with torch.cuda.stream(side):
                h1 = self.pre_feedforward_layernorm(residual)
                h1 = self.mlp(h1)
                hidden_states_1 = self.post_feedforward_layernorm_1(h1)

            _, top_k_weights, top_k_index = self.router(hidden_states_flat)
            hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)
            hidden_states_2 = self.experts(hidden_states_2, top_k_index, top_k_weights)
            hidden_states_2 = hidden_states_2.reshape(residual.shape)
            hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)

            current.wait_stream(side)
            hidden_states_1.record_stream(current)
            hidden_states = hidden_states_1 + hidden_states_2

            hidden_states = self.post_feedforward_layernorm(hidden_states)
            hidden_states = residual + hidden_states

            if self.hidden_size_per_layer_input:
                residual = hidden_states
                hidden_states = self.per_layer_input_gate(hidden_states)
                hidden_states = self.act_fn(hidden_states)
                hidden_states = hidden_states * per_layer_input
                hidden_states = self.per_layer_projection(hidden_states)
                hidden_states = self.post_per_layer_input_norm(hidden_states)
                hidden_states = residual + hidden_states

            hidden_states = hidden_states * self.layer_scalar
            return hidden_states

        # Install via Halo's patch_layer_forward so GradientCheckpointingLayer keeps its outermost GC wrapper intact.
        patch_layer_forward(cls_layer, _overlapped_gemma4_layer_forward)
        setattr(cls_layer, _GEMMA4_LAYER_PATCHED_ATTR, True)
