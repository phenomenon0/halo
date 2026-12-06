"""Muse Glimmer patched forwards: fused Triton CenteredRMSNorm (+ residual add), weightless
Q/K RMSNorm + qk_scale_factor + RoPE + layout transpose, attention output sigmoid gate, fused
SwiGLU MLP, active-token-filtered chunked softcapped linear cross-entropy, fast ``addmm_`` LoRA,
and deterministic late-layer Adaptive SAC.

Applied at model preparation time (even when ``use_liger_kernel: false``, as all five Muse Glimmer
reference configs configure), accelerating ``lora-1gpu``, ``fsdp2``, ``cp2``, ``tp2``, and
``offline-grpo-fsdp2`` with zero edits to reference configs.
"""

from __future__ import annotations

import functools
import logging

import torch
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_modeling

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine
from halo.kernels.fused_softcap_ce import fused_softcap_ce_enabled, fused_softcap_linear_cross_entropy
from halo.kernels.lora_fast import install_fast_lora_patch
from halo.kernels.muse_glimmer_ops import (
    fused_attn_sigmoid_gate,
    fused_centered_rms_norm,
    fused_centered_rms_norm_residual_add,
    fused_qk_norm_scale_rope,
    fused_rms_norm,
    muse_triton_enabled,
)
from halo.models.families.adaptive_sac import adaptive_sac_enabled, attach_adaptive_sac
from halo.models.gradient_checkpointing import patch_layer_forward
from transformers.modeling_layers import GradientCheckpointingLayer

logger = logging.getLogger(__name__)


def _safe_patch_forward(owner: type, forward) -> None:
    """Use Halo's ``patch_layer_forward`` on transformers>=5.20 (where GradientCheckpointingLayer
    defines a Python ``__init_subclass__`` wrapper) and plain assignment on older versions."""
    if hasattr(GradientCheckpointingLayer.__init_subclass__, "__func__"):
        patch_layer_forward(owner, forward)
    else:
        owner.forward = forward

_MUSE_PATCH_ENABLED = env_flag("HALO_MUSE_GLIMMER_OPT", True)
_GLU_SILU = GluCombine.silu()

# Preserved for parity tests.
UPSTREAM_MUSE_CENTERED_RMS_NORM_FORWARD = muse_modeling.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MUSE_RMS_NORM_FORWARD = muse_modeling.MuseGlimmerRMSNorm.forward
UPSTREAM_MUSE_MLP_FORWARD = muse_modeling.MuseGlimmerTextMLP.forward
UPSTREAM_MUSE_ATTN_FORWARD = muse_modeling.MuseGlimmerTextAttention.forward
UPSTREAM_MUSE_DECODER_LAYER_FORWARD = muse_modeling.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_MUSE_TEXT_MODEL_FORWARD = muse_modeling.MuseGlimmerTextModel.forward
UPSTREAM_MUSE_FOR_CG_FORWARD = muse_modeling.MuseGlimmerForConditionalGeneration.forward


def _centered_rmsnorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return fused_centered_rms_norm(x, self.weight, self.eps)


def _rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    weight = self.weight if getattr(self, "with_scale", True) else None
    return fused_rms_norm(hidden_states, weight, self.eps)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.down_proj(_GLU_SILU(self.gate_proj(x), self.up_proj(x)))


def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    past_key_values=None,
    **kwargs,
):
    if not hidden_states.is_cuda or not muse_triton_enabled():
        return UPSTREAM_MUSE_ATTN_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            **kwargs,
        )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q_raw = self.q_proj(hidden_states).view(hidden_shape)
    k_raw = self.k_proj(hidden_states).view(hidden_shape)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    query_states, key_states = fused_qk_norm_scale_rope(
        q_raw,
        k_raw,
        cos,
        sin,
        self.qk_scale_factor,
        self.qk_norm.eps,
    )

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    attention_interface = muse_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, muse_modeling.eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    gate = self.gate_proj(hidden_states)
    attn_output = fused_attn_sigmoid_gate(attn_output, gate)
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values=None,
    **kwargs,
):
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        **kwargs,
    )
    hidden_states = fused_centered_rms_norm_residual_add(
        hidden_states,
        residual,
        self.post_attention_layernorm.weight,
        self.post_attention_layernorm.eps,
    )

    residual = hidden_states
    hidden_states = self.pre_feedforward_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = fused_centered_rms_norm_residual_add(
        hidden_states,
        residual,
        self.post_feedforward_layernorm.weight,
        self.post_feedforward_layernorm.eps,
    )
    return hidden_states


@functools.wraps(UPSTREAM_MUSE_TEXT_MODEL_FORWARD)
def _text_model_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    use_cache=None,
    **kwargs,
):
    if adaptive_sac_enabled() and self.training and torch.is_grad_enabled():
        ref_tensor = inputs_embeds if inputs_embeds is not None else input_ids
        if ref_tensor is not None and ref_tensor.is_cuda:
            num_tokens = int(ref_tensor.shape[0] * ref_tensor.shape[1])
            attach_adaptive_sac(self).on_forward_start(num_tokens=num_tokens, device=ref_tensor.device)
    return UPSTREAM_MUSE_TEXT_MODEL_FORWARD(
        self,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **kwargs,
    )


def _is_plain_local_linear(head) -> bool:
    return (
        isinstance(head, torch.nn.Linear)
        and type(head).forward is torch.nn.Linear.forward
        and not hasattr(head.weight, "to_local")
    )


@functools.wraps(UPSTREAM_MUSE_FOR_CG_FORWARD)
def _for_conditional_generation_forward(
    self,
    input_ids=None,
    pixel_values=None,
    image_grid_thw=None,
    pixel_values_videos=None,
    video_grid_thw=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    labels=None,
    use_cache=None,
    logits_to_keep=0,
    **kwargs,
):
    # Use active-token-filtered fused chunked softcap CE during labelled SFT training.
    # Preserves exact logits output for eval, generation, CP (labels=None), and DTensor TP heads.
    use_fused_head = (
        labels is not None
        and self.training
        and fused_softcap_ce_enabled()
        and isinstance(logits_to_keep, int)
        and logits_to_keep == 0
        and _is_plain_local_linear(self.lm_head)
    )
    if not use_fused_head:
        return UPSTREAM_MUSE_FOR_CG_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

    num_items_in_batch = kwargs.pop("num_items_in_batch", None)
    shift_labels = kwargs.pop("shift_labels", None)
    return_dict = kwargs.get("return_dict", None)

    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state
    if not hidden_states.is_cuda:
        logits = self.lm_head(hidden_states)
        logits = logits * self.config.text_config.output_multiplier
        logits = torch.tanh(logits / self.config.text_config.final_logit_softcapping) * self.config.text_config.final_logit_softcapping
        loss = self.loss_function(
            logits,
            labels,
            self.config.text_config.vocab_size,
            num_items_in_batch=num_items_in_batch,
            shift_labels=shift_labels,
            **kwargs,
        )
        return muse_modeling.MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=outputs.image_hidden_states,
        )

    text_cfg = self.config.text_config
    loss, token_accuracy = fused_softcap_linear_cross_entropy(
        hidden_states,
        self.lm_head.weight,
        labels,
        bias=self.lm_head.bias,
        shift_labels=shift_labels,
        num_items_in_batch=num_items_in_batch,
        logit_scale=getattr(text_cfg, "output_multiplier", None),
        softcap=getattr(text_cfg, "final_logit_softcapping", None),
    )

    result = muse_modeling.MuseGlimmerCausalLMOutputWithPast(
        loss=loss,
        logits=None,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_hidden_states=outputs.image_hidden_states,
    )
    # Consumed directly by DistributedSFTTrainer._record_loss_metrics when logits is None.
    result.token_accuracy = token_accuracy
    if return_dict is False:
        return (loss, None, outputs.past_key_values, outputs.hidden_states, outputs.attentions, outputs.image_hidden_states)
    return result


def apply_muse_glimmer_patches() -> None:
    """Install Muse Glimmer fused Triton ops, fast LoRA, softcap CE, and Adaptive SAC (idempotent)."""
    if not _MUSE_PATCH_ENABLED:
        return
    if muse_modeling.MuseGlimmerTextCenteredRMSNorm.forward is _centered_rmsnorm_forward:
        return

    _safe_patch_forward(muse_modeling.MuseGlimmerTextCenteredRMSNorm, _centered_rmsnorm_forward)
    _safe_patch_forward(muse_modeling.MuseGlimmerRMSNorm, _rmsnorm_forward)
    _safe_patch_forward(muse_modeling.MuseGlimmerTextMLP, _mlp_forward)
    _safe_patch_forward(muse_modeling.MuseGlimmerTextAttention, _attention_forward)
    _safe_patch_forward(muse_modeling.MuseGlimmerTextDecoderLayer, _decoder_layer_forward)
    muse_modeling.MuseGlimmerTextModel.forward = _text_model_forward
    muse_modeling.MuseGlimmerForConditionalGeneration.forward = _for_conditional_generation_forward
    install_fast_lora_patch()
    logger.info(
        "Applied Muse Glimmer optimization suite (fused CenteredRMSNorm+Residual, QKNorm+Scale+RoPE, "
        "AttnSigmoidGate, SwiGLU, chunked SoftcapCE, fast addmm_ LoRA, AdaptiveSAC)."
    )
