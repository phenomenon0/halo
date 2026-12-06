"""Qwen3 family runtime optimizations: fast ``addmm_`` PEFT LoRA and late-layer Adaptive SAC.

Accelerates ``qwen3-4b-sft-lora-1gpu``, ``qwen3-4b-offline-grpo-1gpu``, and ``qwen3-8b-sft-*``
without altering reference configs or numerical trajectory.
"""

from __future__ import annotations

import functools
import logging

import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling

from halo.env import env_flag
from halo.kernels.lora_fast import install_fast_lora_patch
from halo.models.families.adaptive_sac import adaptive_sac_enabled, attach_adaptive_sac

logger = logging.getLogger(__name__)

_QWEN3_OPT_ENABLED = env_flag("HALO_QWEN3_OPT", True)
UPSTREAM_QWEN3_MODEL_FORWARD = qwen3_modeling.Qwen3Model.forward


@functools.wraps(UPSTREAM_QWEN3_MODEL_FORWARD)
def _qwen3_model_forward(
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
    return UPSTREAM_QWEN3_MODEL_FORWARD(
        self,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **kwargs,
    )


def apply_qwen3_patches() -> None:
    """Install fast ``addmm_`` LoRA and Adaptive SAC on ``Qwen3Model`` (idempotent)."""
    if not _QWEN3_OPT_ENABLED:
        return
    if qwen3_modeling.Qwen3Model.forward is _qwen3_model_forward:
        return
    qwen3_modeling.Qwen3Model.forward = _qwen3_model_forward
    install_fast_lora_patch()
    logger.info("Applied Qwen3 optimization suite (fast addmm_ LoRA, AdaptiveSAC).")
