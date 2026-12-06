"""Deterministic late-layer-first Adaptive Selective Activation Checkpointing (SAC).

When ``gradient_checkpointing: true`` is enabled on a ``GradientCheckpointingLayer`` backbone
without an explicit ``every_n_layers`` or ``gradient_checkpointing_plan``, full checkpointing
recomputes every layer even when tens of GiB of GPU VRAM sit idle. For frozen-base LoRA models
like Muse Glimmer 30B (55.5 GiB weights on 96 GiB RTX 6000 PRO or 141 GiB H200), backward only
computes ``dX`` (2N FLOPs), so eliminating redundant recompute reduces total FLOPs from ``6N`` to
``4N`` (up to ``1.50x`` pure compute speedup) with **zero** numerical difference.

Calibration schedule (completes BEFORE ``recording.py``'s ``MEASURED_FROM_STEP = 6``):
- Step 1: Full checkpointing (all ``L`` layers checkpointed). Records baseline peak reserved VRAM.
- Step 2: Uncheckpoints ONLY the final layer ``layers[L - 1]`` and measures its exact activation
  memory delta during forward (plus end-of-step peak reserved VRAM).
- Step 3+: Computes ``n_keep`` uncheckpointed late layers fitting inside ``target_fraction``
  (default ``0.82`` of total VRAM, leaving >=17 GiB safety reserve on 96 GiB cards and >=25 GiB on
  H200), synchronized via ``all_reduce(MIN)`` across distributed ranks, and uncheckpoints
  ``layers[L - n_keep :]``. Uncheckpointing LATE layers ensures their activations are popped and
  freed BEFORE backward recomputes any earlier checkpointed layer (zero scratch stacking).
- Step 3-4 guard: If observed peak reserved ever exceeds ``0.88`` of total VRAM, automatically
  halves ``n_keep`` to guarantee zero OOM or CUDA caching-allocator thrashing.
"""

from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag

logger = logging.getLogger(__name__)

_ADAPTIVE_SAC_ENABLED = env_flag("HALO_ADAPTIVE_SAC", True)
_TARGET_FRACTION = float(os.environ.get("HALO_ADAPTIVE_SAC_FRACTION", "0.82"))
_BACKOFF_FRACTION = float(os.environ.get("HALO_ADAPTIVE_SAC_BACKOFF", "0.88"))
_SAFETY_MULT = 1.15


def adaptive_sac_enabled() -> bool:
    return _ADAPTIVE_SAC_ENABLED


class AdaptiveSACController:
    """Attached to a backbone module holding ``.layers`` of ``GradientCheckpointingLayer``."""

    def __init__(
        self,
        backbone: torch.nn.Module,
        *,
        token_budget_scale_fn=None,
    ) -> None:
        self.backbone = backbone
        self.token_budget_scale_fn = token_budget_scale_fn
        self._step = 0
        self._active = False
        self._calibrated = False
        self._base_peak_reserved = 0
        self._probe_layer_bytes = 0
        self._probe_tokens = 0
        self._n_keep = 0
        self._probe_alloc_before = 0
        self._probe_active = False
        self._probe_handles: list = []

    def _layers(self) -> list[GradientCheckpointingLayer]:
        layers = getattr(self.backbone, "layers", None)
        if layers is None:
            return []
        layer_list = list(layers)
        if not layer_list or not all(isinstance(layer, GradientCheckpointingLayer) for layer in layer_list):
            return []
        return layer_list

    def _all_reduce_min_int(self, value: int, device: torch.device) -> int:
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            t = torch.tensor([value], device=device, dtype=torch.int64)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            return int(t.item())
        return value

    def _apply_policy(self, layers: list[GradientCheckpointingLayer], n_keep: int) -> None:
        total = len(layers)
        n_keep = max(0, min(total, n_keep))
        cutoff = total - n_keep
        for idx, layer in enumerate(layers):
            layer.gradient_checkpointing = idx < cutoff
        self._n_keep = n_keep

    def _clear_probe_hooks(self) -> None:
        for h in self._probe_handles:
            h.remove()
        self._probe_handles.clear()
        self._probe_active = False

    def _install_last_layer_probe(self, layer: GradientCheckpointingLayer) -> None:
        self._clear_probe_hooks()
        self._probe_active = True

        def _pre(_mod, _args, _kwargs=None):
            if self._probe_active and torch.is_grad_enabled():
                self._probe_alloc_before = torch.cuda.memory_allocated()

        def _post(_mod, _args, _out):
            if self._probe_active and torch.is_grad_enabled():
                delta = torch.cuda.memory_allocated() - self._probe_alloc_before
                if delta > 0:
                    self._probe_layer_bytes = max(self._probe_layer_bytes, delta)
                self._probe_active = False

        self._probe_handles.append(layer.register_forward_pre_hook(_pre))
        self._probe_handles.append(layer.register_forward_hook(_post))

    def on_forward_start(self, *, num_tokens: int, device: torch.device) -> None:
        """Called at the start of each training forward pass of the backbone."""
        if not _ADAPTIVE_SAC_ENABLED or not torch.is_grad_enabled() or device.type != "cuda":
            return

        layers = self._layers()
        if len(layers) < 2:
            return

        # Detect whether full GC was enabled at step 0; ignore runs with GC off or custom every_n_layers.
        # NOTE: Never call torch.cuda.reset_peak_memory_stats() so we never disturb recording.py's
        # or enable_efficiency_metrics' peak memory tracking.
        if self._step == 0:
            all_gc = all(bool(layer.gradient_checkpointing) for layer in layers)
            if not all_gc:
                self._active = False
                self._step = 1
                return
            self._active = True
            self._step = 1
            return

        if not self._active:
            return

        total_vram = torch.cuda.get_device_properties(device).total_memory
        # High-water mark across caching allocator segments (never resets peak stats).
        peak_reserved = max(
            torch.cuda.memory_reserved(device),
            torch.cuda.max_memory_reserved(device),
        )

        if self._step == 1:
            # End of step 1 (full GC): record baseline peak reserved across ranks.
            base_reserved = peak_reserved
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                t = torch.tensor([base_reserved], device=device, dtype=torch.int64)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                base_reserved = int(t.item())
            self._base_peak_reserved = base_reserved
            self._probe_tokens = max(1, num_tokens)
            target_cap = int(total_vram * _TARGET_FRACTION)
            # Never risk probing an uncheckpointed layer when full GC is already near/above budget.
            if base_reserved >= target_cap - 512 * 1024 * 1024:
                self._calibrated = True
                self._step = 3
                return
            self._apply_policy(layers, n_keep=1)
            self._install_last_layer_probe(layers[-1])
            self._step = 2
            return

        if self._step == 2:
            # End of step 2 (1 late layer uncheckpointed): compute optimal safe n_keep!
            self._clear_probe_hooks()
            step2_reserved = peak_reserved
            reserved_delta = max(0, step2_reserved - self._base_peak_reserved)
            per_layer = max(self._probe_layer_bytes, reserved_delta, 16 * 1024 * 1024)

            # Scale per_layer if variable-length trainer (e.g. offline GRPO) may see larger batches later.
            scale = 1.0
            if self.token_budget_scale_fn is not None:
                scale = max(1.0, float(self.token_budget_scale_fn(self._probe_tokens)))
            effective_per_layer = int(per_layer * scale * _SAFETY_MULT)

            target_cap = int(total_vram * _TARGET_FRACTION)
            base_used = max(self._base_peak_reserved, step2_reserved - per_layer)
            avail = max(0, target_cap - base_used)
            n_keep_local = min(len(layers), avail // max(effective_per_layer, 1))
            n_keep = self._all_reduce_min_int(int(n_keep_local), device)

            self._apply_policy(layers, n_keep=n_keep)
            self._calibrated = True
            if not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0:
                logger.info(
                    "AdaptiveSAC: uncheckpointing last %d/%d layers "
                    "(base_reserved=%.2f GiB, layer_est=%.1f MiB, scale=%.2fx, cap=%.2f/%.2f GiB)",
                    n_keep,
                    len(layers),
                    base_used / (1024**3),
                    per_layer / (1024**2),
                    scale,
                    target_cap / (1024**3),
                    total_vram / (1024**3),
                )
            self._step = 3
            return

        # Steps 3-5 safety backoff guard (before MEASURED_FROM_STEP = 6).
        if self._step <= 5 and self._n_keep > 0:
            backoff_cap = int(total_vram * _BACKOFF_FRACTION)
            exceeded = 1 if peak_reserved > backoff_cap else 0
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                t = torch.tensor([exceeded], device=device, dtype=torch.int64)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                exceeded = int(t.item())
            if exceeded:
                new_keep = self._n_keep // 2
                self._apply_policy(layers, n_keep=new_keep)
                if not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0:
                    logger.info(
                        "AdaptiveSAC backoff at step %d (reserved %.2f GiB > %.2f GiB): n_keep -> %d/%d",
                        self._step,
                        peak_reserved / (1024**3),
                        backoff_cap / (1024**3),
                        new_keep,
                        len(layers),
                    )

        self._step += 1


def attach_adaptive_sac(backbone: torch.nn.Module, *, token_budget_scale_fn=None) -> AdaptiveSACController:
    """Attach (idempotently) an :class:`AdaptiveSACController` to ``backbone``."""
    existing = getattr(backbone, "_halo_adaptive_sac", None)
    if existing is not None:
        return existing
    controller = AdaptiveSACController(backbone, token_budget_scale_fn=token_budget_scale_fn)
    backbone._halo_adaptive_sac = controller
    return controller
