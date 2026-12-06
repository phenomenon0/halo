"""Fast zero-overhead cuBLAS ``addmm_`` path for PEFT ``LoraLinear`` modules.

Stock PEFT ``LoraLinear.forward`` runs 5 kernels and allocates two extra full-width buffers per
projection: ``x.to(lora_A.dtype)`` (often upcasting the entire ``[B, S, H]`` activation to fp32
when LoRA parameters are fp32!), ``F.linear(x, A)``, ``F.linear(h, B)``, ``delta * scaling``, and
``base_out + delta.to(bf16)`` (plus matching full-width ``dX_lora`` allocation and add in
backward). On a 52-layer model like Muse Glimmer 30B with 7 adapted projections (364 LoRA modules,
``r=64``), this wastes ~25 GiB of HBM traffic per forward and runs all LoRA GEMMs in slow fp32.

``_FastLoraLinearFn`` casts only the tiny low-rank weights ``A [r, in]`` and ``B [out, r]`` to the
activation dtype (bf16/fp16) and fuses ``base_out + scaling * (x @ A.T @ B.T)`` in-place via
cuBLAS ``addmm_`` in forward AND ``dX_base + dX_lora`` via ``addmm_`` in backward, while keeping
the master ``lora_A`` and ``lora_B`` weights and gradients in their original dtype (e.g. fp32).
"""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn

from halo.env import env_flag

logger = logging.getLogger(__name__)

_FAST_LORA_ENABLED = env_flag("HALO_FAST_LORA", True)
_PATCHED = False


def fast_lora_enabled() -> bool:
    return _FAST_LORA_ENABLED


def _is_dtensor(tensor: torch.Tensor) -> bool:
    return hasattr(tensor, "to_local")


class _FastLoraLinearFn(torch.autograd.Function):
    """Fused base + low-rank projection using cuBLAS ``addmm_`` epilogue on both fwd and bwd."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_dtype = x.dtype
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        a_cast = lora_a if lora_a.dtype == x_dtype else lora_a.to(x_dtype)
        b_cast = lora_b if lora_b.dtype == x_dtype else lora_b.to(x_dtype)

        # Tiny [N, r] intermediate + base GEMM + fused in-place addmm_ epilogue (zero [N, out] delta buffer).
        h_a = torch.mm(x_2d, a_cast.t())
        out = torch.mm(x_2d, base_weight.t())
        out.addmm_(h_a, b_cast.t(), beta=1.0, alpha=scaling)

        ctx.save_for_backward(x_2d, h_a, base_weight, lora_a, lora_b)
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], base_weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h_a, base_weight, lora_a, lora_b = ctx.saved_tensors
        scaling = ctx.scaling
        x_dtype = x_2d.dtype

        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        if dy_2d.dtype != x_dtype:
            dy_2d = dy_2d.to(x_dtype)

        a_cast = lora_a if lora_a.dtype == x_dtype else lora_a.to(x_dtype)
        b_cast = lora_b if lora_b.dtype == x_dtype else lora_b.to(x_dtype)

        needs_x, _, needs_a, needs_b = ctx.needs_input_grad[:4]

        # dB = (dy^T @ h_a) * scaling; scaling tiny [N, r] h_a avoids touching [out, r].
        if needs_b:
            h_a_scaled = h_a * scaling if scaling != 1.0 else h_a
            grad_b = torch.mm(dy_2d.t(), h_a_scaled)
            if grad_b.dtype != lora_b.dtype:
                grad_b = grad_b.to(lora_b.dtype)
        else:
            grad_b = None

        # dh_a = (dy @ B) * scaling -> [N, r]
        if needs_a or needs_x:
            dh_a = torch.mm(dy_2d, b_cast)
            if scaling != 1.0:
                dh_a.mul_(scaling)
        else:
            dh_a = None

        if needs_a:
            grad_a = torch.mm(dh_a.t(), x_2d)
            if grad_a.dtype != lora_a.dtype:
                grad_a = grad_a.to(lora_a.dtype)
        else:
            grad_a = None

        if needs_x:
            # Fused dX = dy @ W + dh_a @ A in-place via addmm_ (zero extra [N, in] allocation).
            grad_x = torch.mm(dy_2d, base_weight)
            grad_x.addmm_(dh_a, a_cast, beta=1.0, alpha=1.0)
            grad_x = grad_x.view(ctx.orig_shape)
        else:
            grad_x = None

        return grad_x, None, grad_a, grad_b, None


def _can_use_fast_lora(module, x: torch.Tensor):
    """Return ``(base_weight, lora_a, lora_b, scaling)`` if eligible for fast addmm_ path, else ``None``."""
    if (
        not _FAST_LORA_ENABLED
        or not x.is_cuda
        or module.merged
        or module.disable_adapters
        or len(module.active_adapters) != 1
    ):
        return None

    adapter = module.active_adapters[0]
    if adapter not in module.lora_A:
        return None
    if getattr(module, "lora_variant", None) and adapter in module.lora_variant:
        return None
    use_dora = getattr(module, "use_dora", None)
    if isinstance(use_dora, dict) and use_dora.get(adapter, False):
        return None

    base = module.base_layer
    if type(base) is not nn.Linear or base.bias is not None:
        return None
    base_weight = base.weight
    if base_weight.requires_grad or base_weight.dtype != x.dtype or _is_dtensor(base_weight):
        return None

    lora_a_mod = module.lora_A[adapter]
    lora_b_mod = module.lora_B[adapter]
    if lora_b_mod.bias is not None:
        return None

    dropout = module.lora_dropout[adapter]
    if not isinstance(dropout, nn.Identity) and getattr(dropout, "p", 0.0) != 0.0:
        return None

    lora_a = lora_a_mod.weight
    lora_b = lora_b_mod.weight
    if _is_dtensor(lora_a) or _is_dtensor(lora_b):
        return None

    scaling = float(module.scaling[adapter])
    return base_weight, lora_a, lora_b, scaling


def install_fast_lora_patch() -> bool:
    """Monkey-patch ``peft.tuners.lora.layer.Linear.forward`` with the fast cuBLAS addmm_ path.

    Idempotent. Falls back cleanly to stock PEFT for any adapter with dropout, bias, DoRA,
    multiple active adapters, DTensor weights, or trainable base weights.
    """
    global _PATCHED
    if _PATCHED or not _FAST_LORA_ENABLED:
        return _PATCHED
    try:
        from peft.tuners.lora.layer import Linear as PeftLoraLinear
    except ImportError:
        return False

    orig_forward = PeftLoraLinear.forward
    if getattr(orig_forward, "_halo_fast_lora", False):
        _PATCHED = True
        return True

    @functools.wraps(orig_forward)
    def fast_lora_forward(self, x: torch.Tensor, *args, **kwargs):
        if not args and not kwargs:
            fast = _can_use_fast_lora(self, x)
            if fast is not None:
                base_weight, lora_a, lora_b, scaling = fast
                return _FastLoraLinearFn.apply(x, base_weight, lora_a, lora_b, scaling)
        return orig_forward(self, x, *args, **kwargs)

    fast_lora_forward._halo_fast_lora = True
    fast_lora_forward._halo_orig_forward = orig_forward
    PeftLoraLinear.forward = fast_lora_forward
    _PATCHED = True
    logger.info("Installed fast cuBLAS addmm_ PEFT LoraLinear forward/backward patch.")
    return True
