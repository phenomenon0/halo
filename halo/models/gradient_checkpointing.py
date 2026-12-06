"""Recompute scopes shared by an activation checkpoint's two passes, and the gradient-checkpointing enable that
installs them. A scope makes the pass count an exact recompute signal and lets a layer replay first-pass results. Also
the input a reentrant checkpoint needs for its layer's trainable parameters to take a gradient, and the forward
replacement that keeps a transformers layer checkpointing."""

from __future__ import annotations

import functools
import inspect
import logging
import threading
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils._pytree import tree_leaves
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag

logger = logging.getLogger(__name__)

_local = threading.local()


def _stack() -> list[RecomputeScope]:
    """Per thread, as the recompute pass runs on an autograd engine thread."""
    stack = getattr(_local, "stack", None)
    if stack is None:
        stack = _local.stack = []
    return stack


class RecomputeScope:
    """``slot(owner, name)`` hands out that owner's cache dict in call order within the pass: the first pass creates
    slots, the recompute re-reads them positionally. Keyed by checkpoint frame, as a 1F1B pipeline schedule keeps
    several microbatches in flight and the non-reentrant checkpoint runs both passes with grad enabled."""

    __slots__ = ("_slots", "_cursors", "_pass", "grad_enabled")

    def __init__(self):
        self._slots: dict[tuple[int, str], list[dict]] = {}
        self._cursors: dict[tuple[int, str], int] = {}
        self._pass = 0
        # Read before the checkpoint's internal no_grad, so this tells a training microbatch from a no_grad reference
        # or eval forward through the same checkpointed block.
        self.grad_enabled = torch.is_grad_enabled()

    @property
    def is_recompute(self) -> bool:
        return self._pass > 1

    def slot(self, owner: object, name: str) -> dict:
        key = (id(owner), name)
        index = self._cursors.get(key, 0)
        self._cursors[key] = index + 1
        slots = self._slots.setdefault(key, [])
        if index == len(slots):
            if self.is_recompute:
                raise RuntimeError(
                    f"{type(owner).__name__}: checkpoint recompute reached call {index + 1} of "
                    f"'{name}' but the original forward made only {len(slots)} — the recompute took "
                    f"a different path than the forward it must reproduce."
                )
            slots.append({})
        return slots[index]

    def __enter__(self) -> RecomputeScope:
        self._pass += 1
        self._cursors.clear()
        _stack().append(self)
        return self

    def __exit__(self, *exc_info) -> bool:
        _stack().pop()
        # The last pass that reads the slots; the reentrant checkpoint keeps this scope until the loss is dropped, and
        # with it every layer's replay cache, DeepEP receive buffers included.
        if self.is_recompute:
            self._slots.clear()
        return False


def current_graph_task() -> int:
    """``-1`` outside backward."""
    return torch._C._current_graph_task_id()


def in_backward_pass() -> bool:
    """A training forward reaching a layer here is a checkpoint recompute (the signal torch's FSDP2 uses)."""
    return current_graph_task() != -1


def active_recompute_scope() -> RecomputeScope | None:
    stack = _stack()
    return stack[-1] if stack else None


def counts_toward_expert_load() -> bool:
    """Inside a scope, the original pass of a grad-driven invocation; outside one, a grad-enabled pass, as a frozen
    reference forward would skew the balance. The scope's outer grad mode is read, as the reentrant checkpoint runs its
    original forward under ``no_grad``."""
    scope = active_recompute_scope()
    if scope is not None:
        return scope.grad_enabled and not scope.is_recompute
    return torch.is_grad_enabled()


def scoped_checkpoint_func(inner: Callable) -> Callable:
    """Wrapping the installed function keeps the checkpoint kwargs the model resolved, ``use_reentrant`` above all."""
    if getattr(inner, "_ep_scoped", False):
        return inner

    @functools.wraps(inner)
    def scoped(function: Callable, *args, **kwargs):
        scope = RecomputeScope()

        def in_scope(*call_args, **call_kwargs):
            with scope:
                return function(*call_args, **call_kwargs)

        return inner(in_scope, *args, **kwargs)

    scoped._ep_scoped = True
    return scoped


def install_recompute_scopes(model) -> int:
    """Run after the model's own ``gradient_checkpointing_enable``. Returns the checkpoint functions now scoped,
    already-scoped ones included, so a caller re-enabling GC can tell scopes in place from no checkpoint function."""
    installed = 0
    for module in model.modules():
        inner = getattr(module, "_gradient_checkpointing_func", None)
        if inner is None:
            continue
        module._gradient_checkpointing_func = scoped_checkpoint_func(inner)
        installed += 1
    return installed


def _split_enable_kwargs(
    gradient_checkpointing_kwargs: dict | None, every_n_layers: int = 1, offload: bool = False
) -> tuple[dict | None, int, bool]:
    """Left in the checkpoint kwargs they would reach ``torch.utils.checkpoint`` and fail the first recompute (TRL's
    re-enable passes the args dict unchanged)."""
    kwargs = dict(gradient_checkpointing_kwargs or {})
    every_n_layers = kwargs.pop("every_n_layers", every_n_layers)
    offload = kwargs.pop("offload", offload)
    return kwargs or None, every_n_layers, offload


def _scoped_enable(model: nn.Module, enable: Callable, kwargs_name: str) -> Callable:
    """``enable`` followed by the scope install, taking the checkpoint kwargs first or as ``kwargs_name``."""

    @functools.wraps(enable)
    def enable_with_scopes(checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False, **named):
        checkpointing_kwargs = named.pop(kwargs_name, checkpointing_kwargs)
        kwargs, every_n_layers, offload = _split_enable_kwargs(checkpointing_kwargs, every_n_layers, offload)
        result = enable(**{kwargs_name: kwargs}, every_n_layers=every_n_layers, offload=offload, **named)
        install_recompute_scopes(model)
        _install_gptoss_sac(model, every_n_layers=every_n_layers, offload=offload)
        return result

    enable_with_scopes._ep_scoped = True
    return enable_with_scopes


def _rescope_on_reenable(model: nn.Module) -> None:
    """A re-enable installs HF's bare checkpoint function, and online GRPO re-enables every step. Both spellings are
    wrapped: TRL calls ``gradient_checkpointing_enable``, transformers' Trainer ``activation_checkpointing_enable``."""
    for method, kwargs_name in (
        ("gradient_checkpointing_enable", "gradient_checkpointing_kwargs"),
        ("activation_checkpointing_enable", "activation_checkpointing_kwargs"),
    ):
        enable = getattr(model, method, None)
        if enable is not None and not getattr(enable, "_ep_scoped", False):
            setattr(model, method, _scoped_enable(model, enable, kwargs_name))


def enable_scoped_gradient_checkpointing(model: nn.Module, *, gradient_checkpointing_kwargs: dict) -> None:
    """An EP layer replays its DeepEP dispatch/combine from the scope, as a fresh all-to-all in the recompute would
    invalidate the handle the first pass's backward still holds."""
    if not hasattr(model, "gradient_checkpointing_enable"):
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__} has no "
            f"gradient_checkpointing_enable(): the EP path has already disabled HF Trainer's own GC "
            f"setup, so returning here would train with NO gradient checkpointing at the memory "
            f"profile of a run that asked for it. Disable gradient_checkpointing for this model."
        )

    kwargs, every_n_layers, offload = _split_enable_kwargs(gradient_checkpointing_kwargs)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs=kwargs, every_n_layers=every_n_layers, offload=offload
    )
    scoped = install_recompute_scopes(model)
    if scoped == 0:
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__}.gradient_checkpointing_enable() "
            f"installed no checkpoint function: EP's dispatch replay hangs off that function, so the "
            f"run would issue a second DeepEP dispatch inside backward and corrupt every gradient."
        )
    _rescope_on_reenable(model)
    _install_gptoss_sac(model, every_n_layers=every_n_layers, offload=offload)
    logger.info(
        f"Gradient checkpointing enabled on {scoped} modules (kwargs={kwargs}, every_n_layers={every_n_layers})"
    )


def patch_layer_forward(owner: type, forward: Callable) -> None:
    """Replace ``owner.forward`` with ``forward``. transformers checkpoints a ``GradientCheckpointingLayer`` inside the
    wrapper its ``__init_subclass__`` puts around the class's ``forward``, and only while that wrapper is the class's
    outermost ``forward``. A bare replacement on such a layer therefore runs it unchecked with no error, so the
    replacement is wrapped the same way, and the wrapper it replaces passes through as an inner one."""
    owner.forward = forward
    if issubclass(owner, GradientCheckpointingLayer):
        GradientCheckpointingLayer.__init_subclass__.__func__(owner)


def _declares_non_reentrant(checkpoint_func: Callable) -> bool:
    """Read through :func:`scoped_checkpoint_func` to the ``partial`` transformers installs. A function that declares
    nothing counts as reentrant, as the input it then gets changes no gradient under a non-reentrant one."""
    while (wrapped := getattr(checkpoint_func, "__wrapped__", None)) is not None:
        checkpoint_func = wrapped
    return getattr(checkpoint_func, "keywords", {}).get("use_reentrant") is False


def _with_gradient_carrying_input(layer: GradientCheckpointingLayer, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """A reentrant checkpoint's outputs carry a gradient only if a positional input does. transformers' input-grad hook
    gives that to the text embedding and to a tower declaring ``get_input_embeddings``; any other layer behind frozen
    modules, a tower block behind its patch embedding above all, would keep its trainable parameters at no gradient, and
    a frozen one would drop a gradient arriving in another argument. A hidden state passed by keyword moves to the
    positional slot it names, and a detached alias leaves the caller's tensor out of the graph. A layer with nothing
    trainable and no gradient arriving takes no new input."""
    if any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
        return args, kwargs
    if _declares_non_reentrant(layer._gradient_checkpointing_func):
        return args, kwargs
    if not args:
        first_parameter = next(iter(inspect.signature(layer.forward).parameters), None)
        if isinstance(kwargs.get(first_parameter), torch.Tensor):
            args = (kwargs[first_parameter],)
            kwargs = {name: value for name, value in kwargs.items() if name != first_parameter}
            if args[0].requires_grad:
                return args, kwargs
    arriving = any(isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in tree_leaves((args, kwargs)))
    if not arriving and not any(param.requires_grad for param in layer.parameters()):
        return args, kwargs
    for index, arg in enumerate(args):
        if isinstance(arg, torch.Tensor) and arg.is_floating_point():
            return (*args[:index], arg.detach().requires_grad_(), *args[index + 1 :]), kwargs
    raise ValueError(
        f"{type(layer).__name__} trains or takes a gradient under reentrant gradient checkpointing, and takes no "
        f"floating tensor as its first argument or positionally, so its checkpoint's outputs could carry no gradient. "
        f"Pass its hidden state positionally, or train it without gradient checkpointing."
    )


# Conservative per-token-per-layer extra activation cost for uncheckpointed GptOssDecoderLayer (hidden=2880),
# accounting for ~2x real-text MoE routing skew on the busiest EP rank (~260 KiB measured -> 300 KiB budget).
_GPTOSS_SAC_BYTES_PER_TOK_LAYER = 300 * 1024
_GPTOSS_SAC_VRAM_FRACTION = 0.75
_GPTOSS_SAC_VRAM_RESERVE_BYTES = 28 * (1024**3)
_GPTOSS_SAC_MIN_LAYERS = 8
_GPTOSS_SAC_MIN_HIDDEN = 1024


def _is_gptoss_decoder_layer(module: nn.Module) -> bool:
    """True for ``GptOssDecoderLayer`` and its FSDP2 dynamic subclass ``FSDPGptOssDecoderLayer``."""
    return any(cls.__name__ == "GptOssDecoderLayer" for cls in type(module).__mro__)


def compute_gptoss_sac_skip_layers(
    num_layers: int,
    hidden_size: int,
    max_tokens: int,
    max_mem_bytes: int,
    min_total_bytes: int,
) -> int:
    """Pure deterministic count of leading ``GptOssDecoderLayer``s that safely skip activation checkpointing."""
    if num_layers <= 0 or hidden_size <= 0 or max_tokens <= 0 or min_total_bytes <= 0:
        return 0
    ceiling = min(
        int(min_total_bytes * _GPTOSS_SAC_VRAM_FRACTION),
        max(0, min_total_bytes - _GPTOSS_SAC_VRAM_RESERVE_BYTES),
    )
    headroom = ceiling - max_mem_bytes
    if headroom <= 0:
        return 0
    bytes_per_tok_layer = max(1, int(_GPTOSS_SAC_BYTES_PER_TOK_LAYER * (hidden_size / 2880.0)))
    per_layer_bytes = max_tokens * bytes_per_tok_layer
    return max(0, min(num_layers, headroom // per_layer_bytes))


def _install_gptoss_sac(model: nn.Module, *, every_n_layers: int = 1, offload: bool = False) -> int:
    """Attach deterministic cross-rank memory-guarded SAC state to full-scale non-PP ``GptOssDecoderLayer`` stacks."""
    if not env_flag("HALO_GPTOSS_SAC", True) or offload or every_n_layers != 1:
        return 0
    layers = [m for m in model.modules() if _is_gptoss_decoder_layer(m)]
    if len(layers) < _GPTOSS_SAC_MIN_LAYERS:
        return 0
    hidden_size = int(getattr(layers[0], "hidden_size", 0) or 0)
    if hidden_size < _GPTOSS_SAC_MIN_HIDDEN:
        return 0
    # Skip under Pipeline Parallelism (partial layer stack on this rank) so no cross-stage collective can deadlock.
    attn_cfg = getattr(getattr(layers[0], "self_attn", None), "config", None)
    cfg_layers = getattr(attn_cfg, "num_hidden_layers", None)
    if cfg_layers is not None and len(layers) != int(cfg_layers):
        return 0
    state = {"num_layers": len(layers), "hidden_size": hidden_size, "n_skip": 0}
    for idx, layer in enumerate(layers):
        layer._gptoss_sac_state = state
        layer._gptoss_sac_idx = idx
    return len(layers)


def _maybe_skip_gptoss_sac(layer: GradientCheckpointingLayer, args: tuple, kwargs: dict) -> bool:
    """Decide whether ``layer`` skips checkpointing on this forward, synchronized identically across all ranks."""
    state = getattr(layer, "_gptoss_sac_state", None)
    if state is None:
        return False
    if kwargs.get("use_cache") or kwargs.get("cache") is not None or kwargs.get("layer_past") is not None:
        return False
    hidden_states = args[0] if args and isinstance(args[0], torch.Tensor) else kwargs.get("hidden_states")
    if not isinstance(hidden_states, torch.Tensor) or not hidden_states.is_cuda:
        return False
    idx = getattr(layer, "_gptoss_sac_idx", -1)
    if idx == 0:
        num_tokens = int(hidden_states.numel() // max(1, hidden_states.shape[-1]))
        device = hidden_states.device
        mem_alloc = int(torch.cuda.memory_allocated(device))
        total_vram = int(torch.cuda.get_device_properties(device).total_memory)
        if dist.is_initialized() and dist.get_world_size() > 1:
            stats = torch.tensor([num_tokens, mem_alloc, -total_vram], dtype=torch.int64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.MAX)
            max_tokens = int(stats[0].item())
            max_mem = int(stats[1].item())
            min_total = -int(stats[2].item())
        else:
            max_tokens, max_mem, min_total = num_tokens, mem_alloc, total_vram
        state["n_skip"] = compute_gptoss_sac_skip_layers(
            state["num_layers"], state["hidden_size"], max_tokens, max_mem, min_total
        )
    return 0 <= idx < state["n_skip"]


_stock_layer_call = GradientCheckpointingLayer.__call__


@functools.wraps(_stock_layer_call)
def _call_with_gradient_carrying_input(self, *args, **kwargs):
    if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
        if _maybe_skip_gptoss_sac(self, args, kwargs):
            self.gradient_checkpointing = False
            try:
                return _stock_layer_call(self, *args, **kwargs)
            finally:
                self.gradient_checkpointing = True
        args, kwargs = _with_gradient_carrying_input(self, args, kwargs)
    return _stock_layer_call(self, *args, **kwargs)


# At import, as every trainer imports this module and every transformers layer that checkpoints itself runs this call.
GradientCheckpointingLayer.__call__ = _call_with_gradient_carrying_input
