"""Unstructured and structured magnitude pruning via ``torch.nn.utils.prune``.

Sparsity here is the fraction of exact zeros in linear weight matrices (and
packed integer weights after quantization). Parameter counts elsewhere also
include embeddings, norms, and biases, so a 50% linear-weight sparsity target
does not by itself halve the full parameter store.
"""

from __future__ import annotations

import math

import torch
from torch import nn

try:
    from torch.nn.utils import prune
except ImportError as exc:  # pragma: no cover - torch always ships prune
    raise ImportError("torch.nn.utils.prune is required") from exc

__all__ = [
    "compute_sparsity",
    "global_unstructured_prune",
    "make_pruning_permanent",
    "prune_model",
    "structured_ln_prune",
    "unstructured_l1_prune",
]


def _linear_modules(model: nn.Module) -> list[nn.Linear]:
    return [module for module in model.modules() if isinstance(module, nn.Linear)]


def _weight_tensor(module: nn.Module) -> torch.Tensor | None:
    qweight = getattr(module, "qweight", None)
    if isinstance(qweight, torch.Tensor):
        return qweight
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor):
        return weight
    if callable(weight):
        try:
            value = weight()
        except (RuntimeError, TypeError, ValueError):
            return None
        if isinstance(value, torch.Tensor):
            return value
    return None


def _is_linear_like(module: nn.Module) -> bool:
    if isinstance(module, nn.Linear):
        return True
    if _weight_tensor(module) is None:
        return False
    return "linear" in module.__class__.__name__.lower()


def _zero_and_total(tensor: torch.Tensor) -> tuple[int, int]:
    if getattr(tensor, "is_quantized", False):
        raw = tensor.int_repr()
        return int((raw == 0).sum().item()), int(raw.numel())
    return int((tensor == 0).sum().item()), int(tensor.numel())


def unstructured_l1_prune(
    module: nn.Module,
    name: str = "weight",
    amount: float = 0.5,
) -> nn.Module:
    """L1 unstructured magnitude pruning of one parameter, in place."""
    _check_amount(amount)
    if not hasattr(module, name):
        raise ValueError(f"{module.__class__.__name__} has no parameter {name!r}")
    prune.l1_unstructured(module, name=name, amount=amount)
    return module


def global_unstructured_prune(model: nn.Module, amount: float = 0.5) -> nn.Module:
    """Global L1 unstructured pruning across every ``nn.Linear`` weight."""
    _check_amount(amount)
    parameters = [(module, "weight") for module in _linear_modules(model)]
    if not parameters:
        raise ValueError("global pruning needs at least one nn.Linear weight")
    prune.global_unstructured(
        parameters,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )
    return model


def structured_ln_prune(
    module: nn.Module,
    name: str = "weight",
    amount: float = 0.5,
    n: int = 2,
    dim: int = 0,
) -> nn.Module:
    """Ln structured pruning along one dimension of a linear weight.

    ``amount`` is the fraction of channels to zero. ``n`` is the norm order
    passed to ``torch.nn.utils.prune.ln_structured`` (L2 by default). Channel
    rank is unchanged; pruned channels are exact zeros.
    """
    _check_amount(amount)
    if n < 1:
        raise ValueError("n must be >= 1")
    weight = getattr(module, name, None)
    if not isinstance(weight, torch.Tensor):
        raise ValueError(f"{module.__class__.__name__} has no floating weight {name!r}")
    if dim < 0 or dim >= weight.ndim:
        raise ValueError(f"dim {dim} is outside weight rank {weight.ndim}")
    channels = int(weight.shape[dim])
    n_prune = int(math.floor(amount * channels))
    if n_prune <= 0:
        return module
    if n_prune >= channels:
        raise ValueError(
            f"structured pruning would remove all {channels} channels along dim {dim}"
        )
    prune.ln_structured(module, name=name, amount=amount, n=n, dim=dim)
    return module


def compute_sparsity(model: nn.Module) -> float:
    """Fraction of exact zeros among linear (and packed linear) weights.

    Embeddings, layer-norm scales, and biases are excluded so the value tracks
    the pruning target applied to ``nn.Linear`` weights.
    """
    zeros = 0
    total = 0
    for module in model.modules():
        if not _is_linear_like(module):
            continue
        weight = _weight_tensor(module)
        if weight is None:
            continue
        try:
            module_zeros, module_total = _zero_and_total(weight)
        except (RuntimeError, NotImplementedError, TypeError, AttributeError):
            continue
        zeros += module_zeros
        total += module_total
    if total == 0:
        return 0.0
    return zeros / total


def make_pruning_permanent(model: nn.Module) -> nn.Module:
    """Fold pruning masks into the parameters and drop the prune reparameterization."""
    for module in model.modules():
        names = []
        for param_name, _param in list(module.named_parameters(recurse=False)):
            if param_name.endswith("_orig"):
                base = param_name[: -len("_orig")]
                if hasattr(module, f"{base}_mask"):
                    names.append(base)
        for base in names:
            prune.remove(module, base)
    return model


def prune_model(
    model: nn.Module,
    amount: float = 0.5,
    method: str = "global",
    structured_n: int = 2,
    structured_dim: int = 0,
    make_permanent: bool = True,
) -> dict[str, float | int | str | nn.Module]:
    """Prune ``model`` in place and return sparsity and active-parameter stats.

    ``method`` is ``global`` (global unstructured L1), ``l1`` (per-tensor L1),
    or ``structured`` (Ln structured pruning of each linear weight). The returned
    mapping includes the same ``model`` object, ``sparsity``, ``total_parameters``,
    and ``active_parameters``.
    """
    _check_amount(amount)
    if method == "global":
        global_unstructured_prune(model, amount=amount)
    elif method == "l1":
        modules = _linear_modules(model)
        if not modules:
            raise ValueError("l1 pruning needs at least one nn.Linear weight")
        for module in modules:
            unstructured_l1_prune(module, name="weight", amount=amount)
    elif method == "structured":
        modules = _linear_modules(model)
        if not modules:
            raise ValueError("structured pruning needs at least one nn.Linear weight")
        for module in modules:
            structured_ln_prune(
                module,
                name="weight",
                amount=amount,
                n=structured_n,
                dim=structured_dim,
            )
    else:
        raise ValueError("method must be 'global', 'l1', or 'structured'")

    if make_permanent:
        make_pruning_permanent(model)

    from edge_llm.benchmark import count_parameters

    return {
        "method": method,
        "amount": float(amount),
        "sparsity": float(compute_sparsity(model)),
        "total_parameters": int(count_parameters(model, active_only=False)),
        "active_parameters": int(count_parameters(model, active_only=True)),
        "model": model,
    }


def _check_amount(amount: float) -> None:
    if not 0.0 <= float(amount) <= 1.0:
        raise ValueError("amount must be between 0 and 1")
