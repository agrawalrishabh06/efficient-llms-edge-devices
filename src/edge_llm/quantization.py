"""INT8 quantization that runs on every CPU backend.

``quantize_model_int8`` replaces each ``nn.Linear`` with
``WeightOnlyInt8Linear``: per-channel symmetric INT8 weights and FP32 scales.
That path uses only ordinary PyTorch kernels, so it does not depend on a
quantized engine being available for the host architecture.

``quantize_dynamic_int8`` tries ``torch.ao.quantization.quantize_dynamic`` and
falls back to the weight-only path if that backend raises.
"""

from __future__ import annotations

import copy
import warnings

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    "WeightOnlyInt8Linear",
    "quantize_dynamic_int8",
    "quantize_model_int8",
]


class WeightOnlyInt8Linear(nn.Module):
    """Linear layer with per-channel symmetric INT8 weights and an FP32 scale.

    The stored weight has shape ``(out_features, in_features)``. Channel ``i``
    uses ``scale[i] = max(abs(weight[i])) / 127``. Zero stays zero. The forward
    pass dequantizes to FP32 and calls ``F.linear``.
    """

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError("WeightOnlyInt8Linear expects an nn.Linear module")
        weight = linear.weight.detach()
        if weight.ndim != 2:
            raise ValueError("only 2D linear weights can be packed as INT8")
        out_features, in_features = weight.shape
        max_abs = torch.clamp(weight.abs().amax(dim=1), min=1e-8)
        scale = max_abs / 127.0
        quantized = torch.round(weight / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("qweight", quantized)
        self.register_buffer("scale", scale.to(dtype=torch.float32))
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().to(dtype=torch.float32).clone())
        else:
            self.register_parameter("bias", None)

    def dequantized_weight(self) -> torch.Tensor:
        return self.qweight.to(dtype=self.scale.dtype) * self.scale.unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequantized_weight(), self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


def quantize_model_int8(model: nn.Module, *, inplace: bool = False) -> nn.Module:
    """Replace every ``nn.Linear`` with ``WeightOnlyInt8Linear``.

    The input module is left unchanged unless ``inplace`` is true. Modules that
    are already weight-only INT8 linears are kept.
    """
    target = model if inplace else copy.deepcopy(model)
    _replace_linear_modules(target)
    return target


def quantize_dynamic_int8(model: nn.Module, *, inplace: bool = False) -> nn.Module:
    """Dynamic INT8 quantization of ``nn.Linear``, with a portable fallback.

    The dynamic attempt always runs on a copy, so a backend error cannot
    destroy the caller's weights. On success the returned module is that
    converted copy. If ``torch.ao.quantization.quantize_dynamic`` is missing or
    raises, the result comes from :func:`quantize_model_int8` instead, and
    ``inplace`` is forwarded only to that fallback.
    """
    quantize = _dynamic_quantize_fn()
    if quantize is not None:
        attempt = copy.deepcopy(model)
        try:
            attempt.eval()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                warnings.simplefilter("ignore", category=DeprecationWarning)
                return quantize(attempt, {nn.Linear}, dtype=torch.qint8)
        except (RuntimeError, NotImplementedError, AttributeError, ValueError):
            pass
    return quantize_model_int8(model, inplace=inplace)


def _dynamic_quantize_fn():
    ao = getattr(torch, "ao", None)
    quantization = getattr(ao, "quantization", None) if ao is not None else None
    if quantization is not None and hasattr(quantization, "quantize_dynamic"):
        return quantization.quantize_dynamic
    legacy = getattr(torch, "quantization", None)
    if legacy is not None and hasattr(legacy, "quantize_dynamic"):
        return legacy.quantize_dynamic
    return None


def _replace_linear_modules(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, WeightOnlyInt8Linear(child))
        else:
            _replace_linear_modules(child)
