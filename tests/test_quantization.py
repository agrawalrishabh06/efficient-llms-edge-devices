"""Tests for portable weight-only INT8 and dynamic INT8 fallback."""

import copy

import torch
from torch import nn

from edge_llm.benchmark import benchmark_module, count_parameters, measure_model_size_mb
from edge_llm.models import TinyTransformerLM, TransformerConfig, make_synthetic_sequences
from edge_llm.quantization import (
    WeightOnlyInt8Linear,
    quantize_dynamic_int8,
    quantize_model_int8,
)


def _tiny() -> TinyTransformerLM:
    torch.manual_seed(0)
    return TinyTransformerLM(
        TransformerConfig(
            vocab_size=32,
            d_model=32,
            n_heads=4,
            n_layers=1,
            d_ff=64,
            max_seq_len=16,
        )
    )


def test_weight_only_linear_respects_the_int8_grid():
    torch.manual_seed(0)
    layer = nn.Linear(32, 16, bias=True)
    packed = WeightOnlyInt8Linear(layer)
    error = (layer.weight.detach() - packed.dequantized_weight()).abs()
    limit = packed.scale.unsqueeze(1) * 0.5 + 1e-5
    assert torch.all(error <= limit)
    x = torch.randn(4, 32)
    with torch.no_grad():
        reference = layer(x)
        quantized = packed(x)
    assert torch.allclose(reference, quantized, rtol=0.05, atol=0.05)

    no_bias = nn.Linear(8, 4, bias=False)
    packed_no_bias = WeightOnlyInt8Linear(no_bias)
    assert packed_no_bias.bias is None
    assert packed_no_bias(torch.randn(2, 8)).shape == (2, 4)


def test_quantize_model_int8_preserves_the_caller_and_parameter_count():
    model = _tiny()
    before = count_parameters(model)
    quantized = quantize_model_int8(model)
    assert quantized is not model
    assert any(isinstance(module, nn.Linear) for module in model.modules())
    assert not any(isinstance(module, nn.Linear) for module in quantized.modules())
    assert any(isinstance(module, WeightOnlyInt8Linear) for module in quantized.modules())
    assert count_parameters(quantized) == before
    inputs, targets = make_synthetic_sequences(4, 8, 32, seed=1)
    with torch.no_grad():
        original_logits, _ = model(inputs)
        quantized_logits, loss = quantized(inputs, targets)
    relative = (original_logits - quantized_logits).abs().mean() / original_logits.abs().mean()
    assert relative < 0.15
    assert torch.isfinite(loss)
    fp32_file = measure_model_size_mb(model, "int8")
    int8_file = measure_model_size_mb(quantized, "serialized")
    assert int8_file < fp32_file
    assert measure_model_size_mb(model, "fp32") == pytest_approx(before * 4 / 1_000_000)


def test_dynamic_quantization_runs_or_falls_back():
    model = _tiny()
    converted = quantize_dynamic_int8(model)
    assert any(isinstance(module, nn.Linear) for module in model.modules())
    inputs = torch.randint(0, 32, (2, 6))
    converted.eval()
    with torch.no_grad():
        logits, _ = converted(inputs)
    assert logits.shape == (2, 6, 32)
    assert torch.isfinite(logits).all()
    result = benchmark_module(
        converted,
        "dynamic-or-fallback",
        inputs,
        inputs,
        inputs[:1],
        warmup=1,
        iters=2,
    )
    assert result.latency_mean_ms >= 0.0
    assert result.size_serialized_mb > 0.0


def test_inplace_weight_only_replaces_linears():
    model = _tiny()
    same = quantize_model_int8(model, inplace=True)
    assert same is model
    assert not any(isinstance(module, nn.Linear) for module in model.modules())
    clone = copy.deepcopy(model)
    assert count_parameters(clone) == count_parameters(model)


def pytest_approx(value: float):
    return pytest_approx_impl(value)


def pytest_approx_impl(value: float):
    import pytest

    return pytest.approx(value)
