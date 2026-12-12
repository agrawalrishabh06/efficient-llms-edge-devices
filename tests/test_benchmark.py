"""Tests for local size, latency, and report formatting."""

import json
from pathlib import Path

import torch

from edge_llm.benchmark import (
    LOCAL_BENCHMARK_DISCLAIMER,
    PUBLISHED_ICMLAS_2025_ABSTRACT,
    benchmark_module,
    count_parameters,
    evaluate_lm,
    format_markdown_table,
    format_published_markdown,
    measure_latency_ms,
    measure_model_size_mb,
    render_benchmark_report,
    run_reference_benchmark,
    save_report_json,
)
from edge_llm.models import TinyTransformerLM, TransformerConfig, make_synthetic_sequences
from edge_llm.pipeline import load_edge_config
from edge_llm.pruning import prune_model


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


def test_published_abstract_matches_ieee_icmlas_2025():
    published = PUBLISHED_ICMLAS_2025_ABSTRACT
    assert published["doi"] == "10.1109/ICMLAS64557.2025.10968787"
    assert published["pruning"]["size_before_mb"] == 500
    assert published["pruning"]["size_after_mb"] == 200
    assert published["pruning"]["accuracy"] == 0.895
    assert published["pruning"]["accuracy_display"] == "89.5%"
    assert published["pruning"]["inference_latency_ms"] == 125
    assert published["quantization"]["memory_before_mb"] == 500
    assert published["quantization"]["memory_after_mb"] == 250
    assert published["quantization"]["accuracy"] == 0.912
    assert published["quantization"]["latency_before_ms"] == 150
    assert published["quantization"]["latency_after_ms"] == 110
    assert published["knowledge_distillation"]["student_size_mb"] == 250
    assert published["knowledge_distillation"]["training_time_before_hours"] == 30
    assert published["knowledge_distillation"]["training_time_after_hours"] == 15
    assert published["knowledge_distillation"]["teacher_correctness"] == 0.85
    text = format_published_markdown()
    for snippet in ("89.5%", "91.2%", "85.0%", "500 MB", "200 MB", "250 MB", "125 ms", "15 hours"):
        assert snippet in text


def test_size_latency_and_eval_on_a_tiny_model():
    model = _tiny()
    params = count_parameters(model)
    assert measure_model_size_mb(model, "fp32") == pytest_approx(params * 4 / 1_000_000)
    assert measure_model_size_mb(model, "sparse") <= measure_model_size_mb(model, "fp32") + 1e-12
    assert measure_model_size_mb(model, "serialized") > 0.0
    inputs, targets = make_synthetic_sequences(8, 6, 32, seed=0)
    metrics = evaluate_lm(model, inputs, targets)
    assert metrics["perplexity"] > 1.0
    assert 0.0 <= metrics["token_accuracy"] <= 1.0
    latency = measure_latency_ms(model, inputs[:2], warmup=1, iters=4)
    assert latency["min_ms"] <= latency["mean_ms"] <= latency["max_ms"]
    assert latency["p95_ms"] + 1e-9 >= latency["p50_ms"]
    pruned = _tiny()
    dense_sparse = measure_model_size_mb(pruned, "sparse")
    prune_model(pruned, amount=0.5, method="global")
    assert measure_model_size_mb(pruned, "sparse") < dense_sparse


def test_report_keeps_published_numbers_out_of_the_local_section(tmp_path: Path):
    config = load_edge_config()
    tiny = {
        "vocab_size": 32,
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 1,
        "d_ff": 64,
        "max_seq_len": 16,
    }
    config["teacher"].update(tiny)
    config["student"].update(tiny)
    config["data"].update({"n_samples": 16, "seq_len": 8, "pattern": "arithmetic"})
    config["distillation"].update({"epochs": 1, "batch_size": 8, "lr": 0.05})
    config["benchmark"].update({"warmup": 1, "iters": 2, "batch_size": 2})
    config["pruning"]["sparsity"] = 0.5
    report = run_reference_benchmark(config, command_line="edge-llm benchmark --seed 0")
    assert report["report_type"] == "local_pytorch_reference"
    assert report["disclaimer"] == LOCAL_BENCHMARK_DISCLAIMER
    assert report["published_icmlas_2025_abstract"]["pruning"]["accuracy"] == 0.895
    assert len(report["local_results"]) == 6
    rendered = render_benchmark_report(report)
    local = rendered.split("### Local PyTorch Reference Benchmark", 1)[1]
    assert "TinyTransformerLM" in local
    assert "500 MB" not in local
    assert "89.5%" not in local
    assert "91.2%" not in local
    assert "15 hours" not in local
    table = format_markdown_table(report["local_results"])
    assert "Teacher FP32" in table
    assert "Student distill→prune→INT8" in table
    destination = tmp_path / "nested" / "report.json"
    save_report_json(report, destination)
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["published_icmlas_2025_abstract"]["quantization"]["accuracy"] == 0.912
    assert payload["local_results"][0]["size_fp32_mb"] < 50
    assert "model" not in payload["distillation_local"]


def test_benchmark_module_notes_roundtrip():
    model = _tiny()
    inputs, targets = make_synthetic_sequences(4, 4, 32, seed=3)
    result = benchmark_module(model, "unit", inputs, targets, inputs[:1], 1, 2, notes="local only")
    assert result.notes == "local only"
    assert "unit" in format_markdown_table([result])


def pytest_approx(value: float):
    import pytest

    return pytest.approx(value, rel=1e-9, abs=1e-12)
