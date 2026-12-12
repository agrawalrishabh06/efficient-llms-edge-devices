"""Tests for the compression pipeline, config loader, example, and CLI."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from edge_llm.cli import main
from edge_llm.models import TinyTransformerLM, TransformerConfig
from edge_llm.pipeline import (
    DEFAULT_EDGE_CONFIG,
    EdgeCompressionPipeline,
    load_edge_config,
    prepare_runtime,
)
from edge_llm.quantization import WeightOnlyInt8Linear

ROOT = Path(__file__).resolve().parents[1]


def _models():
    torch.manual_seed(0)
    config = TransformerConfig(
        vocab_size=32,
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        max_seq_len=16,
    )
    return TinyTransformerLM(config), TinyTransformerLM(config)


def _tiny_config():
    config = load_edge_config()
    config["seed"] = 0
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
    config["distillation"].update({"epochs": 1, "batch_size": 8, "lr": 0.05, "alpha": 0.5})
    config["benchmark"].update({"warmup": 1, "iters": 2, "batch_size": 2})
    config["pruning"]["sparsity"] = 0.4
    return config


def test_default_config_roundtrip_and_isolation():
    loaded = load_edge_config(ROOT / "configs" / "default_edge_config.yaml")
    assert loaded == DEFAULT_EDGE_CONFIG
    loaded["seed"] = 99
    loaded["teacher"]["d_model"] = 8
    assert load_edge_config()["seed"] == 0
    assert load_edge_config()["teacher"]["d_model"] == 64


def test_prepare_runtime_is_deterministic():
    config = _tiny_config()
    first = prepare_runtime(config)
    second = prepare_runtime(config)
    assert torch.equal(first["teacher"].lm_head.weight, second["teacher"].lm_head.weight)
    assert torch.equal(first["inputs"], second["inputs"])
    assert torch.equal(first["latency_inputs"], second["latency_inputs"])


def test_pipeline_steps_do_not_mutate_the_originals():
    teacher, student = _models()
    teacher_weight = teacher.lm_head.weight.detach().clone()
    student_weight = student.lm_head.weight.detach().clone()
    pipeline = EdgeCompressionPipeline(teacher, student, seed=0)
    inputs, targets = torch.randint(0, 32, (16, 8)), torch.randint(0, 32, (16, 8))
    pruned = pipeline.run_pruning(amount=0.3, method="l1")
    quantized = pipeline.run_quantization(mode="weight_only_int8")
    from edge_llm.distillation import DistillationConfig

    distilled = pipeline.run_distillation(
        inputs,
        targets,
        DistillationConfig(epochs=1, batch_size=8, lr=0.01, seed=0),
    )
    combined = pipeline.run_combined(
        inputs,
        targets,
        DistillationConfig(epochs=1, batch_size=8, lr=0.01, seed=0),
        sparsity=0.25,
        prune_method="global",
        quant_mode="weight_only_int8",
    )
    assert torch.equal(teacher.lm_head.weight, teacher_weight)
    assert torch.equal(student.lm_head.weight, student_weight)
    assert pruned["sparsity"] == pytest_approx(0.3, abs=1e-3)
    assert any(isinstance(module, WeightOnlyInt8Linear) for module in quantized["model"].modules())
    assert distilled["training_time_s"] >= 0.0
    assert any(isinstance(module, WeightOnlyInt8Linear) for module in combined["model"].modules())
    logits, loss = combined["model"](inputs[:2], targets[:2])
    assert logits.shape == (2, 8, 32)
    assert torch.isfinite(loss)
    try:
        EdgeCompressionPipeline(teacher, None).run_distillation(inputs, targets)
    except ValueError:
        return
    raise AssertionError("expected distillation without a student to fail")


def test_cli_help_version_and_validation():
    for argv in (["--help"], ["--version"], ["benchmark", "--help"]):
        try:
            main(argv)
        except SystemExit as exc:
            assert exc.code == 0
        else:
            raise AssertionError(f"expected SystemExit for {argv}")
    try:
        main(["prune", "--sparsity", "2"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("expected argparse to reject sparsity")
    assert main(["benchmark", "--config", "configs/does-not-exist.yaml"]) == 1


def test_cli_subcommands_write_split_reports(tmp_path: Path):
    common = [
        "--seed",
        "0",
        "--samples",
        "16",
        "--seq-len",
        "8",
        "--teacher-layers",
        "1",
        "--teacher-d-model",
        "32",
        "--student-layers",
        "1",
        "--student-d-model",
        "32",
        "--warmup",
        "1",
        "--iters",
        "2",
        "--sparsity",
        "0.25",
    ]
    benchmark_json = tmp_path / "benchmark.json"
    code = main(
        [
            "benchmark",
            *common,
            "--epochs",
            "1",
            "--output-json",
            str(benchmark_json),
        ]
    )
    assert code == 0
    payload = json.loads(benchmark_json.read_text(encoding="utf-8"))
    assert payload["report_type"] == "local_pytorch_reference"
    assert payload["published_icmlas_2025_abstract"]["pruning"]["size_after_mb"] == 200
    assert len(payload["local_results"]) == 6
    assert all(row["size_fp32_mb"] < 50 for row in payload["local_results"])

    prune_json = tmp_path / "prune.json"
    assert main(["prune", *common, "--method", "structured", "--output-json", str(prune_json)]) == 0
    prune_payload = json.loads(prune_json.read_text(encoding="utf-8"))
    assert prune_payload["local_results"][1]["sparsity"] > 0.2

    quant_json = tmp_path / "quant.json"
    quant_argv = [
        "quantize",
        *common,
        "--quant-mode",
        "weight_only_int8",
        "--output-json",
        str(quant_json),
    ]
    assert main(quant_argv) == 0
    quant_payload = json.loads(quant_json.read_text(encoding="utf-8"))
    quant_rows = quant_payload["local_results"]
    assert quant_rows[1]["size_serialized_mb"] < quant_rows[0]["size_serialized_mb"]

    distill_json = tmp_path / "distill.json"
    assert main(["distill", *common, "--epochs", "1", "--output-json", str(distill_json)]) == 0
    distill_payload = json.loads(distill_json.read_text(encoding="utf-8"))
    assert distill_payload["distillation_local"]["epochs"] == 1


def test_console_script_and_example(tmp_path: Path):
    executable = shutil.which("edge-llm")
    assert executable, "edge-llm entry point is not installed"
    completed = subprocess.run(
        [executable, "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "benchmark" in completed.stdout

    config = _tiny_config()
    config_path = tmp_path / "tiny.yaml"
    _write_yaml(config_path, config)
    example_path = ROOT / "examples" / "run_edge_benchmark.py"
    example = subprocess.run(
        [sys.executable, str(example_path), "--config", str(config_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert example.returncode == 0, example.stderr
    assert "Published Paper Results" in example.stdout
    assert "Local PyTorch Reference Benchmark" in example.stdout
    local = example.stdout.split("Local PyTorch Reference Benchmark", 1)[1]
    assert "500 MB" not in local


def _write_yaml(path: Path, config: dict) -> None:
    import yaml

    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def pytest_approx(value: float, abs: float):
    import pytest

    return pytest.approx(value, abs=abs)
