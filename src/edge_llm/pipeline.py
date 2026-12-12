"""Standalone and combined edge compression steps for ``TinyTransformerLM``."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from edge_llm.distillation import DistillationConfig, distill_student
from edge_llm.models import TinyTransformerLM, TransformerConfig, make_synthetic_sequences, set_seed
from edge_llm.pruning import prune_model
from edge_llm.quantization import quantize_dynamic_int8, quantize_model_int8

__all__ = [
    "DEFAULT_EDGE_CONFIG",
    "EdgeCompressionPipeline",
    "load_edge_config",
    "prepare_runtime",
    "validate_edge_config",
]

DEFAULT_EDGE_CONFIG: dict[str, Any] = {
    "seed": 0,
    "teacher": {
        "vocab_size": 64,
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 2,
        "d_ff": 128,
        "max_seq_len": 32,
        "dropout": 0.0,
    },
    "student": {
        "vocab_size": 64,
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 1,
        "d_ff": 64,
        "max_seq_len": 32,
        "dropout": 0.0,
    },
    "data": {
        "n_samples": 128,
        "seq_len": 16,
        "pattern": "arithmetic",
    },
    "pruning": {
        "method": "global",
        "sparsity": 0.5,
        "structured_n": 2,
        "structured_dim": 0,
    },
    "quantization": {
        "mode": "weight_only_int8",
    },
    "distillation": {
        "temperature": 2.0,
        "alpha": 0.5,
        "lr": 0.01,
        "epochs": 2,
        "batch_size": 32,
        "max_grad_norm": 1.0,
    },
    "benchmark": {
        "warmup": 3,
        "iters": 20,
        "batch_size": 4,
    },
}


class EdgeCompressionPipeline:
    """Run pruning, quantization, distillation, or distill → prune → quantize.

    Each step returns a new module and leaves the pipeline's teacher and student
    weights unchanged. Pass an explicit ``model`` to prune or quantize a module
    that is not the teacher.
    """

    def __init__(
        self,
        teacher: TinyTransformerLM,
        student: TinyTransformerLM | None = None,
        seed: int = 0,
    ) -> None:
        if seed < 0:
            raise ValueError("seed must be >= 0")
        self.teacher = teacher
        self.student = student
        self.seed = int(seed)

    def run_pruning(
        self,
        model: TinyTransformerLM | None = None,
        amount: float = 0.5,
        method: str = "global",
        structured_n: int = 2,
        structured_dim: int = 0,
    ) -> dict[str, Any]:
        """Return a pruned copy plus sparsity and active-parameter stats."""
        source = self.teacher if model is None else model
        pruned = copy.deepcopy(source)
        stats = prune_model(
            pruned,
            amount=amount,
            method=method,
            structured_n=structured_n,
            structured_dim=structured_dim,
            make_permanent=True,
        )
        stats["model"] = pruned
        return stats

    def run_quantization(
        self,
        model: TinyTransformerLM | None = None,
        mode: str = "weight_only_int8",
    ) -> dict[str, Any]:
        """Return an INT8 copy. ``mode`` is ``weight_only_int8`` or ``dynamic``."""
        source = self.teacher if model is None else model
        if mode == "weight_only_int8":
            quantized = quantize_model_int8(source, inplace=False)
        elif mode == "dynamic":
            quantized = quantize_dynamic_int8(source, inplace=False)
        else:
            raise ValueError("mode must be 'weight_only_int8' or 'dynamic'")
        return {"model": quantized, "mode": mode}

    def run_distillation(
        self,
        inputs: Any,
        targets: Any,
        config: DistillationConfig | None = None,
    ) -> dict[str, Any]:
        """Train a copy of the student and return timing, loss, and quality."""
        if self.student is None:
            raise ValueError("student model is required for distillation")
        student = copy.deepcopy(self.student)
        stats = distill_student(
            self.teacher,
            student,
            inputs,
            targets,
            config or DistillationConfig(seed=self.seed),
        )
        stats["model"] = student
        return stats

    def run_combined(
        self,
        inputs: Any,
        targets: Any,
        distill_config: DistillationConfig | None = None,
        sparsity: float = 0.5,
        prune_method: str = "global",
        quant_mode: str = "weight_only_int8",
        structured_n: int = 2,
        structured_dim: int = 0,
    ) -> dict[str, Any]:
        """Distill a student copy, prune that copy, then quantize it."""
        distilled = self.run_distillation(inputs, targets, distill_config)
        pruned = self.run_pruning(
            model=distilled["model"],
            amount=sparsity,
            method=prune_method,
            structured_n=structured_n,
            structured_dim=structured_dim,
        )
        quantized = self.run_quantization(model=pruned["model"], mode=quant_mode)
        return {
            "distilled": distilled,
            "pruned": pruned,
            "quantized": quantized,
            "model": quantized["model"],
        }


def load_edge_config(path: str | Path | None = None) -> dict[str, Any]:
    """Return a validated config, starting from ``DEFAULT_EDGE_CONFIG``.

    ``path`` is a YAML file whose keys override the defaults. The returned
    mapping is a deep copy, so callers can edit it.
    """
    config = copy.deepcopy(DEFAULT_EDGE_CONFIG)
    if path is not None:
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError(f"config must be a mapping: {config_path}")
        _deep_update(config, loaded)
    validate_edge_config(config)
    return config


def prepare_runtime(config: dict[str, Any]) -> dict[str, Any]:
    """Build a seeded teacher, student, synthetic corpus, and latency batch."""
    validate_edge_config(config)
    seed = int(config["seed"])
    set_seed(seed)
    teacher = _build_transformer(config["teacher"])
    student = _build_transformer(config["student"])
    if teacher.config.vocab_size != student.config.vocab_size:
        raise ValueError("teacher and student vocab_size must match")
    seq_len = int(config["data"]["seq_len"])
    if seq_len > teacher.config.max_seq_len or seq_len > student.config.max_seq_len:
        raise ValueError("data.seq_len must be <= teacher and student max_seq_len")
    inputs, targets = make_synthetic_sequences(
        n_samples=int(config["data"]["n_samples"]),
        seq_len=seq_len,
        vocab_size=teacher.config.vocab_size,
        seed=seed,
        pattern=str(config["data"]["pattern"]),
    )
    import torch

    batch = int(config["benchmark"]["batch_size"])
    generator = torch.Generator().manual_seed(seed + 17)
    latency_inputs = torch.randint(
        0,
        teacher.config.vocab_size,
        (batch, seq_len),
        generator=generator,
    )
    return {
        "teacher": teacher,
        "student": student,
        "inputs": inputs,
        "targets": targets,
        "latency_inputs": latency_inputs,
    }


def _build_transformer(spec: dict[str, Any]) -> TinyTransformerLM:
    config = TransformerConfig(
        vocab_size=int(spec["vocab_size"]),
        d_model=int(spec["d_model"]),
        n_heads=int(spec["n_heads"]),
        n_layers=int(spec["n_layers"]),
        d_ff=int(spec["d_ff"]),
        max_seq_len=int(spec["max_seq_len"]),
        dropout=float(spec["dropout"]),
    )
    return TinyTransformerLM(config)


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def validate_edge_config(config: dict[str, Any]) -> None:
    required = (
        "seed",
        "teacher",
        "student",
        "data",
        "pruning",
        "quantization",
        "distillation",
        "benchmark",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"config missing {', '.join(missing)}")
    if int(config["seed"]) < 0:
        raise ValueError("seed must be >= 0")
    sparsity = float(config["pruning"]["sparsity"])
    if not 0.0 <= sparsity <= 1.0:
        raise ValueError("pruning.sparsity must be between 0 and 1")
    if config["pruning"]["method"] not in {"global", "l1", "structured"}:
        raise ValueError("pruning.method must be global, l1, or structured")
    if int(config["pruning"].get("structured_n", 2)) < 1:
        raise ValueError("pruning.structured_n must be >= 1")
    if config["quantization"]["mode"] not in {"weight_only_int8", "dynamic"}:
        raise ValueError("quantization.mode must be weight_only_int8 or dynamic")
    if config["data"]["pattern"] not in {"arithmetic", "random"}:
        raise ValueError("data.pattern must be arithmetic or random")
    if int(config["data"]["n_samples"]) < 1 or int(config["data"]["seq_len"]) < 1:
        raise ValueError("data.n_samples and data.seq_len must be positive")
    if int(config["benchmark"]["iters"]) < 1 or int(config["benchmark"]["warmup"]) < 0:
        raise ValueError("benchmark warmup must be >= 0 and iters must be >= 1")
    if int(config["benchmark"]["batch_size"]) < 1:
        raise ValueError("benchmark.batch_size must be positive")
    for name in ("teacher", "student"):
        TransformerConfig(
            vocab_size=int(config[name]["vocab_size"]),
            d_model=int(config[name]["d_model"]),
            n_heads=int(config[name]["n_heads"]),
            n_layers=int(config[name]["n_layers"]),
            d_ff=int(config[name]["d_ff"]),
            max_seq_len=int(config[name]["max_seq_len"]),
            dropout=float(config[name]["dropout"]),
        )
    seq_len = int(config["data"]["seq_len"])
    if seq_len > int(config["teacher"]["max_seq_len"]) or seq_len > int(
        config["student"]["max_seq_len"]
    ):
        raise ValueError("data.seq_len must be <= teacher and student max_seq_len")
    if int(config["teacher"]["vocab_size"]) != int(config["student"]["vocab_size"]):
        raise ValueError("teacher and student vocab_size must match")
    DistillationConfig(
        temperature=float(config["distillation"]["temperature"]),
        alpha=float(config["distillation"]["alpha"]),
        lr=float(config["distillation"]["lr"]),
        epochs=int(config["distillation"]["epochs"]),
        batch_size=int(config["distillation"]["batch_size"]),
        seed=int(config["seed"]),
        max_grad_norm=float(config["distillation"].get("max_grad_norm", 1.0)),
    )
