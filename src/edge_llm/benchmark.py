"""Size, latency, and next-token metrics for the local CPU reference.

Published IEEE ICMLAS 2025 abstract figures are stored in
``PUBLISHED_ICMLAS_2025_ABSTRACT`` and are never overwritten by a measurement.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from edge_llm.pruning import compute_sparsity

__all__ = [
    "LOCAL_BENCHMARK_DISCLAIMER",
    "PUBLISHED_ICMLAS_2025_ABSTRACT",
    "EdgeBenchmarkResult",
    "benchmark_module",
    "build_report",
    "collect_environment",
    "count_parameters",
    "evaluate_lm",
    "format_markdown_table",
    "format_published_markdown",
    "measure_latency_ms",
    "measure_model_size_mb",
    "render_benchmark_report",
    "distillation_config_from_mapping",
    "run_reference_benchmark",
    "save_report_json",
]

_MB = 1_000_000

LOCAL_BENCHMARK_DISCLAIMER = (
    "Local CPU reference measurements on TinyTransformerLM produced by running "
    "this repository. These figures are not the IEEE ICMLAS 2025 published "
    "abstract benchmarks."
)

# Quoted from the abstract of Agrawal, Kumar, and Lnu, IEEE ICMLAS 2025,
# DOI 10.1109/ICMLAS64557.2025.10968787. Do not replace these with local runs.
PUBLISHED_ICMLAS_2025_ABSTRACT: dict[str, Any] = {
    "source": "IEEE ICMLAS 2025 abstract",
    "doi": "10.1109/ICMLAS64557.2025.10968787",
    "url": "https://ieeexplore.ieee.org/abstract/document/10968787/",
    "authors": [
        "Rishabh Agrawal",
        "Himanshu Kumar",
        "Shashikant Reddy Lnu",
    ],
    "title": "Efficient LLMs for Edge Devices: Pruning, Quantization, and Distillation Techniques",
    "pruning": {
        "size_reduction": "up to 60%",
        "size_before_mb": 500,
        "size_after_mb": 200,
        "accuracy": 0.895,
        "accuracy_display": "89.5%",
        "inference_latency_ms": 125,
    },
    "quantization": {
        "memory_reduction": "50%",
        "memory_before_mb": 500,
        "memory_after_mb": 250,
        "accuracy": 0.912,
        "accuracy_display": "91.2%",
        "latency_before_ms": 150,
        "latency_after_ms": 110,
    },
    "knowledge_distillation": {
        "student_size_mb": 250,
        "training_time_before_hours": 30,
        "training_time_after_hours": 15,
        "teacher_correctness": 0.85,
        "teacher_correctness_display": "85.0% of teacher correctness",
    },
}


@dataclass
class EdgeBenchmarkResult:
    """One local measurement row for a ``TinyTransformerLM`` variant."""

    name: str
    num_parameters: int
    active_parameters: int
    sparsity: float
    size_fp32_mb: float
    size_sparse_mb: float
    size_serialized_mb: float
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    loss: float
    perplexity: float
    token_accuracy: float
    notes: str = ""


def count_parameters(model: nn.Module, active_only: bool = False) -> int:
    """Count learned parameter elements, plus packed INT8 weight buffers.

    Floating buffers such as quantization scales and the attention mask are not
    parameters. ``active_only`` counts elements that are not exact zeros, so
    pruned weights and zero-initialized biases drop out.
    """
    total = 0
    for tensor in _counted_tensors(model):
        if active_only:
            total += _nnz(tensor)
        else:
            total += int(tensor.numel())
    return total


def measure_model_size_mb(model: nn.Module, mode: str = "fp32") -> float:
    """Return a model footprint in decimal megabytes (1 MB = 1e6 bytes).

    Modes
    -----
    fp32:
        Dense FP32-equivalent size of counted parameters. INT8 weight buffers
        are counted as four bytes per element.
    sparse:
        Sparse-effective size. Nonzero counted elements use their real dtype
        width, and FP32 quantization scales are included in full.
    int8, serialized:
        Byte size of ``torch.save`` on the state dict. For a weight-only INT8
        model this is the on-disk INT8 checkpoint, including PyTorch's zip
        container. The same mode on an FP32 model is an ordinary checkpoint.
    """
    selected = mode.lower().replace("-", "_")
    if selected == "fp32":
        nbytes = _fp32_equivalent_nbytes(model)
    elif selected in {"sparse", "sparse_effective"}:
        nbytes = _sparse_effective_nbytes(model)
    elif selected in {"int8", "serialized", "int8_serialized"}:
        nbytes = _serialized_nbytes(model)
    else:
        raise ValueError("mode must be 'fp32', 'sparse', or 'int8'")
    return nbytes / _MB


def measure_latency_ms(
    model: nn.Module,
    input_ids: torch.Tensor,
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, float]:
    """Time ``model(input_ids)`` on CPU. Warmup iterations are not recorded.

    The result has ``mean_ms``, ``p50_ms``, and ``p95_ms``, plus ``min_ms`` and
    ``max_ms``. The module's train/eval flag is restored afterwards.
    """
    if iters < 1:
        raise ValueError("iters must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if input_ids.ndim != 2 or input_ids.size(0) < 1 or input_ids.size(1) < 1:
        raise ValueError("input_ids must have shape (batch, seq)")
    was_training = model.training
    model.eval()
    samples: list[float] = []
    try:
        with torch.inference_mode():
            for _ in range(warmup):
                model(input_ids)
            for _ in range(iters):
                started = time_ns()
                model(input_ids)
                samples.append((time_ns() - started) / 1_000_000.0)
    finally:
        model.train(was_training)
    values = np.asarray(samples, dtype=np.float64)
    return {
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.quantile(values, 0.50)),
        "p95_ms": float(np.quantile(values, 0.95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
    }


def time_ns() -> int:
    """Monotonic timer in nanoseconds, split out so tests can read the unit."""
    return time_perf_counter_ns()


def time_perf_counter_ns() -> int:
    import time

    return time.perf_counter_ns()


def evaluate_lm(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int = 64,
) -> dict[str, float]:
    """Mean next-token loss, perplexity, and token accuracy.

    Perplexity is ``exp(loss)`` with the loss capped at 50 before the exp so
    the value stays JSON-finite. The module's train/eval flag is restored.
    """
    if inputs.shape != targets.shape or inputs.ndim != 2:
        raise ValueError("inputs and targets must share shape (batch, seq)")
    if inputs.numel() == 0:
        raise ValueError("inputs are empty")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    try:
        with torch.inference_mode():
            for start in range(0, inputs.size(0), batch_size):
                batch_inputs = inputs[start : start + batch_size]
                batch_targets = targets[start : start + batch_size]
                logits, loss = _forward_logits(model, batch_inputs, batch_targets)
                tokens = int(batch_targets.numel())
                total_loss += float(loss.item()) * tokens
                total_tokens += tokens
                correct += int((logits.argmax(dim=-1) == batch_targets).sum().item())
    finally:
        model.train(was_training)
    mean_loss = total_loss / total_tokens
    if math.isfinite(mean_loss):
        perplexity = math.exp(min(mean_loss, 50.0))
    else:
        perplexity = float("inf")
    return {
        "loss": float(mean_loss),
        "perplexity": float(perplexity),
        "token_accuracy": float(correct / total_tokens),
    }


def benchmark_module(
    model: nn.Module,
    name: str,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    latency_inputs: torch.Tensor,
    warmup: int,
    iters: int,
    notes: str = "",
) -> EdgeBenchmarkResult:
    """Measure size, latency, and next-token quality for one module."""
    metrics = evaluate_lm(model, inputs, targets)
    latency = measure_latency_ms(model, latency_inputs, warmup=warmup, iters=iters)
    return EdgeBenchmarkResult(
        name=name,
        num_parameters=count_parameters(model, active_only=False),
        active_parameters=count_parameters(model, active_only=True),
        sparsity=float(compute_sparsity(model)),
        size_fp32_mb=measure_model_size_mb(model, "fp32"),
        size_sparse_mb=measure_model_size_mb(model, "sparse"),
        size_serialized_mb=measure_model_size_mb(model, "int8"),
        latency_mean_ms=latency["mean_ms"],
        latency_p50_ms=latency["p50_ms"],
        latency_p95_ms=latency["p95_ms"],
        loss=metrics["loss"],
        perplexity=metrics["perplexity"],
        token_accuracy=metrics["token_accuracy"],
        notes=notes,
    )


def format_published_markdown(published: dict[str, Any] | None = None) -> str:
    """Markdown section quoting the IEEE ICMLAS 2025 abstract benchmarks."""
    data = published or PUBLISHED_ICMLAS_2025_ABSTRACT
    pruning = data["pruning"]
    quant = data["quantization"]
    distill = data["knowledge_distillation"]
    authors = ", ".join(data["authors"])
    return "\n".join(
        [
            "### Published Paper Results (IEEE ICMLAS 2025)",
            "",
            (
                f"Quoted from the abstract of {authors}, *{data['title']}*, "
                f"IEEE ICMLAS 2025, pp. 1413–1418 (DOI: {data['doi']}). "
                "These figures were not measured by this repository."
            ),
            "",
            "| Technique | Size / memory | Accuracy | Latency / training time |",
            "| --- | --- | --- | --- |",
            (
                f"| Pruning | {pruning['size_reduction']} size reduction "
                f"({pruning['size_before_mb']} MB → {pruning['size_after_mb']} MB) | "
                f"{pruning['accuracy_display']} | {pruning['inference_latency_ms']} ms inference |"
            ),
            (
                f"| Quantization | {quant['memory_reduction']} memory reduction "
                f"({quant['memory_before_mb']} MB → {quant['memory_after_mb']} MB) | "
                f"{quant['accuracy_display']} | "
                f"{quant['latency_before_ms']} ms → {quant['latency_after_ms']} ms |"
            ),
            (
                f"| Knowledge distillation | {distill['student_size_mb']} MB student | "
                f"{distill['teacher_correctness_display']} | "
                f"training time halved "
                f"({distill['training_time_before_hours']} → "
                f"{distill['training_time_after_hours']} hours) |"
            ),
        ]
    )


def format_markdown_table(results: list[EdgeBenchmarkResult] | list[dict[str, Any]]) -> str:
    """Render local benchmark rows as a GitHub-flavored Markdown table."""
    header = (
        "| Variant | Params | Active | Sparsity | FP32 MB | Sparse MB | Serialized MB | "
        "Mean ms | P50 ms | P95 ms | Perplexity | Token acc. |"
    )
    rule = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, rule]
    if not results:
        lines.append("| _no local rows_ | | | | | | | | | | | |")
        return "\n".join(lines)
    for item in results:
        row = _coerce_result(item)
        lines.append(
            "| {name} | {params} | {active} | {sparsity} | {fp32} | {sparse} | {serialized} | "
            "{mean} | {p50} | {p95} | {ppl} | {acc} |".format(
                name=row.name,
                params=f"{row.num_parameters:,}",
                active=f"{row.active_parameters:,}",
                sparsity=f"{100.0 * row.sparsity:.2f}%",
                fp32=f"{row.size_fp32_mb:.4f}",
                sparse=f"{row.size_sparse_mb:.4f}",
                serialized=f"{row.size_serialized_mb:.4f}",
                mean=f"{row.latency_mean_ms:.3f}",
                p50=f"{row.latency_p50_ms:.3f}",
                p95=f"{row.latency_p95_ms:.3f}",
                ppl=f"{row.perplexity:.3f}",
                acc=f"{100.0 * row.token_accuracy:.2f}%",
            )
        )
    return "\n".join(lines)


def render_benchmark_report(report: dict[str, Any]) -> str:
    """Full CLI report: published abstract table, then local measurements."""
    env = report["environment"]
    config = report["resolved_config"]
    teacher = config["teacher"]
    student = config["student"]
    summary = (
        f"Resolved seed={config['seed']} sparsity={float(config['pruning']['sparsity']):.2f} "
        f"samples={config['data']['n_samples']} seq_len={config['data']['seq_len']} "
        f"epochs={config['distillation']['epochs']} "
        f"teacher=L{teacher['n_layers']}/d{teacher['d_model']} "
        f"student=L{student['n_layers']}/d{student['d_model']} "
        f"quant={config['quantization']['mode']} prune={config['pruning']['method']}"
    )
    parts = [
        format_published_markdown(report.get("published_icmlas_2025_abstract")),
        "",
        "### Local PyTorch Reference Benchmark",
        "",
        report["disclaimer"],
        "",
        f"Command: `{report['command_line']}`",
        (
            f"Python {env['python']} · PyTorch {env['torch']} · {env['platform']} · "
            f"{env['cpu']} · torch threads: {env['torch_num_threads']}"
        ),
        "",
        summary,
        "",
        format_markdown_table(report["local_results"]),
        "",
        (
            "FP32 MB is the dense float32-equivalent footprint of parameters "
            "(1 MB = 1e6 bytes). Sparse MB counts nonzero values at their real "
            "dtype width and is the size to read for pruned models, which stay "
            "densely stored in a standard checkpoint. Serialized MB is the byte "
            "size of `torch.save` on the state dict (PyTorch zip container); for "
            "weight-only INT8 models this is the on-disk INT8 checkpoint."
        ),
    ]
    distillation = report.get("distillation_local")
    if distillation:
        curve = ", ".join(f"{value:.4f}" for value in distillation["loss_curve"])
        parts.extend(
            [
                "",
                (
                    f"Local distillation training time: {distillation['training_time_s']:.3f} s "
                    f"over {distillation['epochs']} epoch(s). Epoch mean losses: {curve}."
                ),
            ]
        )
    return "\n".join(parts)


def save_report_json(report: dict[str, Any], path: str | Path) -> None:
    """Write a report whose published block and local rows are separate keys."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = report_to_jsonable(report)
    text = json.dumps(payload, indent=2, allow_nan=False, sort_keys=False)
    destination.write_text(text + "\n", encoding="utf-8")


def report_to_jsonable(report: dict[str, Any]) -> dict[str, Any]:
    """Convert dataclass rows so ``json.dumps`` can persist the report."""
    payload = dict(report)
    payload["local_results"] = [_result_dict(item) for item in report["local_results"]]
    return payload


def build_report(
    command: str,
    command_line: str,
    config: dict[str, Any],
    results: list[EdgeBenchmarkResult],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a report that keeps published figures and local rows apart."""
    report: dict[str, Any] = {
        "report_type": "local_pytorch_reference",
        "disclaimer": LOCAL_BENCHMARK_DISCLAIMER,
        "command": command,
        "command_line": command_line,
        "seed": int(config["seed"]),
        "sparsity": float(config["pruning"]["sparsity"]),
        "resolved_config": config,
        "environment": collect_environment(),
        "published_icmlas_2025_abstract": PUBLISHED_ICMLAS_2025_ABSTRACT,
        "local_results": results,
    }
    if extra:
        report.update(extra)
    return report


def collect_environment() -> dict[str, Any]:
    """Host details recorded next to a local measurement."""
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_model(),
        "cpu_count": int(os_cpu_count()),
        "torch_num_threads": int(torch.get_num_threads()),
        "executable": sys.executable,
    }


def run_reference_benchmark(
    config: dict[str, Any],
    command_line: str = "edge-llm benchmark",
) -> dict[str, Any]:
    """Run teacher prune, teacher INT8, distillation, and the combined pipeline.

    Every row is a live measurement on ``TinyTransformerLM``. The published
    abstract block in the report is the constant citation table, not an output
    of this function's timers.
    """
    from edge_llm.pipeline import EdgeCompressionPipeline, prepare_runtime

    runtime = prepare_runtime(config)
    teacher = runtime["teacher"]
    student = runtime["student"]
    inputs = runtime["inputs"]
    targets = runtime["targets"]
    latency_inputs = runtime["latency_inputs"]
    warmup = int(config["benchmark"]["warmup"])
    iters = int(config["benchmark"]["iters"])
    sparsity = float(config["pruning"]["sparsity"])
    method = str(config["pruning"]["method"])
    quant_mode = str(config["quantization"]["mode"])
    distill_cfg = distillation_config_from_mapping(config)

    def _bench(model: nn.Module, name: str, notes: str) -> EdgeBenchmarkResult:
        return benchmark_module(
            model,
            name,
            inputs,
            targets,
            latency_inputs,
            warmup,
            iters,
            notes,
        )

    pipeline = EdgeCompressionPipeline(teacher, student, seed=int(config["seed"]))
    pruned = pipeline.run_pruning(
        amount=sparsity,
        method=method,
        structured_n=int(config["pruning"].get("structured_n", 2)),
        structured_dim=int(config["pruning"].get("structured_dim", 0)),
    )
    quantized = pipeline.run_quantization(mode=quant_mode)
    combined_run = pipeline.run_combined(
        inputs,
        targets,
        distill_config=distill_cfg,
        sparsity=sparsity,
        prune_method=method,
        quant_mode=quant_mode,
        structured_n=int(config["pruning"].get("structured_n", 2)),
        structured_dim=int(config["pruning"].get("structured_dim", 0)),
    )
    distilled_stats = {
        key: value for key, value in combined_run["distilled"].items() if key != "model"
    }
    distilled_model = combined_run["distilled"]["model"]
    pruned_student = combined_run["pruned"]
    combined = combined_run["quantized"]

    notes_prune = (
        f"{method} pruning of the FP32 teacher at sparsity target {sparsity:.2f}. "
        "Read Sparse MB for the sparse-effective footprint."
    )
    notes_quant = (
        f"{quant_mode} quantization of a fresh FP32 teacher copy. "
        "Read Serialized MB for the checkpoint footprint."
    )
    rows = [
        _bench(teacher, "Teacher FP32", "Uncompressed FP32 teacher on synthetic sequences."),
        _bench(pruned["model"], "Teacher pruned", notes_prune),
        _bench(quantized["model"], "Teacher INT8", notes_quant),
        _bench(
            distilled_model,
            "Student distilled",
            "Student after knowledge distillation, before pruning or INT8.",
        ),
        _bench(
            pruned_student["model"],
            "Student distilled+pruned",
            "Distilled student after pruning and before INT8.",
        ),
        _bench(
            combined["model"],
            "Student distill→prune→INT8",
            "Combined edge pipeline: distill, then prune, then quantize.",
        ),
    ]
    return build_report(
        "benchmark",
        command_line,
        config,
        rows,
        extra={"distillation_local": distilled_stats},
    )


def distillation_config_from_mapping(config: dict[str, Any]) -> Any:
    """Build a ``DistillationConfig`` from a resolved edge config mapping."""
    from edge_llm.distillation import DistillationConfig

    block = config["distillation"]
    return DistillationConfig(
        temperature=float(block["temperature"]),
        alpha=float(block["alpha"]),
        lr=float(block["lr"]),
        epochs=int(block["epochs"]),
        batch_size=int(block["batch_size"]),
        seed=int(config["seed"]),
        max_grad_norm=float(block.get("max_grad_norm", 1.0)),
    )


def _coerce_result(item: EdgeBenchmarkResult | dict[str, Any]) -> EdgeBenchmarkResult:
    if isinstance(item, EdgeBenchmarkResult):
        return item
    return EdgeBenchmarkResult(**item)


def _result_dict(item: EdgeBenchmarkResult | dict[str, Any]) -> dict[str, Any]:
    if isinstance(item, EdgeBenchmarkResult):
        return asdict(item)
    return dict(item)


def _counted_tensors(model: nn.Module) -> list[torch.Tensor]:
    tensors: list[torch.Tensor] = []
    seen: set[int] = set()
    for param in model.parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        tensors.append(param.detach())
    for name, buf in model.named_buffers():
        if id(buf) in seen:
            continue
        packed = bool(getattr(buf, "is_quantized", False)) or buf.dtype in (
            torch.int8,
            torch.uint8,
        )
        if packed or name.endswith("qweight"):
            seen.add(id(buf))
            tensors.append(buf.detach())
    return tensors


def _scale_tensors(model: nn.Module) -> list[torch.Tensor]:
    scales = []
    for name, buf in model.named_buffers():
        if name.endswith("scale") and torch.is_floating_point(buf):
            scales.append(buf.detach())
    return scales


def _fp32_equivalent_nbytes(model: nn.Module) -> int:
    total = 0
    for tensor in _counted_tensors(model):
        total += int(tensor.numel()) * 4
    for scale in _scale_tensors(model):
        total += int(scale.numel()) * 4
    return total


def _sparse_effective_nbytes(model: nn.Module) -> int:
    total = 0
    for tensor in _counted_tensors(model):
        width = 1 if _is_packed_integer(tensor) else int(tensor.element_size())
        total += _nnz(tensor) * width
    for scale in _scale_tensors(model):
        total += int(scale.numel()) * int(scale.element_size())
    return total


def _serialized_nbytes(model: nn.Module) -> int:
    import io

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return int(buffer.tell())


def _is_packed_integer(tensor: torch.Tensor) -> bool:
    if getattr(tensor, "is_quantized", False):
        return True
    return tensor.dtype in (torch.int8, torch.uint8)


def _nnz(tensor: torch.Tensor) -> int:
    try:
        if getattr(tensor, "is_quantized", False):
            return int(torch.count_nonzero(tensor.int_repr()).item())
        return int(torch.count_nonzero(tensor).item())
    except (RuntimeError, NotImplementedError, TypeError, AttributeError):
        return int(tensor.numel())


def _forward_logits(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    output = model(inputs, targets)
    if isinstance(output, tuple):
        logits = output[0]
        loss = output[1] if len(output) > 1 else None
    else:
        logits = output
        loss = None
    if loss is None:
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
    return logits, loss


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def os_cpu_count() -> int:
    import os

    return os.cpu_count() or 1
