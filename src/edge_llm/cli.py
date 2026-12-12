"""Command line for the local TinyTransformerLM edge reference."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from edge_llm import __version__
from edge_llm.benchmark import (
    benchmark_module,
    build_report,
    render_benchmark_report,
    run_reference_benchmark,
    save_report_json,
)
from edge_llm.pipeline import EdgeCompressionPipeline, load_edge_config, prepare_runtime

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edge-llm",
        description=(
            "CPU reference for pruning, INT8 quantization, and distillation of "
            "TinyTransformerLM. Local measurements are not the IEEE ICMLAS 2025 "
            "abstract benchmarks."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"edge-llm {__version__}")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--seed", type=_nonnegative_int, default=None, help="override config seed")
    shared.add_argument(
        "--output-json",
        default=None,
        help="write the report JSON (published block and local rows are separate)",
    )
    shared.add_argument(
        "--sparsity",
        type=_sparsity,
        default=None,
        help="linear-weight sparsity target in [0, 1]",
    )
    shared.add_argument("--config", default=None, help="YAML config path")
    shared.add_argument("--samples", type=_positive_int, default=None)
    shared.add_argument("--seq-len", type=_positive_int, default=None)
    shared.add_argument("--teacher-layers", type=_positive_int, default=None)
    shared.add_argument("--teacher-d-model", type=_positive_int, default=None)
    shared.add_argument("--student-layers", type=_positive_int, default=None)
    shared.add_argument("--student-d-model", type=_positive_int, default=None)

    subparsers = parser.add_subparsers(dest="command", required=True)

    benchmark = subparsers.add_parser(
        "benchmark",
        parents=[shared],
        help="measure teacher, pruned, INT8, distilled, and combined variants",
    )
    _add_train_flags(benchmark)
    benchmark.add_argument("--warmup", type=_nonnegative_int, default=None)
    benchmark.add_argument("--iters", type=_positive_int, default=None)
    benchmark.add_argument("--method", choices=["global", "l1", "structured"], default=None)
    benchmark.add_argument(
        "--quant-mode",
        choices=["weight_only_int8", "dynamic"],
        default=None,
    )

    prune = subparsers.add_parser("prune", parents=[shared], help="prune a teacher copy")
    prune.add_argument("--method", choices=["global", "l1", "structured"], default=None)
    _add_latency_flags(prune)

    quantize = subparsers.add_parser(
        "quantize",
        parents=[shared],
        help="INT8-quantize a teacher copy",
    )
    quantize.add_argument(
        "--quant-mode",
        choices=["weight_only_int8", "dynamic"],
        default=None,
    )
    _add_latency_flags(quantize)

    distill = subparsers.add_parser(
        "distill",
        parents=[shared],
        help="distill a student on synthetic sequences",
    )
    _add_train_flags(distill)
    _add_latency_flags(distill)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command_line = "edge-llm " + " ".join(sys.argv[1:] if argv is None else argv)
    try:
        config = _resolve_config(args)
        if args.command == "benchmark":
            report = run_reference_benchmark(config, command_line=command_line)
        elif args.command == "prune":
            report = _run_prune(args, config, command_line)
        elif args.command == "quantize":
            report = _run_quantize(args, config, command_line)
        elif args.command == "distill":
            report = _run_distill(args, config, command_line)
        else:
            parser.error(f"unknown command {args.command}")
            return 2
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(render_benchmark_report(report))
    if args.output_json:
        save_report_json(report, args.output_json)
        print(f"\nWrote {args.output_json}")
    return 0


def _run_prune(
    args: argparse.Namespace,
    config: dict[str, Any],
    command_line: str,
) -> dict[str, Any]:
    del args
    runtime = prepare_runtime(config)
    pipeline = EdgeCompressionPipeline(runtime["teacher"], runtime["student"], seed=config["seed"])
    pruned = pipeline.run_pruning(
        amount=float(config["pruning"]["sparsity"]),
        method=str(config["pruning"]["method"]),
        structured_n=int(config["pruning"].get("structured_n", 2)),
        structured_dim=int(config["pruning"].get("structured_dim", 0)),
    )
    rows = [
        _measure(runtime, config, runtime["teacher"], "Teacher FP32", "Teacher before pruning."),
        _measure(
            runtime,
            config,
            pruned["model"],
            "Teacher pruned",
            (
                f"{pruned['method']} pruning at amount {pruned['amount']:.2f}; "
                f"linear-weight sparsity {pruned['sparsity']:.4f}."
            ),
        ),
    ]
    return build_report("prune", command_line, config, rows)


def _run_quantize(
    args: argparse.Namespace,
    config: dict[str, Any],
    command_line: str,
) -> dict[str, Any]:
    del args
    runtime = prepare_runtime(config)
    pipeline = EdgeCompressionPipeline(runtime["teacher"], runtime["student"], seed=config["seed"])
    quantized = pipeline.run_quantization(mode=str(config["quantization"]["mode"]))
    rows = [
        _measure(runtime, config, runtime["teacher"], "Teacher FP32", "Teacher before INT8."),
        _measure(
            runtime,
            config,
            quantized["model"],
            "Teacher INT8",
            f"{quantized['mode']} quantization. Read Serialized MB for the checkpoint size.",
        ),
    ]
    return build_report("quantize", command_line, config, rows)


def _run_distill(
    args: argparse.Namespace,
    config: dict[str, Any],
    command_line: str,
) -> dict[str, Any]:
    del args
    runtime = prepare_runtime(config)
    pipeline = EdgeCompressionPipeline(runtime["teacher"], runtime["student"], seed=config["seed"])
    from edge_llm.benchmark import distillation_config_from_mapping

    distilled = pipeline.run_distillation(
        runtime["inputs"],
        runtime["targets"],
        distillation_config_from_mapping(config),
    )
    local = {key: value for key, value in distilled.items() if key != "model"}
    rows = [
        _measure(
            runtime,
            config,
            runtime["teacher"],
            "Teacher FP32",
            "Uncompressed teacher evaluated on the synthetic set.",
        ),
        _measure(
            runtime,
            config,
            distilled["model"],
            "Student distilled",
            "Student after knowledge distillation.",
        ),
    ]
    return build_report("distill", command_line, config, rows, extra={"distillation_local": local})


def _measure(runtime: dict[str, Any], config: dict[str, Any], model: Any, name: str, notes: str):
    return benchmark_module(
        model,
        name,
        runtime["inputs"],
        runtime["targets"],
        runtime["latency_inputs"],
        warmup=int(config["benchmark"]["warmup"]),
        iters=int(config["benchmark"]["iters"]),
        notes=notes,
    )


def _resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    config = load_edge_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.sparsity is not None:
        config["pruning"]["sparsity"] = args.sparsity
    if args.samples is not None:
        config["data"]["n_samples"] = args.samples
    if args.seq_len is not None:
        config["data"]["seq_len"] = args.seq_len
    if args.teacher_layers is not None:
        config["teacher"]["n_layers"] = args.teacher_layers
    if args.teacher_d_model is not None:
        config["teacher"]["d_model"] = args.teacher_d_model
    if args.student_layers is not None:
        config["student"]["n_layers"] = args.student_layers
    if args.student_d_model is not None:
        config["student"]["d_model"] = args.student_d_model
    if getattr(args, "epochs", None) is not None:
        config["distillation"]["epochs"] = args.epochs
    if getattr(args, "temperature", None) is not None:
        config["distillation"]["temperature"] = args.temperature
    if getattr(args, "alpha", None) is not None:
        config["distillation"]["alpha"] = args.alpha
    if getattr(args, "lr", None) is not None:
        config["distillation"]["lr"] = args.lr
    if getattr(args, "warmup", None) is not None:
        config["benchmark"]["warmup"] = args.warmup
    if getattr(args, "iters", None) is not None:
        config["benchmark"]["iters"] = args.iters
    if getattr(args, "method", None) is not None:
        config["pruning"]["method"] = args.method
    if getattr(args, "quant_mode", None) is not None:
        config["quantization"]["mode"] = args.quant_mode
    from edge_llm.pipeline import validate_edge_config

    validate_edge_config(config)
    return config


def _add_train_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epochs", type=_positive_int, default=None)
    parser.add_argument("--temperature", type=_positive_float, default=None)
    parser.add_argument("--alpha", type=_unit_float, default=None)
    parser.add_argument("--lr", type=_positive_float, default=None)


def _add_latency_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--warmup", type=_nonnegative_int, default=None)
    parser.add_argument("--iters", type=_positive_int, default=None)


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected an integer >= 1")
    return value


def _nonnegative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("expected an integer >= 0")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a float > 0")
    return value


def _unit_float(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("expected a float in [0, 1]")
    return value


def _sparsity(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("sparsity must be between 0 and 1")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
