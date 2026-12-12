"""Run the local TinyTransformerLM edge benchmark from Python.

From the repository root:

    python examples/run_edge_benchmark.py
    python examples/run_edge_benchmark.py --config configs/default_edge_config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from edge_llm.benchmark import render_benchmark_report, run_reference_benchmark, save_report_json
from edge_llm.pipeline import load_edge_config

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default_edge_config.yaml",
        help="YAML config. Defaults to configs/default_edge_config.yaml.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)
    command = "python examples/run_edge_benchmark.py"
    if args.config is not None:
        command += f" --config {args.config}"
    config = load_edge_config(args.config)
    report = run_reference_benchmark(config, command_line=command)
    print(render_benchmark_report(report))
    if args.output_json is not None:
        save_report_json(report, args.output_json)
        print(f"\nWrote {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
