"""Reference pruning, quantization, distillation, and CPU benchmarking for compact LMs.

The IEEE ICMLAS 2025 abstract benchmarks live in
``edge_llm.benchmark.PUBLISHED_ICMLAS_2025_ABSTRACT``. Numbers produced by
running the models in this package are local CPU measurements on
``TinyTransformerLM`` and are not those published results.
"""

from edge_llm.benchmark import (
    LOCAL_BENCHMARK_DISCLAIMER,
    PUBLISHED_ICMLAS_2025_ABSTRACT,
    EdgeBenchmarkResult,
    count_parameters,
    evaluate_lm,
    format_markdown_table,
    measure_latency_ms,
    measure_model_size_mb,
    save_report_json,
)
from edge_llm.distillation import DistillationConfig, DistillationLoss, distill_student
from edge_llm.models import (
    TinyTransformerLM,
    TransformerConfig,
    make_synthetic_sequences,
    set_seed,
)
from edge_llm.pipeline import EdgeCompressionPipeline, load_edge_config
from edge_llm.pruning import (
    compute_sparsity,
    global_unstructured_prune,
    make_pruning_permanent,
    prune_model,
    structured_ln_prune,
    unstructured_l1_prune,
)
from edge_llm.quantization import (
    WeightOnlyInt8Linear,
    quantize_dynamic_int8,
    quantize_model_int8,
)

__version__ = "0.1.0"

__all__ = [
    "LOCAL_BENCHMARK_DISCLAIMER",
    "PUBLISHED_ICMLAS_2025_ABSTRACT",
    "DistillationConfig",
    "DistillationLoss",
    "EdgeBenchmarkResult",
    "EdgeCompressionPipeline",
    "TinyTransformerLM",
    "TransformerConfig",
    "WeightOnlyInt8Linear",
    "__version__",
    "compute_sparsity",
    "count_parameters",
    "distill_student",
    "evaluate_lm",
    "format_markdown_table",
    "global_unstructured_prune",
    "load_edge_config",
    "make_pruning_permanent",
    "make_synthetic_sequences",
    "measure_latency_ms",
    "measure_model_size_mb",
    "prune_model",
    "quantize_dynamic_int8",
    "quantize_model_int8",
    "save_report_json",
    "set_seed",
    "structured_ln_prune",
    "unstructured_l1_prune",
]
