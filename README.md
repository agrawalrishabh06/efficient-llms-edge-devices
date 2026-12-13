# Efficient LLMs for Edge Devices

[![IEEE ICMLAS 2025](https://img.shields.io/badge/IEEE%20ICMLAS%202025-10.1109%2FICMLAS64557.2025.10968787-0A4D8C)](https://doi.org/10.1109/ICMLAS64557.2025.10968787)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/agrawalrishabh06/efficient-llms-edge-devices/actions/workflows/ci.yml/badge.svg)](https://github.com/agrawalrishabh06/efficient-llms-edge-devices/actions/workflows/ci.yml)

PyTorch reference implementation and CPU edge benchmarking suite for **Efficient LLMs for Edge Devices: Pruning, Quantization, and Distillation Techniques**, by **Rishabh Agrawal**, Himanshu Kumar, and Shashikant Reddy Lnu. The paper was presented at the 2025 International Conference on Machine Learning and Autonomous Systems (ICMLAS), 10–12 March 2025, Prawet, Thailand, and published by IEEE on pages 1413–1418.

- DOI: [10.1109/ICMLAS64557.2025.10968787](https://doi.org/10.1109/ICMLAS64557.2025.10968787)
- IEEE Xplore: <https://ieeexplore.ieee.org/abstract/document/10968787/>

This repository is a from-scratch, download-free reference. `TinyTransformerLM` is a small causal Transformer used to exercise pruning, INT8 quantization, knowledge distillation, and latency measurement on CPU. It is not a re-run of the models behind the published abstract, and the local tables below are not those published results.

The code is released under the MIT license. The IEEE paper remains under its publisher's copyright; the abstract benchmarks are cited in the table below.

## Pipeline

```mermaid
flowchart TB
  subgraph models [Reference models]
    Teacher[Teacher TinyTransformerLM]
    Student[Student TinyTransformerLM]
  end
  Data[Seeded synthetic sequences]
  Distill[Knowledge distillation<br/>temperature-scaled KL plus hard CE]
  Prune[Pruning<br/>L1, global unstructured, structured Ln]
  Quant[INT8 quantization<br/>dynamic or per-channel weight-only]
  Bench[Edge benchmark<br/>size, latency, perplexity, token accuracy]
  Local[Local CPU reference report]
  Paper[Published IEEE ICMLAS 2025 abstract table]

  Teacher --> Distill
  Student --> Distill
  Data --> Distill
  Teacher --> Prune
  Distill --> Prune
  Prune --> Quant
  Teacher --> Quant
  Distill --> Bench
  Prune --> Bench
  Quant --> Bench
  Bench --> Local
```

`EdgeCompressionPipeline` runs each technique on its own or as the combined edge path `distill → prune → quantize`. The published abstract table and the local report are written side by side and stored under different keys in the JSON output.

## Published Paper Results (IEEE ICMLAS 2025)

Quoted from the abstract of Rishabh Agrawal, Himanshu Kumar, and Shashikant Reddy Lnu, *Efficient LLMs for Edge Devices: Pruning, Quantization, and Distillation Techniques*, IEEE ICMLAS 2025, pp. 1413–1418 (DOI: [10.1109/ICMLAS64557.2025.10968787](https://doi.org/10.1109/ICMLAS64557.2025.10968787)). These figures were not measured by this repository.

| Technique | Size / memory | Accuracy | Latency / training time |
| --- | --- | --- | --- |
| Pruning | up to 60% size reduction (500 MB → 200 MB) | 89.5% | 125 ms inference |
| Quantization | 50% memory reduction (500 MB → 250 MB) | 91.2% | 150 ms → 110 ms |
| Knowledge distillation | 250 MB student | 85.0% of teacher correctness | training time halved (30 → 15 hours) |

## Local PyTorch Reference Benchmark

These rows are the local CPU measurement produced by running:

```bash
edge-llm benchmark --config configs/default_edge_config.yaml --seed 0 --output-json reports/local_cpu_reference.json
```

Host for this captured run: Python 3.12.3, PyTorch 2.15.0+cpu, Linux-6.12.115+-x86_64-with-glibc2.39, Intel(R) Xeon(R) Processor, 4 PyTorch threads. Resolved config: seed 0, sparsity 0.50, 128 samples, sequence length 16, 2 distillation epochs, teacher L2/d64, student L1/d32, global pruning, weight-only INT8. The table is the Markdown the command printed. Full-precision floats from that same process are in [`reports/local_cpu_reference.json`](reports/local_cpu_reference.json) under `local_results`.

| Variant | Params | Active | Sparsity | FP32 MB | Sparse MB | Serialized MB | Mean ms | P50 ms | P95 ms | Perplexity | Token acc. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher FP32 | 77,312 | 76,096 | 0.00% | 0.3092 | 0.3044 | 0.3215 | 0.417 | 0.415 | 0.439 | 65.557 | 1.27% |
| Teacher pruned | 77,312 | 41,280 | 50.00% | 0.3092 | 0.1651 | 0.3215 | 0.420 | 0.414 | 0.446 | 65.383 | 1.42% |
| Teacher INT8 | 77,312 | 75,507 | 0.85% | 0.3131 | 0.0987 | 0.1191 | 0.493 | 0.492 | 0.522 | 65.557 | 1.27% |
| Student distilled | 13,728 | 13,728 | 0.00% | 0.0549 | 0.0549 | 0.0621 | 0.214 | 0.208 | 0.232 | 8.674 | 100.00% |
| Student distilled+pruned | 13,728 | 8,608 | 50.00% | 0.0549 | 0.0344 | 0.0621 | 0.217 | 0.211 | 0.239 | 9.005 | 100.00% |
| Student distill→prune→INT8 | 13,728 | 8,608 | 50.00% | 0.0561 | 0.0202 | 0.0338 | 0.248 | 0.247 | 0.264 | 9.004 | 100.00% |

Local distillation training time on this host was 0.039 s over 2 epochs (epoch mean losses 1.9111 and 1.4372).

What this run is measuring:

- The teacher is an untrained `TinyTransformerLM`. Token accuracy near 1.3% is chance on a 64-way vocabulary.
- The student is trained for 2 epochs on the synthetic rule `next = (token + 1) mod vocab`. Token accuracy of 100% is accuracy on that rule after this local run. It is not a published paper accuracy.
- At the 0.50 linear-weight sparsity target, the teacher's sparse-effective size falls from 0.3044 MB to 0.1651 MB. Serialized size stays 0.3215 MB because pruned zeros remain in a dense checkpoint.
- Weight-only INT8 reduces the teacher's serialized checkpoint from 0.3215 MB to 0.1191 MB.
- Sizes are fractions of a megabyte and the distillation step took a fraction of a second. Those are properties of this CPU reference model, not the 500 MB / 250 MB and 30 h / 15 h figures in the abstract.

Running the command again records a new latency sample. It does not change the published abstract table.

## Quickstart

Install a CPU PyTorch wheel, then this package:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

Run the reference benchmark and the individual compression commands:

```bash
edge-llm benchmark --config configs/default_edge_config.yaml --seed 0
edge-llm prune --sparsity 0.6 --seed 0
edge-llm quantize --seed 0
edge-llm distill --seed 0 --epochs 2
pytest -v
```

`--output-json report.json` writes a report whose `published_icmlas_2025_abstract` block is the citation table and whose `local_results` block is the measurement. `python examples/run_edge_benchmark.py` calls the same benchmark through the Python API.

```python
from edge_llm import (
    DistillationConfig,
    EdgeCompressionPipeline,
    TinyTransformerLM,
    TransformerConfig,
    make_synthetic_sequences,
    set_seed,
)

set_seed(0)
teacher = TinyTransformerLM(
    TransformerConfig(vocab_size=64, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=32)
)
student = TinyTransformerLM(
    TransformerConfig(vocab_size=64, d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=32)
)
inputs, targets = make_synthetic_sequences(128, 16, 64, seed=0, pattern="arithmetic")
pipeline = EdgeCompressionPipeline(teacher, student, seed=0)
pruned = pipeline.run_pruning(amount=0.5, method="global")
quantized = pipeline.run_quantization(mode="weight_only_int8")
distilled = pipeline.run_distillation(inputs, targets, DistillationConfig(epochs=2, batch_size=32, seed=0))
combined = pipeline.run_combined(inputs, targets, sparsity=0.5)
logits, loss = combined["model"](inputs[:4], targets[:4])
print(tuple(logits.shape), round(float(loss.detach()), 4))
```

`pattern="arithmetic"` builds the rule `next = (token + 1) % vocab_size`, so the reference run has a learnable target without downloading a corpus. Weight-only INT8 uses per-channel symmetric scales and stays on ordinary FP32 kernels, which keeps quantization working on x86_64 and ARM CPUs that do not ship a quantized engine. Dynamic INT8 is available where `torch.ao.quantization.quantize_dynamic` succeeds, and otherwise falls back to the weight-only path.

## Repository layout

```text
src/edge_llm/          package: models, pruning, quantization, distillation, benchmark, pipeline, CLI
configs/               default YAML for the local CPU reference run
examples/              Python API example
tests/                 CPU tests for every module and the CLI
reports/               captured local CPU benchmark JSON from the verification run
.github/workflows/     Python 3.10 and 3.11 CI with the CPU PyTorch wheel
CITATION.bib           IEEE ICMLAS 2025 BibTeX
```

| Module | Role |
| --- | --- |
| `models.py` | `TransformerConfig`, `TinyTransformerLM`, seeded synthetic sequences |
| `pruning.py` | L1 unstructured, global unstructured, structured Ln pruning, sparsity, permanent masks |
| `quantization.py` | Dynamic INT8 and portable `WeightOnlyInt8Linear` |
| `distillation.py` | Temperature-scaled KL plus hard-target cross-entropy |
| `benchmark.py` | Size, latency, perplexity, token accuracy, Markdown and JSON reports |
| `pipeline.py` | Standalone steps and `distill → prune → quantize` |
| `cli.py` | `edge-llm benchmark`, `prune`, `quantize`, `distill` |

Size columns in a local report use decimal megabytes (1 MB = 1e6 bytes):

- **FP32 MB** is the dense float32-equivalent parameter footprint.
- **Sparse MB** counts nonzero values at their real dtype width. Read this for pruned models, which remain densely stored in a normal `state_dict`.
- **Serialized MB** is the `torch.save` state-dict size. For weight-only INT8 models this is the on-disk INT8 checkpoint, including PyTorch's zip container.

## Citation

```bibtex
@inproceedings{Agrawal_2025,
  author    = {Agrawal, Rishabh and Kumar, Himanshu and Lnu, Shashikant Reddy},
  title     = {Efficient LLMs for Edge Devices: Pruning, Quantization, and Distillation Techniques},
  booktitle = {2025 International Conference on Machine Learning and Autonomous Systems (ICMLAS)},
  year      = {2025},
  month     = mar,
  pages     = {1413--1418},
  publisher = {IEEE},
  doi       = {10.1109/ICMLAS64557.2025.10968787},
  url       = {https://ieeexplore.ieee.org/abstract/document/10968787/}
}
```

## Authors

- **Rishabh Agrawal** — [GitHub](https://github.com/agrawalrishabh06), [Google Scholar](https://scholar.google.com/citations?user=hof-rWQAAAAJ&hl=en), [LinkedIn](https://www.linkedin.com/in/rishabh-a-2394b1155/)
- Himanshu Kumar
- Shashikant Reddy Lnu
