# LeanDecode

**Which inference costs can we actually remove?** LeanDecode follows an idea from a specific LLM operation to code, a baseline and a measured outcome. Experiments cover CPU experts, weight offload, matrix multiplication and long-context attention.

On an RTX 3090, compressing a 128K history made one dense attention step **1.324×** as fast when it had to cross PCIe. With that same history already in VRAM, the compressed path reached **0.351×**. [See the two measurements side by side](docs/attention.md).

## Research tree

Read from left to right. A speedup is baseline time divided by candidate time. **Above 1× is faster.** Teal marks a gain, rust a slowdown and gray a near tie. Ranges span the measured cases. Each result covers one operator or transfer. Full-model throughput, quality, energy and cost per token remain unmeasured.

[![Four ideas branch into inference stages, specific implementations and measured gains or slowdowns. The full linked tree follows.](results/research-tree.svg)](results/research-tree.svg)

<details open>
<summary><b>Explore the evidence</b> · Select a stage for the method, an implementation for the code, or a number for the measurements.</summary>

<!-- tree:start -->
- **1. Rank frequent values**
  - [Query projection](docs/projection.md)
    - [CUDA / cuBLAS · Stream 7-bit vs FP8](benchmarks/cross_gpu/paired_fast.cu) → [**1.072–1.086×**](results/deepseek_pairs.csv)
    - [CUDA / cuBLAS · Rank vs first-seen](benchmarks/cross_gpu/fast.inc) → [**1.016–1.027×**](results/deepseek_pairs.csv)
    - [CUDA / cuBLAS · Resident 7-bit vs FP8](benchmarks/cross_gpu/fast.inc) → [**0.929–0.946×**](results/operators.csv)
    - [AVX-512 · 7-bit vs FP8](benchmarks/cross_cpu/seven.cpp) → [**0.635–0.789×**](results/operators.csv)
  - [MoE expert transfer](benchmarks/expert_transfer/README.md)
    - [TensorRT-LLM PR · V4-Pro-Base FP8](benchmarks/expert_transfer/moeWeightTransferBenchmark.cu) → [**1.064×**](results/expert_transfers.csv)
    - [TensorRT-LLM PR · V3 FP8](benchmarks/expert_transfer/moeWeightTransferBenchmark.cu) → [**1.065×**](results/expert_transfers.csv)
    - [TensorRT-LLM PR · V4-Pro FP4 fallback](benchmarks/expert_transfer/moeWeightTransferBenchmark.cu) → [**1.000×**](results/expert_transfers.csv)
- **2. Use 12-bit BF16 codes**
  - [Weight matmul](docs/projection.md)
    - [CUDA / cuBLAS · Stream weights](benchmarks/cross_gpu/cross.cu) → [**1.268–1.312×**](results/operators.csv)
    - [CUDA / cuBLAS · Resident weights](benchmarks/cross_gpu/cross.cu) → [**0.193–0.649×**](results/operators.csv)
    - [AVX-512 · Single CPU thread](benchmarks/cross_cpu/cross.cpp) → [**0.153–0.693×**](results/operators.csv)
    - [OpenCL · Iris Xe shared RAM](benchmarks/cross_uma/kernels.cl) → [**0.513–0.681×**](results/operators.csv)
  - [Dense decode](docs/attention.md)
    - [CUDA / cuBLAS · Stream KV, 2K–128K](benchmarks/cross_gpu/cross.cu) → [**1.040–1.324×**](results/operators.csv)
    - [CUDA / cuBLAS · Resident KV](benchmarks/cross_gpu/cross.cu) → [**0.351–0.738×**](results/operators.csv)
    - [AVX-512 · Single CPU thread](benchmarks/cross_cpu/cross.cpp) → [**0.336–0.710×**](results/operators.csv)
    - [OpenCL · Iris Xe shared RAM](benchmarks/cross_uma/kernels.cl) → [**0.203–0.530×**](results/operators.csv)
  - [Dense prefill](docs/attention.md)
    - [CUDA / cuBLAS · Resident, 512–2K](benchmarks/cross_gpu/ds.cu) → [**0.728–0.944×**](results/operators.csv)
- **3. Look up BF16 products**
  - [Weight matmul](docs/products.md)
    - [CUDA · 32 KiB vs FMA](benchmarks/cross_gpu/arith.cu) → [**0.508–0.703×**](results/operators.csv)
    - [AVX-512 · 32 KiB vs FMA](benchmarks/cross_cpu/mant.cpp) → [**0.057–0.175×**](results/operators.csv)
  - [Dense decode](docs/products.md)
    - [CUDA · 32 KiB vs FMA](benchmarks/cross_gpu/arith.cu) → [**0.527–0.670×**](results/operators.csv)
    - [AVX-512 · 32 KiB vs FMA](benchmarks/cross_cpu/mant.cpp) → [**0.058–0.169×**](results/operators.csv)
  - [Dense prefill](docs/products.md)
    - [CUDA · 32 KiB vs FMA](benchmarks/cross_gpu/arith.cu) → [**0.532–0.586×**](results/operators.csv)
- **4. Specialize row loops**
  - [Q2 CPU experts](benchmarks/fixed40/README.md)
    - [Strata / Xeon · Fixed40, S1](benchmarks/fixed40/strata-q2-fixed40-v2.patch) → [**2.340–2.357×**](benchmarks/fixed40/data/speed.csv)
    - [Strata / Xeon · Fixed40, mixed M0](benchmarks/fixed40/runner.cpp) → [**1.962–1.970×**](benchmarks/fixed40/data/speed.csv)
    - [Strata / i7 · Fixed40, S1](benchmarks/fixed40/strata-q2-fixed40-v2.patch) → [**1.317–1.395×**](benchmarks/fixed40/data/speed.csv)
    - [Strata / i7 · Layer 0, M1](benchmarks/fixed40/runner.cpp) → [**0.942×**](benchmarks/fixed40/data/speed.csv)
<!-- tree:end -->

</details>

The CUDA and OpenCL paths are standalone experiments. [TensorRT-LLM #24044](https://github.com/NVIDIA/TensorRT-LLM/pull/24044) proposes an isolated transfer benchmark. [Strata #9781](https://github.com/Niko1221/Strata/pull/9781) proposes an opt-in CPU kernel. Neither entry assumes upstream adoption.

## Where to start

| If your bottleneck is… | Try this first | Watch for |
| --- | --- | --- |
| Frequent weight transfers | [Compare 7-bit packing against the original scaled FP8](docs/projection.md) | One-time preprocessing needs 292–341 repeat transfers to break even in the tested slices. |
| KV traffic across PCIe | [Read the 2K–128K sweep](docs/attention.md) | The dense control deliberately keeps every position. Production attention can read much less. |
| A packed FP4 expert | [Inspect the fallback](benchmarks/expert_transfer/README.md) | No byte savings for the sampled V4-Pro expert. |
| Compute with data already local | [Check the product lookup](docs/products.md) | A small table still adds instructions and dependent reads. |
| Short CPU expert batches | [Check the row dimensions and dispatch](benchmarks/fixed40/README.md) | Speed depends on the CPU, compiler and workload. One Windows case regressed. |

## Check the evidence offline

Python 3.9+ and the standard library are enough. No model weights, GPU, package installation or network access are required for these commands.

```sh
python tools/report.py --check
python tools/tree.py --check
python benchmarks/cross_cpu/verify.py
python benchmarks/cross_uma/verify.py
python -m unittest discover -s tests
```

The [results guide](results/README.md) explains 184 operator comparisons, 12 four-layer comparisons and 7 expert-transfer cases. The [Fixed40 archive](benchmarks/fixed40/data/speed.csv) adds four CPU runs with 40 workload and cache combinations.

### Estimate when packing pays back

```sh
python tools/cost.py --layer 7 --m 1 --uses 1000 --share 0.25 --hourly-usd 1.50
```

This example assumes the measured projection accounts for a quarter of a serial workload. The calculation gives **1.011×** overall after packing. The share and hourly price are hypothetical. [Inspect the arithmetic and assumptions](docs/cost.md).

### Run the benchmarks

Start with [pinned input preparation](benchmarks/INPUTS.md), then select [CUDA](benchmarks/cross_gpu/README.md), [CPU](benchmarks/cross_cpu/README.md) or [Intel OpenCL](benchmarks/cross_uma/README.md). The [expert transfer](benchmarks/expert_transfer/README.md) and [Strata](benchmarks/fixed40/README.md) studies have their own inputs and build steps.

| Main sweep | Weight slice, rows × width | Dense decode control |
| --- | ---: | --- |
| [Qwen3 235B A22B](benchmarks/cross_qwen/source.json) | 4096 × 4096 | 16 query heads, one KV head, width 128 |
| [GLM-4.5 355B](benchmarks/cross_glm/source.json) | 4096 × 5120 | 12 query heads, one KV head, width 128 |
| [Nemotron 3 Ultra 550B](benchmarks/cross_nem/source.json) | 4096 × 8192 | 16 query heads sampled from one group, width 128 |
| [DeepSeek-V4-Pro 1.6T](benchmarks/cross_ds/source.json) | 4096 × 1536 | 8 query heads, shared K/V vector, width 512 |

These tests combine real weight slices with seeded synthetic activations. The repository contains code, measurements and manifests. Model files stay outside Git.

## Extend the tree

[Open questions](docs/next.md) include incremental KV packing, native compressed attention, real expert reuse and unified memory. [Contribution notes](CONTRIBUTING.md) describe how to add a branch with raw timings, memory measurements, a correctness check and a reproducible control. See [source and licensing notes](SOURCES.md) for attribution.
