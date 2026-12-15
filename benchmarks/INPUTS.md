# Prepare the four benchmark inputs

These experiments combine real projection weights with synthetic hidden states.
You can inspect all recorded timings without downloading any model data.
Use the steps below only to rerun the kernels.

## Quick start

Run from the repository root in a fresh working copy. Use a little-endian machine
and regular Python with assertions enabled. The reference setup used Windows,
Python 3.9, NumPy 2.0.2 and a single BLAS thread. To reuse exactly those inputs
on Linux, copy the prepared directories together with their local manifests.

```sh
python -m pip install "numpy==2.0.2" requests
python benchmarks/inputs.py --plan
python benchmarks/inputs.py
python benchmarks/inputs.py --verify --strict
```

The full run requests **191,430,560 bytes** of checkpoint data across 35 slices
before HTTP overhead or retries. Allow about 1 GiB of working disk space for
these inputs. The four-model preparation step uses the CPU. It sets the common
BLAS thread limits to one and processes models in sequence. Generating the long
synthetic contexts can take several minutes.

To prepare just DeepSeek, use the following commands. The first step requires
network access. The remaining two steps can run offline.

```sh
python benchmarks/inputs.py --fetch-only ds
python benchmarks/inputs.py --offline ds
python benchmarks/inputs.py --verify ds
```

Valid model names are `qwen`, `glm`, `nem` and `ds`. Omit the names to select all four.
Keep the directory layout intact. Follow the [CPU](cross_cpu/README.md),
[OpenCL](cross_uma/README.md) or [CUDA](cross_gpu/README.md) guide next.

## Provenance and validation

Each `source.json` records the repository, full revision, tensor name, shard,
absolute byte offset, length, dtype, selected shape and SHA-256 digest. Offsets
already include the safetensors header. The downloader uses HTTP range requests
of at most 4 MiB and requires a matching 206 response before reading the body.
It checks every source digest, including files already on disk. A stale source
stops the run. Move that file aside before retrying. The driver runs only the
local preparation scripts and processes raw tensor bytes. Check the upstream
model terms before using or redistributing any weights.

| Model and pinned revision | Source manifest | Source bytes | W shape | Query heads × width |
| --- | --- | ---: | ---: | ---: |
| [Qwen3 235B A22B Instruct](https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507/tree/ac9c66cc9b46af7306746a9250f23d47083d689e) | [Qwen](cross_qwen/source.json) | 35,660,288 | 4,096 × 4,096 | 16 × 128 |
| [GLM-4.5](https://huggingface.co/zai-org/GLM-4.5/tree/cbb2c7cfb52fa128a9660cb1a7a78e017899e115) | [GLM](cross_glm/source.json) | 44,583,936 | 4,096 × 5,120 | 12 × 128 |
| [Nemotron 3 Ultra 550B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/tree/77df655d5e9f8362164ed14dd8b48f8bce657498) | [Nemotron](cross_nem/source.json) | 71,319,552 | 4,096 × 8,192 | 16 × 128 |
| [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/b5968e9190ef611bbf34a7229255be88a0e937c1) | [Layer 7](cross_ds/source.json), [extra layers](cross_ds/more/source.json) | 39,866,784 | 4,096 × 1,536 | 8 × 512 |

After generation, each `cross_<model>` directory contains a local `inputs.sha256`
for the benchmark files. Repeated generation replaces the derived data.
`--verify` only reads files. It checks source digests and the local manifest,
compares against the recorded hashes in `cross_gpu/*_inputs.sha256` and checks
the extra DeepSeek files against [their fixed hashes](cross_ds/more/inputs.sha256).
The weight hashes must always match. Small floating-point differences across
BLAS builds can change the bytes of synthetic activations. By default a mismatch
against the published activation hashes prints a warning. Add `--strict` to make
it an error. Never mix activation files from different runs within a comparison.

## Layout

All files use row-major, little-endian storage with no header. The main five
files contain BF16 bit patterns. Positions and layers are zero-based.

| File | Shape | Meaning |
| --- | --- | --- |
| `w.bin` | [4096, K] | First 4,096 rows of the layer 7 query projection, or the second part of that projection for DeepSeek |
| `x.bin` | [128, K] | Input to that matrix for the first 128 positions |
| `cache.bin` | [131072, 2, 128] or [131072, 512] | K followed by V at each position, or one shared DeepSeek vector per position |
| `dec.bin` | [4, heads, width] | Last queries at prefix lengths 2,048, 8,192, 32,768 and 131,072, in that order |
| `pre.bin` | [2048, width] | The first query head at positions 0 through 2,047 |

The generators draw FP32 standard normal values with NumPy PCG64 seed
`1215550`, round them to BF16, then use the selected normalization and
projection weights. The common seed controls the input distribution. These are
operator comparisons with synthetic activations. The files contain no text
generation, expert routing or end-to-end quality measurements.

- **Qwen and GLM** use the first KV group, per-head normalization and rotary
  embeddings. GLM also uses projection biases and rotates half of each head.
- **Nemotron** uses 16 of the first KV group's 32 query heads for decoding.
  The generator computes only the sequence prefix and weight rows used here.
- **DeepSeek** uses the first eight query heads of `wq_b`. The native
  `w.fp8.bin` contains E4M3 weights and `w.scale.bin` contains one E8M0 scale
  for each 128 × 128 block. The [decoder](cross_ds/codec.py) checks the BF16
  reconstruction against an independent integer implementation. Layers 1, 31
  and 59 under `cross_ds/more` reuse the layer 7 matrix input to isolate weight
  effects. A match to the decoded checkpoint does not establish equality to
  any earlier training checkpoint.

**DeepSeek attention is a dense control.** It keeps every historical position.
The [original implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py)
uses a sliding window and compressed history at this layer. These benchmarks
omit that selection, the attention sink and the final inverse rotary transform.
Their timings and memory figures apply only to the stated workloads.
