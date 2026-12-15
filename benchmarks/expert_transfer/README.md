# Lossless MoE weight transfers

Can a smaller host-to-device transfer pay for the GPU work to reconstruct an
expert weight tensor? On one RTX 3090 the two FP8 samples took about 6% less
device time after prepacking. The packed FP4 sample took the raw copy path.
None of these measurements include expert routing, matrix multiplication
or generation.

The [CUDA source](moeWeightTransferBenchmark.cu) matches the benchmark proposed
in [TensorRT-LLM PR #24044](https://github.com/NVIDIA/TensorRT-LLM/pull/24044).
It retains its [Apache 2.0 license](LICENSE.Apache-2.0). This directory adds
a standalone CMake entry point, [boundary tests](boundary.cu), pinned data
manifests and an independent NumPy reference.

## What ran

Each sample is the stored gate projection of layer 7, expert 0. The scale
tensor stays separate and is excluded from both times and transfer sizes.
The links below pin the original checkpoint revisions. V4 Pro and V4 Pro Base
have different weights. A comparison between them cannot isolate the effect
of changing precision.

| Checkpoint | Format | Raw bytes | Bytes sent | Copy (µs) | PackOrCopy (µs) | Host packing attempt (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [DeepSeek-V4-Pro-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-Base/tree/98730c030fbdbaca4950788280a35c4642b208a9) | E4M3 | 22,020,096 | 19,932,124 | 1,788.14 | 1,680.39 | 46.38 |
| [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/tree/e815299b0bcbac849fa540c768ef21845365c9eb) | E4M3 | 14,680,064 | 13,280,584 | 1,193.79 | 1,121.02 | 30.51 |
| [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/b5968e9190ef611bbf34a7229255be88a0e937c1) | Packed FP4 | 11,010,048 | 11,010,048 | 896.53 | 896.59 | 5.75 |

[Summary with buffer sizes and controls](../../results/expert_transfers.csv)
· [Raw Google Benchmark records](raw/)

The reported values are medians of nine randomly interleaved repetitions,
each with 27 iterations, on an RTX 3090 with CUDA 12.6, GCC 10.5 and Google
Benchmark 1.8.3. The original build used CMake 3.30.5 and CUDA C++20 through
the TensorRT-LLM microbenchmark target in an isolated parent project.
The standalone CMake build below has yet to be tested on a CUDA host.

## Cost and correctness

- **Copy** transfers the original bytes directly from pinned memory.
  **PackOrCopy** tries a frequency dictionary on the host before timing.
  Each of the 127 most frequent bytes gets a 7-bit index. Index 127
  introduces a literal byte. One dictionary covers the whole tensor.
  One warp restores each group of up to 256 bytes, masking the final stores.
  The benchmark compares all output bytes against the source before timing.
- The encoded length is `128 + 228 * ceil(raw_bytes / 256) + literal_count`.
  Each group needs a four-byte offset and 224 bytes of codes. The V4 Pro
  sample had 2,900,515 literals, making the proposed format 12,706,467 bytes.
  The packer rejected it and transferred the original 11,010,048 bytes.
  Bytes containing pairs of FP4 weights are indivisible symbols here.
- CUDA events time the copy and any decoding kernel on one stream.
  File reads, host packing, pinned staging, allocations and the correctness
  check fall outside the interval. At these median savings, recovering just
  the initial packing cost takes **431** transfers for V4 Pro Base and
  **420** for V3. A single transfer loses time overall.
- A packed transfer reserves the full output **plus** a scratch buffer the
  size of the transmitted payload. For V4 Pro Base this takes 40.01 MiB of
  explicit GPU buffers versus 21 MiB for the copy. These counters exclude
  the CUDA context and host allocations. No peak process RAM was recorded
  for this experiment. Fallback uses only the raw destination buffer.

## Verify on CPU

From a fresh repository checkout, use Python 3.9 or later with NumPy and
Requests. The first two commands after entering the directory are offline.
The controls use one byte that must fall back and a 6,241-byte input whose
partial final group contains literal bytes.

```bash
cd benchmarks/expert_transfer
python3 verify.py --controls
python3 download.py --plan
python3 download.py
python3 verify.py
```

The downloader requests 48,407,296 bytes in six slices via the
[shared range reader](../inputs.py). It checks the three manifests
([v4base](v4base.json), [v3](v3.json), [v4](v4.json)) and
[SHA-256 digests](inputs.sha256). Existing mismatched files cause an error.
Use a single tag such as `python3 download.py v4` and `python3 verify.py v4`
to limit work. For cached inputs use `python3 verify.py --input-dir DIR`.
The verifier reconstructs packed bytes on CPU, checks every weight and scale
hash, and compares the selected format and buffer counts with the recorded
CUDA runs. It never fetches files.

## Run on a CUDA host

Use a free GPU. The following commands assume a Linux shell, a CUDA C++20
toolchain and an installed Google Benchmark CMake package. Set
`CMAKE_PREFIX_PATH` if the package is outside the default search path.
Run from the same directory as above. Adjust the GPU index and architecture
for the host. The tests and synthetic benchmark do not need model inputs.

```bash
export CUDA_VISIBLE_DEVICES=0
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure

set -e
mkdir -p local-results
run_case() {
    local name=$1
    shift
    ./build/moeWeightTransferBenchmark "$@" \
        --benchmark_min_time=27x --benchmark_repetitions=9 \
        --benchmark_enable_random_interleaving=true \
        --benchmark_out="local-results/result_$name.json" --benchmark_out_format=json
}
run_case synthetic
for tag in v4base v3 v4; do
    run_case "$tag" "--weights=$tag.bin"
done
```

The built-in skewed control must shrink, while uniformly distributed bytes
must trigger fallback. The boundary harness exercises 523 cases covering
all final-group lengths, including guard bytes around decoded output. The
two tiny archived controls use one repetition of three iterations and
serve only as correctness checks. For custom trials, pass a contiguous
binary weight payload of 1 byte to 1 GiB to `--weights=FILE`. Compare
`real_time` in microseconds and inspect `h2d_bytes`, `device_bytes`,
`pack_ms` and the fallback label together.
