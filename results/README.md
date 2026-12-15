[Research tree](../README.md) / Evidence

# Read and rebuild the measurements

These records come from operator experiments on December 14–15, 2026. A row compares two methods within one workload. It does not estimate tokens per second. All memory quantities labeled MiB use 1,048,576 bytes per MiB.

| File | What one row means | Raw inputs |
| --- | --- | --- |
| [operators.csv](operators.csv) | One of 184 backend, format and shape combinations | [CUDA](../benchmarks/cross_gpu/), [CPU](../benchmarks/cross_cpu/), [OpenCL](../benchmarks/cross_uma/) |
| [deepseek_pairs.csv](deepseek_pairs.csv) | One layer and M value with 32 interleaved rounds across four methods | [1,536 timings](../benchmarks/cross_gpu/pairs_fast.csv), [preparations](../benchmarks/cross_gpu/prepare_fast.csv) |
| [expert_transfers.csv](expert_transfers.csv) | One tensor or control comparing raw copy with adaptive packing | [Google Benchmark JSON](../benchmarks/expert_transfer/raw/) |
| [Fixed40 speed.csv](../benchmarks/fixed40/data/speed.csv) | One CPU, layer, workload and cache state, with 24 trials grouped into 12 process blocks | [Four-arm timings](../benchmarks/fixed40/data/) |

## Reading an operator row

- `mat` means `X[M,K] @ W[N,K].T`. `gqa` denotes a dense single-token decode control, including the shared-vector DeepSeek variant. `pre` denotes one-head causal prefill. For decode the dimensions are query heads, history length and head width. For prefill they are query length, key length and width.
- `product_lut` compares mantissa lookup with the same-layout FMA kernel. `stream_12` and `resident_12` compare 12-bit BF16 dictionaries with uncompressed BF16. `stream_7` and `resident_7` use the optimized scaled FP8 control. `dict_12` and `dict_7` identify CPU or shared-memory experiments. The cross-model 12-bit sweep starts from BF16 even when a smaller checkpoint format exists.
- `baseline_ms` and `candidate_ms` are medians. CUDA and OpenCL use device events. CPU uses wall time. `ratio_of_medians` divides the two medians. Where rounds are paired the tree uses `median_paired_ratio`, the median of the per-round ratios. These statistics can differ. Blank fields indicate unavailable or inapplicable measurements.
- `storage_MiB` measures the represented payload. `h2d_MiB` measures bytes copied across the host-to-device link per invocation. `device_buffers_MiB` includes explicit allocations, workspace and decode buffers. `sampled_vram_MiB` is the largest of three process readings. A transient peak could be higher.
- `peak_ram_MiB` is the host process high-water RSS on Linux or peak working set on Windows. `ready_ram_MiB` is a snapshot. The OpenCL device and host can share physical pages. Adding those two counters would double-count memory.
- `offline_encode_ms` covers recorded preparation work outside the timed operator. For the product lookup there is no payload encoding. The extra 32 KiB table is not part of payload storage.

## Paired query projections

`native_B` counts the published FP8 codes and scales. `rank7_B` and `first7_B` include codes, dictionary, offsets, exceptions and alignment. `paired_speedup` and `wall_paired_speedup` compare the optimized FP8 control with ranked coding. `vs_first` isolates frequency ordering. `vs_transfer` compares the copy-only control with the full ranked path. `amort_calls` estimates how many reuses cover one encoding pass. It is blank when there is no positive time saving.

The controlled CUDA runs verify restored words and identical FP32 outputs at the same partition boundaries. Splitting a GEMM can change accumulation order. The maximum recorded relative L2 error against the unpartitioned control in the resident 12-bit sweep was approximately 1.17 × 10⁻⁵.

## Rebuild without a GPU

From the repository root, omit `--check` to regenerate the tracked summaries and diagram. The tree reads the summaries, so always regenerate them first.

```sh
python tools/report.py --check
python tools/tree.py --check
python benchmarks/cross_cpu/verify.py
python benchmarks/cross_uma/verify.py
python -m unittest discover -s tests
```

To compare a new complete GPU run without touching published results, use a separate output directory. The resulting operator table still includes the archived CPU and OpenCL records. The expert-transfer table reads its own JSON archive.

```sh
python tools/report.py --gpu-dir benchmarks/cross_gpu/new-run/merged --out local-results
```

The independent [Fixed40 replay](../benchmarks/fixed40/README.md) computes its table with `python stats.py` from that benchmark directory. Recomputing summary statistics cannot reproduce hardware timings or substitute for a new inference run.
