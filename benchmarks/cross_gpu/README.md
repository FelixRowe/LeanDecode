# CUDA operator experiments

Start with [pairs_fast.csv](pairs_fast.csv) for the main DeepSeek comparison.
It measures a 4096 x 1536 slice of the query projection streamed from pinned
host RAM on an RTX 3090. The 7-bit dictionary reduces host-to-device traffic.
The multiply still runs in BF16 through cuBLAS. These measurements cover one
operator at a time. They cannot predict generated tokens per second.

## Reproduce on Linux

The original runs used an RTX 3090 with 24 GiB, CUDA 11.8, driver 575.57.08,
and an sm_86 target. The runners require Bash, GNU coreutils, Python 3.9 or
later with NumPy, nvcc with a CUDA-compatible C++17 host compiler, cuBLAS,
and nvidia-smi with per-process memory reporting. Use a dedicated idle GPU
and local storage. The wrappers poll for less than 400 MiB of used VRAM,
less than 10% utilization, and no compute processes. Launches stop if the
device stays busy. CPU niceness does not limit GPU use.

Prepare the [four input sets](../INPUTS.md) first. From the repository root
the following commands check the 31 files and benchmark GPU index 0.

```bash
cd benchmarks/cross_gpu
python3 check_inputs.py ..
bash reproduce.sh .. ./new-run 0
```

Use `python3 check_inputs.py .. --strict` to require every archived SHA-256
digest. By default the checker requires every size and weight hash to match.
It warns about changes in generated activations, which can vary across BLAS
implementations. Keep the same activations for both methods in a comparison.

The first argument to the shell script is the parent of `cross_qwen`,
`cross_glm`, `cross_nem` and `cross_ds`. The second must be a new directory.
The third is the physical device index reported by nvidia-smi. For another
supported GPU, set `CUDA_ARCH` to its nvcc target. Hardware and toolchain
changes can alter both timings and floating-point reductions.

The script stages inputs with symbolic links, compiles seven executables, then
runs the sweeps serially. Fresh records land in `new-run/merged/` with the
same flat names as the archived CSV files here. The original results stay
intact. Use the scripted shapes because the kernels assume fixed dimensions,
tile alignment, and the prepared data layouts.

## Which experiment to read

| Question | Implementation | Records |
| --- | --- | --- |
| Can a 32 KiB table of BF16 mantissa products beat the same-layout FMA kernel? | [arith.cu](arith.cu), [run_arith.py](run_arith.py) | `*_arith_{raw,mem}.csv` |
| How do 12-bit dictionaries behave with weights or KV on the device or streamed from the host? | [cross.cu](cross.cu) for Qwen, GLM and Nemotron, [ds.cu](ds.cu) for DeepSeek | `{qwen,glm,nem,ds}_{raw,mem}.csv` |
| How does 7-bit coding compare with the original DeepSeek FP8 format at layer 7? | [fast.inc](fast.inc), [run_fast.py](run_fast.py) | [ds_fast_raw.csv](ds_fast_raw.csv), [ds_fast_mem.csv](ds_fast_mem.csv) |
| Does the result hold across four layers, and how much comes from frequency sorting? | [paired_fast.cu](paired_fast.cu), [pair_fast.py](pair_fast.py) | [pairs_fast.csv](pairs_fast.csv), [prepare_fast.csv](prepare_fast.csv) |

The `*_seven_*` files, `pairs.csv` and `prepare.csv` retain an earlier scalar
FP8 decoder for comparison. The main `*_fast` experiment decodes four bytes per
thread in 8 x 128 tiles specialized to width 1536. Both decode E4M3 weights
with E8M0 scales to BF16. Use the optimized decoder for speedup claims.
The BF16 multiplication table supports the finite exponent range checked in
`arith.cu` and zero. It does not implement all BF16 special values.

## Reading the tables

- `mat` multiplies X[m,d] by the transpose of W[n,d]. `gqa` decodes one
  position for m query heads over n historical positions of width d.
  `pre` runs single-head causal prefill. DeepSeek uses the same history
  vector for K and V. The dense control omits the model's sliding window,
  history compression, sparse selection and attention sink. It materializes
  scores. At more than two slabs the DeepSeek streaming path transfers the
  shared history twice, once for each multiply.
- Each `*_raw.csv` row gives per-iteration CUDA event and host wall times in
  milliseconds after warmup. `loops` records the number of iterations in that
  sample. Separate processes run each method and shape for 11 samples, or
  21 for the two 7-bit decoder sweeps. Compare the medians. To replay the
  original shuffle, the script runs the general DeepSeek matrix subset first
  and resumes its full sweep.
- Each `*_mem.csv` row describes one process. `stored_bytes` counts the
  input representation and `h2d_bytes` counts input transfers per timed
  iteration. `cuda_bytes` covers explicit device buffers including workspace.
  `smi_max_mib` is the largest of three process VRAM readings at context
  initialization, readiness and completion. Sampling can miss transient
  peaks. Host RSS and the RSS high-water mark use KiB. The 64 MiB limit on
  explicit streaming buffers excludes the CUDA context.
- The paired test uses layers 1, 7, 31 and 59 with the same generated layer-7
  inputs at m = 1, 16 and 128. It runs three warmups and 32 measured rounds.
  Each method occurs eight times in each launch position. Group by
  `(layer, m, rep)` and take the median of `native8 / rank7` time ratios.
  `first7` assigns codes in first-seen order and isolates the effect of sorting.
  `native8_only_H2D` only copies bytes. The other methods must match every
  recovered BF16 word and each FP32 output bit for identical slab boundaries.
  A single unpartitioned GEMM may round differently.
- `prepare_fast.csv` records the calculated bytes for one method and offline
  counting, sorting and packing times. The paired process shares a device
  arena. Read the independent memory records for observed RAM and VRAM.
  The encoded representation is prepared before timing. Estimate reuse by
  dividing the preprocessing time by positive per-call savings and rounding
  up. File I/O and initial FP8 expansion add further cost.
