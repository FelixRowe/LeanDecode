# Shared-memory inference on Intel Iris Xe

The 12-bit dictionary saved between 11.7% and 18.7% of BF16 payload
bytes on this integrated GPU. It took longer in all 128 timing pairs.
This is a useful counterexample when evaluating techniques that save
traffic on a discrete GPU. The OpenCL kernels still pay to extract each
index and look up its value in global memory.

| DeepSeek test | Raw BF16 (ms) | Dictionary (ms) | Raw buffers (MiB) | Dictionary buffers (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Query projection | 0.560 | 0.834 | 12.019 | 9.769 |
| 8,192 positions | 1.049 | 2.740 | 8.773 | 7.274 |
| 32,768 positions | 5.497 | 11.616 | 35.023 | 29.024 |
| 131,072 positions | 25.720 | 52.499 | 140.023 | 116.027 |

These are device medians for the [four-model comparison](all_summary.csv).
DeepSeek uses a dense, shared K/V control and an expanded BF16 weight.
The measurement excludes the model's native window, compression,
attention sink, sparse selection and inverse output rotation. It cannot
predict a deployed model's tokens per second, savings against original FP8,
or performance on Apple silicon or DGX Spark.

## Audit the recorded data

From the repository root, the following read-only check uses standard
Python 3.9 or newer. It needs neither OpenCL nor weights.

```powershell
python -B benchmarks/cross_uma/verify.py
```

It reconciles the individual and combined records, checks interleaving,
medians, storage accounting and output hashes, and verifies the separate
memory observations. With prepared model files, add `--inputs` to compare
their SHA-256 digests against [the captured inputs](inputs.json).

## Repeat on Windows

The [recorded setup](device.json) used Windows x64, Intel Iris Xe Graphics,
driver 32.0.101.7088, OpenCL 3.0 NEO, Python 3.9 and NumPy 2.0.2. The
[driver wrapper](ocl.py) selects the first Intel GPU reporting unified
host memory and builds OpenCL C 1.2 with the system `OpenCL.dll`. It
uses a local size of 128. The host process uses logical CPU 2, idle
priority and one BLAS thread. Leave Python assertions enabled.

Use a disposable repository copy. Benchmark commands replace local CSVs,
update device descriptions and share a temporary staging file. Run each
command only after the preceding one succeeds. Follow the
[input instructions](../INPUTS.md) to populate `w.bin`, `x.bin`,
`cache.bin` and `dec.bin` in `benchmarks/cross_{qwen,glm,nem,ds}`.
Start the following sequence from the repository root. The self-test
alone needs only the software and GPU.

```powershell
Set-Location benchmarks/cross_uma
python -B selftest.py
python -B run.py
python -B memory.py
python -B run.py ds
python -B memory.py ds_
python -B verify.py --merge
python -B midmem.py all_
python -B verify.py --inputs
```

The first batch covers Qwen, GLM and Nemotron. The `ds_` files cover
DeepSeek. The merge step rebuilds `all_summary.csv`, `all_timings.csv`
and `all_memory.csv`. The separate `midmem.py` pass generates
`all_middle_memory.csv` for lengths 8,192 and 32,768. Different BLAS
implementations can change synthetic input bits. If a digest differs,
report the new inputs separately and keep the captured hashes intact.

## Protocol

- [Projection and attention](kernels.cl) compare direct reads against
  dictionary reads using the same FP32 math. The projection takes the
  first activation and 4,096 weight rows. Attention includes QK, scaled
  softmax, AV partials in groups of 256 positions and a final reduction.
  Probabilities stay in FP32 on OpenCL. Compare timings within this
  backend because other experiments may round probabilities to BF16.
- For Qwen, GLM and Nemotron, K uses shape `[128,L]` and V uses
  `[L,128]`. Four queries reuse each load. The [DeepSeek kernels](ds.cl)
  read one `[L,512]` stream as both K and V for eight heads.
- [The encoder](run.py) sorts BF16 bit patterns by descending frequency,
  then ascending code. Each 65,536-value block stores a four-byte offset
  and either an 8,192-byte dictionary with 98,304 bytes of packed indices
  or a raw block when the distinct count exceeds 4,096. The top offset bit
  selects raw storage. A kernel reads the representation in place.
  Prefixes are encoded independently before the timed run.
- [Timing records](all_timings.csv) use `L=0` for projection and
  `coded=1` for the dictionary. After warmup each case alternates order for
  eight pairs. Device time spans the first event start to the last event
  end, including gaps. Host time covers dispatch, waiting and profiling.
  Both omit compilation, host layout, encoding, buffer copies and output
  readback. Speedup divides direct time by dictionary time. The summary
  distinguishes ratios of medians from medians of paired ratios.
- The encoder checks every restored BF16 pattern. Each device run compares
  the full FP32 output byte for byte. The FP64 reference samples 64 rows
  or one full query head. The largest sampled relative L2 error was
  1.4e-6. [The synthetic check](selftest.py) exercises mixed raw and
  dictionary blocks and checks all eight shared K/V heads.
- Paired tests retain both layouts. [Isolated memory runs](all_memory.csv)
  and [intermediate lengths](all_middle_memory.csv) each allocate one
  layout in a fresh process. The process peak includes Python, mappings,
  copies and driver overhead. Do not add the Windows working set to OpenCL
  allocations on shared memory. The test uses `CL_MEM_COPY_HOST_PTR` and
  makes no zero-copy assumption.
