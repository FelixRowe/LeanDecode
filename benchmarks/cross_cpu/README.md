# Single-thread CPU experiments

Can a smaller read or a table lookup repay its extra instructions on one core?
On a Core i7-1165G7, direct computation won the median of each tested case.
The dictionary reduced storage, which can still matter for capacity.

| Comparison | Cases | Pairs per case | Range of paired speedups |
| --- | ---: | ---: | ---: |
| [BF16 vs 12-bit values](summary.csv) | 24 | 6 | 0.153 to 0.710x |
| [Direct FMA vs mantissa products](mant_summary.csv) | 24 | 6 | 0.057 to 0.175x |
| [Scaled FP8 vs 7-bit values](seven_summary.csv) | 2 | 12 | 0.635 to 0.789x |

Each speedup is the median of baseline wall time divided by candidate wall
time within each round. A value below one means the candidate took longer.
For example, the DeepSeek projection at M=1 took 1.435 ms in scaled FP8
and 2.276 ms with the 7-bit format. Its stored weight shrank from 6,291,840
to 5,796,592 bytes. The 12-bit representation expands this same weight
to 9,461,784 bytes. The choice of baseline matters.

## Read the results without the hardware

From the repository root, run this read-only audit with Python 3.9 or newer.
It checks timings, interleaving, storage and output hashes in the CSV records.

```powershell
python -B benchmarks/cross_cpu/verify.py
```

## Repeat on Windows

The captured run used Windows x64, Python 3.9 and TDM-GCC 10.3 with
`g++` on PATH. The runners build C++17 using `-march=native` and require
FMA, AVX-512F/BW/VL and AVX-512 VBMI2. They pin one thread to logical
CPU 4 and use below-normal priority. That processor must be available.
The scripts use the Python standard library after input preparation.
Leave assertions enabled.

Use a disposable copy of the repository. Each run replaces CSV rows in
its own directory and uses a shared temporary file. Run commands in
sequence. Prepare the [model slices](../INPUTS.md) first. The three
benchmark commands below start from the repository root.

```powershell
Set-Location benchmarks/cross_cpu
python -B run.py --build nem qwen glm ds
python -B mant.py --build nem qwen glm ds
python -B seven.py --build
python -B verify.py
```

For just DeepSeek, pass `ds` to the first two scripts. The other models'
archived rows will remain in the CSVs. Keep fresh measurements separate
from archived data when reporting. The mantissa test uses the direct hashes
in `memory.csv` from the first run. Without `--build`, `seven.py` only
recalculates its summary from the existing timing and block files.

The input folders `../cross_{nem,qwen,glm,ds}` hold little-endian BF16
`w.bin`, `x.bin`, `cache.bin` and `dec.bin`. The scaled FP8 experiment
also reads `../cross_ds/w.fp8.bin` and `../cross_ds/w.scale.bin`.
The C++ drivers include [the same softmax](../large_attn/sm.inc).
Use the Python entry points with these known input layouts. The C++
executables expect the specific shapes and argument combinations they supply.

## What each test measures

- [Cross-model dictionary](cross.cpp) ranks exact BF16 bit patterns by
  frequency, breaking ties by numeric code. Each 4 MiB raw block stores
  4,095 entries, one escape code, counts and padding. The byte count is
  `1.5 * elements + 8200 * blocks + 2 * escapes`. A masked gather reads
  dictionary entries, and masked expand loads supply the original bits for
  exceptions. Key and value exceptions use separate streams. Computation
  uses the same FP32 FMA and reduction order as the direct path.
- [Mantissa products](mant.cpp) keep BF16 inputs and add a 32 KiB table
  of 128 by 128 two-byte entries. The kernel combines a gathered product
  with the sign and exponent before FP32 addition. The self-test covers
  every pair of mantissas and signed zeros. Guards restrict nonzero inputs
  to normal values and biased exponent sums to 128 through 380. These
  results do not cover arbitrary IEEE special values.
- [Seven-bit dictionary](seven.cpp) compares against the released E4M3
  bytes with E8M0 scales for the DeepSeek layer-7 query projection.
  Each 1,024-row slab stores 127 frequent BF16 codes and one escape.
  Both methods decode 256 values at a time before identical FP32 math.
  They check every weight against the expanded reference and every output
  against the direct computation. This test reports format bytes only.
  [The first run](seven_first/seven_summary.csv) had high wall-clock
  variability. The primary table uses the repeat. Both runs show higher
  median thread cycles with the dictionary.

The matrices have 4,096 output rows and M of 1 or 16. The attention
controls process one query at lengths 2,048 through 131,072. Qwen and
Nemotron use 16 heads and GLM uses 12, all with width 128 and one KV
head. DeepSeek uses eight heads with a shared 512-value K/V vector per
position. The test reads every position and rounds probabilities to BF16.
It omits DeepSeek's native window, compression and sparse selection.
All cases use synthetic activations. None measures token throughput.

## Reading the files

The prefixes `mant_` and `seven_` identify the follow-ups. Timing files
contain alternating runs after warmup, including decoding and computation
but excluding preprocessing, I/O and validation. Compare thread cycles
when scheduling noise affects wall time. The `paired_direct_over_*` and
`paired_fp8_over_index7` columns report speedups. Reverse-order columns
report candidate cost relative to baseline.

Block files separate packing time and metadata. Memory files use fresh
processes per layout and include Windows runtime overhead. Peak working
set and private commit are distinct measurements. For the DeepSeek
131,072-position case, peak working set fell from 135.54 to 103.79 MiB
while median wall time rose from 42.00 to 136.14 ms. Separate medians
need not reproduce the median of paired ratios.
