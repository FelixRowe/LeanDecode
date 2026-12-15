# Fixed40 measurements for Strata S2 Q2_0 CPU experts

This is a CPU microbenchmark of [Strata 53f58154](https://github.com/Niko1221/Strata/tree/53f58154dc32c889d34be7ccd2a0985fc4fa97c7) and the patches archived here. See the [upstream proposal](https://github.com/Niko1221/Strata/pull/9781). It measures eight experts per call. End-to-end generation speed, GPU overlap, memory saturation at high core counts and real routing remain unmeasured.

## Results

Median milliseconds for all eight experts after flushing the weights. Lower is better. Ratios use unrounded medians. [Full results](data/speed.csv) include warm runs, individual batch sizes, paired variability and the cost of disabling the feature at runtime.

| CPU / compiler | Layer | Pool workload | Original | v1 | v2 | Original / v2 |
|---|---:|---|---:|---:|---:|---:|
| Xeon Gold 6338 / Linux GCC 9.4 | 0 | S1 | 1.994 | 1.273 | 0.852 | 2.34× |
| Xeon Gold 6338 / Linux GCC 9.4 | 16 | S1 | 2.040 | 1.261 | 0.865 | 2.36× |
| Xeon Gold 6338 / Linux GCC 9.4 | 0 | M0 | 2.557 | 1.933 | 1.304 | 1.96× |
| Xeon Gold 6338 / Linux GCC 9.4 | 16 | M0 | 2.567 | 1.930 | 1.303 | 1.97× |
| i7-1165G7 / Windows MSVC 19.36 | 0 | S1 | 2.042 | 1.775 | 1.550 | 1.32× |
| i7-1165G7 / Windows MSVC 19.36 | 16 | S1 | 2.950 | 2.296 | 2.115 | 1.39× |
| i7-1165G7 / Windows MSVC 19.36 | 0 | M0 | 2.927 | 2.110 | 2.467 | 1.19× |
| i7-1165G7 / Windows MSVC 19.36 | 16 | M0 | 3.736 | 3.171 | 2.908 | 1.28× |

Windows results varied. On layer 0, M1 regressed from 1.955 to 2.074 ms versus the original. S1 beat v1 in 7 of 12 Windows process groups on layer 0 and 6 of 12 on layer 16. Xeon S1 beat v1 in all 12 groups on both layers. The compiled-in runtime-off variant also cost 6.3% versus original on Xeon S1 layer 0. The final CMake option defaults to OFF. [GCC object hashes](data/guard_linux.txt) and [MSVC code sections and relocations](data/guard_windows.txt) matched the original with the build option off and the timed kernel with it on.

## What changed

The baseline selects the unpack path inside the block loop. v1 specializes 40-block gate/up rows for 1, 2 and 4 tokens. v2 also handles 3 tokens and the 10-block down projection. It reuses the VBMI unpack and VNNI integer dot, retains the FP32 accumulation order and masks the final two blocks of down. It requires the planar S2 layout, 2560/640 dimensions and compatible AVX-512 hardware. Compile with `-DSTRATA_BUILD_Q2_FIXED40=ON` and set `STRATA_Q2_FIXED40=1` before launch to opt in. Use a separate default build for baseline comparisons.

### Nemotron scope

Only Qwen3.8-Flash-Next planar weights enter this benchmark. Separate Nemotron projection tests used existing GGUF kernels and did not exercise Fixed40. These measurements give no speed estimate for Nemotron, native GGUF rows, IQ quantization or GPU experts.

## Measurement and checks

The [pinned Q2_0 shard](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/ed59f92082b1e93c0e96d60a8b11aab089b52f09/Q2_0) supplied layer 0 experts 0–7 and layer 16 experts 400–407. Inputs are seeded synthetic activations shared across experts. Layer 16 used fresh seeds and a separate set of weights. The harness times expert computation including the second quantization. Input preparation, warm-up, cache flush, I/O, validation and routing are outside the timer.

- F1 uses the single-threaded complete expert entry. S1 uses Strata's two-worker run_split with one token per expert. M1–M4 use run_split_multi with 1–4 tokens per expert. M0 uses 1, 2, 1, 3, 1, 4, 2, 1. The host handles coordination and intermediate quantization. Linux used nice 18 and three logical CPUs on one NUMA node.
- Each process group runs orig, v1, v2 and off in a balanced order, with two trials per configuration. The off arm uses the v2 binary with the runtime flag unset. Each median spans 24 trials in 12 process groups. Paired estimates use the median ratio within each group, then the median over groups. The 95% descriptive intervals resample groups 5,000 times.
- [Xeon layer 0](data/xeon_perf.csv), [Xeon layer 16](data/xeon16_perf.csv), [Windows layer 0](data/ms_perf.csv) and [Windows layer 16](data/ms16_perf.csv) contain individual times in microseconds. Cold=1 flushes weights after warm-up. Each matching .txt file records the common SHA-256 of the byte-compared outputs per group.
- Each platform matched 17,448,960 FP32 positions per arm across the two samples. Reuse across experts means these counts include correlated outputs. Cross-platform output hashes can differ. [One scalar discrepancy](data/scalar404.txt) at layer 16 expert 404 came from a rounding boundary shared by all three implementations. [Separate MinGW checks](data/guarded_i7.json) include a deliberately broken tail mask. An earlier candidate crashed in the native GGUF control on MinGW GCC 10.3. The archived kernel forces the affected unpack helper inline on MinGW GCC. The failure did not recur in 12 fresh starts of the corrected build.

## Replay

Run `python stats.py` here with Python 3.9+ to regenerate `build/speed.csv` offline. To replay the kernel measurements, use a clean local checkout of the exact upstream commit linked above. The two fetch scripts require NumPy and requests and fetch only the specified byte ranges. No weights or binaries are included.

On Linux, run from this directory with a fresh build directory and source paths without spaces. Use a host with AVX-512F/BW/DQ/VL, VBMI, VNNI, F16C and FMA. Adjust CPU numbers for your machine.

```sh
REPO=/path/to/Strata
python3 prepare.py "$REPO"
python3 fetch_experts.py
python3 get_extra.py
bash build.sh "$REPO/engine"
STRATA_Q2_FIXED40=1 build/expert_multi_test
nice -n 18 taskset -c 12-14 python3 compare.py experts.bin local
nice -n 18 taskset -c 12-14 python3 compare.py layer16.bin local16
python3 stats.py build/local_perf.csv build/local16_perf.csv
```

On Windows, start with a fresh build directory. Use an x64 Native Tools Command Prompt with CMake and Ninja. Run `python prepare.py C:\path\to\Strata --windows`, the same two fetch scripts, then `build.cmd`. Run the same compare and stats commands with Python, omitting nice and taskset.

The replay scripts reconstruct v1, the timed inner kernel and the guarded variant from three independent diffs against the same original file. They verify each source hash. The layer 0 replay uses the inner v2 kernel. Layer 16 uses the guarded build. Only [the guarded patch](strata-q2-fixed40-v2.patch) contains the CMake option. Do not stack these diffs. The archived data describe this specific revision. Re-run after changes to the source, toolchain or workload.

## Integration checks

The proposed change adds CTest registration and a tail regression to the guarded kernel. The SHA-256 of the LF-normalized `expert.cpp` matches the guarded source in [prepare.py](prepare.py). The new test puts NaNs in unused scale and correction slots of a separate row-split scratch buffer. A temporary mutation that widened the last mask from `0x000f` to `0xffff` failed 40 comparisons with the feature enabled. The unchanged paths for 5–8 tokens still passed.

[Build ON](data/ctest-ON.txt) and [build OFF](data/ctest-OFF.txt) record MSVC Release CTest and parity output with local paths removed. Each sample file stores one layer of eight experts. Local layer 0, indices 0–7, map to the original layer 0 experts 0–7 in `experts.bin` and layer 16 experts 400–407 in `layer16.bin`. These checks exercise CPU experts only.
