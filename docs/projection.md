[Research tree](../README.md) / Rank frequent values / Query projection

# How much does sorting buy?

On the four DeepSeek-V4-Pro slices, ranking values by frequency made the 7-bit path **1.016–1.027×** as fast as assigning codes in encounter order. Relative to the optimized FP8 path the **whole technique** reached **1.072–1.086×**. Assigning the full gain to sorting would overstate its contribution.

## What gets sorted

Consider a row of values `[B, A, B, C, B]`. With space for just one frequent symbol, B gets the short code and A and C go into a literal stream. The indices stay in the same positions. No matrix row, column, token or channel moves.

The [CUDA implementation](../benchmarks/cross_gpu/fast.inc) works on the exact BF16 bit patterns obtained by expanding the checkpoint's FP8 weights and scales. It ranks the values in each 1,024-row slab, uses 127 short codes, and reserves code 127 for a literal. Each group of 256 entries has a four-byte offset. A warp finds the literal's position using a ballot mask and a population count. Decoding recovers the BF16 values before cuBLAS performs the multiplication.

### Byte budget for layer 7

The slice has 4,096 × 1,536 values. FP8 with one E8M0 scale per 128 × 128 block takes 6,291,840 bytes. The slice expands to 275 distinct BF16 bit patterns. A fixed 7-bit index alone could only represent 128 values.

| Component | Bytes |
| --- | ---: |
| 7-bit indices | 5,505,024 |
| Group offsets | 98,304 |
| Four dictionaries | 1,024 |
| 96,117 BF16 literals | 192,234 |
| Padding | 6 |
| **Total** | **5,796,592** |

First-seen assignment produced 161,251 literals. Ranking reduced the total payload by **7.87% against FP8**. The dictionary is lossless relative to the decoded checkpoint. It does not recover precision lost before publication.

## Does that translate into lower latency?

[Four-way paired experiment](../benchmarks/cross_gpu/paired_fast.cu) · [raw timing](../benchmarks/cross_gpu/pairs_fast.csv) · [setup costs](../benchmarks/cross_gpu/prepare_fast.csv) · [all 12 results](../results/deepseek_pairs.csv)

The operation is `X[M,1536] @ W[4096,1536].T`. We used the same seeded layer-7 inputs for all four sets of weights, with M equal to 1, 16 or 128. The device reads four slabs from pinned RAM with double buffering. Times below are CUDA event medians in milliseconds for M = 1. The ratios use the median of per-round ratios, so rounded columns may give a slightly different answer.

| Layer, zero-based | FP8 copy only | FP8 + GEMM | First-seen + GEMM | Ranked + GEMM | FP8 / ranked |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.52501 | 0.54208 | 0.51378 | 0.50290 | 1.077× |
| 7 | 0.52437 | 0.53970 | 0.51138 | 0.50306 | 1.072× |
| 31 | 0.52480 | 0.53755 | 0.51291 | 0.50192 | 1.075× |
| 59 | 0.52547 | 0.54387 | 0.51378 | 0.50094 | 1.086× |

Each method appeared in each launch position eight times per shape. The ranked path beat FP8 in 384/384 device pairs and 383/384 wall-clock pairs. Repeated measurements share one host and one GPU. Treat these counts as a check on consistency within this experiment.

**Why the baseline matters.** The first FP8 decoder took 0.07168 ms for the resident layer-7 M = 1 case. Decoding four values per thread reduced that to 0.04693 ms. Ranked 7-bit took 0.05052 ms. Optimizing the control reversed the conclusion for resident weights. This RTX 3090 path expands FP8 to BF16 and uses cuBLAS. A GPU with native FP8 instructions needs a fresh comparison.

We verified the decoded BF16 words and the FP32 outputs bit for bit against the same slab layout. Comparing a split calculation to one unsplit GEMM can change floating-point reduction order.

## Does packing also save memory?

Independent processes at layer 7, M = 1, in MiB. [Memory records](../benchmarks/cross_gpu/ds_fast_mem.csv) include the workspace. The paired timing process instead shares an arena.

| Placement | Explicit CUDA buffers | Sampled process VRAM | Peak host RSS |
| --- | ---: | ---: | ---: |
| Streamed, FP8 → 7-bit | 10.02 → 9.80 | 280 → 278 | 234.20 → 233.62 |
| Resident, FP8 → 7-bit | 13.02 → 12.55 | 282 → 282 | 234.11 → 233.48 |

The input shrinks more than the device working set because both schemes need decoding buffers. At layer 7 and M = 1, setup alone cost 12.32 ms. The [break-even calculator](cost.md) puts that in the context of repeated loads.

## Related branch · 12-bit BF16 weights

[CUDA](../benchmarks/cross_gpu/cross.cu) assigns up to 4,095 BF16 values per slab, with a reserved escape and exact exceptions. The benchmark keeps the same GEMM and changes the read path. Across 16 matrix shapes it reached 1.268–1.312× when streamed and 0.193–0.649× when resident. The four-model sweep uses expanded BF16 throughout. For the DeepSeek slice, 12-bit storage would take 9,469,952 bytes against the published FP8 payload of 6,291,840 bytes. The stronger FP8 control above is the relevant comparison for deployment.

On [one i7 core](../benchmarks/cross_cpu/README.md) the 7-bit approach took 2.276 ms against 1.435 ms for FP8 at M = 1. On [Iris Xe](../benchmarks/cross_uma/README.md) all four 12-bit matrix cases also slowed down. Both illustrate why the transfer boundary belongs in the experiment description.
