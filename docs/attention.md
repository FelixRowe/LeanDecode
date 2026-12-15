[Research tree](../README.md) / Pack BF16 values / Dense attention

# When does compressing the KV cache help?

For the DeepSeek-shaped 128K control, streaming compressed history took **16.570 ms**. Keeping plain BF16 in device memory took **0.517 ms**. The compressed stream wins against the 21.944 ms uncompressed stream only when an offload is necessary. Keeping reusable pages on the GPU is the first option to test.

## The operation

We start after the queries, keys and values have been generated. A single decode step computes scaled QKᵀ, softmax and the weighted sum of V. CUDA uses BF16 probabilities and explicit scores. The OpenCL experiment uses FP32 probabilities. Compare formats within one backend. Context lengths are exact powers of two.

The [general CUDA implementation](../benchmarks/cross_gpu/cross.cu) streams K and V in separate passes. The [DeepSeek control](../benchmarks/cross_gpu/ds.cu) uses one historical vector for both. For long histories the second pass transfers that data again. At 131,072 positions this moves **256 MiB → 192.5 MiB** across PCIe for an uncompressed history that occupies 128 MiB. An online softmax implementation could change the number of passes.

Each CUDA slab holds up to 4 MiB of raw values. It encodes frequent BF16 words with 12-bit indices and preserves exceptional words exactly. Two input buffers let a copy overlap decoding and computation. The experiment forces streaming on a 24 GiB RTX 3090 to simulate limited device capacity.

## Decode, streamed history

Speedups compare BF16 time to 12-bit time for the same shape, using independent process medians. The final column gives the actual 128K latencies. [Full data](../results/operators.csv) · [DeepSeek timing rows](../benchmarks/cross_gpu/ds_raw.csv)

| Control | 2,048 | 8,192 | 32,768 | 131,072 | BF16 → packed, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 | 1.161× | 1.265× | 1.305× | 1.320× | 5.501 → 4.168 |
| GLM-4.5 | 1.040× | 1.096× | 1.131× | 1.136× | 5.503 → 4.845 |
| Nemotron 3 Ultra | 1.180× | 1.262× | 1.299× | 1.314× | 5.502 → 4.187 |
| DeepSeek-V4-Pro dense control | 1.195× | 1.223× | 1.321× | 1.324× | 21.944 → 16.570 |

These workloads use different head counts and dimensions. The table compares each row with itself. The model names identify the weight sources.

## DeepSeek-shaped control, 131,072 positions

| Placement | BF16 → packed latency | Explicit CUDA buffers | Sampled process VRAM | Peak host RSS |
| --- | ---: | ---: | ---: | ---: |
| Streamed | 21.944 → 16.570 ms | 18.02 → 20.04 MiB | 288 → 290 MiB | 351.04 → 320.95 MiB |
| Resident | 0.517 → 1.471 ms | 138.02 → 110.27 MiB | 408 → 380 MiB | 346.19 → 321.12 MiB |

Streaming needs additional device scratch for decoded values. Resident storage saves device memory at a latency cost. [Raw memory records](../benchmarks/cross_gpu/ds_mem.csv) sample VRAM three times, so short-lived peaks can go unseen.

### Why the production model can behave differently

The [pinned configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/config.json) and [reference code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py) use a local window and compressed history in layer 7. Under the 128K allocation used for this illustration, 128 local slots plus 1,024 compressed entries would require about **1.125 MiB** for the main 512-wide BF16 cache alone. That estimate excludes the compressor state and other allocations.

Our dense control keeps all 131,072 positions. It omits history compression, sparse selection, the attention sink and output inverse RoPE. The 1.324× result cannot predict native attention speed. There is no comparison with a production fused attention kernel.

## Prefill and online writes

The single-head causal prefill cases at 512 and 2,048 positions all slowed down with resident dictionaries. The 128K measurements cover one decode step over an existing prefix. They exclude generating, packing and appending the prefix.

Across four models a 128K prefix took roughly 53–166 ms to encode on the host. A realistic next experiment would keep the open page uncompressed and encode each completed page once. Charge page creation, eviction and decoding to the request that caused them. [Next experiments](next.md)
