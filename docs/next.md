[Research tree](../README.md) / Open questions

# What to test next

These branches are proposals. Each needs an implementation and a matched control before it gets a measured speedup in the tree.

| Idea | LLM stage | Candidate framework or backend | Next decision |
| --- | --- | --- | --- |
| Pack only sealed pages | KV append and decode | CUDA paged attention | Keep the active page writable. Charge packing, evictions and future reads to the same request. Compare against an online softmax path. |
| Start with the native cache | DeepSeek windowed and compressed attention | DeepSeek reference implementation | Preserve the native compression schedule, selection, positions and sink. Count the bytes that still cross PCIe before adding a codec. |
| Select a codec per tensor | MoE expert movement | TensorRT-LLM microbenchmark | Inspect scale tensors and packed FP4 symbols separately. Skip incompatible layouts. Include scratch, repacking and synchronization. |
| Keep hot experts resident | Routing and weight movement | Strata CPU/GPU offload | Replay an actual routing trace under a fixed VRAM budget. Compare cache hits, bytes per emitted token and latency tails. |
| Fuse the value lookup | Matrix multiply | CUDA, Metal or OpenCL | Decode into registers and consume values in the same tile. Compare to native matrix instructions and measure memory traffic. |
| Reuse a dictionary across tiles | Weight and KV reads | Apple silicon and DGX Spark | Measure shared DRAM bandwidth and energy on each device. The Iris Xe results cannot substitute for either. |
| Dispatch by active row count | CPU experts | Strata | Compare specialized paths at one to eight tokens per expert across compilers. Preserve fallback performance on unaffected shapes. |

## From an operator to a service

1. Pin one model revision, generation configuration and prompt set. Record model format, native attention, route frequencies, precision and cache state.
2. Fix device memory, available RAM, concurrency, power limits and the serving objective. Compare cold startup, first token and steady-state decode separately.
3. Check exact output where intended. For a changed numerical policy report errors, generated-token differences and the chosen quality metric.
4. Randomize matched runs, include failed requests and publish full records. Report median and tail latency, throughput, peak memory, transfer volume and joules or cost per successful token.
5. Promote a branch only when another reader can reproduce the result and locate a case where the technique should be disabled.
