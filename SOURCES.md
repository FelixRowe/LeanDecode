# Sources and scope

## Implementations

- [Strata](https://github.com/Niko1221/Strata/tree/53f58154dc32c889d34be7ccd2a0985fc4fa97c7) supplied the baseline for [Fixed40](benchmarks/fixed40/README.md). That directory carries the [Strata MIT notice](benchmarks/fixed40/LICENSE). The [upstream proposal](https://github.com/Niko1221/Strata/pull/9781) includes later integration work. The archived performance controls use the pinned baseline.
- [TensorRT-LLM proposal at commit 6ce3c23](https://github.com/NVIDIA/TensorRT-LLM/pull/24044/commits/6ce3c23dc0ee357700f7df188989c29b4e8926e6) is the source of [moeWeightTransferBenchmark.cu](benchmarks/expert_transfer/moeWeightTransferBenchmark.cu). Its original NVIDIA copyright and [Apache 2.0 text](benchmarks/expert_transfer/LICENSE.Apache-2.0) are retained. The standalone CMake harness is specific to this repository.
- [cuBLAS](https://developer.nvidia.com/cublas), [Google Benchmark](https://github.com/google/benchmark), OpenCL, the CUDA toolkit and the compilers are external dependencies. No vendor library binaries are bundled.

## Model material

The [four-model manifest guide](benchmarks/INPUTS.md) lists checkpoint sources and revisions. Additional manifests accompany the [three DeepSeek expert samples](benchmarks/expert_transfer/README.md). The [Fixed40 downloader](benchmarks/fixed40/fetch_experts.py) pins a Qwen3.8-Flash-Next GGUF revision. Model weights and activations are excluded. Review the applicable model terms at each source before obtaining or redistributing weights.

## Repository scope

This independent project documents experiments and upstream proposals. References to hardware vendors and frameworks identify the systems under study. Upstream licenses apply to their respective files. No additional project-wide license is granted here.
