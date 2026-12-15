# Adding an experiment

Organize each proposal as **idea → LLM operation → backend and implementation → measured outcome**. Start with a short question a reader could disprove. Keep untested ideas in [open questions](docs/next.md).

1. Name the exact operation, checkpoint revision, tensor layout, dimensions, cache state and device. Explain how activations were produced and which model behavior was omitted.
2. Choose the fastest applicable baseline you can validate. Hold input values and numerical policy fixed. Include the native storage format as a control when studying offload.
3. Preserve the code, input hashes, raw runs, order of execution and environment. Separate preprocessing from recurring costs. Record host memory, device allocations and transfer bytes where possible. Label unavailable measurements.
4. Check output agreement before reporting time. Document reduction differences, exceptions, guards and fallback behavior. Include at least one adverse case if the method has a restricted domain.
5. Put the implementation and its replay instructions under `benchmarks/`. Add evidence to [tools/report.py](tools/report.py) or a self-contained summary script. Add the stage and leaves in [tools/tree.py](tools/tree.py). Every leaf should point to code and data.
6. Run the commands below from the root. Commit the generated diagram, tables and Markdown with the source. Include the tests that you ran and any hardware you could not access.

```sh
python tools/report.py
python tools/tree.py
python benchmarks/cross_cpu/verify.py
python benchmarks/cross_uma/verify.py
python -m unittest discover -s tests
```

Use English for public text and keep generated weights, cached inputs, executables, machine identifiers, credentials and private prompts out of Git. Use a clean copy when replaying a benchmark that overwrites local CSV files. Describe changes to upstream frameworks as experiments or proposals until their actual integration has been verified.
