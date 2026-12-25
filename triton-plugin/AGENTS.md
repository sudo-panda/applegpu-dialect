# AGENTS.md for triton-plugin/

This guide adds to the `AGENTS.md` at the root of the repository. It gives the rules for the Triton plugin, the Triton backend and the vLLM platform plugin. Paths are relative to the root of the repository.

## Terms

"Terms" in `README.md` defines the plugin, the Triton backend and the platform plugin.

- **Entry point**: a name that an installed Python package registers, so that another package can find it. Triton finds backends this way, and vLLM finds platform plugins.
- **`coalesce`**: a Triton pass that gives each thread adjacent elements, so that the thread can load them together.

## How a kernel compiles

- A Triton kernel compiles fully inside Triton's process. The plugin runs these parts, in this order: Triton's passes, our lowering, our passes and the MSL emitter.
- The plugin stores the MSL and the kernel metadata on the module, as string attributes. Nothing goes from one process to another as text. Text is only for tests, debugging and other frontends.
- Use Triton's passes. Do not write them again. The passes are the TTIR and TTGIR passes in `make_ttir` and `make_ttgir` in `triton-plugin/triton_applegpu/compiler.py`. They run in Triton's process, with the target `apple:<family>` and 32 threads per warp.
- The Triton backend and the test helpers compile with the same stages. Change the passes only in `compiler.py`.
- Do not use these Triton passes:
  - NVIDIA's or AMD's `accelerate_matmul`: it fails an assertion with an Apple target;
  - pipelining: it makes asynchronous copies;
  - `prefetch`;
  - the cluster, TMA, tensor-memory and warp-specialization passes.
- Give each pointer argument `tt.divisibility = 16`. Make each unit stride a constant 1 (a constexpr). If you do not, `coalesce` gives each thread only one element.
- Print Triton IR only for tests and debugging. Use `--mlir-print-op-generic --mlir-print-local-scope --mlir-print-debuginfo`. Then tools without Triton's dialects can read the IR and print it again without changes.

## How the plugin builds and loads

- The plugin works only with the exact Triton release that it was built for. It needs a Triton that was built with `TRITON_EXT_ENABLED=1`.
- Rebuild the plugin after each Triton update. **Expected**: each update needs small fixes.
- The plugin links our `applegpu` libraries. It takes MLIR and LLVM from the process that loads it (`libtriton` or `triton-opt`). The reason: two copies of MLIR in one process break the global registries of MLIR.
- `applegpu-opt` and `applegpu-translate` never link the plugin.
