# Terms

The general terms of this project. `AGENTS.md` and the guides define the terms that only they use.

- **MLIR**: a framework in LLVM that builds compilers from reusable parts.
- **Dialect**: a named set of MLIR operations and types, for example `arith` or `gpu`.
- **IR** (intermediate representation): the program as the compiler holds it, between the input and the output.
- **Pass**: one step of the compiler that reads IR and changes it.
- **Lower**: to change IR into a form that is closer to the hardware.
- **Kernel**: a function that runs on the GPU, in many threads at the same time.
- **Per-thread IR**: IR that says what one GPU thread does.
- **Frontend**: a source of kernels for this project, for example Triton.
- **Backend**: the part of a compiler that makes code for one kind of hardware.
- **Emitter**: code that prints lowered IR as text in another language.
- **MSL** (Metal Shading Language): Apple's C++-based language for GPU programs.
- **AIR**: the LLVM-based IR that Apple's Metal compiler makes from MSL.
- **Upstream**: the official LLVM, MLIR or Triton code, without our changes.
- **TableGen**: an LLVM tool that makes C++ code and documents from `.td` files.
- **Triton**: a Python language for GPU kernels, and its compiler.
- **TTIR and TTGIR**: Triton's IR before and after Triton gives each tensor a layout.
- **Layout**: the rule that says which thread holds which element of a tensor.
- **Plugin**: our library in `triton-plugin/`, which Triton loads when it runs.
- **Triton backend**: Tritonite, the Python package `tritonite` in `triton-plugin/`. Through it, Triton compiles and launches kernels for Apple GPUs.
- **Platform plugin**: a package that tells vLLM how to run models on one kind of hardware.
- **SIMD-group**: 32 threads that run the same instruction together. Triton calls it a warp.
- **Threadgroup**: a group of threads that share fast threadgroup memory. Triton calls it a program.
- **`simdgroup_matrix`**: an MSL type for an 8x8 matrix that one SIMD-group holds and multiplies.
- **Fragment**: the part of a `simdgroup_matrix` that one thread holds.
- **Unified memory**: the CPU and the GPU use the same memory.
- **Command buffer**: a list of GPU work that Metal sends to the GPU as one unit.
- **MPS**: PyTorch's backend for Apple GPUs. Its stream is the queue of GPU work that PyTorch uses.
