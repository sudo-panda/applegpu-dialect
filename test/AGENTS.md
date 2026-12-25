# AGENTS.md for test/

This guide adds to the `AGENTS.md` at the root of the repository. It tells you how the tests are organized and how lit runs them. Paths are relative to the root of the repository.

## Terms

- **lit and FileCheck**: LLVM's test runner, and its tool that compares output with expected text.
- **Lit feature**: a name that lit sets when a tool is available. A test that needs a missing feature is reported as unsupported.
- **Lit substitution**: a name such as `%triton_opt` that lit replaces with a command or a path in a test.
- **API validation**: Metal's checks of the calls that a program makes to Metal on the CPU.
- **Shader validation**: Metal's checks of each memory access that a kernel makes on the GPU.
- **CI** (continuous integration): GitHub Actions builds and tests each push to `main` and each pull request.

## Folders

- A test folder with a capital letter mirrors a layer of the code. A folder with a lowercase name holds helpers, not tests.
- `test/Integration/Inputs/` holds files that only other tests run.
- The `--show-dialects` check is in `test/Dialect/AppleGPU/commandline.mlir`. The name comes from upstream's `mlir/test/mlir-opt/commandline.mlir`.
- lit runs `.mlir` files. The Triton test folders also run `.py` files, and `test/TritonPlugin/` also runs `.metal` files.

## Kinds of tests

- Tests use only `FileCheck` and `not` from the LLVM tools. The reason: Triton's LLVM does not include `count` or `lit`. lit comes from `requirements.txt`.
- When lit has the `metal` feature, the tests in `test/Target/MSL/` also compile the output of the emitter with `xcrun metal`.
- `test/Integration/` runs kernels on the GPU:
  1. `applegpu-translate` prints the MSL.
  2. `xcrun metal` and `metallib` compile it.
  3. `%run_grid` runs it.
  4. FileCheck or `diff` checks the output.
- Some tests in `test/Integration/Triton/` use `test/runners/run_kernel.py` instead. It runs the kernel on MPS tensors and compares the results with torch.
  - These tests need the lit feature `mps`.
- Tests whose names end in `_launch.py` launch kernels through Triton itself, with the Triton backend.
  - They need the lit feature `triton-applegpu`.
  - They give the backend the plugin in the environment variable `APPLEGPU_TRITON_PLUGIN`.
- lit puts `test/runners/` and `triton-plugin/` on `PYTHONPATH` for the Triton tests. So they import the `triton_applegpu` of their own checkout, not the installed one.

## Tests that need a GPU or Triton

- `test/Integration/` needs the full Xcode, the Metal toolchain and a GPU. It runs only when lit has the feature `gpu`. Without it, lit reports these tests as unsupported, not as failed.
- `lit -D applegpu_gpu=0` turns off `gpu`. `test/gpu_support.mlir` checks this.
- CI gives `-D applegpu_gpu=0`. **Expected**: the virtual GPU of a hosted macOS runner cannot run the GPU tests.
- When Triton support is off, lit lists no tests in `test/Triton`, `test/TritonPlugin` or `test/Integration/Triton`.
- `test/triton_support.mlir` checks both cases with `lit --show-tests`. `lit -D applegpu_enable_triton=0` (or `=1`) overrides the setting of the build.
- Without the Triton Python and `triton-opt`, lit reports the Triton tests as unsupported. "Triton support" in `docs/build-and-test.md` says how the build finds them.
- With them, `test/Triton/plugin_extend_with.py` fails if Triton was built without `TRITON_EXT_ENABLED=1`.

## Lit features

| Feature | lit sets it when |
|---|---|
| `metal` | the Metal toolchain works |
| `gpu` | the Metal toolchain works, and lit has no `-D applegpu_gpu=0` |
| `triton` | Triton support is on, and the Triton Python and `triton-opt` work |
| `apple-triton-plugin` | the build has the Triton plugin |
| `triton-applegpu` | the Triton Python finds the entry point of the Triton backend |
| `vllm` | the Triton Python can find `vllm` |
| `mps` | the Triton Python has PyTorch, and PyTorch's MPS backend works |
| `vllm-applegpu` | the Triton Python finds the entry point of the vLLM platform plugin |
| `qwen3-0.6b` | Hugging Face's cache has the weights of `Qwen/Qwen3-0.6B` |

Lit substitutions for the Triton tests: `%triton_python`, `%triton_opt`, `%triton_tensor_layout`, `%triton_to_ttgir`, `%apple_triton_plugin` and `%vllm_dir`.

## Metal validation

`lit -D applegpu_metal_validation=shader` runs every test under shader validation. `=api` runs them under API validation instead.

- Shader validation drops each invalid write, and each invalid read gives 0.
- A shader validation report from one of our kernels fails its test. `test/lit_metal_validation.py` finds the reports in the stderr that lit captures.
- Reports from PyTorch's own kernels do not fail a test. `TORCH_KERNELS` in that file lists them by name.
- lit never sees the reports of a RUN line that redirects stderr.
- An API validation error stops the process, so its test fails.
- Do not turn on both kinds of validation in one run.
  - Under shader validation, the API validation counts twice the threadgroup memory of a kernel.
  - **Tested** on 2026-12-25 on an M4: it then rejects `kernel_unified_attention`, which uses 20 KB of the 32 KB limit.
- `test/metal_validation.mlir` checks the parameter on a kernel that reads past the end of a buffer.
- To give the parameter to `check-applegpu`, put it in `LIT_OPTS`, as "Everyday commands" in the root `AGENTS.md` shows.
