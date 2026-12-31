# Build and test

This guide gives the setup, the build, the sanitizers and the known failures. `test/AGENTS.md` gives the kinds of tests, the lit features and Metal validation. All paths are relative to the root of the repository.

## Terms

`docs/terms.md` defines the general terms, and `AGENTS.md` the terms of this project.

- **venv**: the Python environment in `.venv/`.
- **ExternalProject**: a CMake feature that builds a separate project as one step of this build.
- **ASan and UBSan**: AddressSanitizer and UndefinedBehaviorSanitizer. The compiler adds checks for memory errors and undefined behavior to the code.

## Requirements

- **To build and run the non-GPU tests**: Git, CMake 3.20 or newer, Ninja, a C++17 compiler and Python. This also works on Linux.
  - Python can come from python.org, a package manager or pyenv. Its version is `PYTHON_VERSION` in `utils/pins.txt`, which vllm-metal supports.
  - Python runs lit (the test runner) and the Triton build.
- **For the GPU tests**: an Apple silicon Mac with the full Xcode and the Metal toolchain. Install the toolchain with `xcodebuild -downloadComponent MetalToolchain`.

lit reports a test that cannot run on a machine as unsupported, not as failed.

## Setup

`utils/setup.sh` installs LLVM, Triton and this project. Then it runs the tests.

- The versions come from `utils/pins.txt`.
- LLVM is the prebuilt LLVM that Triton's `TRITON_TAG` names in its `cmake/llvm-info.json`. The script builds no part of LLVM.
  - The script uses Triton's own copy in `~/.triton/llvm/`, or in `$TRITON_HOME/.triton/llvm/`.
  - If there is no copy, the script downloads LLVM, about 400 MB. It checks the download against the checksum in that file.
- With `--no-triton`, the script fetches only that one file of Triton.
- The first run builds Triton from source. This takes tens of minutes.
- After you change a pin, a new run updates only what changed.
- lit comes from `requirements.txt`, because Triton's LLVM does not include `llvm-lit`.

| Option | What it does |
|---|---|
| `--no-triton` | Builds without Triton. |
| `--with-vllm` | Also installs PyTorch, vLLM and vllm-metal in `.venv`, and builds the GPU error check of the vLLM platform. It needs macOS on Apple silicon and the Metal toolchain. |
| `--llvm-build DIR` | Uses your own LLVM and MLIR build. It must be from the same LLVM commit. The script reads the commit from `include/llvm/Support/VCSRevision.h`. |
| `--jobs N` | Builds Triton with N jobs at the same time. The default is `MAX_JOBS`, or else one job for each 4 GB of memory, at most 2 × the number of cores. |
| `PYTHON=<python3.13>` | An environment variable: the Python for the venv. The script stops if its version is not `PYTHON_VERSION`. |

Triton's own default, 2 × the number of cores, can use all the memory. **Tested**: it made a 16 GB Mac stop responding, and 4 jobs did not.

The script makes these folders. git ignores all of them.

```text
build/              the build of this project
deps/llvm-<hash>-<platform>-<build>/  Triton's prebuilt LLVM and MLIR, when ~/.triton/llvm has no copy
deps/triton/        Triton sources and build, at the pinned tag (about 7 GB)
deps/vllm-metal/    vllm-metal sources, at the pinned tag (--with-vllm)
.venv/              the venv: lit (requirements.txt), and, unless --no-triton, Triton
                    and the Triton backend Tritonite (both editable)
```

- To keep hours of builds, use `git clean -fdx -e deps/ -e .venv/`, not `git clean -fdx`.
- Make editors that watch files, such as VS Code and clangd, leave out `deps/`.

## Build and run the tests

After the setup, rebuild and test with `ninja -C build check-applegpu`.

To run one test, build the tools first:

```sh
ninja -C build applegpu-opt applegpu-translate
.venv/bin/lit -v build/test/Target/MSL/msl_emit.mlir
```

To build without the script, use your own LLVM and MLIR build, from the LLVM commit that Triton uses (`llvm_hash` in Triton's `cmake/llvm-info.json`). Install lit with `pip install -r requirements.txt`. Then run:

```sh
cmake -G Ninja -S . -B build \
    -DMLIR_DIR=<llvm-build>/lib/cmake/mlir \
    -DLLVM_EXTERNAL_LIT=<path to lit> \
    -DMLIR_INCLUDE_TESTS=ON
ninja -C build check-applegpu
```

- This builds without Triton support. "Triton support" below says how to add it.
- `utils/setup.sh --llvm-build <llvm-build>` does the same, and also sets up Triton, unless you give `--no-triton`.

## CMake

- Without `-DMLIR_INCLUDE_TESTS=ON`, there is no `check-applegpu` target.
- Run `cmake` again after you move files or change a `CMakeLists.txt`.
- When you remove a target, its old binary stays in `build/bin`. If that causes a problem, delete `build/` and run `cmake` again.
- `ninja -C build mlir-doc` makes the documents of the dialect from TableGen.
- The top-level `CMakeLists.txt` has a branch for monolithic LLVM builds (`LLVM_EXTERNAL_PROJECTS`). It comes from MLIR's `standalone` example. **Not tested**, and not supported.

## Triton support

- Triton support is off by default. To build the Triton plugin and run the Triton tests, add `-DAPPLEGPU_ENABLE_TRITON=ON`.
- Triton support needs a Triton build, in `deps/triton/build/*` or in the folder that `APPLEGPU_TRITON_BUILD_DIR` gives. Without one, `cmake` fails.
- When Triton support is on, the top-level `CMakeLists.txt` builds `triton-plugin/` as an ExternalProject into `build/triton-plugin/`.
  - The ninja target is `apple-triton-plugin`.
  - It uses Triton's LLVM and compiler.
  - `check-applegpu` rebuilds it.
- The Triton tests use two optional CMake cache variables:
  - `APPLEGPU_TRITON_PYTHON`: a Python that can `import triton`;
  - `APPLEGPU_TRITON_OPT`: `triton-opt` from the same Triton build.
- If you do not set them, `test/CMakeLists.txt` looks for `.venv/bin/python`, and for `triton-opt` in `APPLEGPU_TRITON_BUILD_DIR`.
- The output of `cmake` shows the paths that it found: `Triton build: '...'` and `Triton for tests: python='...' triton-opt='...' plugin='...'`. An empty path means that it found none.

To launch Triton kernels through the Triton backend, give it the plugin that the build makes, and use the venv's Python:

```sh
export TRITONITE_PLUGIN=$PWD/build/triton-plugin/libAppleTritonPlugin.dylib
.venv/bin/python my_kernel.py
```

## Python and the Triton build

- The venv uses Python 3.13, because vllm-metal needs a Python from 3.12 up to, but not including, 3.14.
- Each Triton build works with only one Python version (`build/cmake.<platform>-cpython-3.13`). So if you change the Python version, you need a new `.venv` and a full Triton rebuild.
- Keep only one build folder in `deps/triton/build/`. The tests use the first `build/*/bin/triton-opt`.

## Sanitizers

To run the tests under ASan and UBSan, build in a separate folder, `build-asan/` (git ignores it):

```sh
cmake -G Ninja -S . -B build-asan \
    -DMLIR_DIR=<llvm-build>/lib/cmake/mlir \
    -DLLVM_EXTERNAL_LIT=$PWD/.venv/bin/lit \
    -DMLIR_INCLUDE_TESTS=ON -DAPPLEGPU_ENABLE_TRITON=ON \
    -DLLVM_USE_SANITIZER="Address;Undefined"
ninja -C build-asan check-applegpu
```

- `LLVM_USE_SANITIZER` instruments our libraries, our tools, `run-grid` and the plugin. LLVM, MLIR and Triton are prebuilt, so they are not instrumented.
- lit loads the sanitizer runtime into `triton-opt` and Python with `DYLD_INSERT_LIBRARIES`. This works only on macOS.
- With Triton support, `cmake` accepts only `Address`, `Undefined` or both, on macOS. Triton must be built with the same compiler as this project.
- The first error stops the test and prints its stack.
- `ASAN_OPTIONS` and `UBSAN_OPTIONS` in the environment override the defaults in `test/lit.cfg.py`.
- ASan cannot check for leaks on Apple silicon: it rejects `detect_leaks=1`. Use `leaks --atExit -- <command>` instead.

## Known failures

- If `xcrun metal` fails, run `xcodebuild -downloadComponent MetalToolchain`. An Xcode update can remove the toolchain.
- If the MLX backend of vllm-metal fails at startup with `as_strided(): incompatible function arguments`, install the nanobind version that vllm-metal pins, and rebuild its Metal kernels. **Expected**: `utils/setup.sh --with-vllm` does both.
- If the Triton build fails with `Imported target "MLIRAnalysis" includes non-existent path` and names a `MacOSX<version>.sdk`, an Xcode update removed that SDK. The CMake cache of Triton still names it.
  - **Tested** on 2026-12-30: the update from the 27.2 SDK to 27.3 caused it. The Triton that is already installed still works.
  - **Expected**: delete `deps/triton/build` and run `utils/setup.sh` again. This builds all of Triton again.
