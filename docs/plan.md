# Plan

What is built next, in order, and why. Each step ends with the check that shows it is done (*Done when*). A finished step keeps one line, the findings that later work needs, and its open points; the code, its tests and git history hold the rest. Steps are named by number elsewhere (plan step 1.15 is the fifteenth step of item 1). The rules are in [`AGENTS.md`](../AGENTS.md), the reasons in [`design-faq.md`](design-faq.md) and what works in [`supported.md`](supported.md). Keep this file up to date when a step finishes or changes.

Unless a line says otherwise, **Tested** means on an M4 with 16 GB.

1. Kernels through Triton, in this order. The goal is that vLLM's own Triton attention and fused MoE run on this backend, not only its small worker kernels, so matrix multiplication (`tt.dot`) is on the critical path.
   1. **Triton with plugins.** Done: `utils/setup.sh` builds Triton with `TRITON_EXT_ENABLED=1`. `deps/triton` takes about 7 GB, and its first build about 30 minutes.
   2. **PyTorch and vLLM in the venv.** Done: `utils/setup.sh --with-vllm`. It builds vllm-metal's C++ extensions with `/usr/bin/clang`, because a Homebrew LLVM first on `PATH` fails in `<complex>`.
   3. **`triton_to_ttgir.py`.** Done: `test/runners/triton_to_ttgir.py` runs Triton's passes for an Apple target.
   4. **`triton-plugin/`.** Done: the `#apple_tt.simdgroup_mma` layout and `apple-accelerate-matmul`.
   5. **One LLVM, and Triton as an option.** Done: Triton's prebuilt LLVM, and the CMake option `APPLEGPU_ENABLE_TRITON`.
   6. **Our code inside Triton's process.** Done: the plugin links the `applegpu` libraries and runs the MSL emitter as `apple_emit_msl`.
   7. **Fragment mapping on more chips.** `test/TritonPlugin/simdgroup_mma_hardware.metal` checks the fragments on the GPU it runs on. It passes on M4. MLX uses the same mapping on every GPU, so every Apple GPU is **Expected** to use it. *Done when* it has also passed on M1, M2, M3 and M5, and the GPU names are recorded here.
   8. **Per-thread ops in the `applegpu` dialect.** Done: the pointer type and its ops, threadgroup allocation and `simdgroup_matrix` fragments.
   9. **`convert-triton-to-applegpu`.** Done: a pass in `triton-plugin/` lowers TTGIR to per-thread IR inside Triton's process, with Triton's own analyses. No conversion yet: `tt.trans`, an early return inside an `if` whose other path goes on, and an atomic whose old value is used when several threads hold one element.
       - A `simdgroup_matrix` dot needs M, N and K to be multiples of 8. Below 8, a fragment repeats elements, and a K below 8 would count products twice.
       - Lanes and SIMD-groups that hold the same element write the same value to the same place in threadgroup memory, so this race does no harm.
       - Both kinds of dot ignore the input precision, so `tf32` dots of `f32` operands run in full `f32`. **Not tested** for `simdgroup_matrix`: the test's inputs are integers that `tf32` also holds exactly.
   10. **The emitter.** Done: it prints what steps 8 and 9 produce as MSL. `arith.maximumf` and `arith.minimumf`, `bf16` `math` (which upstream's `math-extend-to-supported-types` could compute in `f32`), and kernels with more arguments than Metal's 31 buffer slots still fail with `emitError`.
       - Apple's GPU compiler has two bugs that the emitter works around (macOS 27.2.1, Metal compiler 32023.928). A `bfloat` gets the `half`'s bits when a kernel narrows one value to both, so `arith.truncf` to `bf16` rounds with integer ops. And `half(long)` of 65505 to 65519, and of their negatives, gives infinity instead of 65504, so `i64` to `f16` converts through `float`.
       - Measured, but not checked by the tests: `simd_min` and `simd_max` skip NaN lanes in relaxed and safe math too, `gpu.subgroup_reduce` on i8 and i16 wraps in its own width, and `half(x)` of every NaN is the positive default NaN.
   11. **Vector add end to end.** Done (`test/Integration/Triton/vector_add.py`).
   12. **Kernel metadata and a Python harness.** Done: the emitter writes the kernel's ABI as JSON, and `test/runners/run_kernel.py` binds MPS tensors as the JSON says. **Tested**: Metal's own size of the threadgroup memory was at most the JSON's `threadgroup_memory_bytes`.
   13. **Matrix multiplication.** Done: Triton's matmul tutorial runs through Triton's own launch and matches `torch.matmul` within its rounding (`test/Integration/Triton/matmul_launch.py`).
       - **Tested** on 2026-12-24, time per call in bf16 against `torch.matmul`: 1024x1024x1024 takes 0.77 against 0.70 ms, and 6.0 ms with FMA dots. M = 512, N = 3072, K = 1024 takes 1.18 against 1.04 ms.
       - The block size matters most for one row: M = 1, N = 1024, K = 3072 takes 0.25 ms with 64-row blocks, 0.07 ms with blocks of 8x32x64, and 0.05 ms in PyTorch. The driver has no benchmarker, so Triton's autotuner cannot pick the blocks.
   14. **Attention.** Done: vLLM's `kernel_unified_attention`, in its 2-D and 3-D modes, matches a torch attention over the same paged KV cache (`test/Integration/Triton/unified_attention_mps.py`). Each output is within the bound that the kernel's two roundings to bf16 give; `test/runners/paged_attention.py` computes the bound.
   15. **Qwen3-0.6B through vLLM.** Done: vLLM serves `Qwen/Qwen3-0.6B` in bf16 on our own platform, the plugin `tritonite` (4.5). vllm-metal is only the baseline of the benchmarks. **Tested** (`test/Integration/Triton/vllm_qwen3.py`): of 96 greedy tokens, 94 equal the argmax of Hugging Face transformers in f32; the largest logit gap is 0.024.

       What the platform changes in vLLM, and why:
       - **Pointer tables.** vLLM fills them with `data_ptr()`, which on MPS is not a GPU address. The worker replaces `BlockTables._make_ptr_tensor` with the driver's `pointer_table` (step 17). It rejects context parallelism, whose tables vLLM fills elsewhere.
       - **Kernel warm-up.** The worker calls vLLM's `profile_run`, also with `--kv-cache-memory-bytes`, so that the sampler's kernels compile before the first request. With that flag, it then frees the heap that MPS keeps: **Tested**, 1.0 GiB of driver memory with 128 sequences and 8192 batch tokens. **Not tested**: how much of it was physical memory. **Not tested**: the encoder of image models, which it profiles too.
       - **KV-cache size.** The cache takes at most 0.8 of the memory that macOS reports as available. **Tested**: without this limit it took 8.9 GiB, and 3 of 9 servers failed with a GPU timeout. With it, 7 of 7 answered all requests. The model's maximum of 40960 tokens needs 4.4 GiB, so without `--max-model-len` vLLM can refuse to start.
       - **GPU errors.** A plain MPS event gives no error after a failed command buffer: vLLM reads token IDs that no kernel wrote, or waits forever. So the worker's `CheckedEvent` waits for completion handlers, and then reads PyTorch's stored errors. Polling the event is not enough: **Tested**, it missed a forced GPU timeout. The check must wait only for its own step: waiting for the next one, which vLLM has already queued, cost 0.4 s of the time to first token with 8 requests. **Expected**: Metal runs the handlers of one queue in order.
       - **`tl.debug_barrier`**, in the sampler's `_bias_kernel`, also fences tensor memory, which Apple GPUs lack. The conversion drops that part, as Triton's AMD backend does.
       - **Top-k and top-p** run on vLLM's PyTorch code, because the Triton kernel of vLLM 0.36.0 runs only on CUDA and AMD GPUs. **Tested**, time per call with both filters: 0.35 ms for 1 row, 2.4 ms for 8 and 13.6 ms for 32. The kernel of vLLM 0.34.0 took 0.38, 0.47 and 1.1 ms. The PyTorch code also keeps every logit that equals the k-th largest.
       - **RoPE.** The platform's `rope_kernel` gives the same bits as vLLM's PyTorch code. It does not check positions, and past the end of the RoPE cache it returns zeros. So the platform rejects a `max_model_len` above the cache's size, and only warns when the kernel is off. vLLM disables custom ops in its default compile mode, so the platform sets the mode in `apply_config_platform_defaults`, before vLLM decides this. Open: the scaled variants, which are subclasses that vLLM does not replace.
       - **RMSNorm.** The platform's `rms_norm_kernel` normalizes in one launch, alone or with the residual add. **Tested**, GPU time for 2048 tokens: the norm of the query's 16 heads takes 178 µs, against 2874 µs for vLLM's PyTorch code and 339 µs for `F.rms_norm`. In `F.rms_norm`, 26% of the elements differ from vLLM's code, by up to 0.8%. vLLM is removing the registry that it uses (`vllm.ir`); `RMSNorm.register_oot` can take its place (**Not tested**).
       - **Attention's launch sizes.** The kernel is vLLM's, unchanged. With 2 query heads per KV head, 14 of the 16 rows of vLLM's decode launch are masked, and the GPU computes them all the same. So decode launches with 8 rows, KV tiles of 32 and at most 4 segments, and long prefills with 32 rows and KV tiles of 16. **Tested**, GPU time per call:

         | requests, tokens in each | vLLM's launch | the platform's launch | vllm-metal (for vLLM 0.34) |
         |---|---|---|---|
         | decode: 1, 640 | 59 µs | 41 µs | 47 µs |
         | decode: 8, 128 | 107 µs | 69 µs | 58 µs |
         | decode: 8, 640 | 348 µs | 226 µs | 240 µs |
         | prefill: 1, 512 | 0.65 ms | 0.53 ms | 0.79 ms |
         | prefill: 1, 4096 | 35.9 ms | 28.6 ms | 34.9 ms |

         4 rows are slower than 8. The prefill launch needs new tokens for at least 4 programs of 32 rows per sequence, because below that it is often slower. The decode launch rounds a little more: its RMS error is 1.29 times that of the exact answer in bf16, against 1.23. With `VLLM_BATCH_INVARIANT=1`, a decoding request gives the same bits alone and beside a short prompt, but KV tiles of 16 would change up to 20% of the elements. Open: launches with 2 to 8 new tokens per sequence (speculative decoding), which keep vLLM's sizes.

       How fast it is, with vLLM 0.36.0 and vllm-metal v0.36.0.post1. Arm A is vllm-metal's MPS backend, arm B this platform, and arm C vllm-metal's MLX backend. `benchmarks/run_all.sh` runs everything:
       - **Tested** on 2026-12-30, five runs per arm (`benchmarks/results/m4-16gb.md`): B is about as fast as A. The median time per output token is 13.9 against 14.4 ms for one request after 512 tokens, 18.2 against 18.5 ms after 4096 tokens, and 22.1 against 22.7 ms for 8 requests. The time to first token is 0.19 s on both for 512 tokens, 2.10 against 2.21 s for 4096 tokens, and 1.10 against 1.15 s for 8 requests.
       - Only for the 4096-token prompts do the runs of B not overlap with those of A. With 8 requests, C takes less time per output token (20.7 ms), but more to the first token (1.45 s).
       - With vLLM 0.34, before the RoPE and RMSNorm kernels and the launch sizes, B took 1.15 to 1.38 times A's time per output token (`benchmarks/results/m4-16gb.md` at commit `f7a6db3`). The runs do not show how much each change gave.
       - In that older run, B's time to first token rose from 2.72 s to over 3.15 s within 8 long prompts. It now rises by about 3%. **Expected**: heat was the cause. The new run cools down before each workload, but the kernels changed too.
       - Battery power gave A 17% more time to the first token of a long prompt, so `run_all.sh` stops on battery power.

       Where the time goes, from `benchmarks/profile_step.py`. **Tested** on 2026-12-30: means of 3 rounds, in ms per decode step or per prefill. The rows under B − A add up to it, except for rounding:

         | | decode, 1 request | decode, 8 requests | prefill, 4096 tokens |
         |---|---|---|---|
         | A, wall time | 15.17 | 21.59 | 2232 |
         | B, wall time | 14.07 | 20.88 | 2087 |
         | **B − A** | **−1.10** | **−0.71** | **−145** |
         | attention, with `reduce_segments` on B | +0.21 | +0.24 | −118 |
         | PyTorch's other kernels | −0.18 | −0.45 | −15 |
         | fused RMSNorm and RoPE kernels | −0.21 | −0.15 | +1.7 |
         | matmul (the same PyTorch kernels on both arms) | −0.43 | +0.05 | +8.8 |
         | KV-cache write | −0.09 | −0.08 | −4.4 |
         | runner Triton kernels and residency dispatches | +0.03 | +0.06 | +0.2 |
         | GPU time with no shader sample | −0.03 | −0.03 | −0.4 |
         | GPU idle | −0.34 | +0.44 | −36 |
         | tracing (the plain wall time minus the light trace's) | −0.06 | −0.79 | +17 |

       - B is faster in each round of each case, but only the prefill's rounds do not overlap. The decode columns are noisy: with 1 request, A's matmul varied by 3.1 ms, and the medians give a gap of 0.71 ms.
       - Matmul is the largest part: 13.1 of B's 14.8 ms of GPU time per decode step with 1 request, 14.6 of 22.4 ms with 8, and 1165 of 2112 ms per prefill.
       - B launches 233 Triton kernels per decode step, at about 19 µs of CPU time each. This saves no wall time while the GPU is the limit.

       Memory does not grow while the platform serves. **Tested** on 2026-12-25 with 500 requests after a warm-up (`benchmarks/serve_memory.py`): the bytes in use and Python's blocks grow no faster than on A, and the MPS memory took one step of 2 MiB that went back.
       - Triton never frees a compiled module, about 6 KB for each compile. The steady state compiles nothing.
       - RSS and the physical footprint are poor measures: RSS leaves out the MPS buffers, and both fall when macOS takes memory back.
       - A GPU timeout stopped one run while another checkout ran GPU tests and swap was almost full. **Not tested**: whether a busy GPU alone causes it.
   16. **Fused MoE**: `vllm/model_executor/layers/fused_moe/fused_moe.py`. One dot in a K loop, from 16×128·128×64 to 128×64·64×128 with the default configurations. *Done when* it matches a torch reference MoE layer for the default configurations.
   17. **vLLM's worker kernels**: loops and early returns, `tt.reduce`, pointer tables (`tt.int_to_ptr`) and integer atomics. *Done when* each matches the torch replacement vllm-metal uses for it. Done so far: bool tensors, pointer tables, atomics, layout conversions of pointers, and the kernels that `supported.md` lists.
       - Open: an early return inside an `if` whose other path goes on. **Expected** to be rare: 18 of the 230 `@triton.jit` functions of vLLM 0.34.0 that return early have one, `_copy_mamba_state_block` and `_philox_gumbel_kernel` among the worker kernels.
       - Memory order. `torch.mps.compile_shader` compiles Metal 4.0, which has only the `memory_order_seq_cst` fence; acquire and release fences need Metal 4.1. So each order gets that fence, on each side of a barrier. **Not tested**: a litmus test of the order on the GPU.
       - MSL's other limits: `atomic_ulong` has only maxima and minima that return nothing, in device memory; there is no `atomic_long`; a threadgroup `atomic_float` needs Metal 4.1.
       - Residency. Metal requires `useResource:` or `useHeap:` for each buffer that a kernel reaches through an address, and `torch.mps.compile_shader` gives no access to the encoder. **Tested** (`test/Integration/Triton/pointer_table_residency_launch.py`): a write through a table into a new heap was lost, with no error. So before each launch that takes a table, the launcher dispatches `residency_kernel` with the table's tensors in the same compute encoder, 30 tensors at a time. A dispatch with an empty body, or one in an earlier command buffer, is not enough for Metal's shader validation. The extra dispatch costs 2.6 µs of CPU time.
       - Ordering. **Tested** (`pointer_table_ordering_launch.py`): each read through a table saw every earlier write. **Not tested**: why Metal orders accesses through a table without that dispatch, since its rules do not promise it.

   Do this performance work only when measurements on steps 13–16 show a loss:
   - Software pipelining: prefetch the next loop iteration into registers. It is a plugin pass after `combine_tensor_select_and_if`, where Triton's own pipelining runs.
   - Load `simdgroup_matrix` operands from threadgroup memory with `simdgroup_load`, instead of `local_load` and `from_thread_elements`.
   - Do `ttg.convert_layout` with shuffles inside a SIMD-group. Or use `simdgroup_barrier` when the conversion stays inside each SIMD-group (`isCvtDimSync` on warp).
   - Print `arith.truncf` to `bf16` as MSL's `bfloat(x)`, instead of about ten integer operations. Do this only in kernels that never narrow the same value to `half`, or once Apple fixes the compiler bug in step 10.

   Gaps to fix when a kernel needs them:
   - The emitter has no casts between floats and i8 or i16.
   - The emitter does integer arithmetic only on 32-bit and 64-bit types. So expanded i8 and i16 reductions do not print.
   - The emitter cannot shuffle `bf16` values, because MSL has no shuffle for `bfloat`.
   - `tt.reduce` and `ttg.local_alloc` of pointers have no conversion, because an `!applegpu.ptr` cannot point to a pointer.
   - No pass checks threadgroup memory against the limit of the GPU family, and `include/applegpu/Hardware.h` has no such limit. **Tested**: an oversized array compiles and links. Then the pipeline creation fails with `XPC_ERROR_CONNECTION_INTERRUPTED`.

   Not planned as steps yet, but not to be forgotten:
   - Math mode for compiling MSL: `xcrun metal` and `MTLCompileOptions` default to `fast`, which assumes there are no NaNs or infinities. Choose `relaxed` (keeps both) or `safe` for Triton kernels, and test NaN inputs on the GPU.
   - Quantized dots: fp8 and int8 inputs, as in vLLM's fp8 KV caches and its w8a8 and w8a16 MoE kernels. Until then they stay FMA dots. Upcast them to half for `simdgroup_matrix`, which holds every fp8 and int8 value exactly; mixed inputs upcast the narrower side. int8 also needs an exact int32 accumulation, because f32 holds integers exactly only up to 2^24.
   - M5: Metal 4 tensor operations (`matmul2d`) with their own opaque `cooperative_tensor` layout, beside `simdgroup_matrix`. Check which input types they accept (int8, and whether fp8).
   - fp16 accumulators: `simdgroup_matrix<half>` can accumulate in half; add it if a kernel needs it.
2. Test tiers, using lit features so each machine reports what it cannot run as unsupported:
   - Tier 1, no requirements and no Triton: per-thread `applegpu` IR through `applegpu-opt` and `applegpu-translate`, checked with FileCheck, including saved outputs of `convert-triton-to-applegpu` as fixtures.
   - Tier 2, `triton`: Triton kernels through Triton's passes and the plugin, checked with FileCheck and compared with the tier 1 fixtures, to catch Triton upgrades.
   - Tier 3, Metal toolchain and GPU: the end-to-end run.
   - Metal's validation. Done: `lit -D applegpu_metal_validation=shader` or `=api` runs the tests under it. The two do not run together, because the API validation then counts a kernel's threadgroup memory twice. PyTorch's own `mmul_kernel_a16_bfloat_bfloat_float` reports a read just past the end of a buffer.
     - PyTorch gives an empty tensor no `MTLBuffer`, which API validation rejects. So the driver binds a placeholder for one, and `make_resident` skips it.
   - Sanitizers. Done: a build with `LLVM_USE_SANITIZER="Address;Undefined"`, as `docs/build-and-test.md` shows. **Tested** on 2026-12-25: all tests passed with no report.
3. CI: GitHub-hosted runners for as much as possible. LLVM is Triton's prebuilt download, so CI builds no LLVM.
   - Tier 1. Done: `.github/workflows/ci.yml` runs `utils/setup.sh --no-triton` on Linux and macOS for each push to `main` and each pull request. The GPU tests are off there (`-D applegpu_gpu=0`). **Expected**: the virtual GPU of a hosted runner cannot run them correctly.
   - Tier 2: Linux also runs the tests with Triton. The Triton build is cached, keyed by `utils/pins.txt`.
   - Tier 3: GPU runs happen on contributors' Macs. Later, a script (`utils/report-gpu-tests.sh`) runs tier 3 on a clean tree, posts the results as a PR comment and sets a `gpu-e2e` commit status that branch protection requires.
4. Plug and play: let Triton, or any package that builds for Metal, use the backend without building it.
   - Contract: MSL or `.metallib` out, from Triton kernels in Triton's process or from our IR as text, plus a JSON metadata file per kernel. Launchers read the metadata instead of hard-coding the ABI.
   - Order:
     1. Kernel ABI and metadata: a short doc. The compiler already writes the JSON (step 1.12).
     2. `applegpu-compile`, for frontends other than Triton: `applegpu-compile in.mlir -o k.metallib --emit-metadata k.json` (also `--emit=msl`). It runs the registered `applegpu-pipeline` and then the emitter.
     3. Runtime library in `runtime/`: Objective-C++ with a C interface (`applegpu_load`, `applegpu_launch`, ...) driven by the metadata. `run-grid` becomes a thin wrapper around it; `mlir-runner` uses it later.
     4. `tritonite`, a Python package registered under Triton's `triton.backends` entry points. Done in `triton-plugin/tritonite/`. Still to do: a benchmarker for Triton's autotuner, and shipping the plugin library built for the matching Triton release (4.6) instead of the path in `TRITONITE_PLUGIN`.
     5. vLLM integration, in `tritonite` through entry points. Done for dense models (`test/Integration/Triton/vllm_qwen3.py`).
        - The `triton.backends` entry `cpu` (`tritonite/inactive_cpu/`) is never active. It exists because vLLM's macOS wheel is a `+cpu` build, which turns Triton off unless a backend named `cpu` exists.
        - Still to do: the MoE backend. vLLM selects no MoE kernel on an out-of-tree platform; select the Triton one. The fused path also calls C++ ops that the macOS wheel lacks (`moe_align_block_size`, `moe_sum`, `silu_and_mul`); replace them with Triton or torch code.
     6. CMake `install()`/export for `find_package(AppleGPU)`, then wheels (`applegpu` with the tool and runtime dylib, `tritonite` with the plugin, which contains our dialect code) built on GitHub's macOS runners.
   - Size: `applegpu-opt` is 14 MB, 6.3 MB stripped and 2.1 MB gzipped. Strip release binaries.
   - Packaging LLVM build: configure with `-DLLVM_ENABLE_ZSTD=OFF`, since a build may link Homebrew's `libzstd`, which a packaged binary cannot rely on. Check with `otool -L` that release binaries link only system libraries.
   - `torch.mps.compile_shader` passes a Python int as 8 bytes and a float as 4 bytes, so a launcher must give `arg_casts` for `int32`, `fp16` and `bf16`. **Tested**: without its cast, an fp16 scalar of 1.5 read as 0.
5. Target: vLLM on Apple silicon, on our own vLLM platform (4.5).
   - Versions: vllm-metal v0.36.0.post1 tracks vLLM 0.36.0; it needs Python `>=3.12,<3.14`, torch `2.16.0.dev20261130` (nightly) and `mlx==0.32.5`. PyTorch deletes a nightly after about 60 days, and `utils/setup.sh --with-vllm` then fails until `VLLM_METAL_TAG` moves.
   - Triton version: stay on v3.9.0. vLLM 0.36.0 pins torch 2.14.0, which requires Triton `~=3.8.0` on Linux, but on macOS torch does not depend on Triton. Do not go back to 3.8: the plugin interfaces for out-of-tree layouts first appear in 3.9.
   - Kernels with `tt.dot` in vLLM 0.34.0: `kernel_unified_attention` and `fused_moe_kernel` (steps 1.14 and 1.16). Not compiled yet: fp8 and int8 KV caches, quantized MoE variants (w8a8, w8a16, GPTQ/AWQ) and the tensor-descriptor paths (CUDA and XPU only).
   - Operations of the 68 worker kernels of vLLM 0.34.0 that few of them use: `tt.atomic_rmw` (3), `scf.while` (2), `tt.int_to_ptr` (2), and one each of `tt.scan`, `tt.bitcast` and `tt.call`. No `tt.dot`.
   - Related projects: `triton-msl` (community, built on Triton 3.7.0) and triton-ext PR #127 in `triton-lang` (a minimal Apple GPU backend). Both are Triton-only backends; this project is an MLIR dialect and backend usable by any frontend.
6. Later project, after fused MoE runs (step 1.16): a Metal tile IR, a stable, documented tile-level IR for Apple GPUs, in the spirit of NVIDIA's CUDA Tile IR (`cuda_tile`).
   - Why: Apple has no tile-level compiler, so Metal kernels are written by hand. A stable tile IR would be a target for frontends other than Triton (a Python tile DSL, Julia, MLX custom kernels, or `cuda_tile` programs), and they would depend on a spec we control instead of on Triton's internals.
   - How: a thin front layer over the Triton path, not a second layout engine. Tile IR is lowered to Triton's tile level, and then takes the same path as a Triton kernel. Triton kernels keep going straight from TTGIR. On M5, tile matmuls can map to Metal 4's `matmul2d`.
   - Its loads and stores work on whole tiles, so they carry a mask and a padding value, as CUDA Tile IR's and Triton's do.
   - Open question: this layering makes the tile IR depend on Triton's passes, while the design rules keep users without Triton untouched by Triton. Either the tile IR ships as part of the optional Triton support, or it needs its own layout engine (the expensive option).
   - First experiment: read `cuda_tile` IR and map its ops onto Triton's tile level, to see how much fits directly.
