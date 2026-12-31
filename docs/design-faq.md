# Design FAQ

Short answers to "why is it done this way?". The rules are in [`AGENTS.md`](../AGENTS.md) and the plan in [`plan.md`](plan.md).

## Goal and scope

**Why an MLIR dialect for Apple GPUs at all?**
Upstream MLIR has dialects for NVIDIA, AMD and Intel GPUs but none for Apple's. Its only route to Apple GPUs goes through SPIR-V, which cannot express SIMD-group reductions or `simdgroup_matrix`.

**Why not just write a Triton backend?**
Triton is the first frontend, not the only one. Independence from Triton lets standard MLIR GPU code use the backend too, and keeps Triton's frequent internal changes out of the core.

**Why is vLLM the target?**
The goal is an LLM running through Triton on a Mac GPU. vLLM is the most popular framework built on Triton kernels. Ollama, LM Studio, llama.cpp and MLX do not use Triton.

**Why not build a tile IR like NVIDIA's CUDA Tile IR first?**
Apple's compiler only takes per-thread MSL, so a Metal tile IR needs a layout engine in front of it. Triton's passes are that engine. So the Triton path comes first, and the tile IR later sits on top of it.

**Why must attention and MoE run through Triton, not only vLLM's small kernels?**
They are where the computation is. Otherwise Triton would only run bookkeeping.

**Why is Qwen3-0.6B the first whole model?**
It is vllm-metal's own reference model for its MPS backend, it is dense, and it loads in seconds on a 16 GB Mac. Larger Qwen3 models use the same kernels at larger shapes.

**What does the comparison with vllm-metal measure?**
vLLM's own Triton kernels on this backend, against vllm-metal's hand-written Metal and torch code. Both run vLLM's PyTorch model code on MPS. Both also have their own kernels for RoPE and RMSNorm, so the results compare more than attention.

**Why our own vLLM platform instead of vllm-metal's?**
vllm-metal's platform always picks its own attention, so our kernels would run only after patches to it. Ours is small: a platform class, a worker, and vLLM's own GPU model runner. It adds two Triton kernels, for RMSNorm and RoPE, because vLLM has none for them.

**Why a Triton kernel for RMSNorm, when PyTorch has `F.rms_norm` on MPS?**
- In bf16, about a quarter of the elements of `F.rms_norm` differ from vLLM's code, by up to 0.8%. The kernel rounds where vLLM's code rounds.
- `F.rms_norm` does not add the residual, which half of the norms in Qwen3 need.
- It takes about twice the GPU time on the query and the key of a long prompt. `docs/plan.md` has the measurements.

**Why is `rope_kernel` not the MPS version of vLLM's `_C.rotary_embedding`?**
That would replace the platform's own class, but each call takes 2.3 µs more CPU time, and serving shows no difference.

**Why vLLM's GPU model runner, and not its CPU runner?**
The GPU runner prepares the inputs and samples with vLLM's own Triton kernels. The CPU runner does that in torch and numpy. The cost: the GPU runner names CUDA streams and events, which the worker maps to PyTorch's MPS versions.

**Why does the platform change the tile sizes of vLLM's attention?**
vLLM picks them for NVIDIA GPUs, and has none for Apple's. In a decode step, most rows of its 16-row tile are masked, but the GPU still computes them. The platform changes only the launch, so the kernel stays vLLM's own. vLLM has no setting for these sizes, so the platform puts a stand-in in front of the kernel.

## Output format

**Why MSL and not AIR?**
MSL is documented, and Apple's compiler validates and optimizes it. It reaches everything we need, including M5's tensor operations. AIR is undocumented.

**Then why is AIR still planned?**
As a learning exercise, not for speed. MSL stays the default and the reference for AIR output.

**Why do emitters make no decisions?**
Decisions made in passes can be tested with FileCheck, and every output format shares them.

**Why does an emitter fail with `emitError` instead of printing its best guess?**
A guess gives kernels that compile and return wrong answers, the hardest kind of bug to find on a GPU.

**Why does the MSL emitter print integers as unsigned types?**
`arith` arithmetic wraps on overflow. In MSL, overflow of a signed type is undefined, and unsigned arithmetic wraps. Operations that read an integer as signed reinterpret its bits with `as_type<int>`. Upstream's `arith-to-emitc` does the same.

## Triton boundary

**Is Triton required?**
No. It is a CMake option, off by default. Without it, the only trace of Triton is the LLVM version.

**Why use Triton's LLVM?**
So that our code can run inside Triton's process and use its analyses directly. With two LLVMs, everything Triton knows would have to be copied or exported as text. Its prebuilt download also saves building LLVM.

**Why not stay on our own, newer LLVM?**
It cost a parser for Triton's text and a copy of about 4,700 lines of Triton code. Our code needs two include changes to build on newer LLVMs, so moving back stays cheap.

**Why not build Triton against a newer LLVM instead?**
Triton supports only the LLVM it pins. Any other means patching Triton.

**Why is the Triton lowering in the plugin and not in `applegpu-opt`?**
It needs Triton's IR and analyses, which exist only in Triton's process.

**Why read TTGIR instead of TTIR?**
TTGIR carries Triton's layout decisions. From TTIR, we would have to make them all again.

**Why reuse Triton's passes instead of writing our own?**
They are mature and tested; contiguity analysis, coalescing and layout propagation alone are about 4,000 lines. All of Triton's target-independent passes run unchanged with an Apple target.

**Why are some of Triton's passes left out?**
They target hardware that Apple GPUs lack: clusters, TMA, tensor memory, warp specialization and async copies. Only matrix multiplication and software pipelining need Apple versions.

**Why put the Apple matmul pass in a Triton plugin?**
Attention needs the matrix layout to flow through softmax, reductions and loops. Triton's layout propagation does that for any layout that implements its interfaces, and a plugin can provide one. Copying that code would mean keeping about 10,000 lines in sync.

**What does the plugin cost?**
Triton must be built with `TRITON_EXT_ENABLED=1`, and the plugin must be rebuilt, mostly with small fixes, for every Triton release.

**Why must the plugin not contain its own copy of MLIR?**
MLIR keeps global registries of dialects, passes and options. A second copy in one process registers everything twice and crashes. So the plugin takes MLIR from the process that loads it. It links only upstream code that Triton's process lacks (`SubgroupReduceLowering` and the CFG-to-SCF lift), with hidden symbols.

**Does anything cross as text?**
Not when compiling a Triton kernel: the plugin hands back the MSL as a string attribute on the module. Text is for tests, debugging and other frontends.

**Why is Triton IR printed with `--mlir-print-op-generic --mlir-print-local-scope --mlir-print-debuginfo`?**
So that tools without Triton's dialects read it and print it back unchanged. Without `--mlir-print-local-scope`, a `#ttg.slice` refers to its parent layout through an alias, which such a tool drops.

**Why not patch Triton?**
A patched Triton is a fork to maintain forever. The plugin interface exists so that out-of-tree backends do not need one.

**Why is the Triton backend in `triton-plugin/`?**
It is the Python side of the plugin: it loads the plugin and runs its passes. A wheel will ship both together.

**Why does the Triton backend use the front-end settings of CUDA's sm80?**
Triton's front end needs these settings from a backend, and our passes and tests were checked with sm80's. Apple settings come when a kernel needs them.

**Why compile Triton kernels in Triton's process instead of calling a compiler?**
It needs no subprocess, no parsing and no separate compiler. It saves about 10 to 20 ms per kernel on the first compile.

## Layouts and lowering

**Why lower from Triton's layouts straight to per-thread code?**
Triton's layouts already are the tile level, where its passes and our plugin make every performance decision. A tile level of our own would repeat them.

**Why one lowering pass instead of several stages?**
Intel's Triton backend removed its staged lowering once the single-step path matched its performance.

**Why a pointer type of our own?**
Triton computes on pointers, which matches MSL's `device` pointer arithmetic. `memref` would force a base plus index form that Triton kernels do not have. The emitter supports both.

**Why does each element of a tensor become its own value after the lowering?**
A thread's elements are usually not contiguous after reductions, dots or layout conversions, so one vector per tensor would need constant reshuffling. Triton's own LLVM lowering does the same. Contiguous elements still load and store together, as one `float4` access.

**Why do `applegpu.load` and `applegpu.store` have no mask?**
For one thread, a mask is one condition on one access, which `scf.if` already expresses. Masks with a padding value belong to tile-level IRs.

**Why are barriers, shuffles and SIMD-group reductions upstream `gpu` ops, not `applegpu` ones?**
Upstream has them, other frontends produce them, and NVIDIA's and AMD's MLIR paths use them. They are broader than MSL, so upstream passes expand what they can, and the emitter reports the rest with `emitError`.

**Why one threadgroup buffer per kernel, read through pointer casts?**
Triton's allocation gives buffers whose lifetimes do not overlap the same bytes, and Apple GPUs allow only 32 KB per threadgroup. An MSL array has one element type, so `applegpu.addptr` and `applegpu.ptr_cast` give each buffer its own type at its offset. Such an access costs the same as one through a typed array.

**Why are elements in threadgroup memory not swizzled?**
Triton's NVIDIA lowering swizzles against NVIDIA's bank conflicts. Ours keeps each element at its flattened position. Swizzling is added if measurements show conflicts.

**Why do layout conversions within a SIMD-group go through threadgroup memory?**
It is one path, which every conversion that moves elements between threads exercises. So our scratch-size function gives these conversions threadgroup memory, where Triton's gives none. Shuffles are added if measurements show a cost.

**Why do pointers go through threadgroup memory as 64-bit integers?**
An `!applegpu.ptr` cannot point to a pointer. A 64-bit address needs only the two casts that pointer tables already use, and Triton's LLVM lowering does the same. The cost is 8 bytes for each element.

**Why does the lowering lift early returns to `scf.if` before it converts the kernel?**
MSL has no `goto`, so the emitter needs `scf`. Lifting the `tt.func` first means that Triton's analyses and our patterns see only the `scf.if` that they already handle. The pinned LLVM's `lift-cf-to-scf` pass lifts only `func.func`, so the lowering calls `transformCFGToSCF` itself.

**Why is the `simdgroup_matrix` fragment layout treated as known, not opaque?**
It was measured on the GPU: each lane holds two adjacent elements of one row, in a pattern that is a Triton linear layout. MLX relies on the same mapping on every chip generation. So attention's softmax can work on the fragments in registers.

**Why is M5's matrix layout handled separately?**
Apple defines the fragment layout of Metal 4's tensor operations as opaque and device specific. `simdgroup_matrix` remains the path that works on every chip.

**What happens to fp8 and int8 dots?**
They stay plain FMA dots: correct, but slow. The plan is to upcast them to half for `simdgroup_matrix`, which holds every fp8 and int8 value exactly.

**Why split float atomics in the lowering?**
Triton has no target information for Apple GPUs, so `coalesce` widens float atomic adds to several elements per thread. Metal atomics work on one element.

**Why do atomics with acquire or release order get barriers and sequentially consistent fences?**
MSL's atomic functions take only the relaxed order, so the order comes from `atomic_thread_fence`. Metal 4.0, which `torch.mps.compile_shader` compiles, has only the sequentially consistent fence. It is stronger than each order Triton asks for.

Triton's order covers the whole program, so a barrier joins its threads before a release and after an acquire, as in Triton's other backends. MSL's barrier orders memory only within the threadgroup, and the specification does not say if a fence in one thread orders what the barrier passed to it. So a fence goes on each side of the barrier.

**Why does only one thread update an element that several threads hold?**
If each of them did the atomic, the update would happen several times. Triton's NVIDIA backend does the same.

**Why is software pipelining deferred?**
Triton's relies on asynchronous copies, which Metal does not have. Apple GPUs hide memory latency by running many SIMD-groups at once. An Apple version is added only if measurements show a loss.

**Why put hardware facts in one table keyed by GPU family?**
`bfloat` support, 64-bit atomics, matrix units and the best tile sizes differ across generations. One table keeps the differences out of the passes.

## Running kernels

**Why does the emitter print the kernel metadata, and not a pass?**
Each argument's buffer slot is its position: a fixed rule, not a decision. One function gives the slots to the MSL signature and the JSON, so the two cannot disagree. A pass will set the layout when a kernel needs more than Metal's 31 buffer slots, or when a measurement shows a launch cost.

**Why launch on PyTorch's MPS stream without copies?**
The CPU and the GPU share memory. For vLLM's many small kernels, the cost is in dispatching, copying and waiting.

**Why load kernels through `torch.mps` from Python instead of a libtorch C++ extension?**
Both run at the same speed. An extension must be rebuilt for every torch version, and vllm-metal pins a nightly torch.

**Why test kernels through a Python harness and not only `run-grid`?**
Attention and MoE need fp16 and bf16 tensors, block tables and a reference result. The harness uses the launch path that vLLM uses, and needs no Xcode.

**Why does our Triton launcher take tensors instead of `data_ptr()`?**
On MPS, `data_ptr()` loses the `MTLBuffer` that a Metal kernel needs. The tensor still has it, with the byte offset.

**Why do pointer tables hold Metal GPU addresses?**
Some of vLLM's kernels read tensors through a table of their addresses. With GPU addresses, those kernels run unchanged, and the worker needs no copy of vLLM's logic in torch code.

The risk is residency: a kernel must make each buffer that it reaches through an address resident on its encoder, which `torch.mps.compile_shader` does not expose. **Tested**: a write into a heap that no GPU work has used is lost. So each launch that takes a table first makes its tensors resident in the same compute encoder. Plan step 1.17 has the details.

**Why does a small kernel make the tensors of a pointer table resident, and not a copy?**
A copy of one element would do the same, but it allocates a tensor at each launch. The kernel writes each buffer only under a condition that is false at run time. It must use each buffer. **Tested**: with an empty body, the write was lost.

**Why ship one `applegpu-compile` binary instead of `applegpu-opt` and `applegpu-translate`?**
Each tool links LLVM statically, so shipping two would package LLVM twice.

**Why is the GPU test runner Objective-C++ and not Swift?**
CMake builds it with the same toolchain as the rest of the project.

## Build and tests

**Why put LLVM and Triton in `deps/` instead of using submodules?**
Not every clone needs them. A submodule pins the source but not the build, which is the slow part. `utils/setup.sh` and `utils/pins.txt` do both.

**Why pin the Triton release in `TRITON_TAG` rather than the one before it?**
It has the plugin interfaces for out-of-tree layouts, and vLLM's kernels compile with it.

**Why the Python version in `PYTHON_VERSION`?**
vllm-metal supports only certain Python versions, and this is one of them.

**Why does CI cache the LLVM download and the Triton build?**
LLVM is about 400 MB, and Triton builds for about half an hour. The caches are keyed on the pins.

**Why does `--no-triton` still need anything from Triton?**
Triton's `cmake/llvm-info.json` names the LLVM commit and its checksum. Nothing else of Triton is fetched.

**Why three test tiers?**
So every machine runs what it can and reports the rest as unsupported. Saved IR needs nothing, regenerating it needs Triton, and end-to-end runs need a Mac GPU.

**Why does CI turn off the GPU tests with `-D applegpu_gpu=0`?**
A hosted macOS runner has a virtual GPU, which is not expected to run kernels as an Apple GPU does. lit cannot see that from the Metal toolchain, which works there.

**Why does lit look for shader validation reports in stderr, instead of letting Metal stop the process?**
Metal cannot leave out PyTorch's own kernels by name, and PyTorch's bf16 matmul reports reads past the end of a buffer. The cost: lit never sees the reports of a RUN line that redirects stderr.

**Why is `AGENTS.md` short, with the plan and the state of the code elsewhere?**
It is loaded into every agent's context, so every line costs on every task. Each fact lives where it is read when needed, and changes together with what it describes. A 2026 study (Gloaguen et al., arXiv 2602.11988) supports this: agents followed instructions in these files well, but repository overviews did not help, and the files raised the inference cost by over 20% on average.
