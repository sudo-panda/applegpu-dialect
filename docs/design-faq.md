# Design FAQ

Short answers to "why is it done this way?". The rules themselves are in [`AGENTS.md`](../AGENTS.md) and the plan in [`plan.md`](plan.md); this file gives the reasons.

## Goal and scope

**Why an MLIR dialect for Apple GPUs at all?**
Upstream MLIR has dialects for NVIDIA, AMD and Intel GPUs but none for Apple's. Its only route to Apple GPUs goes through SPIR-V and a translator, which cannot express Apple features such as SIMD-group reductions and `simdgroup_matrix`. A dialect gives every MLIR-based frontend one place to target.

**Why not just write a Triton backend?**
Triton is the first frontend, not the only one. Keeping the backend independent of Triton lets standard MLIR GPU code use it too, and keeps Triton's frequent internal changes out of the core.

**Why is vLLM the target?**
The goal is an LLM running through Triton on a Mac GPU. The popular laptop tools (Ollama, LM Studio, llama.cpp, MLX) do not use Triton. vLLM is the most popular framework built on Triton kernels, and vllm-metal is its official Apple silicon plug-in.

**Why not build a tile IR like NVIDIA's CUDA Tile IR first?**
CUDA Tile IR can leave threads and layouts out because NVIDIA's compiler chooses them behind it. Apple's compiler only takes per-thread MSL, so a Metal tile IR needs a layout engine in front of it, and Triton's passes are that engine. Building the Triton path first builds everything a tile IR would sit on; the tile IR is planned as a later front layer over it.

**Why must attention and MoE run through Triton, not only vLLM's small kernels?**
Otherwise Triton would only run bookkeeping, while the model's real work stays in hand-written Metal code. vLLM's Triton attention and fused MoE kernels are where the computation is, and both use matrix multiplication.

**Why is Qwen3-0.6B the first whole model?**
- It is vllm-metal's own reference model for its PyTorch MPS backend, so the comparison starts from a path that is known to work.
- Its attention (head size 128, grouped queries) has the shapes the attention step targets.
- It is dense, and vllm-metal's MPS backend does not run mixture-of-experts models.
- It is small enough to load in seconds beside a Triton build on a 16 GB Mac.

Larger Qwen3 models use the same kernels at larger shapes.

**What does the comparison with vllm-metal measure?**
vLLM's own Triton kernels on this backend, against vllm-metal's hand-written replacements.
- Both runs use vLLM's same PyTorch model code on MPS. Ours runs on our platform, with vLLM's Triton attention and runner kernels compiled by this backend. vllm-metal's MPS backend runs its own Metal attention and torch code instead.
- vllm-metal also has hand-written Metal for RoPE and for the fused add and RMSNorm. Our platform has its own Triton kernels for both. So the results compare more than attention.
- Attention is a small part of one request's decode step and a large part of long prompts and batches. So results give attention's kernel time next to the end-to-end times, which depend on the workload.

**Why our own vLLM platform instead of vllm-metal's?**
- vllm-metal's MPS backend replaces vLLM's Triton kernels with its own code. Its platform always picks its own attention. So our kernels would run only after patches to it.
- Our platform is small: a platform class, a worker, and vLLM's own GPU model runner. Every Triton kernel that vLLM launches then goes to this backend. It adds two Triton kernels of its own, for RMSNorm and RoPE, because vLLM has none for them.
- vllm-metal stays as the baseline in the benchmarks.

**Why a Triton kernel for RMSNorm, when PyTorch has `F.rms_norm` on MPS?**
- `F.rms_norm` gives other results than vLLM's code in bf16: about a quarter of the elements differ, by up to 0.8%. The kernel rounds where vLLM's code rounds.
- `F.rms_norm` does not add the residual, which half of the norms in Qwen3 need.
- `F.rms_norm` also takes about twice the GPU time on the query and the key of a long prompt. `docs/plan.md` has the measurements.

**Why is `rope_kernel` not the MPS version of vLLM's `_C.rotary_embedding`?**
vLLM's CUDA code calls that operation, so registering the kernel there would replace the platform's own class. But each call takes 2.3 µs more CPU time, and serving shows no difference.

**Why vLLM's GPU model runner, and not its CPU runner?**
- The GPU runner prepares the inputs and samples with vLLM's own Triton kernels. So those kernels run on this backend too.
- The CPU runner does that work in torch and numpy, so Triton would run only attention.
- The cost: the GPU runner names CUDA streams and events. The worker maps them to PyTorch's MPS versions.

**Why does matrix multiplication come right after vector add?**
Attention and MoE need it, so it is on the critical path. Vector add comes first because it is the smallest kernel that exercises the whole pipeline; a matmul then builds on that working base instead of on nothing.

## Output format

**Why MSL and not AIR?**
MSL is documented and validated by Apple's compiler, which also does the low-level optimization. It already reaches everything we need, including `simdgroup_matrix` and M5's tensor operations. AIR is undocumented.

**Then why is AIR still planned?**
As a learning exercise, not for speed. The MSL path stays the default and the reference that AIR output is checked against.

**Why do emitters make no decisions?**
Decisions made in passes can be tested with FileCheck and are shared by every output format. An emitter that chose things would need the same logic again for AIR.

**Why does an emitter fail with `emitError` instead of printing its best guess?**
A guess produces kernels that compile and give wrong answers, which is the hardest kind of bug to find on a GPU.

**Why does the MSL emitter print integers as unsigned types?**
MLIR's integers have no sign, and `arith` arithmetic wraps around on overflow. In MSL, as in C++, overflow of a signed type is undefined, and the compiler may assume it never happens; unsigned arithmetic wraps. Operations that read an integer as signed, such as a signed comparison, reinterpret its bits with `as_type<int>`. Upstream's `arith-to-emitc` computes in unsigned types for the same reason.

## Triton boundary

**Is Triton required?**
No. Triton support is a CMake option, off by default. Without it, nothing of Triton is fetched, built or tested; the only trace of Triton is which LLVM version the project uses.

**Why use Triton's LLVM?**
So that our dialect can run inside Triton's process and use Triton's own analyses directly. With two different LLVMs, everything Triton knows would have to be copied or exported as text: its layout math, its alignment analysis, its threadgroup-memory allocation and its barrier placement. Triton's LLVM is a few months behind LLVM main, which is normal for an out-of-tree dialect, and its prebuilt download saves building LLVM.

**Why not stay on our own, newer LLVM?**
It only helped users who need LLVM main and do not use Triton, and it cost a hand-written parser for Triton's text, a copy of about 4,700 lines of Triton code and more of the same for every analysis we needed. Our code builds on both LLVMs today with two include changes, so moving back stays cheap if a user ever needs it.

**Why not build Triton against a newer LLVM instead?**
Triton supports only the LLVM it pins; any other means patching Triton, and it needs LLVM's NVIDIA and AMD code generators as well.

**Why is the Triton lowering in the plugin and not in `applegpu-opt`?**
It needs Triton's IR and analyses, which exist only in Triton's process. Keeping it there leaves `applegpu-opt` without any Triton dependency.

**Why read TTGIR instead of TTIR?**
TTGIR carries Triton's layout decisions: which thread holds which elements. Starting from TTIR would mean redoing all of those decisions ourselves.

**Why reuse Triton's passes instead of writing our own?**
They are mature and tested: contiguity analysis, coalescing and layout propagation alone are about 4,000 lines. Rewriting them would add bugs and take months. All of Triton's target-independent passes run unchanged with an Apple target: with `apple:m1` they run without errors on vector add, a matmul, 68 of vLLM's worker kernels and float-atomic kernels, and give the same TTGIR as with `cuda:80`, except for float atomics.

**Why are some of Triton's passes left out?**
They target hardware Apple GPUs lack: clusters, TMA, tensor memory, warp specialization and async copies. Skipping them loses nothing on Apple GPUs. Only matrix multiplication and software pipelining need Apple versions.

**Why put the Apple matmul pass in a Triton plugin?**
Attention needs the matrix layout to flow through softmax, reductions and loops. Triton's own layout propagation already does that for any layout that implements its interfaces, and a plugin can provide one. The alternatives were worse: rewriting propagation ourselves, or copying about 10,000 lines of Triton code and keeping them in sync.

**What does the plugin cost?**
Triton must be built with `TRITON_EXT_ENABLED=1`. The plugin must be rebuilt for every Triton release, with small source fixes most of the time. The tier 2 tests catch breakage after an upgrade.

**Why must the plugin not contain its own copy of MLIR?**
Triton's process already has MLIR, and MLIR keeps global registries of dialects, passes and options. A second copy in the same process registers everything twice and crashes. The plugin links our code and takes MLIR from the process that loads it. The pieces of upstream MLIR it links, the `SubgroupReduceLowering` patterns and the CFG-to-SCF lift (`ControlFlowToSCF` and `transformCFGToSCF`), are code Triton's process does not contain, so they are no second copy, and their symbols are hidden.

**Does anything cross as text?**
Not when compiling a Triton kernel. The plugin runs everything from Triton's passes to the MSL emitter in Triton's process and hands back the MSL as a string attribute on the module, as Triton's NVIDIA backend hands back PTX. Text is for tests, debugging and other frontends: the plugin can print its per-thread IR, which our tools parse and verify, and we control that syntax, so Triton changes do not reach it.

**Why is Triton IR printed with `--mlir-print-op-generic --mlir-print-local-scope --mlir-print-debuginfo`?**
So that tools without Triton's dialects, such as `applegpu-opt`, read it and print it back unchanged. Without `--mlir-print-local-scope`, a `#ttg.slice` refers to its parent layout through an alias such as `#blocked`, which such a tool drops; 3 of 68 vLLM kernels broke that way. With the three flags, Triton → text → `applegpu-opt` → text → Triton was identical on all 137 files tried.

**Why not MLIR bytecode between the two?**
With one shared LLVM, bytecode would work, and it parses faster than text. But compiling in-process removes the need to cross at all, and text stays readable for tests.

**Why not patch Triton?**
A patched Triton is a fork to maintain forever. The plugin interface exists so that out-of-tree backends do not need one.

**Why is the Triton backend in `triton-plugin/`?**
All Apple-specific Triton code lives there, and the backend is the Python side of the plugin: it loads the plugin and runs its passes. A wheel of the backend will ship the plugin library next to it.

**Why does the Triton backend use the front-end settings of CUDA's sm80?**
Triton's front end needs code generation functions, a module map and option values from a backend. Our passes and tests were checked with CUDA's sm80 settings, and the TTIR does not depend on the GPU otherwise. Apple settings come when a kernel needs them, for example fp8 conversions or `libdevice` functions.

## Layouts and lowering

**Why lower from Triton's layouts straight to per-thread code?**
Triton's layouts already are the tile level: every performance decision (wide loads, coalescing, reductions inside one SIMD-group, matrix units) is made there by Triton's passes and our plugin. A tile level of our own would only repeat them.

**Why a pointer type of our own?**
Triton computes on pointers (`tt.addptr`, pointer tables), which matches MSL's `device` pointer arithmetic directly. `memref` would force every address into a base plus index form that Triton kernels do not have. Standard MLIR frontends keep using `memref`; the emitter supports both.

**Why one threadgroup buffer per kernel, read through pointer casts?**
Triton's allocation (`ModuleAllocation`) gives buffers whose lifetimes do not overlap the same bytes, so a kernel needs only the threadgroup memory it uses at once, not the sum of all its reductions, layout conversions and dot tiles; Apple GPUs allow 32 KB per threadgroup. So the lowering puts every buffer at Triton's offset in one `i8` buffer from `applegpu.threadgroup_alloc`. An MSL array has a single element type, so `applegpu.addptr` and `applegpu.ptr_cast` give each buffer its own type at its offset, as `reinterpret_cast` does in MSL; an access through the cast pointer costs the same as one through an array of that type.

**Why are elements in threadgroup memory not swizzled?**
Triton's NVIDIA lowering swizzles the shared memory of each layout conversion against NVIDIA's bank conflicts, and may split a conversion into several passes to use less of it. Our lowering keeps each element at its position in the tensor, flattened: the writes and the reads find it by the same function of the position, and the size is the tensor's element count. A reduction across SIMD-groups keeps there only one partial result for each element of the result and each SIMD-group along the axis. Swizzling is added if measurements show bank conflicts.

**Why do layout conversions within a SIMD-group go through threadgroup memory?**
Triton's NVIDIA lowering moves elements between the lanes of one warp with shuffles when a few rounds of them suffice (`cvtNeedsWarpShuffle`), and through shared memory otherwise. Ours sends every conversion that moves elements between threads through threadgroup memory: one path, which every such conversion exercises. Our scratch-size function therefore gives conversions within a SIMD-group threadgroup memory, where Triton's gives none. Only a conversion in which each thread keeps its elements takes no code, as in Triton. Shuffles are added if measurements show that conversions within a SIMD-group cost time.

**Why do pointers go through threadgroup memory as 64-bit integers?**
A layout conversion of a tensor of pointers, as in vLLM's `_bincount_kernel`, writes each pointer to threadgroup memory and reads it back. An `!applegpu.ptr` cannot point to a pointer, and a pointer type for that would need new rules in the verifier and the emitter. A 64-bit GPU address needs only `applegpu.ptr_to_int` and `applegpu.int_to_ptr`, which pointer tables already use. Triton's LLVM lowering also stores pointers as `i64` (`ptrtoint`). The cost is 8 bytes of threadgroup memory for each element, so 8 KB for 1024 pointers.

**Why does the lowering lift early returns to `scf.if` before it converts the kernel?**
Triton's front end ends a kernel early with a `cf.cond_br` to a block that returns. Triton's own backends keep the blocks, because LLVM IR has branches, but MSL has no `goto`, so the emitter needs `scf`. Upstream's `transformCFGToSCF` lifts the `tt.func` first, so Triton's analyses and our patterns see only the `scf.if` that they already handle, tensors in its results included. Lifting the `gpu.func` after the lowering instead would need conversions of block arguments that carry tensors. The pinned LLVM's `lift-cf-to-scf` pass lifts only `func.func`, so the lowering calls `transformCFGToSCF` itself.

**Why one lowering pass instead of several stages?**
Intel's Triton backend removed its staged lowering once the single-step path matched its performance. Stages can be added later if they pay off.

**Why is the `simdgroup_matrix` fragment layout treated as known, not opaque?**
It was measured on the GPU: each lane holds two adjacent elements of one row, in a pattern that is a plain permutation of bits, so it is a Triton linear layout. MLX relies on the same mapping on every chip generation. Knowing it lets attention's softmax work on the fragments in registers instead of going through threadgroup memory.

**What happens to fp8 and int8 dots?**
For now they stay plain FMA dots: correct, but slow. The plan is to upcast them to half for `simdgroup_matrix`, as NVIDIA's Triton backend does for types its older GPUs lack: every fp8 and int8 value is exact in half, the conversion is cheap next to the multiply, and memory traffic stays at the narrow size. On M5, Metal 4's tensor operations may take some of these types directly.

**Why is M5's matrix layout handled separately?**
M5's matrix units are reached through Metal 4 tensor operations, whose fragment layout Apple defines as opaque and device specific. It gets its own layout, used only through Apple's library. `simdgroup_matrix` remains the path that works on every chip.

**Why split float atomics in the lowering?**
Triton has no target information for Apple GPUs, so `coalesce` widens float atomic adds to several elements per thread. Metal atomics work on one element, so the lowering turns them back into scalar atomics.

**Why do atomics with acquire or release order get barriers and sequentially consistent fences?**
MSL's atomic functions take only the relaxed order, so the order comes from `atomic_thread_fence`. `torch.mps.compile_shader` compiles Metal 4.0, which has only the sequentially consistent fence. That fence is both an acquire and a release fence, so it is stronger than each order Triton asks for, never weaker. Triton's order covers the whole program, not one thread. So a barrier joins the program's threads before a release and after an acquire, as in Triton's NVIDIA and AMD backends. MSL's barrier orders memory only within the threadgroup. The specification does not say if a fence in one thread orders what the barrier passed to it from the others. So a fence goes on each side of the barrier:

- The fence between the atomics and the barrier orders the atomics of the thread that does them with what the barrier passes between threads.
- The other fence orders each thread's own accesses.

**Why does only one thread update an element that several threads hold?**
Triton's layouts can give one element to several threads, and every thread holds a scalar. If each of them did the atomic, the update would happen several times. As in Triton's NVIDIA backend, the threads whose lane and warp bits only repeat an element skip it.

**Why is software pipelining deferred?**
Triton's pipelining relies on asynchronous copies, which Metal does not have. Apple GPUs hide memory latency by running many SIMD-groups at once. An Apple version, prefetching the next loop iteration into registers, is added only if measurements show a loss.

**Why put hardware facts in one table keyed by GPU family?**
They differ across generations: `bfloat` support, 64-bit atomics, Dynamic Caching from M3 onward, and M5's matrix units. Best tile sizes differ too. One table keeps those differences in one place instead of scattered through passes.

## Running kernels

**Why does the emitter print the kernel metadata, and not a pass?**
- The metadata gives each argument's `[[buffer(i)]]` slot. Today the slot is the argument's position: a fixed rule, not a decision.
- One function in the emitter gives the slots to both the MSL signature and the JSON, so the two cannot disagree.
- The JSON works without Triton: `applegpu-translate --mlir-to-msl-metadata` prints it for any frontend.
- Packing scalars into one buffer, and `align` from `tt.divisibility`, are real decisions. A pass will make them later and set the layout as attributes. The emitter will print those attributes as the same JSON, so the launchers that read it do not change.
- That pass comes when a kernel needs more than Metal's 31 buffer slots, or when a measurement shows a launch cost.

**Why launch on PyTorch's MPS stream without copies?**
Mac memory is shared by the CPU and GPU, so the data is already where the GPU can read it. For vLLM's many small kernels, the cost is in dispatching, copying and waiting, not in the kernels themselves.

**Why load kernels through `torch.mps` from Python instead of a libtorch C++ extension?**
Both run at the same speed. A C++ extension must be rebuilt for every torch version, and vllm-metal pins a nightly torch.

**Why test kernels through a Python harness and not only `run-grid`?**
Attention and MoE need fp16 and bf16 tensors, block tables and a reference result. A harness that loads kernels with `torch.mps.compile_shader` and compares with torch on the CPU covers all of that, and it exercises the same launch path vLLM will use. It compiles the MSL at run time with the Metal framework, so it needs no Xcode. The Triton backend loads kernels the same way, with the same code.

**Why does our Triton launcher take tensors instead of `data_ptr()`?**
On MPS, `data_ptr()` loses the `MTLBuffer` a Metal kernel needs. The tensor still has it, with the byte offset.

**Why do pointer tables hold Metal GPU addresses?**
Some of vLLM's own kernels read tensors through a table of their addresses, for example a block table for each KV-cache group. Decided on 2026-12-24: the tables hold Metal GPU addresses (`gpu_address` in the driver).
- vLLM's own kernels run unchanged, compiled by this backend.
- The platform's worker needs no copy of vLLM's logic in torch code.
- Later kernels that read pointer tables need nothing new.

The risk is residency. Metal's rules say that a kernel must make each buffer that it reaches through an address resident, with `useResource:` or `useHeap:` on its encoder. `torch.mps.compile_shader` gives no access to the encoder. **Tested**: a write into a heap that no GPU work has used is lost. So the driver's `pointer_table` keeps the tensors of each table, and each launch that takes the table first makes them resident in the kernel's own compute encoder. Then Metal's shader validation reports nothing. Plan step 1.17 has the details.

**Why does a small kernel make the tensors of a pointer table resident, and not a copy?**
A dispatch makes its buffers resident for the later dispatches in its compute encoder, and torch puts consecutive dispatches in one encoder. A copy of one element (`clone()`) would do the same, but it allocates a tensor at each launch.
- The kernel allocates nothing and writes nothing. It writes each buffer only under a condition that is false at run time.
- It must use each buffer. **Tested**: a kernel with an empty body made no buffer resident, and the write was lost.
- Launches without a table only check the type of their i64 buffers. **Tested**: their CPU time stayed the same, within the noise of the measurement.

**Why ship one `applegpu-compile` binary instead of `applegpu-opt` and `applegpu-translate`?**
Each tool links LLVM statically, so shipping two would package LLVM twice.

**Why compile Triton kernels in Triton's process instead of calling a compiler?**
No subprocess, no printing and no parsing, and the Triton package needs no separate compiler. The plugin links our passes and emitter anyway, so this costs one pass that stores the MSL on the module. The saving is about 10 to 20 ms per kernel on the first compile, which adds up when vLLM compiles a few dozen kernels at start.

**Why is the GPU test runner Objective-C++ and not Swift?**
CMake builds it with the same toolchain as the rest of the project, with no Swift dependency, and the Metal API is the same from either language.

**Why does the platform change the tile sizes of vLLM's attention?**
vLLM picks them for NVIDIA GPUs, and it already has other sizes for some AMD GPUs. It has none for Apple GPUs. In a decode step, most rows of its 16-row tile are masked, but the GPU still computes them. For a long prompt, a tile of 32 rows and 16 KV tokens is faster than vLLM's 16 rows and 32 KV tokens. The platform changes only the launch, so the kernel stays vLLM's own. vLLM has no setting for these sizes, so the platform puts a stand-in in front of the kernel.

## Build and tests

**Why put LLVM and Triton in `deps/` inside the repository instead of using submodules?**
Neither is needed by every clone: tier 1 tests and CI do not need Triton, and LLVM can be Triton's prebuilt download or an existing build. A submodule pins the source but not the build, which is the slow part. `utils/setup.sh` and `utils/pins.txt` pin both and set them up in one command.

**Why pin the Triton release in `TRITON_TAG` rather than the one before it?**
vLLM's kernels compile with the pinned release, and the only API difference that matters from the release before it (`tl.advance`) is unused by vLLM. The pinned release also has the plugin interfaces for out-of-tree layouts.

**Why the Python version in `PYTHON_VERSION`?**
vllm-metal supports only certain Python versions, and `PYTHON_VERSION` is one of them. Both pins are in `utils/pins.txt`.

**Why are barriers, shuffles and SIMD-group reductions upstream `gpu` ops, not `applegpu` ones?**
Upstream has them (`gpu.barrier`, `gpu.shuffle`, `gpu.subgroup_reduce`), other frontends already produce them, and NVIDIA's and AMD's MLIR paths use them, lowering each to their own target dialect and keeping only vendor-only ops (`nvgpu`, `amdgpu`) to themselves. Our emitter plays the part of their lowerings. The cost is that upstream's ops are broader than MSL (shuffle widths, clustered reductions, barrier scopes): upstream passes expand what can be expanded, and the emitter reports the rest with `emitError`, later than a stricter verifier would.

**Why does each element of a tensor become its own value after the lowering?**
A thread's elements of a tensor are usually not contiguous once reductions, dots or layout conversions are involved, so one vector per tensor would need constant reshuffling. One value per element is what Triton's own LLVM lowering does (it unpacks each tensor into its elements). Contiguous elements still move together: a 4-wide load gives one `vector<4xf32>`, split with `vector.extract`, a 4-wide store takes one built with `vector.from_elements`, and the emitter prints each as one `float4` access.

**Why does vector add run end to end before reductions and dots are lowered?**
A working path through every stage (Triton, our lowering, the emitter, the GPU) finds problems between the stages early, and makes a reviewable milestone. Reductions, dots and layout conversions then extend a pipeline that already runs.

**Why do `applegpu.load` and `applegpu.store` have no mask?**
At the per-thread level a mask is one condition on one access, which `scf.if` already expresses, and MSL, the target, has nothing but `if` and `?:`. Triton's own backends do the same: NVIDIA turns the mask into a PTX predicate, AMD into a branch. Masks with a padding value belong to tile-level IRs (Triton, CUDA Tile IR, our planned Metal tile IR), where one load covers a whole tile.

**Why does CI cache the LLVM download and the Triton build?**
Downloading LLVM is about 400 MB and building Triton about half an hour. Keying each cache on the pins repeats them only when a pin changes. The LLVM cache is keyed on the LLVM that `TRITON_TAG` names, so a Triton update that keeps its LLVM keeps the cache.

**Why does `--no-triton` still need anything from Triton?**
Our one LLVM is the one Triton names, so even a build without Triton reads Triton's `cmake/llvm-info.json` for the commit and checksum. It is one small file; nothing else of Triton is fetched or built.

**Why three test tiers?**
So every machine runs what it can and reports the rest as unsupported. Saved IR fixtures need nothing, regenerating them needs Triton, and end-to-end runs need a Mac GPU. GitHub's hosted runners cover the first two; contributors' Macs cover the third.

**Why does CI turn off the GPU tests with `-D applegpu_gpu=0`?**
A hosted macOS runner is a virtual machine, so its GPU is a virtual one, not expected to run kernels as an Apple GPU does. lit cannot see that from the Metal toolchain, which works there, so CI says it. The MSL still compiles there, with `xcrun metal`.

**Why does lit look for shader validation reports in stderr, instead of letting Metal stop the process?**
Metal can stop the process at the first report (`MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1`), with no text to read. But it cannot leave out PyTorch's own kernels by name, and PyTorch's bf16 matmul reports reads past the end of a buffer in `vllm_qwen3.py`. `MTL_SHADER_VALIDATION_DISABLE_PIPELINES` takes only pipeline labels, which PyTorch's pipelines do not have, or opaque pipeline IDs. **Tested** on 2026-12-25: a kernel name there has no effect. lit keeps the stderr of each command, so one check covers `run-grid`, `run_kernel.py` and Triton's launch. The cost: lit never sees the reports of a RUN line that redirects stderr.

**Why is `AGENTS.md` short, with the plan and the state of the code elsewhere?**
It is loaded into every agent's context, so every line costs on every task, and when it also held the plan and a description of every op, most commits had to edit it. Each fact now lives where it is read when needed and changes together with what it describes: an op's behavior in its TableGen description, a tool's in its usage text, a test's in its header, the plan in `plan.md`, reasons here. `AGENTS.md` keeps what every task needs: the rules, the everyday commands and where things are. The rules of `test/` and `triton-plugin/` are in an `AGENTS.md` in each folder, which an agent reads only when it works there; the full build reference is in `build-and-test.md`, the overview is in `README.md`, the full lists of what works are in `supported.md`, the folders are in `layout.md`, and the general terms are in `terms.md`. A 2026 study, "Evaluating AGENTS.md" (Gloaguen et al., arXiv 2602.11988), supports this: agents followed the instructions in these files well, but repository overviews were not helpful, and the files raised the inference cost by over 20% on average.
