// The apple_tt dialect: Apple GPU layouts and passes that Triton loads as a
// plugin. Built against Triton's headers and Triton's LLVM.

#ifndef APPLE_TT_TD
#define APPLE_TT_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/Pass/PassBase.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUAttrInterfaces.td"

def AppleTT_Dialect : Dialect {
  let name = "apple_tt";
  let cppNamespace = "::mlir::apple_tt";
  let summary = "Apple GPU layouts for Triton";
  let description = [{
    Holds the layout #apple_tt.simdgroup_mma. Triton asks a layout's dialect
    how layouts change through ops and whether a tensor's layout fits its
    module (rank, threads per warp, ttg.num-warps). This dialect forwards both
    questions to TritonGPU, which answers from the layout's LinearLayout, so
    Triton's remove-layout-conversions propagates the layout and Triton's
    verifier reports a wrong SIMD-group count.
  }];
  let useDefaultAttributePrinterParser = 1;
}

def AppleTT_SimdgroupMmaEncodingAttr
    : AttrDef<AppleTT_Dialect, "SimdgroupMmaEncoding", [
        DeclareAttrInterfaceMethods<LayoutEncodingTrait, ["getCGALayout"]>,
        DeclareAttrInterfaceMethods<DistributedEncodingTrait,
                                    ["getRepOrder", "toLinearLayout"]>,
        DeclareAttrInterfaceMethods<MmaEncodingTrait,
                                    ["getRepOrderForOperand",
                                     "dotOperandToLinearLayout"]>]> {
  let mnemonic = "simdgroup_mma";
  let summary = "Result layout of a dot computed with simdgroup_matrix<T, 8, 8>";
  let description = [{
    The tensor is tiled into 8x8 simdgroup_matrix fragments. Within a
    fragment, each lane holds 2 adjacent elements of one row: register bit 0
    is column bit 0, and lane bits 0-4 are column bit 1, row bits 0 and 1,
    column bit 2 and row bit 2. This was measured on the GPU, is the mapping
    MLX uses on every chip (get_coord in steel/gemm/mma.h), and is checked on
    the GPU by test/TritonPlugin/simdgroup_mma_hardware.metal. SIMD-groups
    are arranged as warpsPerCTA, row-major (N first), and the pattern repeats
    over the tensor in registers.

    Dot operands with this parent use the same fragment mapping, with rows
    and columns being (M, K) for operand 0 and (K, N) for operand 1. Each
    operand is replicated across the SIMD-groups that share its rows (A) or
    columns (B).
  }];
  let parameters = (ins ArrayRefParameter<"unsigned">:$warpsPerCTA);
  let assemblyFormat = "`<` `{` `warpsPerCTA` `=` `[` $warpsPerCTA `]` `}` `>`";
  let genVerifyDecl = 1;
}

def AppleAccelerateMatmul
    : Pass<"apple-accelerate-matmul", "mlir::ModuleOp"> {
  let summary = "Give tt.dot the simdgroup_matrix layout";
  let description = [{
    Rewrites each 2-D tt.dot with a blocked result into one with the
    #apple_tt.simdgroup_mma layout when the inputs are f16, bf16 or f32, the
    accumulator is f32, and M, N and K are multiples of 8. SIMD-groups are
    placed as NVIDIA's warpsPerTileV2 places warps, with 8x8 tiles. Layout
    conversions are added around the dot for remove-layout-conversions to
    propagate.
  }];
  let dependentDialects = ["::mlir::apple_tt::AppleTTDialect",
                           "::mlir::triton::gpu::TritonGPUDialect"];
}

def AppleEmitMSL : Pass<"apple-emit-msl", "mlir::ModuleOp"> {
  let summary = "Emit the module's gpu kernels as Metal Shading Language";
  let description = [{
    Translates the gpu.func kernels in the module, written in the applegpu,
    gpu and standard dialects, to MSL with the applegpu MSL emitter, and
    stores the MSL on the module as the string attribute applegpu.msl, for
    Triton's Python backend to read with
    module.get_operation().get_str_attr("applegpu.msl"). Fails, with the
    emitter's errors, on anything the emitter does not support.
  }];
}

def ConvertTritonToAppleGPU
    : Pass<"convert-triton-to-applegpu", "mlir::ModuleOp"> {
  let summary = "Lower Triton kernels to per-thread gpu and applegpu IR";
  let description = [{
    Turns each public tt.func into a gpu.func kernel in a gpu.module
    @kernels, with Triton's global pointers as !applegpu.ptr<T, device>
    and the threadgroup size (ttg.num-warps x ttg.threads-per-warp) as
    known_block_size. tt.return becomes gpu.return.

    A tensor with a layout becomes the elements this thread holds, one
    value per register of its LinearLayout. tt.get_program_id becomes
    gpu.block_id, and tt.make_range each element's index, computed from
    gpu.thread_id through the layout. tt.splat gives its scalar for every
    element, and an elementwise arith or math op on tensors becomes the same
    op on each element, a scalar operand (such as arith.select's condition)
    serving every element; arith and math on scalars stay as they are.
    tt.addptr becomes applegpu.addptr, on a scalar pointer or on each element
    of a pointer tensor, with an i32 or i64 offset. tt.load and tt.store move
    a thread's elements in groups of 1, 2 or 4 adjacent ones, as wide as
    Triton's AxisInfo allows: one applegpu.load or applegpu.store of an
    element or a vector per group, in an scf.if on the group's mask when
    there is one; a masked-off load gives `other`, or zero without it. Cache
    policies are dropped, and volatile loads are not converted.

    tt.reduce is computed as Triton's LLVM lowering computes it: the combine
    region is applied, in a pairwise tree, to the thread's elements that
    differ only along the axis, then to that and the results of the lanes
    that differ from the thread only along the axis, through gpu.shuffle
    xor, one lane bit at a time from the highest. While SIMD-groups hold
    elements at different positions along the axis, the results move
    through threadgroup memory to a layout where lanes hold them instead
    (Triton's getInterWarpReductionLayout) and are combined again; one more
    move puts them in the result's layout when they are not in it.

    A kernel's threadgroup memory is one i8 applegpu.threadgroup_alloc at
    the start of its body, of the size Triton's ModuleAllocation gives. An
    op reaches its buffer there through applegpu.addptr to its offset and
    applegpu.ptr_cast to its element type, and keeps each element at its
    position in the tensor, flattened. A reduction's moves have a
    gpu.barrier between writing and reading, and before writing again.
    Triton's ModuleMembarAnalysis places a ttg.barrier where an op would
    write or read threadgroup memory before another op is done with it.
    ttg.barrier becomes gpu.barrier fencing the same memory: local memory
    is workgroup memory, global memory global; tensor memory has no
    counterpart.

    Any op it does not convert makes the pass fail, naming the op.
  }];
  let dependentDialects = ["::mlir::gpu::GPUDialect",
                           "::mlir::applegpu::AppleGPUDialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::scf::SCFDialect",
                           "::mlir::vector::VectorDialect"];
}

#endif // APPLE_TT_TD
