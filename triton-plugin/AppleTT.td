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
  let summary = "Give tt.dot the simdgroup_matrix layout, or f32 FMA inputs";
  let description = [{
    Rewrites each 2-D tt.dot with a blocked result into one with the
    #apple_tt.simdgroup_mma layout when the inputs are f16, bf16 or f32, the
    accumulator is f32, and M, N and K are multiples of 8. SIMD-groups are
    placed as NVIDIA's warpsPerTileV2 places warps, with 8x8 tiles. Layout
    conversions are added around the dot for remove-layout-conversions to
    propagate.

    Every other dot with a blocked result stays an FMA dot. When its inputs
    are f16 or bf16 and its accumulator is f32, the pass extends both inputs
    to f32 with arith.extf, in their own layouts, as Triton's
    accelerate-matmul does for its FMA dots. The reason:
    convert-triton-to-applegpu converts an FMA dot only when the inputs and
    the accumulator have one type. fp8 and integer inputs stay as they are.
  }];
  let dependentDialects = ["::mlir::apple_tt::AppleTTDialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::triton::gpu::TritonGPUDialect"];
}

def AppleEmitMSL : Pass<"apple-emit-msl", "mlir::ModuleOp"> {
  let summary = "Emit the module's gpu kernels as Metal Shading Language";
  let description = [{
    Translates the gpu.func kernels in the module, written in the applegpu,
    gpu and standard dialects, with the applegpu MSL emitter. Stores two
    string attributes on the module:

    - applegpu.msl: the MSL, as applegpu-translate --mlir-to-msl prints it.
    - applegpu.metadata: the JSON that a launcher reads, as
      applegpu-translate --mlir-to-msl-metadata prints it. The comment of
      translateToMSLMetadata in MSLEmitter.h gives its fields.

    Triton's Python reads each with
    module.get_operation().get_str_attr("applegpu.msl"), for example.

    Fails, with the emitter's errors and without either attribute, on
    anything the emitter does not support.
  }];
}

def ConvertTritonToAppleGPU
    : Pass<"convert-triton-to-applegpu", "mlir::ModuleOp"> {
  let summary = "Lower Triton kernels to per-thread gpu and applegpu IR";
  let description = [{
    Lowers a TTGIR module whose tensors have distributed layouts to
    per-thread IR in the gpu, applegpu, arith, math, scf and vector
    dialects. Each op is computed as Triton's LLVM lowering computes it,
    with Triton's own analyses: LinearLayout for indices, AxisInfo for
    vector widths, ModuleAllocation for threadgroup memory and
    ModuleMembarAnalysis for barriers.

    Each public tt.func becomes a gpu.func kernel in a gpu.module
    @kernels, with Triton's global pointers as !applegpu.ptr<T, device>
    and the threadgroup size (ttg.num-warps x ttg.threads-per-warp) as
    known_block_size. A tensor becomes the elements this thread holds, one
    value per register of its LinearLayout. A kernel's threadgroup memory
    is one i8 applegpu.threadgroup_alloc at the start of its body.

    A tt.func with several blocks, as Triton gives a kernel that returns
    early, is first lifted to scf.if with upstream's transformCFGToSCF, so
    Triton's analyses and the patterns see scf only. An early return inside
    an if whose other path goes on gives ub.poison, which has no
    conversion, or scf.index_switch, which the emitter does not print.

    A masked-off load gives `other`, or zero without it, and cache policies
    are dropped. Any op it does not convert, such as a volatile load, makes
    the pass fail, naming the op. The comment on each conversion pattern
    in ConvertTritonToAppleGPU.cpp gives its op's lowering.
  }];
  let dependentDialects = ["::mlir::gpu::GPUDialect",
                           "::mlir::applegpu::AppleGPUDialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::scf::SCFDialect",
                           "::mlir::ub::UBDialect",
                           "::mlir::vector::VectorDialect"];
}

#endif // APPLE_TT_TD
