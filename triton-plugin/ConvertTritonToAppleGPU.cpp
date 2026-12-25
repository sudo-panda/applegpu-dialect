#include "AppleTT.h"

#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOps.h"
#include "applegpu/Hardware.h"
#include "mlir/Conversion/ControlFlowToSCF/ControlFlowToSCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Membar.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/AllocateSharedMemoryUtility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/ADT/TypeSwitch.h"

#include <array>
#include <map>

using namespace mlir;

namespace mlir::apple_tt {
#define GEN_PASS_DEF_CONVERTTRITONTOAPPLEGPU
#include "AppleTTPasses.h.inc"

namespace {

// Triton's types as the per-thread IR has them.
class AppleGPUTypeConverter : public TypeConverter {
public:
  AppleGPUTypeConverter() {
    addConversion([](Type type) { return type; });
    // Converts a pointer in Triton's global memory to a pointer in MSL's
    // device memory. A pointer to i1 becomes a pointer to i8, because Triton
    // and torch store each boolean in one byte. Pointers in Triton's constant
    // space, and pointers to what MSL cannot load (f64, tensor descriptors),
    // have no conversion.
    addConversion([](triton::PointerType ptr) -> Type {
      Type pointee = ptr.getPointeeType();
      if (pointee.isInteger(1))
        pointee = IntegerType::get(ptr.getContext(), 8);
      if (ptr.getAddressSpace() != triton::PtrAddrSpace::Global ||
          !applegpu::PtrType::isValidPointee(pointee))
        return {};
      return applegpu::PtrType::get(ptr.getContext(), pointee,
                                    applegpu::AddressSpace::Device);
    });
    // A tensor with a layout becomes the elements this thread holds: one
    // value per register of its LinearLayout.
    addConversion(
        [this](RankedTensorType tensor,
               SmallVectorImpl<Type> &types) -> std::optional<LogicalResult> {
          if (!isa_and_nonnull<triton::gpu::DistributedEncodingTrait>(
                  tensor.getEncoding()))
            return failure();
          Type element = convertType(tensor.getElementType());
          if (!element)
            return failure();
          types.append(numRegisters(tensor), element);
          return success();
        });
    // A buffer in Triton's shared memory, which is MSL's threadgroup memory,
    // becomes a pointer to its first element. Buffers in other memory, and
    // of elements MSL cannot keep in threadgroup memory, have no conversion.
    addConversion([](triton::gpu::MemDescType memDesc) -> Type {
      Type element = memDesc.getElementType();
      if (!isa<triton::gpu::SharedMemorySpaceAttr>(memDesc.getMemorySpace()) ||
          !applegpu::PtrType::isValidPointee(element))
        return {};
      return applegpu::PtrType::get(memDesc.getContext(), element,
                                    applegpu::AddressSpace::Threadgroup);
    });
  }

  static int numRegisters(RankedTensorType tensor) {
    LinearLayout layout = triton::gpu::toLinearLayout(tensor);
    return layout.getInDimSize(
        StringAttr::get(tensor.getContext(), "register"));
  }
};

Value constantI32(OpBuilder &b, Location loc, int32_t value) {
  return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(value));
}

// The part of output dimension `outDim` that input `x` (a lane or warp
// number, with `inDim`'s bits) contributes in `layout`: the XOR of the bases
// of x's set bits. A run of input bits whose bases are consecutive single
// bits becomes one shift and mask; other bases are multiplied in bit by bit.
// Returns null when x contributes nothing.
Value emitInputPart(OpBuilder &b, Location loc, const LinearLayout &layout,
                    StringAttr inDim, StringAttr outDim, Value x) {
  int numBits = layout.getInDimSizeLog2(inDim);
  Value part;
  auto add = [&](Value term) {
    part = part ? arith::XOrIOp::create(b, loc, part, term).getResult() : term;
  };
  for (int i = 0; i < numBits;) {
    int32_t basis = layout.getBasis(inDim, i, outDim);
    if (basis == 0) {
      ++i;
      continue;
    }
    if (!llvm::isPowerOf2_32(basis)) {
      Value bit = arith::AndIOp::create(
          b, loc, arith::ShRUIOp::create(b, loc, x, constantI32(b, loc, i)),
          constantI32(b, loc, 1));
      add(arith::MulIOp::create(b, loc, bit, constantI32(b, loc, basis)));
      ++i;
      continue;
    }
    int shift = llvm::Log2_32(basis), run = 1;
    while (i + run < numBits &&
           layout.getBasis(inDim, i + run, outDim) == (basis << run))
      ++run;
    Value term = x;
    if (i != 0)
      term = arith::ShRUIOp::create(b, loc, term, constantI32(b, loc, i));
    if (i + run < numBits)
      term = arith::AndIOp::create(b, loc, term,
                                   constantI32(b, loc, (1 << run) - 1));
    if (shift != 0)
      term = arith::ShLIOp::create(b, loc, term, constantI32(b, loc, shift));
    add(term);
    i += run;
  }
  return part;
}

// The part of each element's coordinates in `layout` that its register gives,
// whichever thread holds it: parts[register][dimension], the XOR of the bases
// of the register number's set bits.
SmallVector<SmallVector<int32_t>> registerParts(MLIRContext *ctx,
                                                const LinearLayout &layout) {
  StringAttr kRegister = StringAttr::get(ctx, "register");
  LinearLayout registers =
      layout.sublayout({kRegister}, llvm::to_vector(layout.getOutDimNames()));
  SmallVector<SmallVector<int32_t>> parts;
  for (int r = 0; r < registers.getInDimSize(kRegister); ++r)
    parts.push_back(llvm::to_vector(
        llvm::make_second_range(registers.apply({{kRegister, r}}))));
  return parts;
}

// The first register of `type`'s layout with each register part
// (registerParts). Registers whose basis is zero repeat an element, so
// several registers can have one part.
std::map<SmallVector<int32_t>, int> registersByPart(RankedTensorType type) {
  std::map<SmallVector<int32_t>, int> registers;
  for (auto [reg, part] : llvm::enumerate(
           registerParts(type.getContext(), triton::gpu::toLinearLayout(type))))
    registers.try_emplace(part, reg);
  return registers;
}

// The coordinates of every element this thread holds in `layout`:
// coordinates[register][dimension], as i32. A LinearLayout is XOR-linear,
// so each coordinate is the register's part (registerParts) XOR the part the
// thread's lane and warp give, which is computed once from gpu.thread_id.
SmallVector<SmallVector<Value>> emitCoordinates(OpBuilder &b, Location loc,
                                                const LinearLayout &layout,
                                                int threadsPerWarp) {
  MLIRContext *ctx = b.getContext();
  StringAttr kLane = StringAttr::get(ctx, "lane");
  StringAttr kWarp = StringAttr::get(ctx, "warp");

  Value thread = arith::IndexCastOp::create(
      b, loc, b.getI32Type(),
      gpu::ThreadIdOp::create(b, loc, gpu::Dimension::x));
  Value lane = arith::AndIOp::create(b, loc, thread,
                                     constantI32(b, loc, threadsPerWarp - 1));
  Value warp = arith::ShRUIOp::create(
      b, loc, thread, constantI32(b, loc, llvm::Log2_32(threadsPerWarp)));

  SmallVector<StringAttr> dims = llvm::to_vector(layout.getOutDimNames());
  SmallVector<Value> threadParts;
  for (StringAttr dim : dims) {
    Value lanePart = emitInputPart(b, loc, layout, kLane, dim, lane);
    Value warpPart = emitInputPart(b, loc, layout, kWarp, dim, warp);
    Value part = lanePart && warpPart
                     ? arith::XOrIOp::create(b, loc, lanePart, warpPart)
                     : (lanePart ? lanePart : warpPart);
    threadParts.push_back(part ? part : constantI32(b, loc, 0));
  }

  SmallVector<SmallVector<Value>> coordinates;
  for (ArrayRef<int32_t> part : registerParts(ctx, layout)) {
    SmallVector<Value> &element = coordinates.emplace_back();
    for (auto [threadPart, constant] : llvm::zip_equal(threadParts, part))
      element.push_back(
          constant == 0 ? threadPart
                        : arith::XOrIOp::create(b, loc, threadPart,
                                                constantI32(b, loc, constant))
                              .getResult());
  }
  return coordinates;
}

// A public tt.func becomes a gpu.func kernel in the gpu.module. When the
// kernel needs threadgroup memory, its entry block starts with one i8
// threadgroup_alloc of the size Triton's ModuleAllocation gives, in which
// each op finds its buffer at its offset.
struct FuncOpConversion : OpConversionPattern<triton::FuncOp> {
  FuncOpConversion(const TypeConverter &converter, MLIRContext *ctx,
                   gpu::GPUModuleOp gpuModule, int threadsPerProgram,
                   const DenseMap<Operation *, int64_t> &threadgroupSizes)
      : OpConversionPattern(converter, ctx), gpuModule(gpuModule),
        threadsPerProgram(threadsPerProgram),
        threadgroupSizes(threadgroupSizes) {}

  LogicalResult
  matchAndRewrite(triton::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isPublic() || op.getNumResults() != 0)
      return rewriter.notifyMatchFailure(op, "not a kernel");
    // A kernel's buffers are in its own threadgroup memory, never passed in.
    if (llvm::any_of(op.getArgumentTypes(),
                     llvm::IsaPred<triton::gpu::MemDescType>))
      return rewriter.notifyMatchFailure(op, "buffer argument");
    TypeConverter::SignatureConversion signature(op.getNumArguments());
    if (failed(getTypeConverter()->convertSignatureArgs(op.getArgumentTypes(),
                                                        signature)))
      return rewriter.notifyMatchFailure(op, "unsupported argument type");

    gpu::GPUModuleOp module = gpuModule;
    rewriter.setInsertionPointToEnd(module.getBody());
    auto func = gpu::GPUFuncOp::create(
        rewriter, op.getLoc(), op.getName(),
        rewriter.getFunctionType(signature.getConvertedTypes(), {}));
    func->setAttr(gpu::GPUDialect::getKernelFuncAttrName(),
                  rewriter.getUnitAttr());
    func.setKnownBlockSizeAttr(
        rewriter.getDenseI32ArrayAttr({threadsPerProgram, 1, 1}));

    // Replace the generated entry block with the Triton function's body.
    rewriter.eraseBlock(&func.getBody().front());
    rewriter.inlineRegionBefore(op.getBody(), func.getBody(),
                                func.getBody().end());
    Block *entry = rewriter.applySignatureConversion(
        &func.getBody().front(), signature, getTypeConverter());
    if (int64_t size = threadgroupSizes.lookup(op)) {
      rewriter.setInsertionPointToStart(entry);
      applegpu::ThreadgroupAllocOp::create(
          rewriter, op.getLoc(),
          applegpu::PtrType::get(getContext(), rewriter.getI8Type(),
                                 applegpu::AddressSpace::Threadgroup),
          size);
    }
    rewriter.eraseOp(op);
    return success();
  }

  gpu::GPUModuleOp gpuModule;
  int threadsPerProgram;
  const DenseMap<Operation *, int64_t> &threadgroupSizes;
};

// The kernel's threadgroup memory, which FuncOpConversion allocates at the
// start of the gpu.func holding `op`, or null.
Value findThreadgroupMemory(Operation *op) {
  auto func = op->getParentOfType<gpu::GPUFuncOp>();
  if (!func)
    return {};
  auto allocs = func.getBody().front().getOps<applegpu::ThreadgroupAllocOp>();
  return allocs.empty() ? Value() : (*allocs.begin()).getResult();
}

// A ttg.barrier is a gpu.barrier that fences the same memory: Triton's local
// memory is threadgroup memory (workgroup) and its global memory device
// memory (global). Apple GPUs have no tensor memory.
struct BarrierOpConversion : OpConversionPattern<triton::gpu::BarrierOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::BarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.hasTensorRead() || op.hasTensorWrite())
      return rewriter.notifyMatchFailure(op, "fences tensor memory");
    SmallVector<Attribute> spaces;
    if (op.hasLocal())
      spaces.push_back(gpu::AddressSpaceAttr::get(
          getContext(), gpu::AddressSpace::Workgroup));
    if (op.hasGlobalRead() || op.hasGlobalWrite())
      spaces.push_back(
          gpu::AddressSpaceAttr::get(getContext(), gpu::AddressSpace::Global));
    rewriter.replaceOpWithNewOp<gpu::BarrierOp>(
        op, rewriter.getArrayAttr(spaces), /* named_barrier= */ Value(),
        /* scope= */ gpu::BarrierScopeAttr());
    return success();
  }
};

struct ReturnOpConversion : OpConversionPattern<triton::ReturnOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getNumOperands() != 0)
      return rewriter.notifyMatchFailure(op, "kernels return nothing");
    rewriter.replaceOpWithNewOp<gpu::ReturnOp>(op);
    return success();
  }
};

// Converts a Triton query of the grid along one axis to `GridOp` on the same
// axis, cast to i32: tt.get_program_id to gpu.block_id and
// tt.get_num_programs to gpu.grid_dim, since each program is one threadgroup.
template <typename SourceOp, typename GridOp>
struct GridQueryOpConversion : OpConversionPattern<SourceOp> {
  using OpConversionPattern<SourceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    static constexpr gpu::Dimension dims[] = {
        gpu::Dimension::x, gpu::Dimension::y, gpu::Dimension::z};
    Value value =
        GridOp::create(rewriter, op.getLoc(), dims[op.getAxisAsInt()]);
    rewriter.replaceOpWithNewOp<arith::IndexCastOp>(op, op.getType(), value);
    return success();
  }
};

// Each element of the range is its own index plus the start.
struct MakeRangeOpConversion : OpConversionPattern<triton::MakeRangeOp> {
  MakeRangeOpConversion(const TypeConverter &converter, MLIRContext *ctx,
                        int threadsPerWarp)
      : OpConversionPattern(converter, ctx), threadsPerWarp(threadsPerWarp) {}

  LogicalResult
  matchAndRewrite(triton::MakeRangeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto tensor = op.getType();
    if (!isa_and_nonnull<triton::gpu::DistributedEncodingTrait>(
            tensor.getEncoding()))
      return rewriter.notifyMatchFailure(op, "no distributed layout");
    Location loc = op.getLoc();
    SmallVector<Value> elements;
    for (SmallVector<Value> &coordinates :
         emitCoordinates(rewriter, loc, triton::gpu::toLinearLayout(tensor),
                         threadsPerWarp)) {
      Value index = coordinates.front();
      if (op.getStart() != 0)
        index = arith::AddIOp::create(
            rewriter, loc, index, constantI32(rewriter, loc, op.getStart()));
      elements.push_back(index);
    }
    rewriter.replaceOpWithMultiple(op, {elements});
    return success();
  }

  int threadsPerWarp;
};

// Every element of a splat is its scalar.
struct SplatOpConversion : OpConversionPattern<triton::SplatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::SplatOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> types;
    if (failed(getTypeConverter()->convertType(op.getType(), types)))
      return rewriter.notifyMatchFailure(op, "no distributed layout");
    SmallVector<Value> elements(types.size(), adaptor.getSrc().front());
    rewriter.replaceOpWithMultiple(op, {elements});
    return success();
  }
};

// A tensor constant of one value (tl.zeros, tl.full) is that value's scalar
// constant, used for every element. Other tensor constants have no
// conversion: which of their values a thread holds depends on the thread.
struct ConstantOpConversion : OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto splat = dyn_cast<SplatElementsAttr>(op.getValue());
    if (!splat)
      return rewriter.notifyMatchFailure(op, "not a splat");
    SmallVector<Type> types;
    if (failed(getTypeConverter()->convertType(op.getType(), types)))
      return rewriter.notifyMatchFailure(op, "no distributed layout");
    Value scalar = arith::ConstantOp::create(rewriter, op.getLoc(),
                                             splat.getSplatValue<TypedAttr>());
    SmallVector<Value> elements(types.size(), scalar);
    rewriter.replaceOpWithMultiple(op, {elements});
    return success();
  }
};

// Checks whether each thread holds the source elements of the result
// elements it holds, for an op whose result element at coordinates c is the
// element of its source at project(c), in layouts `src` and `result`.
//
// The thread holds them when `project` maps each basis of `result` along the
// inputs other than registers (lane, warp and block) to `src`'s. This needs a
// linear `project`, with project(a ^ b) = project(a) ^ project(b): removing
// or zeroing dimensions is linear, and so is a row-major reshape, since every
// size is a power of 2.
[[maybe_unused]] bool holdsSourceElements(
    const LinearLayout &src, const LinearLayout &result,
    function_ref<SmallVector<int32_t>(ArrayRef<int32_t>)> project) {
  for (StringAttr inDim : result.getInDimNames()) {
    if (inDim.getValue() == "register")
      continue;
    int numBits = result.getInDimSizeLog2(inDim);
    if (!src.hasInDim(inDim) || src.getInDimSizeLog2(inDim) != numBits)
      return false;
    for (int i = 0; i < numBits; ++i)
      if (!llvm::equal(project(result.getBasis(inDim, i)),
                       src.getBasis(inDim, i)))
        return false;
  }
  return true;
}

// Replaces `op`, whose result element at coordinates c is the element of its
// source at project(c), with elements each thread already holds: each
// register of the result's layout takes the first register of the source's
// whose part (registerParts) is its own part projected, its values in
// `srcValues`.
//
// Triton's verifiers of tt.expand_dims, tt.broadcast and tt.reshape without
// allow_reorder require that the thread holds that element
// (holdsSourceElements), so it is only asserted. Fails when a projected part
// has no source register.
LogicalResult replaceWithSourceRegisters(
    Operation *op, RankedTensorType srcType, ValueRange srcValues,
    function_ref<SmallVector<int32_t>(ArrayRef<int32_t>)> project,
    ConversionPatternRewriter &rewriter) {
  auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
  if (!isa_and_nonnull<triton::gpu::DistributedEncodingTrait>(
          srcType.getEncoding()) ||
      !isa_and_nonnull<triton::gpu::DistributedEncodingTrait>(
          resultType.getEncoding()))
    return rewriter.notifyMatchFailure(op, "no distributed layout");
  LinearLayout result = triton::gpu::toLinearLayout(resultType);
  assert(holdsSourceElements(triton::gpu::toLinearLayout(srcType), result,
                             project) &&
         "Triton's verifiers require each thread to hold the source elements "
         "of its result elements");

  std::map<SmallVector<int32_t>, int> srcRegisters = registersByPart(srcType);
  SmallVector<Value> elements;
  for (ArrayRef<int32_t> part : registerParts(op->getContext(), result)) {
    auto reg = srcRegisters.find(project(part));
    if (reg == srcRegisters.end())
      return rewriter.notifyMatchFailure(op, "element in no source register");
    elements.push_back(srcValues[reg->second]);
  }
  rewriter.replaceOpWithMultiple(op, {elements});
  return success();
}

// A tt.expand_dims moves no data: each register of the result takes the
// source register that holds the element at its coordinates without the new
// axis (replaceWithSourceRegisters). The source's layout is a #ttg.slice of
// the result's, and Triton's LLVM lowering keeps the source's registers as
// they are; finding each element by its coordinates also holds when the
// result has registers that repeat an element, which the #ttg.slice drops.
struct ExpandDimsOpConversion : OpConversionPattern<triton::ExpandDimsOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ExpandDimsOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    unsigned axis = op.getAxis();
    return replaceWithSourceRegisters(
        op, cast<RankedTensorType>(op.getSrc().getType()), adaptor.getSrc(),
        [&](ArrayRef<int32_t> coordinates) {
          SmallVector<int32_t> projected(coordinates);
          projected.erase(projected.begin() + axis);
          return projected;
        },
        rewriter);
  }
};

// A tt.broadcast moves no data: each register of the result takes the source
// register that holds the element at its coordinates with every dimension
// where the source has size 1 set to 0 (replaceWithSourceRegisters), as in
// Triton's LLVM lowering. A thread that holds several result elements along
// such a dimension holds one source element for all of them.
struct BroadcastOpConversion : OpConversionPattern<triton::BroadcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::BroadcastOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = cast<RankedTensorType>(op.getSrc().getType());
    ArrayRef<int64_t> srcShape = srcType.getShape();
    return replaceWithSourceRegisters(
        op, srcType, adaptor.getSrc(),
        [&](ArrayRef<int32_t> coordinates) {
          SmallVector<int32_t> projected(coordinates);
          for (auto [coordinate, size] : llvm::zip_equal(projected, srcShape))
            if (size == 1)
              coordinate = 0;
          return projected;
        },
        rewriter);
  }
};

// A tt.reshape moves no data. Without allow_reorder, each register of the
// result takes the source register that holds the element with the same
// row-major index (replaceWithSourceRegisters). allow_reorder permits any
// order of the elements, and Triton's passes can then choose a result layout
// in which a thread's elements have other row-major indices than its source
// elements, as for tl.sum(x) of a 2-D x. So the result keeps the source's
// registers in their order, as in Triton's LLVM lowering. Fails when the two
// layouts differ in registers per thread or in which threads and registers
// repeat an element (isExpensiveView), since the registers then do not match
// one to one.
struct ReshapeOpConversion : OpConversionPattern<triton::ReshapeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ReshapeOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = cast<RankedTensorType>(op.getSrc().getType());
    if (op.getAllowReorder()) {
      if (!isa_and_nonnull<triton::gpu::DistributedEncodingTrait>(
              srcType.getEncoding()) ||
          !isa_and_nonnull<triton::gpu::DistributedEncodingTrait>(
              op.getType().getEncoding()))
        return rewriter.notifyMatchFailure(op, "no distributed layout");
      if (triton::gpu::isExpensiveView(srcType, op.getType()))
        return rewriter.notifyMatchFailure(op, "registers do not match");
      rewriter.replaceOpWithMultiple(op, {llvm::to_vector(adaptor.getSrc())});
      return success();
    }
    ArrayRef<int64_t> srcShape = srcType.getShape();
    ArrayRef<int64_t> resultShape = op.getType().getShape();
    return replaceWithSourceRegisters(
        op, srcType, adaptor.getSrc(),
        [&](ArrayRef<int32_t> coordinates) {
          int64_t index = 0;
          for (auto [coordinate, size] :
               llvm::zip_equal(coordinates, resultShape))
            index = index * size + coordinate;
          SmallVector<int32_t> projected(srcShape.size());
          for (int dim = srcShape.size() - 1; dim >= 0; --dim) {
            projected[dim] = index % srcShape[dim];
            index /= srcShape[dim];
          }
          return projected;
        },
        rewriter);
  }
};

// A pointer moved by an offset: tt.addptr on a scalar pointer, or on each
// element of a pointer tensor.
struct AddPtrOpConversion : OpConversionPattern<triton::AddPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::AddPtrOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type offsetType = getElementTypeOrSelf(op.getOffset().getType());
    if (!offsetType.isInteger(32) && !offsetType.isInteger(64))
      return rewriter.notifyMatchFailure(op, "offset is not i32 or i64");
    ValueRange ptrs = adaptor.getPtr(), offsets = adaptor.getOffset();
    if (ptrs.size() != offsets.size())
      return rewriter.notifyMatchFailure(op, "operands differ in layout");
    SmallVector<Value> results;
    for (auto [ptr, offset] : llvm::zip(ptrs, offsets))
      results.push_back(applegpu::AddPtrOp::create(rewriter, op.getLoc(),
                                                   ptr.getType(), ptr, offset));
    rewriter.replaceOpWithMultiple(op, {results});
    return success();
  }
};

// Replaces a tt.bitcast of a pointer, or of each element of a pointer tensor,
// with an applegpu.ptr_cast. A pointer to i1 and a pointer to i8 convert to
// the same type, so the bitcast between them, which Triton puts before each
// load or store of a bool tensor, disappears. Bitcasts of numbers have no
// conversion, since no tested kernel uses them.
struct BitcastOpConversion : OpConversionPattern<triton::BitcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::BitcastOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type element = getElementTypeOrSelf(op.getType());
    if (!isa<triton::PointerType>(element))
      return rewriter.notifyMatchFailure(op, "not a pointer bitcast");
    Type type = getTypeConverter()->convertType(element);
    if (!type)
      return rewriter.notifyMatchFailure(op, "unsupported pointer");
    SmallVector<Value> results;
    for (Value ptr : adaptor.getSrc())
      results.push_back(
          ptr.getType() == type
              ? ptr
              : applegpu::PtrCastOp::create(rewriter, op.getLoc(), type, ptr));
    rewriter.replaceOpWithMultiple(op, {results});
    return success();
  }
};

// Replaces a tt.int_to_ptr of a 64-bit GPU address, or of each element of a
// tensor of addresses, with an applegpu.int_to_ptr, as pointer tables need. A
// tt.divisibility attribute on it, which tl.multiple_of sets, is a hint that
// AxisInfo has already read, so it is dropped.
struct IntToPtrOpConversion : OpConversionPattern<triton::IntToPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::IntToPtrOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type =
        getTypeConverter()->convertType(getElementTypeOrSelf(op.getType()));
    if (!type)
      return rewriter.notifyMatchFailure(op, "unsupported pointer");
    SmallVector<Value> results;
    for (Value address : adaptor.getSrc())
      results.push_back(
          applegpu::IntToPtrOp::create(rewriter, op.getLoc(), type, address));
    rewriter.replaceOpWithMultiple(op, {results});
    return success();
  }
};

// Replaces a tt.ptr_to_int of a pointer, or of each element of a pointer
// tensor, with an applegpu.ptr_to_int, which gives its 64-bit GPU address.
struct PtrToIntOpConversion : OpConversionPattern<triton::PtrToIntOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::PtrToIntOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> results;
    for (Value ptr : adaptor.getSrc())
      results.push_back(applegpu::PtrToIntOp::create(
          rewriter, op.getLoc(), rewriter.getI64Type(), ptr));
    rewriter.replaceOpWithMultiple(op, {results});
    return success();
  }
};

// How many adjacent elements one access through `ptr` moves, as Triton's
// NVIDIA backend decides it: the elements a thread holds that are adjacent
// and aligned in memory (AxisInfo's contiguity), as far as `mask` is the same
// for all of them, and as many of those as one applegpu.load or
// applegpu.store moves.
unsigned vectorWidth(triton::ModuleAxisInfoAnalysis &axisInfo, Value ptr,
                     Value mask) {
  unsigned width = axisInfo.getContiguity(ptr);
  if (mask)
    width = std::min(width, axisInfo.getMaskAlignment(mask));
  return applegpu::getAccessWidth(width);
}

// Loads `width` adjacent elements starting at `ptr`: one value, or a vector
// split into its elements.
SmallVector<Value> emitLoad(OpBuilder &b, Location loc, Value ptr,
                            unsigned width) {
  Type pointee = cast<applegpu::PtrType>(ptr.getType()).getPointee();
  if (width == 1)
    return {applegpu::LoadOp::create(b, loc, pointee, ptr)};
  Value vector =
      applegpu::LoadOp::create(b, loc, VectorType::get({width}, pointee), ptr);
  SmallVector<Value> elements;
  for (unsigned i = 0; i < width; ++i)
    elements.push_back(vector::ExtractOp::create(b, loc, vector, i));
  return elements;
}

// Stores `values`, adjacent elements, starting at `ptr`: one value, or a
// vector built from them.
void emitStore(OpBuilder &b, Location loc, Value ptr, ValueRange values) {
  Value value = values.front();
  if (values.size() > 1)
    value = vector::FromElementsOp::create(
        b, loc, VectorType::get({int64_t(values.size())}, value.getType()),
        values);
  applegpu::StoreOp::create(b, loc, value, ptr);
}

// Loads the elements a thread holds in groups of the op's vector width, each
// through the pointer of its first element. MSL has no masked access, so a
// masked group is loaded in an scf.if on its first element's mask, the same
// for the whole group; a masked-off element is `other`, or zero without it,
// as in Triton's NVIDIA and AMD backends. A cache policy is a hint MSL has no
// counterpart for, so it is dropped.
//
// Volatile loads have no conversion. Loads of i1 have none either, since a
// pointer to i1 becomes a pointer to bytes, and Triton's frontend loads a
// bool tensor as i8.
struct LoadOpConversion : OpConversionPattern<triton::LoadOp> {
  LoadOpConversion(const TypeConverter &converter, MLIRContext *ctx,
                   const DenseMap<Operation *, unsigned> &widths)
      : OpConversionPattern(converter, ctx), widths(widths) {}

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getIsVolatile())
      return rewriter.notifyMatchFailure(op, "volatile load");
    if (getElementTypeOrSelf(op.getType()).isInteger(1))
      return rewriter.notifyMatchFailure(op, "load of i1");
    Location loc = op.getLoc();
    ValueRange ptrs = adaptor.getPtr(), masks = adaptor.getMask(),
               others = adaptor.getOther();
    if ((!masks.empty() && masks.size() != ptrs.size()) ||
        (!others.empty() && others.size() != ptrs.size()))
      return rewriter.notifyMatchFailure(op, "operands differ in layout");
    unsigned width = std::max(widths.lookup(op), 1u);
    if (ptrs.size() % width != 0)
      return rewriter.notifyMatchFailure(op, "elements not in whole vectors");
    SmallVector<Value> zeros;
    if (!masks.empty() && others.empty()) {
      Type pointee =
          cast<applegpu::PtrType>(ptrs.front().getType()).getPointee();
      zeros.assign(width, arith::ConstantOp::create(
                              rewriter, loc,
                              cast<TypedAttr>(rewriter.getZeroAttr(pointee))));
    }

    SmallVector<Value> elements;
    for (size_t i = 0; i < ptrs.size(); i += width) {
      Value ptr = ptrs[i];
      if (masks.empty()) {
        llvm::append_range(elements, emitLoad(rewriter, loc, ptr, width));
        continue;
      }
      ValueRange fill =
          others.empty() ? ValueRange(zeros) : others.slice(i, width);
      auto ifOp = scf::IfOp::create(
          rewriter, loc, masks[i],
          [&](OpBuilder &b, Location loc) {
            scf::YieldOp::create(b, loc, emitLoad(b, loc, ptr, width));
          },
          [&](OpBuilder &b, Location loc) {
            scf::YieldOp::create(b, loc, fill);
          });
      llvm::append_range(elements, ifOp.getResults());
    }
    rewriter.replaceOpWithMultiple(op, {elements});
    return success();
  }

  const DenseMap<Operation *, unsigned> &widths;
};

// Stores the elements in groups of the op's vector width, as loads are, in
// an scf.if on the group's mask when there is one. A cache policy is
// dropped, as for loads. Stores of i1 have no conversion, as loads of i1:
// Triton's frontend extends a bool tensor to i8 before it stores it.
struct StoreOpConversion : OpConversionPattern<triton::StoreOp> {
  StoreOpConversion(const TypeConverter &converter, MLIRContext *ctx,
                    const DenseMap<Operation *, unsigned> &widths)
      : OpConversionPattern(converter, ctx), widths(widths) {}

  LogicalResult
  matchAndRewrite(triton::StoreOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (getElementTypeOrSelf(op.getValue().getType()).isInteger(1))
      return rewriter.notifyMatchFailure(op, "store of i1");
    Location loc = op.getLoc();
    ValueRange ptrs = adaptor.getPtr(), values = adaptor.getValue(),
               masks = adaptor.getMask();
    if (ptrs.size() != values.size() ||
        (!masks.empty() && masks.size() != ptrs.size()))
      return rewriter.notifyMatchFailure(op, "operands differ in layout");
    unsigned width = std::max(widths.lookup(op), 1u);
    if (ptrs.size() % width != 0)
      return rewriter.notifyMatchFailure(op, "elements not in whole vectors");
    for (size_t i = 0; i < ptrs.size(); i += width) {
      Value ptr = ptrs[i];
      ValueRange group = values.slice(i, width);
      if (masks.empty()) {
        emitStore(rewriter, loc, ptr, group);
        continue;
      }
      scf::IfOp::create(rewriter, loc, masks[i],
                        [&](OpBuilder &b, Location loc) {
                          emitStore(b, loc, ptr, group);
                          scf::YieldOp::create(b, loc);
                        });
    }
    rewriter.eraseOp(op);
    return success();
  }

  const DenseMap<Operation *, unsigned> &widths;
};

// Finds the bits of a thread's number (gpu.thread_id x) that only repeat
// elements of `type`: the free lane and warp bits of its layout. For a
// scalar, which every thread holds, they are all the bits. Zero when no two
// threads hold one element.
int32_t repeatedThreadBits(Type type, int threadsPerWarp, int numWarps) {
  int32_t laneBits = threadsPerWarp - 1, warpBits = numWarps - 1;
  if (auto tensor = dyn_cast<RankedTensorType>(type)) {
    MLIRContext *ctx = type.getContext();
    llvm::MapVector<StringAttr, int32_t> free =
        triton::gpu::toLinearLayout(tensor).getFreeVariableMasks();
    laneBits = free.lookup(StringAttr::get(ctx, "lane"));
    warpBits = free.lookup(StringAttr::get(ctx, "warp"));
  }
  return warpBits << llvm::Log2_32(threadsPerWarp) | laneBits;
}

// Maps Triton's atomic `kind` on `element` to the applegpu.atomic_rmw kind
// of the same name, with fadd as add and xchg as exch. Gives nothing for a
// pair that the op's verifier rejects, since MSL has no such atomic.
std::optional<applegpu::AtomicRMWKind> getAtomicKind(triton::RMWOp kind,
                                                     Type element) {
  using Kind = applegpu::AtomicRMWKind;
  bool isInteger = element.isInteger(32) || element.isInteger(64);
  if (kind == triton::RMWOp::FADD)
    return element.isF32() ? std::optional(Kind::Add) : std::nullopt;
  if (kind == triton::RMWOp::XCHG)
    return isInteger || element.isF32() ? std::optional(Kind::Exch)
                                        : std::nullopt;
  if (!isInteger)
    return std::nullopt;
  switch (kind) {
  case triton::RMWOp::AND:
    return Kind::And;
  case triton::RMWOp::OR:
    return Kind::Or;
  case triton::RMWOp::XOR:
    return Kind::Xor;
  case triton::RMWOp::ADD:
    return Kind::Add;
  case triton::RMWOp::MAX:
    return Kind::Max;
  case triton::RMWOp::MIN:
    return Kind::Min;
  case triton::RMWOp::UMAX:
    return Kind::UMax;
  case triton::RMWOp::UMIN:
    return Kind::UMin;
  default:
    return std::nullopt;
  }
}

// Lowers a tt.atomic_rmw to one scalar applegpu.atomic_rmw for each element
// this thread holds, in an scf.if on its mask, since MSL has no vector
// atomics. Only the thread whose repeatedThreadBits are zero updates an
// element, so that each element is updated once.
//
// release puts a fence, a gpu.barrier and a fence before the atomics, and
// acquire puts them after; acq_rel does both.
//
// Rejects the sys scope, which MSL's fences do not reach, and a used result
// that several threads hold, since only one of them gets the old value.
struct AtomicRMWOpConversion : OpConversionPattern<triton::AtomicRMWOp> {
  AtomicRMWOpConversion(const TypeConverter &converter, MLIRContext *ctx,
                        int threadsPerWarp, int numWarps)
      : OpConversionPattern(converter, ctx), threadsPerWarp(threadsPerWarp),
        numWarps(numWarps) {}

  LogicalResult
  matchAndRewrite(triton::AtomicRMWOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<applegpu::AtomicRMWKind> kind =
        getAtomicKind(op.getAtomicRmwOp(), getElementTypeOrSelf(op.getType()));
    if (!kind)
      return rewriter.notifyMatchFailure(op, "MSL has no such atomic");
    if (op.getScope() == triton::MemSyncScope::SYSTEM)
      return rewriter.notifyMatchFailure(op, "sys scope");
    applegpu::ThreadScope scope = op.getScope() == triton::MemSyncScope::CTA
                                      ? applegpu::ThreadScope::Threadgroup
                                      : applegpu::ThreadScope::Device;
    ValueRange ptrs = adaptor.getPtr(), values = adaptor.getVal(),
               masks = adaptor.getMask();
    if (ptrs.size() != values.size() ||
        (!masks.empty() && masks.size() != ptrs.size()))
      return rewriter.notifyMatchFailure(op, "operands differ in layout");
    bool resultUsed = !op.getResult().use_empty();
    int32_t repeated =
        repeatedThreadBits(op.getPtr().getType(), threadsPerWarp, numWarps);
    if (resultUsed && repeated)
      return rewriter.notifyMatchFailure(
          op, "result used, and several threads hold one element");

    // firsts[register] = the first register holding the same element, which
    // has the same part of the coordinates (registerParts).
    SmallVector<int> firsts = {0};
    if (auto tensor = dyn_cast<RankedTensorType>(op.getPtr().getType())) {
      std::map<SmallVector<int32_t>, int> seen;
      firsts.clear();
      for (auto [reg, part] : llvm::enumerate(registerParts(
               rewriter.getContext(), triton::gpu::toLinearLayout(tensor))))
        firsts.push_back(seen.try_emplace(part, reg).first->second);
    }

    Location loc = op.getLoc();
    triton::MemSemantic sem = op.getSem();
    auto emitOrdering = [&] {
      applegpu::FenceOp::create(rewriter, loc, scope);
      gpu::BarrierOp::create(rewriter, loc, gpu::AddressSpace::Global);
      applegpu::FenceOp::create(rewriter, loc, scope);
    };
    if (sem == triton::MemSemantic::RELEASE ||
        sem == triton::MemSemantic::ACQUIRE_RELEASE)
      emitOrdering();
    Value unique;
    if (repeated) {
      Value thread = arith::IndexCastOp::create(
          rewriter, loc, rewriter.getI32Type(),
          gpu::ThreadIdOp::create(rewriter, loc, gpu::Dimension::x));
      unique = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::eq,
          arith::AndIOp::create(rewriter, loc, thread,
                                constantI32(rewriter, loc, repeated)),
          constantI32(rewriter, loc, 0));
    }
    Value zero;
    if (resultUsed && !masks.empty())
      zero = arith::ConstantOp::create(
          rewriter, loc,
          cast<TypedAttr>(rewriter.getZeroAttr(values.front().getType())));

    SmallVector<Value> olds;
    for (auto [reg, first] : llvm::enumerate(firsts)) {
      if (first != static_cast<int>(reg)) {
        olds.push_back(olds[first]);
        continue;
      }
      auto emitAtomic = [&](OpBuilder &b, Location loc) -> Value {
        return applegpu::AtomicRMWOp::create(b, loc, *kind, ptrs[reg],
                                             values[reg]);
      };
      Value condition = unique;
      if (!masks.empty())
        condition = condition ? arith::AndIOp::create(rewriter, loc, condition,
                                                      masks[reg])
                                    .getResult()
                              : masks[reg];
      if (!condition) {
        olds.push_back(emitAtomic(rewriter, loc));
      } else if (!resultUsed) {
        scf::IfOp::create(rewriter, loc, condition,
                          [&](OpBuilder &b, Location loc) {
                            emitAtomic(b, loc);
                            scf::YieldOp::create(b, loc);
                          });
        olds.push_back(Value());
      } else {
        auto ifOp = scf::IfOp::create(
            rewriter, loc, condition,
            [&](OpBuilder &b, Location loc) {
              scf::YieldOp::create(b, loc, emitAtomic(b, loc));
            },
            [&](OpBuilder &b, Location loc) {
              scf::YieldOp::create(b, loc, zero);
            });
        olds.push_back(ifOp.getResult(0));
      }
    }
    if (sem == triton::MemSemantic::ACQUIRE ||
        sem == triton::MemSemantic::ACQUIRE_RELEASE)
      emitOrdering();
    if (!resultUsed) {
      rewriter.eraseOp(op);
      return success();
    }
    rewriter.replaceOpWithMultiple(op, {olds});
    return success();
  }

  int threadsPerWarp;
  int numWarps;
};

// An elementwise arith or math op on tensors becomes the same op, with the
// same attributes, on each element this thread holds. A scalar operand,
// such as arith.select's condition, is used for every element.
struct ElementwiseOpConversion : ConversionPattern {
  ElementwiseOpConversion(const TypeConverter &converter, MLIRContext *ctx)
      : ConversionPattern(converter, MatchAnyOpTypeTag(), /* benefit= */ 1,
                          ctx) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<ValueRange> operands,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<arith::ArithDialect, math::MathDialect>(op->getDialect()) ||
        !op->hasTrait<OpTrait::Elementwise>() || op->getNumResults() == 0)
      return rewriter.notifyMatchFailure(op, "not an elementwise op");
    SmallVector<SmallVector<Type>> resultTypes(op->getNumResults());
    for (auto [types, result] : llvm::zip(resultTypes, op->getResults()))
      if (failed(getTypeConverter()->convertType(result.getType(), types)))
        return rewriter.notifyMatchFailure(op, "unsupported result type");
    size_t numElements = resultTypes.front().size();
    for (ValueRange values : operands)
      if (values.size() != 1 && values.size() != numElements)
        return rewriter.notifyMatchFailure(op, "operands differ in layout");

    SmallVector<SmallVector<Value>> results(op->getNumResults());
    for (size_t i = 0; i < numElements; ++i) {
      OperationState state(op->getLoc(), op->getName());
      for (ValueRange values : operands)
        state.addOperands(values.size() == 1 ? values.front() : values[i]);
      for (ArrayRef<Type> types : resultTypes)
        state.addTypes(types[i]);
      state.addAttributes(op->getAttrs());
      Operation *element = rewriter.create(state);
      for (auto [values, result] : llvm::zip(results, element->getResults()))
        values.push_back(result);
    }
    rewriter.replaceOpWithMultiple(op, std::move(results));
    return success();
  }
};

// tt.reduce's combine region applied to `acc` and `cur`, one value per
// operand each: the region's operations cloned on them, and the values its
// tt.reduce.return gives.
SmallVector<Value> emitCombine(OpBuilder &b, Region &combine, ValueRange acc,
                               ValueRange cur) {
  Block &block = combine.front();
  IRMapping mapping;
  mapping.map(block.getArguments().take_front(acc.size()), acc);
  mapping.map(block.getArguments().drop_front(acc.size()), cur);
  for (Operation &op : block.without_terminator())
    b.clone(op, mapping);
  return llvm::map_to_vector(
      block.getTerminator()->getOperands(),
      [&](Value value) { return mapping.lookupOrDefault(value); });
}

// The register number whose bits `bits` hold `value`'s bits, in order.
unsigned depositBits(unsigned value, ArrayRef<int> bits) {
  unsigned reg = 0;
  for (auto [i, bit] : llvm::enumerate(bits))
    if (value & (1u << i))
      reg |= 1u << bit;
  return reg;
}

// The bits `bits` of `reg`, in order: the inverse of depositBits.
unsigned extractBits(unsigned reg, ArrayRef<int> bits) {
  unsigned value = 0;
  for (auto [i, bit] : llvm::enumerate(bits))
    if (reg & (1u << bit))
      value |= 1u << i;
  return value;
}

// The number of dimensions a basis moves along.
int numDimsMoved(ArrayRef<int32_t> basis) {
  return llvm::count_if(basis, [](int32_t x) { return x != 0; });
}

// The bits of input dimension `inDim` whose bases in `layout` are not zero.
// The others repeat elements: input i holds the element that input
// extractBits(i, bits) holds in the layout without them
// (removeZeroBasesAlongDim).
SmallVector<int> nonZeroBits(const LinearLayout &layout, StringAttr inDim) {
  SmallVector<int> bits;
  for (int i = 0; i < layout.getInDimSizeLog2(inDim); ++i)
    if (numDimsMoved(layout.getBasis(inDim, i)) != 0)
      bits.push_back(i);
  return bits;
}

// The gpu.subgroup_reduce reduction that does what `combine` does, when the
// region has one operand and is a single operation that gpu.subgroup_reduce
// has, on the region's two arguments in either order. Flags such as fastmath
// are dropped, which only gives up optimizations they allow.
std::optional<gpu::AllReduceOperation> getSubgroupReduction(Region &combine) {
  Block &block = combine.front();
  if (block.getNumArguments() != 2 ||
      !llvm::hasSingleElement(block.without_terminator()))
    return std::nullopt;
  Operation &op = block.front();
  Operation *yield = block.getTerminator();
  Value a = block.getArgument(0), b = block.getArgument(1);
  if (op.getNumOperands() != 2 || op.getNumResults() != 1 ||
      yield->getNumOperands() != 1 || yield->getOperand(0) != op.getResult(0) ||
      !((op.getOperand(0) == a && op.getOperand(1) == b) ||
        (op.getOperand(0) == b && op.getOperand(1) == a)))
    return std::nullopt;
  using Kind = gpu::AllReduceOperation;
  return llvm::TypeSwitch<Operation *, std::optional<Kind>>(&op)
      .Case<arith::AddFOp, arith::AddIOp>([](auto) { return Kind::ADD; })
      .Case<arith::MulFOp, arith::MulIOp>([](auto) { return Kind::MUL; })
      .Case([](arith::MinNumFOp) { return Kind::MINNUMF; })
      .Case([](arith::MaxNumFOp) { return Kind::MAXNUMF; })
      .Case([](arith::MinimumFOp) { return Kind::MINIMUMF; })
      .Case([](arith::MaximumFOp) { return Kind::MAXIMUMF; })
      .Case([](arith::MinSIOp) { return Kind::MINSI; })
      .Case([](arith::MaxSIOp) { return Kind::MAXSI; })
      .Case([](arith::MinUIOp) { return Kind::MINUI; })
      .Case([](arith::MaxUIOp) { return Kind::MAXUI; })
      .Case([](arith::AndIOp) { return Kind::AND; })
      .Case([](arith::OrIOp) { return Kind::OR; })
      .Case([](arith::XOrIOp) { return Kind::XOR; })
      .Default([](Operation *) { return std::nullopt; });
}

// Combines each element, one value per operand, with those of the lanes that
// differ from this one only along the axis in `layout`. When the combine
// region is one operation gpu.subgroup_reduce has (getSubgroupReduction),
// each run of consecutive lane bits that move along the axis is one
// gpu.subgroup_reduce, its cluster the lanes that differ in those bits, or no
// cluster when they are all the SIMD-group's bits. The ops are not marked
// uniform: nothing checks that every lane of the SIMD-group reaches the
// tt.reduce. Otherwise the values go through gpu.shuffle xor, one lane bit
// at a time from the highest, as Triton's LLVM lowering goes.
void emitLaneReduce(OpBuilder &b, Location loc, Region &combine,
                    const LinearLayout &layout, unsigned axis,
                    int threadsPerWarp,
                    MutableArrayRef<SmallVector<Value>> elements) {
  StringAttr kLane = StringAttr::get(b.getContext(), "lane");
  SmallVector<int> bits;
  for (int bit = 0; bit < layout.getInDimSizeLog2(kLane); ++bit)
    if (layout.getBasis(kLane, bit)[axis] != 0)
      bits.push_back(bit);

  if (std::optional<gpu::AllReduceOperation> reduction =
          getSubgroupReduction(combine)) {
    // Runs of consecutive bits, as (lowest bit, number of bits).
    SmallVector<std::pair<int, int>> runs;
    for (int bit : bits) {
      if (!runs.empty() && runs.back().first + runs.back().second == bit)
        ++runs.back().second;
      else
        runs.emplace_back(bit, 1);
    }
    for (SmallVector<Value> &acc : elements) {
      for (auto [lowest, numBits] : runs) {
        uint32_t size = 1u << numBits, stride = 1u << lowest;
        std::optional<uint32_t> clusterSize;
        if (size != static_cast<uint32_t>(threadsPerWarp))
          clusterSize = size;
        acc.front() = gpu::SubgroupReduceOp::create(
            b, loc, acc.front(), *reduction, /* uniform= */ false, clusterSize,
            stride);
      }
    }
    return;
  }

  for (SmallVector<Value> &acc : elements) {
    for (int bit : llvm::reverse(bits)) {
      SmallVector<Value> shuffled = llvm::map_to_vector(acc, [&](Value v) {
        return gpu::ShuffleOp::create(b, loc, v, 1 << bit, threadsPerWarp,
                                      gpu::ShuffleMode::XOR)
            .getShuffleResult();
      });
      acc = emitCombine(b, combine, acc, shuffled);
    }
  }
}

// The elements a move through threadgroup memory between two layouts of a
// tensor keeps there: one per element of the tensor, at its position in the
// tensor flattened, not swizzled.
unsigned numScratchElements(const LinearLayout &src, const LinearLayout &dst,
                            unsigned bitwidth) {
  return src.getTotalOutDimSize();
}

// For a ttg.convert_layout between two layouts in which each thread holds
// the same elements, the register of `srcType`'s layout that holds the
// element of each register of `dstType`'s, or std::nullopt when elements
// move between threads. Each thread holds the same elements when Triton's
// minimalCvtLayout of the two layouts, without their broadcast registers,
// involves registers only.
std::optional<SmallVector<int>>
getRegisterPermutation(RankedTensorType srcType, RankedTensorType dstType) {
  StringAttr kRegister = StringAttr::get(srcType.getContext(), "register");
  LinearLayout src = triton::gpu::toLinearLayout(srcType);
  LinearLayout dst = triton::gpu::toLinearLayout(dstType);
  LinearLayout conversion =
      minimalCvtLayout(src.removeZeroBasesAlongDim(kRegister),
                       dst.removeZeroBasesAlongDim(kRegister));
  SmallVector<StringAttr> dims = llvm::to_vector(conversion.getInDimNames());
  if (!dims.empty() && dims != ArrayRef<StringAttr>{kRegister})
    return std::nullopt;

  // The register bits whose bases are not zero: minimalCvtLayout numbers the
  // registers by these bits alone. A conversion without a register
  // dimension leaves each register's number as it is.
  SmallVector<int> srcBits = nonZeroBits(src, kRegister),
                   dstBits = nonZeroBits(dst, kRegister);
  SmallVector<int> permutation;
  for (int reg = 0; reg < dst.getInDimSize(kRegister); ++reg) {
    int distinct = extractBits(reg, dstBits);
    if (!dims.empty())
      distinct = conversion.apply({{kRegister, distinct}}).front().second;
    permutation.push_back(depositBits(distinct, srcBits));
  }
  return permutation;
}

// Gives the type in which ttg.convert_layout keeps an element of type
// `element` in threadgroup memory. A pointer becomes i64, its 64-bit GPU
// address, since an !applegpu.ptr cannot point to a pointer. A type that an
// !applegpu.ptr can point to stays as it is.
//
// Returns null for other types, such as i1, which have no move through
// threadgroup memory.
Type scratchElementType(Type element) {
  if (isa<triton::PointerType>(element))
    return IntegerType::get(element.getContext(), 64);
  if (applegpu::PtrType::isValidPointee(element))
    return element;
  return {};
}

// Gives the bytes of threadgroup memory an op uses while it runs, its
// scratch buffer in ModuleAllocation:
// - tt.reduce: the most that any of its moves through threadgroup memory
//   keeps there (numScratchElements of each operand);
// - ttg.convert_layout: numScratchElements of the move between its layouts,
//   each element in its scratchElementType, so 8 bytes for a pointer;
// - other ops: Triton's default.
//
// A ttg.convert_layout in which each thread keeps its elements gets none,
// since it moves no element. So does an op on a tensor without a layout, or
// a ttg.convert_layout of an element without a scratchElementType, since
// the conversion rejects both.
unsigned scratchSizeInBytes(Operation *op) {
  auto hasLayout = [](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return !tensor || isa_and_nonnull<triton::gpu::DistributedEncodingTrait>(
                          tensor.getEncoding());
  };
  if (!llvm::all_of(op->getOperandTypes(), hasLayout) ||
      !llvm::all_of(op->getResultTypes(), hasLayout))
    return 0;
  if (auto reduce = dyn_cast<triton::ReduceOp>(op))
    return ReduceOpHelper(reduce).getScratchSizeInBytes(numScratchElements);
  if (auto convert = dyn_cast<triton::gpu::ConvertLayoutOp>(op)) {
    auto srcType = cast<RankedTensorType>(convert.getSrc().getType());
    Type stored = scratchElementType(srcType.getElementType());
    if (!stored || getRegisterPermutation(srcType, convert.getType()))
      return 0;
    unsigned bitwidth = stored.getIntOrFloatBitWidth();
    return numScratchElements(triton::gpu::toLinearLayout(srcType),
                              triton::gpu::toLinearLayout(convert.getType()),
                              bitwidth) *
           bitwidth / 8;
  }
  return triton::defaultAllocationAnalysisScratchSizeFn(op);
}

// A pointer to elements of `type` at `offset` bytes in the kernel's
// threadgroup memory.
Value emitBuffer(OpBuilder &b, Location loc, Value threadgroupMemory,
                 int64_t offset, Type type) {
  Value buffer = threadgroupMemory;
  if (offset != 0)
    buffer = applegpu::AddPtrOp::create(b, loc, buffer.getType(), buffer,
                                        constantI32(b, loc, offset));
  return applegpu::PtrCastOp::create(
      b, loc,
      applegpu::PtrType::get(b.getContext(), type,
                             applegpu::AddressSpace::Threadgroup),
      buffer);
}

// Moves `elements`, one value per operand for each register of `src`, to the
// layout `dst` through an op's scratch buffer, at `offset` bytes in the
// kernel's threadgroup memory. Each thread writes its elements, each at its
// position in the tensor flattened, then, after a barrier, reads those `dst`
// gives it. Lanes holding the same element write it to the same place. Each
// operand, of type `types[i]`, has its part of the buffer at
// `operandOffsets[i]` bytes from the buffer's start.
SmallVector<SmallVector<Value>> emitMoveThroughScratch(
    OpBuilder &b, Location loc, Value threadgroupMemory, int64_t offset,
    TypeRange types, ArrayRef<unsigned> operandOffsets, const LinearLayout &src,
    const LinearLayout &dst, ArrayRef<SmallVector<Value>> elements,
    int threadsPerWarp) {
  SmallVector<Value> buffers;
  for (auto [type, operandOffset] : llvm::zip_equal(types, operandOffsets))
    buffers.push_back(
        emitBuffer(b, loc, threadgroupMemory, offset + operandOffset, type));
  auto at = [&](Value buffer, Value position) -> Value {
    return applegpu::AddPtrOp::create(b, loc, buffer.getType(), buffer,
                                      position);
  };

  SmallVector<SmallVector<Value>> positions =
      emitCoordinates(b, loc, src.flattenOuts(), threadsPerWarp);
  assert(positions.size() == elements.size() && "one element per register");
  for (auto [element, position] : llvm::zip(elements, positions))
    for (auto [value, buffer] : llvm::zip(element, buffers))
      applegpu::StoreOp::create(b, loc, value, at(buffer, position.front()));
  gpu::BarrierOp::create(b, loc, gpu::AddressSpace::Workgroup);

  SmallVector<SmallVector<Value>> moved;
  for (SmallVector<Value> &position :
       emitCoordinates(b, loc, dst.flattenOuts(), threadsPerWarp))
    moved.push_back(llvm::map_to_vector(buffers, [&](Value buffer) -> Value {
      Type type = cast<applegpu::PtrType>(buffer.getType()).getPointee();
      return applegpu::LoadOp::create(b, loc, type,
                                      at(buffer, position.front()));
    }));
  return moved;
}

// A tt.reduce, computed as Triton's LLVM lowering computes it:
// - each thread combines its elements that differ only along the axis, in a
//   pairwise tree;
// - it combines the result with those of the lanes that differ from it only
//   along the axis (emitLaneReduce);
// - while SIMD-groups hold elements at different positions along the axis,
//   the results move through threadgroup memory to the layout Triton's
//   getInterWarpReductionLayout gives, where lanes hold them instead, and
//   the lanes combine them again;
// - if the elements left are not in the result's layout, one more move
//   through threadgroup memory puts them there.
// The moves use the op's scratch buffer from ModuleAllocation, with a
// gpu.barrier before each one that writes where the previous one read.
struct ReduceOpConversion : OpConversionPattern<triton::ReduceOp> {
  ReduceOpConversion(const TypeConverter &converter, MLIRContext *ctx,
                     int threadsPerWarp,
                     const DenseMap<Operation *, int64_t> &scratchOffsets)
      : OpConversionPattern(converter, ctx), threadsPerWarp(threadsPerWarp),
        scratchOffsets(scratchOffsets) {}

  LogicalResult
  matchAndRewrite(triton::ReduceOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = cast<RankedTensorType>(op.getSrcs().front().getType());
    if (!isa_and_nonnull<triton::gpu::DistributedEncodingTrait>(
            srcType.getEncoding()))
      return rewriter.notifyMatchFailure(op, "no distributed layout");
    unsigned axis = op.getAxis();
    LinearLayout layout = triton::gpu::toLinearLayout(srcType);
    StringAttr kRegister = StringAttr::get(op.getContext(), "register");
    StringAttr kLane = StringAttr::get(op.getContext(), "lane");

    // Each basis that moves along the axis must move along it only, or
    // elements at different positions along other dimensions would be
    // combined.
    bool acrossThreads = false;
    for (const auto &[inDim, bases] : layout.getBases()) {
      for (ArrayRef<int32_t> basis : bases) {
        if (basis[axis] == 0)
          continue;
        if (numDimsMoved(basis) != 1)
          return rewriter.notifyMatchFailure(op, "basis moves diagonally");
        acrossThreads |= inDim != kRegister;
      }
    }

    // The moves through threadgroup memory, from one layout to another: one
    // per round across SIMD-groups, then perhaps one to the result's layout.
    SmallVector<std::pair<LinearLayout, LinearLayout>> moves;
    LinearLayout reduced = ReduceOpHelper::reducedRegLaneLayout(srcType, axis);
    StringAttr kAxis = *(reduced.getOutDimNames().begin() + axis);
    while (reduced.getOutDimSize(kAxis) != 1) {
      LinearLayout lanes =
          ReduceOpHelper::getInterWarpReductionLayout(reduced, axis);
      moves.emplace_back(reduced, lanes);
      reduced = ReduceOpHelper::zeroBasesAlongDimAndReorder(lanes, axis, kLane);
    }
    size_t numRounds = moves.size();
    reduced = triton::removeStandardDim(reduced, axis);
    if (auto resultType =
            dyn_cast<RankedTensorType>(op.getResult().front().getType())) {
      LinearLayout resultLayout = triton::gpu::toLinearLayout(resultType);
      // Without rounds, the op has no scratch buffer to move through.
      if (resultLayout != reduced && numRounds == 0)
        return rewriter.notifyMatchFailure(op, "result needs another layout");
      // Fewer elements than in the first round's move, so they fit.
      if (resultLayout != reduced)
        moves.emplace_back(reduced, resultLayout);
    }

    for (Type type : op.getElementTypes()) {
      if (acrossThreads && !type.isIntOrFloat())
        return rewriter.notifyMatchFailure(op, "operand cannot be shuffled");
      if (!moves.empty() && !applegpu::PtrType::isValidPointee(type))
        return rewriter.notifyMatchFailure(
            op, "operand cannot be kept in threadgroup memory");
    }
    Value threadgroupMemory;
    int64_t offset = scratchOffsets.lookup(op);
    if (!moves.empty()) {
      threadgroupMemory = findThreadgroupMemory(op);
      if (!threadgroupMemory || !scratchOffsets.contains(op))
        return rewriter.notifyMatchFailure(op, "no threadgroup memory");
    }

    // Register bits that move along the axis, and those that move along other
    // dimensions only. A register bit that moves nowhere repeats elements,
    // so the registers where it is set are left out.
    SmallVector<int> axisBits, otherBits;
    for (int i = 0; i < layout.getInDimSizeLog2(kRegister); ++i) {
      ArrayRef<int32_t> basis = layout.getBasis(kRegister, i);
      if (basis[axis] != 0)
        axisBits.push_back(i);
      else if (numDimsMoved(basis) != 0)
        otherBits.push_back(i);
    }

    Location loc = op.getLoc();
    Region &combine = op.getCombineOp();
    ArrayRef<ValueRange> srcs = adaptor.getSrcs();
    // The elements left in each thread, one value per operand each.
    SmallVector<SmallVector<Value>> elements;
    for (unsigned out = 0; out < (1u << otherBits.size()); ++out) {
      SmallVector<SmallVector<Value>> tree;
      for (unsigned k = 0; k < (1u << axisBits.size()); ++k) {
        unsigned reg = depositBits(out, otherBits) | depositBits(k, axisBits);
        tree.push_back(llvm::map_to_vector(
            srcs, [&](ValueRange values) { return values[reg]; }));
      }
      while (tree.size() > 1) {
        SmallVector<SmallVector<Value>> next;
        for (size_t i = 0; i + 1 < tree.size(); i += 2)
          next.push_back(emitCombine(rewriter, combine, tree[i], tree[i + 1]));
        tree = std::move(next);
      }
      elements.push_back(std::move(tree.front()));
    }
    emitLaneReduce(rewriter, loc, combine, layout, axis, threadsPerWarp,
                   elements);
    for (auto [i, move] : llvm::enumerate(moves)) {
      if (i > 0)
        gpu::BarrierOp::create(rewriter, loc, gpu::AddressSpace::Workgroup);
      ReduceOpHelper::ScratchConfig config =
          ReduceOpHelper(op).getScratchConfig(move.first, move.second,
                                              numScratchElements);
      elements = emitMoveThroughScratch(
          rewriter, loc, threadgroupMemory, offset, op.getElementTypes(),
          config.offsets, move.first, move.second, elements, threadsPerWarp);
      if (i < numRounds)
        emitLaneReduce(rewriter, loc, combine, move.second, axis,
                       threadsPerWarp, elements);
    }

    SmallVector<SmallVector<Value>> results(op.getNumResults());
    for (ArrayRef<Value> element : elements)
      for (auto [values, value] : llvm::zip(results, element))
        values.push_back(value);
    rewriter.replaceOpWithMultiple(op, std::move(results));
    return success();
  }

  int threadsPerWarp;
  const DenseMap<Operation *, int64_t> &scratchOffsets;
};

// Converts a ttg.convert_layout. When each thread holds the same elements in
// both layouts, only the registers that hold them change
// (getRegisterPermutation), which takes no code. Otherwise every element goes
// through threadgroup memory (emitMoveThroughScratch): each thread writes its
// elements to the op's scratch buffer from ModuleAllocation, flattened and
// not swizzled. After a barrier, it reads those of the new layout.
//
// A pointer goes through threadgroup memory as its 64-bit GPU address
// (scratchElementType): an applegpu.ptr_to_int before the store, and an
// applegpu.int_to_ptr after the load.
//
// Elements also go through threadgroup memory within one SIMD-group, with no
// shuffles. Rejects an element without a scratchElementType, such as i1,
// since threadgroup memory cannot keep it.
struct ConvertLayoutOpConversion
    : OpConversionPattern<triton::gpu::ConvertLayoutOp> {
  ConvertLayoutOpConversion(
      const TypeConverter &converter, MLIRContext *ctx, int threadsPerWarp,
      const DenseMap<Operation *, int64_t> &scratchOffsets)
      : OpConversionPattern(converter, ctx), threadsPerWarp(threadsPerWarp),
        scratchOffsets(scratchOffsets) {}

  LogicalResult
  matchAndRewrite(triton::gpu::ConvertLayoutOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = cast<RankedTensorType>(op.getSrc().getType());
    RankedTensorType dstType = op.getType();
    if (!isa_and_nonnull<triton::gpu::DistributedEncodingTrait>(
            srcType.getEncoding()) ||
        !isa_and_nonnull<triton::gpu::DistributedEncodingTrait>(
            dstType.getEncoding()))
      return rewriter.notifyMatchFailure(op, "no distributed layout");
    ValueRange values = adaptor.getSrc();
    SmallVector<SmallVector<Value>> results(1);

    if (std::optional<SmallVector<int>> permutation =
            getRegisterPermutation(srcType, dstType)) {
      for (int reg : *permutation)
        results.front().push_back(values[reg]);
      rewriter.replaceOpWithMultiple(op, std::move(results));
      return success();
    }

    Type element = getTypeConverter()->convertType(srcType.getElementType());
    Type stored = scratchElementType(srcType.getElementType());
    if (!element || !stored)
      return rewriter.notifyMatchFailure(
          op, "element cannot be kept in threadgroup memory");
    Value threadgroupMemory = findThreadgroupMemory(op);
    if (!threadgroupMemory || !scratchOffsets.contains(op))
      return rewriter.notifyMatchFailure(op, "no threadgroup memory");
    Location loc = op.getLoc();
    bool isPointer = isa<applegpu::PtrType>(element);
    SmallVector<SmallVector<Value>> elements =
        llvm::map_to_vector(values, [&](Value value) {
          if (isPointer)
            value = applegpu::PtrToIntOp::create(rewriter, loc, stored, value);
          return SmallVector<Value>{value};
        });
    elements = emitMoveThroughScratch(
        rewriter, loc, threadgroupMemory, scratchOffsets.lookup(op), stored,
        /* operandOffsets= */ {0}, triton::gpu::toLinearLayout(srcType),
        triton::gpu::toLinearLayout(dstType), elements, threadsPerWarp);
    for (ArrayRef<Value> moved : elements) {
      Value value = moved.front();
      if (isPointer)
        value = applegpu::IntToPtrOp::create(rewriter, loc, element, value);
      results.front().push_back(value);
    }
    rewriter.replaceOpWithMultiple(op, std::move(results));
    return success();
  }

  int threadsPerWarp;
  const DenseMap<Operation *, int64_t> &scratchOffsets;
};

// Fails, with the reason, when emitLocalAccess cannot move the elements of a
// tensor of type `tensor` to or from a buffer of type `memDesc`.
LogicalResult checkLocalAccess(ConversionPatternRewriter &rewriter,
                               Operation *op, triton::gpu::MemDescType memDesc,
                               RankedTensorType tensor) {
  if (!isa<triton::gpu::SharedMemorySpaceAttr>(memDesc.getMemorySpace()) ||
      !isa<triton::gpu::SharedEncodingTrait>(memDesc.getEncoding()))
    return rewriter.notifyMatchFailure(op, "buffer not in shared memory");
  if (!applegpu::PtrType::isValidPointee(memDesc.getElementType()))
    return rewriter.notifyMatchFailure(
        op, "element cannot be kept in threadgroup memory");
  if (!isa_and_nonnull<triton::gpu::DistributedEncodingTrait>(
          tensor.getEncoding()))
    return rewriter.notifyMatchFailure(op, "no distributed layout");
  // Padding is not a LinearLayout, and a partitioned buffer is several
  // buffers.
  if (triton::gpu::isPaddedEncoding(memDesc.getEncoding()) ||
      isa<triton::gpu::PartitionedSharedEncodingAttr>(memDesc.getEncoding()))
    return rewriter.notifyMatchFailure(op, "padded or partitioned buffer");
  // A view's elements start elsewhere in its buffer.
  if (memDesc.getShape() != memDesc.getAllocShape())
    return rewriter.notifyMatchFailure(op, "view of a buffer");
  StringAttr kBlock = StringAttr::get(op->getContext(), "block");
  if (triton::gpu::toLinearLayout(memDesc).getInDimSize(kBlock) != 1 ||
      triton::gpu::toLinearLayout(tensor).getInDimSize(kBlock) != 1)
    return rewriter.notifyMatchFailure(op, "more than one CTA");
  return success();
}

// Stores `values`, the elements a thread holds of a tensor of type `tensor`,
// one per register, to `buffer`, a pointer to the first element of a buffer
// of type `memDesc`; with no values, loads them from it instead and returns
// them. As in Triton's lowering, the tensor's layout, without the registers
// that repeat an element (zero register bases), composed with the inverse of
// the buffer's shared layout (invertAndComposeLocal) gives the offset of
// each element in the buffer, swizzle included, from (register, lane,
// warp); emitCoordinates emits it. A repeated element is stored once, and
// loaded once for all the registers that hold it. Lanes and SIMD-groups
// that hold the same element store the same value to the same place.
SmallVector<Value> emitLocalAccess(OpBuilder &b, Location loc, Value buffer,
                                   triton::gpu::MemDescType memDesc,
                                   RankedTensorType tensor, ValueRange values,
                                   int threadsPerWarp) {
  MLIRContext *ctx = b.getContext();
  StringAttr kRegister = StringAttr::get(ctx, "register");
  StringAttr kLane = StringAttr::get(ctx, "lane");
  StringAttr kWarp = StringAttr::get(ctx, "warp");
  StringAttr kBlock = StringAttr::get(ctx, "block");
  StringAttr kOffset = StringAttr::get(ctx, "offset");
  LinearLayout layout = triton::gpu::toLinearLayout(tensor);
  LinearLayout offsets =
      triton::invertAndComposeLocal(triton::gpu::toLinearLayout(memDesc),
                                    layout.removeZeroBasesAlongDim(kRegister),
                                    {kBlock})
          .sublayout({kRegister, kLane, kWarp}, {kOffset});
  SmallVector<int> bits = nonZeroBits(layout, kRegister);
  Type type = cast<applegpu::PtrType>(buffer.getType()).getPointee();

  SmallVector<Value> loaded;
  for (auto [i, offset] :
       llvm::enumerate(emitCoordinates(b, loc, offsets, threadsPerWarp))) {
    Value ptr = applegpu::AddPtrOp::create(b, loc, buffer.getType(), buffer,
                                           offset.front());
    if (values.empty())
      loaded.push_back(applegpu::LoadOp::create(b, loc, type, ptr));
    else
      applegpu::StoreOp::create(b, loc, values[depositBits(i, bits)], ptr);
  }
  if (!values.empty())
    return {};
  return llvm::map_to_vector(
      llvm::seq<unsigned>(layout.getInDimSize(kRegister)),
      [&](unsigned reg) { return loaded[extractBits(reg, bits)]; });
}

// A ttg.local_alloc of a tensor: its buffer is where Triton's
// ModuleAllocation places it in the kernel's threadgroup memory
// (emitBuffer), and each thread stores the elements it holds there
// (emitLocalAccess). ModuleMembarAnalysis puts a ttg.barrier between these
// stores and the reads of the buffer. A local_alloc without a tensor, whose
// buffer other ops write, has no conversion.
struct LocalAllocOpConversion : OpConversionPattern<triton::gpu::LocalAllocOp> {
  LocalAllocOpConversion(const TypeConverter &converter, MLIRContext *ctx,
                         int threadsPerWarp,
                         const DenseMap<Operation *, int64_t> &allocOffsets)
      : OpConversionPattern(converter, ctx), threadsPerWarp(threadsPerWarp),
        allocOffsets(allocOffsets) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalAllocOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getSrc())
      return rewriter.notifyMatchFailure(op, "no tensor to store");
    triton::gpu::MemDescType memDesc = op.getType();
    auto tensor = cast<RankedTensorType>(op.getSrc().getType());
    if (failed(checkLocalAccess(rewriter, op, memDesc, tensor)))
      return failure();
    Value threadgroupMemory = findThreadgroupMemory(op);
    auto offset = allocOffsets.find(op);
    if (!threadgroupMemory || offset == allocOffsets.end())
      return rewriter.notifyMatchFailure(op, "no threadgroup memory");
    Location loc = op.getLoc();
    Value buffer = emitBuffer(rewriter, loc, threadgroupMemory, offset->second,
                              memDesc.getElementType());
    emitLocalAccess(rewriter, loc, buffer, memDesc, tensor, adaptor.getSrc(),
                    threadsPerWarp);
    rewriter.replaceOp(op, buffer);
    return success();
  }

  int threadsPerWarp;
  const DenseMap<Operation *, int64_t> &allocOffsets;
};

// A ttg.local_load: each thread loads the elements it holds in the result's
// layout from the buffer (emitLocalAccess).
struct LocalLoadOpConversion : OpConversionPattern<triton::gpu::LocalLoadOp> {
  LocalLoadOpConversion(const TypeConverter &converter, MLIRContext *ctx,
                        int threadsPerWarp)
      : OpConversionPattern(converter, ctx), threadsPerWarp(threadsPerWarp) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalLoadOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    triton::gpu::MemDescType memDesc = op.getSrc().getType();
    RankedTensorType tensor = op.getType();
    if (failed(checkLocalAccess(rewriter, op, memDesc, tensor)))
      return failure();
    SmallVector<Value> elements =
        emitLocalAccess(rewriter, op.getLoc(), adaptor.getSrc().front(),
                        memDesc, tensor, /* values= */ {}, threadsPerWarp);
    rewriter.replaceOpWithMultiple(op, {elements});
    return success();
  }

  int threadsPerWarp;
};

// A tt.dot whose result has a #ttg.blocked layout: the dot
// apple-accelerate-matmul leaves when simdgroup_matrix does not fit, which
// Triton lowers with FMA (parametricConvertFMADot). Its operands then have
// that layout's #ttg.dot_op layouts, in which lanes and SIMD-groups move
// along M in a and along N in b as they do in the result, and each thread
// holds all of K in registers. So each a[m][k] and b[k][n] a result element
// needs is in the thread's own registers: the first whose registerParts are
// the result register's, with k in place of n (a) or of m (b). Each result
// element is its accumulator element followed by
// c = math.fma(a[m][k], b[k][n], c) for k from 0 up, in the order Triton's
// FMA lowering adds the products.
//
// a, b and c must have one float type, f32 or f16. The input precision is
// ignored, as Triton's FMA lowering ignores it: it only allows rounding f32
// operands (to tf32 or bf16), which FMA does not do. A nonzero
// maxNumImpreciseAcc, which only fp8 dots use, has no conversion.
struct DotOpConversion : OpConversionPattern<triton::DotOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::DotOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    RankedTensorType aType = op.getA().getType(), bType = op.getB().getType(),
                     resultType = op.getType();
    // Triton's verifier gives operands with layouts the #ttg.dot_op layouts
    // of the result's.
    if (!isa_and_nonnull<triton::gpu::BlockedEncodingAttr>(
            resultType.getEncoding()) ||
        !aType.getEncoding())
      return rewriter.notifyMatchFailure(op, "not a dot in a blocked layout");
    Type element = resultType.getElementType();
    if (!element.isF32() && !element.isF16())
      return rewriter.notifyMatchFailure(op, "result is not f32 or f16");
    if (aType.getElementType() != element || bType.getElementType() != element)
      return rewriter.notifyMatchFailure(op,
                                         "operand type is not the result's");
    if (op.getMaxNumImpreciseAcc() != 0)
      return rewriter.notifyMatchFailure(op, "maxNumImpreciseAcc is not 0");

    std::map<SmallVector<int32_t>, int> aRegisters = registersByPart(aType),
                                        bRegisters = registersByPart(bType);

    // The registers of a and b each result element multiplies, k from 0 up.
    unsigned rank = resultType.getRank();
    int64_t numK = aType.getShape().back();
    SmallVector<SmallVector<std::pair<int, int>>> products;
    for (SmallVector<int32_t> &part : registerParts(
             op.getContext(), triton::gpu::toLinearLayout(resultType))) {
      SmallVector<std::pair<int, int>> &terms = products.emplace_back();
      for (int32_t k = 0; k < numK; ++k) {
        SmallVector<int32_t> aPart = part, bPart = part;
        aPart[rank - 1] = k;
        bPart[rank - 2] = k;
        auto a = aRegisters.find(aPart), b = bRegisters.find(bPart);
        if (a == aRegisters.end() || b == bRegisters.end())
          return rewriter.notifyMatchFailure(op, "operand in another thread");
        terms.emplace_back(a->second, b->second);
      }
    }

    ValueRange as = adaptor.getA(), bs = adaptor.getB(), cs = adaptor.getC();
    SmallVector<Value> results;
    for (auto [c, terms] : llvm::zip_equal(cs, products)) {
      Value sum = c;
      for (auto [a, b] : terms)
        sum = math::FmaOp::create(rewriter, op.getLoc(), as[a], bs[b], sum);
      results.push_back(sum);
    }
    rewriter.replaceOpWithMultiple(op, {results});
    return success();
  }
};

// Finds, for each 8x8 fragment of `type` (one simdgroup_matrix), the two
// registers this thread holds in it: fragments[top-left corner of the
// fragment] = {left element, right element}.
//
// Each thread holds two side-by-side elements of every fragment. So a
// register's fragment is its position in thread 0 rounded down to
// multiples of 8, and an odd column means the right element.
//
// Correct only when both sizes of `type` are multiples of 8, as
// SimdgroupDotOpConversion checks: below 8, toLinearLayout gives some lanes
// a zero basis, and a fragment repeats elements.
std::map<SmallVector<int32_t>, std::array<int, 2>>
fragmentRegisters(RankedTensorType type) {
  constexpr int32_t size = applegpu::simdgroupMatrixSize;
  std::map<SmallVector<int32_t>, std::array<int, 2>> fragments;
  for (auto [reg, part] : llvm::enumerate(
           registerParts(type.getContext(), triton::gpu::toLinearLayout(type))))
    fragments[{part[0] & -size, part[1] & -size}][part[1] & 1] = reg;
  return fragments;
}

// Lowers a tt.dot whose result has the #apple_tt.simdgroup_mma layout to
// SIMD-group matrix products, one 8x8 fragment of the result at a time.
//
// Each fragment of a, b and c becomes a simdgroup_matrix built from the two
// registers this thread holds in it (fragmentRegisters). A result fragment
// (m, n) starts as c's fragment (m, n), adds a(m, k) * b(k, n) for
// k = 0, 8, 16, ... (applegpu.simdgroup_multiply_accumulate), and goes back
// into two registers (applegpu.thread_elements).
//
// Only the dots apple-accelerate-matmul gives this layout convert: a and b
// of one type (f16, bf16 or f32), c of f32, and M, N and K multiples of 8
// (with K below 8, a fragment would repeat elements and count products
// twice). f32 is multiplied in full f32
// (test/Integration/Triton/simdgroup_dot.py), so the input precision is
// ignored. A nonzero maxNumImpreciseAcc does not convert.
struct SimdgroupDotOpConversion : OpConversionPattern<triton::DotOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::DotOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    RankedTensorType aType = op.getA().getType(), bType = op.getB().getType(),
                     resultType = op.getType();
    if (!isa_and_nonnull<SimdgroupMmaEncodingAttr>(resultType.getEncoding()) ||
        !aType.getEncoding())
      return rewriter.notifyMatchFailure(op,
                                         "not a dot in a simdgroup_mma layout");
    Type input = aType.getElementType();
    if ((!input.isF16() && !input.isBF16() && !input.isF32()) ||
        bType.getElementType() != input || !resultType.getElementType().isF32())
      return rewriter.notifyMatchFailure(
          op, "operands are not one of f16, bf16 or f32, or result not f32");
    if (op.getMaxNumImpreciseAcc() != 0)
      return rewriter.notifyMatchFailure(op, "maxNumImpreciseAcc is not 0");
    constexpr int32_t size = applegpu::simdgroupMatrixSize;
    int64_t numK = aType.getShape()[1];
    if (resultType.getShape()[0] % size != 0 ||
        resultType.getShape()[1] % size != 0 || numK % size != 0)
      return rewriter.notifyMatchFailure(op,
                                         "M, N or K is not a multiple of 8");

    Location loc = op.getLoc();
    using Matrices = std::map<SmallVector<int32_t>, Value>;
    auto vectorType = [](RankedTensorType type) {
      return VectorType::get({2}, type.getElementType());
    };
    // Builds one simdgroup_matrix per fragment of `type` from this thread's
    // registers `values`, keyed like fragmentRegisters.
    auto toMatrices = [&](RankedTensorType type, ValueRange values) {
      auto matrixType = applegpu::SimdgroupMatrixType::get(
          op.getContext(), size, size, type.getElementType());
      Matrices matrices;
      for (auto &[origin, registers] : fragmentRegisters(type)) {
        Value elements = vector::FromElementsOp::create(
            rewriter, loc, vectorType(type),
            ValueRange{values[registers[0]], values[registers[1]]});
        matrices[origin] = applegpu::FromThreadElementsOp::create(
            rewriter, loc, matrixType, elements);
      }
      return matrices;
    };
    // The matrix of the fragment whose top-left corner is (row, col).
    auto fragment = [](const Matrices &matrices, int32_t row, int32_t col) {
      auto it = matrices.find({row, col});
      assert(it != matrices.end() && "the layouts give every fragment");
      return it->second;
    };
    Matrices as = toMatrices(aType, adaptor.getA()),
             bs = toMatrices(bType, adaptor.getB()),
             cs = toMatrices(resultType, adaptor.getC());

    SmallVector<Value> results(adaptor.getC().size());
    for (auto &[origin, registers] : fragmentRegisters(resultType)) {
      Value sum = fragment(cs, origin[0], origin[1]);
      for (int32_t k = 0; k < numK; k += size)
        sum = applegpu::SimdgroupMultiplyAccumulateOp::create(
            rewriter, loc, fragment(as, origin[0], k),
            fragment(bs, k, origin[1]), sum);
      Value elements = applegpu::ThreadElementsOp::create(
          rewriter, loc, vectorType(resultType), sum);
      for (auto [i, reg] : llvm::enumerate(registers))
        results[reg] = vector::ExtractOp::create(rewriter, loc, elements, i);
    }
    rewriter.replaceOpWithMultiple(op, {results});
    return success();
  }
};

struct ConvertTritonToAppleGPUPass
    : impl::ConvertTritonToAppleGPUBase<ConvertTritonToAppleGPUPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    int threadsPerWarp =
        triton::gpu::TritonGPUDialect::getThreadsPerWarp(module);
    int threadsPerProgram =
        triton::gpu::lookupNumWarps(module) * threadsPerWarp;

    // Lifts the blocks of each tt.func to scf ops with upstream's
    // transformCFGToSCF, before Triton's analyses below, since MSL has no
    // goto. Triton ends a kernel early with a cf.cond_br to a block that
    // holds only tt.return. Each becomes an scf.if, with the rest of the
    // kernel on its other side. Early returns that share one tt.return block
    // also leave an empty scf.index_switch, which the canonicalizer after the
    // conversion removes.
    //
    // An early return inside an if whose other path goes on leaves an
    // scf.index_switch, which the emitter does not print. A loop of blocks
    // with no exit fails in the lift; Triton's loops are scf ops.
    ControlFlowToSCFTransformation transformation;
    for (auto func : module.getOps<triton::FuncOp>()) {
      DominanceInfo dominance(func);
      if (failed(transformCFGToSCF(func.getBody(), transformation, dominance)))
        return signalPassFailure();
    }

    // Triton's AxisInfo finds a value's results through its tt.func, so the
    // vector width of each load and store is computed before the conversion
    // moves the body into a gpu.func.
    triton::ModuleAxisInfoAnalysis axisInfo(module);
    DenseMap<Operation *, unsigned> widths;
    module.walk([&](Operation *op) {
      if (auto load = dyn_cast<triton::LoadOp>(op))
        widths[op] = vectorWidth(axisInfo, load.getPtr(), load.getMask());
      else if (auto store = dyn_cast<triton::StoreOp>(op))
        widths[op] = vectorWidth(axisInfo, store.getPtr(), store.getMask());
    });

    // Triton's ModuleAllocation places the threadgroup memory each op uses
    // while it runs (its scratch buffer), and the buffer of each
    // ttg.local_alloc, in one buffer per kernel, and ModuleMembarAnalysis
    // inserts a ttg.barrier where an op would write or read threadgroup
    // memory before other threads are done with it. Both work on tt.func,
    // so they run before the conversion too. In between, as in Triton's
    // AllocateSharedMemory pass, each buffer's offset is attached to its op:
    // a ttg.local_alloc of a tensor reports its write only once it has one.
    ModuleAllocation allocation(module, scratchSizeInBytes);
    triton::gpu::attachAllocationSizeAndOffsetAttr(module, allocation);
    ModuleMembarAnalysis membar(allocation);
    membar.run();
    DenseMap<Operation *, int64_t> threadgroupSizes, scratchOffsets,
        allocOffsets;
    for (auto func : module.getOps<triton::FuncOp>()) {
      Allocation *funcAllocation = allocation.getFuncData(func);
      threadgroupSizes[func] = funcAllocation->getSharedMemorySize();
      func.walk([&](Operation *op) {
        Allocation::BufferId id = funcAllocation->getBufferId(op);
        if (id != Allocation::InvalidBufferId)
          scratchOffsets[op] = funcAllocation->getOffset(id);
        // A partitioned buffer is several, which the conversion rejects.
        if (auto alloc = dyn_cast<triton::gpu::LocalAllocOp>(op)) {
          SmallVector<Allocation::BufferId> ids =
              funcAllocation->getBufferIds(alloc.getResult());
          if (ids.size() == 1)
            allocOffsets[op] = funcAllocation->getOffset(ids.front());
        }
      });
    }

    module->setAttr(gpu::GPUDialect::getContainerModuleAttrName(),
                    UnitAttr::get(ctx));
    OpBuilder builder(ctx);
    builder.setInsertionPointToEnd(module.getBody());
    auto gpuModule =
        gpu::GPUModuleOp::create(builder, module.getLoc(), "kernels");

    AppleGPUTypeConverter converter;
    ConversionTarget target(*ctx);
    target.addLegalOp<ModuleOp>();
    target.addLegalDialect<gpu::GPUDialect, applegpu::AppleGPUDialect>();
    // arith and math on scalars stay; on tensors they must be converted.
    target.addDynamicallyLegalDialect<arith::ArithDialect, math::MathDialect>(
        [&](Operation *op) { return converter.isLegal(op); });
    // The vectors of wide accesses.
    target.addLegalOp<vector::ExtractOp, vector::FromElementsOp>();
    RewritePatternSet patterns(ctx);
    // An scf.for is converted by upstream's structural type conversion of scf
    // ops, which applies the 1:N type conversion to the loop's iter_args, the
    // arguments of its body and its results: in place of each tensor, the
    // loop carries one iter_arg per element the thread holds, in the order
    // of its registers, and its scf.yield yields them. Pointers carried
    // become device pointers, and other scalars stay as they are; a loop
    // without tensors or pointers is legal as it is, and only the ops in its
    // body are converted. Its legality also keeps the scf.if of masked
    // accesses, which the patterns below create with converted types.
    scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                         target);
    patterns.add<FuncOpConversion>(converter, ctx, gpuModule, threadsPerProgram,
                                   threadgroupSizes);
    patterns
        .add<ReturnOpConversion,
             GridQueryOpConversion<triton::GetProgramIdOp, gpu::BlockIdOp>,
             GridQueryOpConversion<triton::GetNumProgramsOp, gpu::GridDimOp>>(
            converter, ctx);
    patterns
        .add<SplatOpConversion, ConstantOpConversion, AddPtrOpConversion,
             BitcastOpConversion, IntToPtrOpConversion, PtrToIntOpConversion>(
            converter, ctx);
    patterns.add<ExpandDimsOpConversion, BroadcastOpConversion,
                 ReshapeOpConversion>(converter, ctx);
    patterns.add<LoadOpConversion, StoreOpConversion>(converter, ctx, widths);
    patterns.add<AtomicRMWOpConversion>(converter, ctx, threadsPerWarp,
                                        threadsPerProgram / threadsPerWarp);
    patterns.add<ElementwiseOpConversion, BarrierOpConversion, DotOpConversion>(
        converter, ctx);
    patterns.add<SimdgroupDotOpConversion>(converter, ctx);
    patterns.add<MakeRangeOpConversion>(converter, ctx, threadsPerWarp);
    patterns.add<ReduceOpConversion, ConvertLayoutOpConversion>(
        converter, ctx, threadsPerWarp, scratchOffsets);
    patterns.add<LocalAllocOpConversion>(converter, ctx, threadsPerWarp,
                                         allocOffsets);
    patterns.add<LocalLoadOpConversion>(converter, ctx, threadsPerWarp);
    if (failed(applyFullConversion(module, target, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace
} // namespace mlir::apple_tt
