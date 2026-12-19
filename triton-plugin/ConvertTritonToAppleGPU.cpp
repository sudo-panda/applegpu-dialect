#include "AppleTT.h"

#include "applegpu/Dialect/AppleGPU/IR/AppleGPUOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"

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
    // Triton's global memory is MSL's device memory. Other pointers (to
    // tensor descriptors, or Triton's constant space) have no conversion.
    addConversion([](triton::PointerType ptr) -> Type {
      if (ptr.getAddressSpace() != triton::PtrAddrSpace::Global)
        return {};
      return applegpu::PtrType::get(ptr.getContext(), ptr.getPointeeType(),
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

// The coordinates of every element this thread holds in `tensor`'s layout:
// coordinates[register][dimension], as i32. A LinearLayout is XOR-linear,
// so each coordinate is a constant per register XOR the part the thread's
// lane and warp give, which is computed once from gpu.thread_id.
SmallVector<SmallVector<Value>> emitCoordinates(OpBuilder &b, Location loc,
                                                RankedTensorType tensor,
                                                int threadsPerWarp) {
  MLIRContext *ctx = b.getContext();
  LinearLayout layout = triton::gpu::toLinearLayout(tensor);
  StringAttr kRegister = StringAttr::get(ctx, "register");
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

  int numRegisters = layout.getInDimSize(kRegister);
  SmallVector<SmallVector<Value>> coordinates(numRegisters);
  for (int r = 0; r < numRegisters; ++r) {
    for (auto [d, dim] : llvm::enumerate(dims)) {
      int32_t constant = 0;
      for (int bit = 0; (1 << bit) < numRegisters; ++bit)
        if (r & (1 << bit))
          constant ^= layout.getBasis(kRegister, bit, dim);
      coordinates[r].push_back(
          constant == 0 ? threadParts[d]
                        : arith::XOrIOp::create(b, loc, threadParts[d],
                                                constantI32(b, loc, constant))
                              .getResult());
    }
  }
  return coordinates;
}

// A public tt.func becomes a gpu.func kernel in the gpu.module.
struct FuncOpConversion : OpConversionPattern<triton::FuncOp> {
  FuncOpConversion(const TypeConverter &converter, MLIRContext *ctx,
                   gpu::GPUModuleOp gpuModule, int threadsPerProgram)
      : OpConversionPattern(converter, ctx), gpuModule(gpuModule),
        threadsPerProgram(threadsPerProgram) {}

  LogicalResult
  matchAndRewrite(triton::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isPublic() || op.getNumResults() != 0)
      return rewriter.notifyMatchFailure(op, "not a kernel");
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
    rewriter.applySignatureConversion(&func.getBody().front(), signature,
                                      getTypeConverter());
    rewriter.eraseOp(op);
    return success();
  }

  gpu::GPUModuleOp gpuModule;
  int threadsPerProgram;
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

// The program's index along an axis is the threadgroup's position in the
// grid.
struct GetProgramIdOpConversion : OpConversionPattern<triton::GetProgramIdOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::GetProgramIdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    static constexpr gpu::Dimension dims[] = {
        gpu::Dimension::x, gpu::Dimension::y, gpu::Dimension::z};
    Value id =
        gpu::BlockIdOp::create(rewriter, op.getLoc(), dims[op.getAxisAsInt()]);
    rewriter.replaceOpWithNewOp<arith::IndexCastOp>(op, op.getType(), id);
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
         emitCoordinates(rewriter, loc, tensor, threadsPerWarp)) {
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

// The elements a thread holds are loaded in groups of the op's vector width,
// each through the pointer of its first element. MSL has no masked access,
// so a masked group is loaded in an scf.if on its first element's mask, the
// same for the whole group; a masked-off element is `other`, or zero without
// it, as in Triton's NVIDIA and AMD backends. A cache policy is a hint MSL
// has no counterpart for, so it is dropped; volatile loads have no
// conversion.
struct LoadOpConversion : OpConversionPattern<triton::LoadOp> {
  LoadOpConversion(const TypeConverter &converter, MLIRContext *ctx,
                   const DenseMap<Operation *, unsigned> &widths)
      : OpConversionPattern(converter, ctx), widths(widths) {}

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getIsVolatile())
      return rewriter.notifyMatchFailure(op, "volatile load");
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

// The elements are stored in groups of the op's vector width, as loads are,
// in an scf.if on the group's mask when there is one. A cache policy is
// dropped, as for loads.
struct StoreOpConversion : OpConversionPattern<triton::StoreOp> {
  StoreOpConversion(const TypeConverter &converter, MLIRContext *ctx,
                    const DenseMap<Operation *, unsigned> &widths)
      : OpConversionPattern(converter, ctx), widths(widths) {}

  LogicalResult
  matchAndRewrite(triton::StoreOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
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

// The number of dimensions a basis moves along.
int numDimsMoved(ArrayRef<int32_t> basis) {
  return llvm::count_if(basis, [](int32_t x) { return x != 0; });
}

// A tt.reduce whose axis lies within each SIMD-group: no warp holds elements
// at different positions along it. As in Triton's LLVM lowering, each thread
// first combines its elements that differ only along the axis, in a pairwise
// tree, then combines the result with those of the lanes that differ from it
// only along the axis, through gpu.shuffle xor, one lane bit at a time from
// the highest. The registers that are left, in order, must be the result's
// layout. Reductions across warps are not converted.
struct ReduceOpConversion : OpConversionPattern<triton::ReduceOp> {
  ReduceOpConversion(const TypeConverter &converter, MLIRContext *ctx,
                     int threadsPerWarp)
      : OpConversionPattern(converter, ctx), threadsPerWarp(threadsPerWarp) {}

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

    // Lane bits that move along the axis. Each must move along the axis
    // only, or the shuffle would combine elements at different positions
    // along other dimensions.
    SmallVector<int> laneBits;
    for (StringAttr inDim : layout.getInDimNames()) {
      for (int i = 0; inDim != kRegister && i < layout.getInDimSizeLog2(inDim);
           ++i) {
        ArrayRef<int32_t> basis = layout.getBasis(inDim, i);
        if (basis[axis] == 0)
          continue;
        if (inDim != kLane)
          return rewriter.notifyMatchFailure(op, "reduces across warps");
        if (numDimsMoved(basis) != 1)
          return rewriter.notifyMatchFailure(op, "lane bit moves diagonally");
        laneBits.push_back(i);
      }
    }
    if (!laneBits.empty())
      for (Value src : op.getSrcs())
        if (!getElementTypeOrSelf(src.getType()).isIntOrFloat())
          return rewriter.notifyMatchFailure(op, "operand cannot be shuffled");

    // Register bits that move along the axis, and those that move along other
    // dimensions only. A register bit that moves nowhere repeats elements,
    // so the registers where it is set are left out.
    SmallVector<int> axisBits, otherBits;
    for (int i = 0; i < layout.getInDimSizeLog2(kRegister); ++i) {
      ArrayRef<int32_t> basis = layout.getBasis(kRegister, i);
      if (basis[axis] != 0 && numDimsMoved(basis) != 1)
        return rewriter.notifyMatchFailure(op, "register bit moves diagonally");
      if (basis[axis] != 0)
        axisBits.push_back(i);
      else if (numDimsMoved(basis) != 0)
        otherBits.push_back(i);
    }
    LinearLayout reduced = triton::removeStandardDim(
        ReduceOpHelper::reducedRegLaneLayout(srcType, axis), axis);
    for (Value result : op.getResult()) {
      auto resultType = dyn_cast<RankedTensorType>(result.getType());
      if (resultType && reduced != triton::gpu::toLinearLayout(resultType))
        return rewriter.notifyMatchFailure(op, "result needs another layout");
    }

    Location loc = op.getLoc();
    ArrayRef<ValueRange> srcs = adaptor.getSrcs();
    SmallVector<SmallVector<Value>> results(op.getNumResults());
    for (unsigned out = 0; out < (1u << otherBits.size()); ++out) {
      // The elements to combine, each with one value per operand.
      SmallVector<SmallVector<Value>> elements;
      for (unsigned k = 0; k < (1u << axisBits.size()); ++k) {
        unsigned reg = depositBits(out, otherBits) | depositBits(k, axisBits);
        elements.push_back(llvm::map_to_vector(
            srcs, [&](ValueRange values) { return values[reg]; }));
      }
      while (elements.size() > 1) {
        SmallVector<SmallVector<Value>> next;
        for (size_t i = 0; i + 1 < elements.size(); i += 2)
          next.push_back(emitCombine(rewriter, op.getCombineOp(), elements[i],
                                     elements[i + 1]));
        elements = std::move(next);
      }
      SmallVector<Value> acc = std::move(elements.front());
      for (int bit : llvm::reverse(laneBits)) {
        SmallVector<Value> shuffled = llvm::map_to_vector(acc, [&](Value v) {
          return gpu::ShuffleOp::create(rewriter, loc, v, 1 << bit,
                                        threadsPerWarp, gpu::ShuffleMode::XOR)
              .getShuffleResult();
        });
        acc = emitCombine(rewriter, op.getCombineOp(), acc, shuffled);
      }
      for (auto [values, value] : llvm::zip(results, acc))
        values.push_back(value);
    }
    rewriter.replaceOpWithMultiple(op, std::move(results));
    return success();
  }

  int threadsPerWarp;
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
    // The scf.if of masked accesses.
    target.addDynamicallyLegalOp<scf::IfOp, scf::YieldOp>(
        [&](Operation *op) { return converter.isLegal(op); });
    // The vectors of wide accesses.
    target.addLegalOp<vector::ExtractOp, vector::FromElementsOp>();
    RewritePatternSet patterns(ctx);
    patterns.add<FuncOpConversion>(converter, ctx, gpuModule,
                                   threadsPerProgram);
    patterns.add<ReturnOpConversion, GetProgramIdOpConversion>(converter, ctx);
    patterns.add<SplatOpConversion, AddPtrOpConversion>(converter, ctx);
    patterns.add<LoadOpConversion, StoreOpConversion>(converter, ctx, widths);
    patterns.add<ElementwiseOpConversion>(converter, ctx);
    patterns.add<MakeRangeOpConversion, ReduceOpConversion>(converter, ctx,
                                                            threadsPerWarp);
    if (failed(applyFullConversion(module, target, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace
} // namespace mlir::apple_tt
