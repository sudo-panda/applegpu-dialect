#include "AppleTT.h"

#include "applegpu/Dialect/AppleGPU/IR/AppleGPUTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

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
  }
};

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

struct ConvertTritonToAppleGPUPass
    : impl::ConvertTritonToAppleGPUBase<ConvertTritonToAppleGPUPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    int threadsPerProgram =
        triton::gpu::lookupNumWarps(module) *
        triton::gpu::TritonGPUDialect::getThreadsPerWarp(module);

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
    RewritePatternSet patterns(ctx);
    patterns.add<FuncOpConversion>(converter, ctx, gpuModule,
                                   threadsPerProgram);
    patterns.add<ReturnOpConversion>(converter, ctx);
    if (failed(applyFullConversion(module, target, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace
} // namespace mlir::apple_tt
