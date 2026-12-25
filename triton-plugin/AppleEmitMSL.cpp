// Defines the pass apple-emit-msl, which stores the module's MSL and kernel
// metadata on the module.

#include "AppleTT.h"

#include "applegpu/Target/MSL/MSLEmitter.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace mlir::apple_tt {
#define GEN_PASS_DEF_APPLEEMITMSL
#include "AppleTTPasses.h.inc"

namespace {

struct AppleEmitMSLPass : impl::AppleEmitMSLBase<AppleEmitMSLPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    std::string msl, metadata;
    llvm::raw_string_ostream mslStream(msl), metadataStream(metadata);
    // The emitter reports what it cannot translate with emitError. The
    // metadata is translated only when the MSL succeeds, so each error is
    // reported once.
    if (failed(applegpu::translateToMSL(module, mslStream)) ||
        failed(applegpu::translateToMSLMetadata(module, metadataStream)))
      return signalPassFailure();
    module->setAttr("applegpu.msl", StringAttr::get(&getContext(), msl));
    module->setAttr("applegpu.metadata",
                    StringAttr::get(&getContext(), metadata));
  }
};

} // namespace
} // namespace mlir::apple_tt
