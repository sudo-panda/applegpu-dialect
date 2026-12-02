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
    std::string msl;
    llvm::raw_string_ostream os(msl);
    // The emitter reports what it cannot translate with emitError.
    if (failed(applegpu::translateToMSL(module, os)))
      return signalPassFailure();
    module->setAttr("applegpu.msl", StringAttr::get(&getContext(), msl));
  }
};

} // namespace
} // namespace mlir::apple_tt
