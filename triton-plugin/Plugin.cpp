// Gives Triton the plugin's passes and dialects, through the entry point that
// Triton calls when it loads this library (TRITON_PLUGIN_PATHS, or
// passes.plugin.extend_with and ir.extend_dialects_with from Python).

#include "AppleTT.h"

#include "applegpu/Conversion/Passes.h"
#include "applegpu/Dialect/AppleGPU/IR/AppleGPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

#include "mlir/Pass/PassManager.h"
#include "triton/Tools/PluginUtils.h"

using namespace mlir;
using namespace mlir::triton;

namespace {

void addAccelerateMatmul(PassManager *pm, const std::vector<std::string> &) {
  pm->addPass(apple_tt::createAppleAccelerateMatmul());
}

void registerAccelerateMatmul() { apple_tt::registerAppleAccelerateMatmul(); }

void addEmitMSL(PassManager *pm, const std::vector<std::string> &) {
  pm->addPass(apple_tt::createAppleEmitMSL());
}

void registerEmitMSL() { apple_tt::registerAppleEmitMSL(); }

void addConvertTritonToAppleGPU(PassManager *pm,
                                const std::vector<std::string> &) {
  pm->addPass(apple_tt::createConvertTritonToAppleGPU());
}

void registerConvertTritonToAppleGPU() {
  apple_tt::registerConvertTritonToAppleGPU();
}

void addExpandSubgroupReduce(PassManager *pm,
                             const std::vector<std::string> &) {
  pm->addPass(applegpu::createExpandSubgroupReducePass());
}

void registerExpandSubgroupReduce() {
  applegpu::registerExpandSubgroupReducePass();
}

void registerDialect(DialectRegistry *registry) {
  registry->insert<apple_tt::AppleTTDialect>();
}

// Registers the dialects of the per-thread IR that Triton does not: applegpu,
// and memref, whose code Triton's process contains.
void registerAppleGPUDialect(DialectRegistry *registry) {
  registry->insert<applegpu::AppleGPUDialect, memref::MemRefDialect>();
}

} // namespace

TRITON_PLUGIN_API plugin::PluginInfo *tritonGetPluginInfo() {
  static plugin::PassInfo passes[] = {
      {"apple_accelerate_matmul", TRITON_VERSION, addAccelerateMatmul,
       registerAccelerateMatmul},
      {"apple_emit_msl", TRITON_VERSION, addEmitMSL, registerEmitMSL},
      {"convert_triton_to_applegpu", TRITON_VERSION, addConvertTritonToAppleGPU,
       registerConvertTritonToAppleGPU},
      {"applegpu_expand_subgroup_reduce", TRITON_VERSION,
       addExpandSubgroupReduce, registerExpandSubgroupReduce}};
  static plugin::DialectInfo dialects[] = {
      {"apple_tt", TRITON_VERSION, registerDialect},
      {"applegpu", TRITON_VERSION, registerAppleGPUDialect}};
  static plugin::PluginInfo info = {TRITON_PLUGIN_API_VERSION,
                                    "AppleTritonPlugin",
                                    TRITON_VERSION,
                                    passes,
                                    /* numPasses= */ 4,
                                    dialects,
                                    /* numDialects= */ 2,
                                    /* ops= */ nullptr,
                                    /* numOps= */ 0,
                                    TRITON_VERSION};
  return &info;
}
