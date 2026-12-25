//===- TranslateRegistration.cpp - Register the MSL translation -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Registers the MSL translations for tools built on mlir-translate. It is
// apart from the emitter, so that code that calls translateToMSL directly,
// such as the Triton plugin, does not link MLIR's translation registry.
//
//===----------------------------------------------------------------------===//

#include "applegpu/Dialect/AppleGPU/IR/AppleGPUDialect.h"
#include "applegpu/Target/MSL/MSLEmitter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Tools/mlir-translate/Translation.h"

using namespace mlir;

// Registers the dialects of the per-thread IR that the emitter reads.
static void registerDialects(DialectRegistry &registry) {
  registry.insert<applegpu::AppleGPUDialect, arith::ArithDialect,
                  func::FuncDialect, gpu::GPUDialect>();
  registry.insert<math::MathDialect, memref::MemRefDialect, scf::SCFDialect,
                  vector::VectorDialect>();
}

void mlir::applegpu::registerToMSLTranslation() {
  TranslateFromMLIRRegistration mslTranslation(
      "mlir-to-msl", "Translate gpu kernels to Metal Shading Language",
      [](Operation *op, raw_ostream &os) { return translateToMSL(op, os); },
      registerDialects);
}

void mlir::applegpu::registerToMSLMetadataTranslation() {
  TranslateFromMLIRRegistration metadataTranslation(
      "mlir-to-msl-metadata",
      "Print the launch metadata of the MSL kernels as JSON",
      [](Operation *op, raw_ostream &os) {
        return translateToMSLMetadata(op, os);
      },
      registerDialects);
}
