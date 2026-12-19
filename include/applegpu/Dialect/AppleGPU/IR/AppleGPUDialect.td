//===- AppleGPUDialect.td - AppleGPU dialect -----------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef APPLEGPU_DIALECT
#define APPLEGPU_DIALECT

include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// AppleGPU dialect definition.
//===----------------------------------------------------------------------===//

def AppleGPU_Dialect : Dialect {
    let name = "applegpu";
    let summary = "Apple GPU operations in Metal Shading Language's terms";
    let description = [{
        What per-thread IR for Apple GPUs needs beyond upstream MLIR: pointers
        in MSL's address spaces and their operations, threadgroup memory,
        `simdgroup_matrix` fragments, and MSL's SIMD-group operations. The
        rest of per-thread IR is upstream's `gpu`, `arith`, `math`, `scf` and
        `vector`, as NVIDIA's `nvgpu` and AMD's `amdgpu` sit beside `gpu`.
        `applegpu-translate --mlir-to-msl` prints it as MSL.
    }];
    let cppNamespace = "::mlir::applegpu";
    let useDefaultTypePrinterParser = 1;
    let extraClassDeclaration = [{
      // Defined in AppleGPUTypes.cpp, where the type classes are complete.
      void registerTypes();
    }];
}

//===----------------------------------------------------------------------===//
// Base applegpu operation definition.
//===----------------------------------------------------------------------===//

class AppleGPU_Op<string mnemonic, list<Trait> traits = []> :
        Op<AppleGPU_Dialect, mnemonic, traits>;

#endif // APPLEGPU_DIALECT
