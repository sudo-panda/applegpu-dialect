//===- AppleGPUTypes.td - AppleGPU dialect types -------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef APPLEGPU_TYPES
#define APPLEGPU_TYPES

include "applegpu/Dialect/AppleGPU/IR/AppleGPUDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

//===----------------------------------------------------------------------===//
// Address spaces
//===----------------------------------------------------------------------===//

def AppleGPU_AddressSpace : I32EnumAttr<"AddressSpace",
    "Metal Shading Language address space", [
      I32EnumAttrCase<"Device", 0, "device">,
      I32EnumAttrCase<"Threadgroup", 1, "threadgroup">
    ]> {
  let cppNamespace = "::mlir::applegpu";
  // Used as a type parameter only, so no attribute class is generated.
  let genSpecializedAttr = 0;
}

//===----------------------------------------------------------------------===//
// Atomic read-modify-write kinds
//===----------------------------------------------------------------------===//

def AppleGPU_AtomicRMWKind : I32EnumAttr<"AtomicRMWKind",
    "What an atomic read-modify-write does", [
      I32EnumAttrCase<"Add", 0, "add">,
      I32EnumAttrCase<"And", 1, "and">,
      I32EnumAttrCase<"Or", 2, "or">,
      I32EnumAttrCase<"Xor", 3, "xor">,
      I32EnumAttrCase<"Max", 4, "max">,
      I32EnumAttrCase<"Min", 5, "min">,
      I32EnumAttrCase<"UMax", 6, "umax">,
      I32EnumAttrCase<"UMin", 7, "umin">,
      I32EnumAttrCase<"Exch", 8, "exch">
    ]> {
  let cppNamespace = "::mlir::applegpu";
}

//===----------------------------------------------------------------------===//
// Thread scopes
//===----------------------------------------------------------------------===//

def AppleGPU_ThreadScope : I32EnumAttr<"ThreadScope",
    "The threads for which a fence orders memory accesses", [
      I32EnumAttrCase<"Threadgroup", 0, "threadgroup">,
      I32EnumAttrCase<"Device", 1, "device">
    ]> {
  let cppNamespace = "::mlir::applegpu";
}

//===----------------------------------------------------------------------===//
// Pointer type
//===----------------------------------------------------------------------===//

def AppleGPU_PtrType : TypeDef<AppleGPU_Dialect, "Ptr"> {
  let mnemonic = "ptr";
  let summary = "a pointer to scalars in an MSL address space";
  let description = [{
    A pointer to values of the scalar type `pointee` in the address space
    `addressSpace`: `device` (buffers bound to the kernel) or `threadgroup`
    (memory shared by the threads of a threadgroup). The pointee is one of
    the scalars MSL keeps in memory: `i8`, `i16`, `i32`, `i64`, `f16`,
    `bf16` or `f32`.

    ```mlir
    !applegpu.ptr<f32, device>         // MSL: device float *
    !applegpu.ptr<f16, threadgroup>    // MSL: threadgroup half *
    ```
  }];
  let parameters = (ins "::mlir::Type":$pointee,
                        EnumParameter<AppleGPU_AddressSpace>:$addressSpace);
  let assemblyFormat = "`<` $pointee `,` $addressSpace `>`";
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    /// Whether `type` is a scalar MSL keeps in memory, so that a pointer
    /// can point to it.
    static bool isValidPointee(::mlir::Type type);
  }];
}

//===----------------------------------------------------------------------===//
// simdgroup_matrix fragment type
//===----------------------------------------------------------------------===//

def AppleGPU_SimdgroupMatrixType
    : TypeDef<AppleGPU_Dialect, "SimdgroupMatrix"> {
  let mnemonic = "simdgroup_matrix";
  let summary = "an 8x8 matrix held by the 32 threads of a SIMD-group";
  let description = [{
    One `rows` x `cols` matrix held jointly by the threads of a SIMD-group,
    MSL's `simdgroup_matrix<float, 8, 8>`: each of the 32 threads holds 2
    of its 64 elements, at the positions the Triton plugin's
    `#apple_tt.simdgroup_mma` layout gives. MSL has only the 8x8 shape; the
    element type is `f16`, `bf16` or `f32`.

    ```mlir
    !applegpu.simdgroup_matrix<8x8xf32>    // MSL: simdgroup_float8x8
    ```
  }];
  let parameters = (ins "int64_t":$rows, "int64_t":$cols,
                        "::mlir::Type":$elementType);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

#endif // APPLEGPU_TYPES
