//===- AppleGPUOps.td - AppleGPU dialect ops -----------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef APPLEGPU_OPS
#define APPLEGPU_OPS

include "applegpu/Dialect/AppleGPU/IR/AppleGPUDialect.td"
include "applegpu/Dialect/AppleGPU/IR/AppleGPUTypes.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def AppleGPU_SimdgroupSumOp : AppleGPU_Op<"simdgroup_sum",
    [Pure, SameOperandsAndResultType]> {
  let summary = "Sums a value across all threads in a SIMD-group";
  let description = [{
    Every thread in the SIMD-group provides a value, and every thread
    receives the total. Corresponds to `simd_sum` in Metal Shading Language.
  }];

  let arguments = (ins AnyTypeOf<[F16, F32, I32]>:$value);
  let results = (outs AnyTypeOf<[F16, F32, I32]>:$result);

  let assemblyFormat = "$value attr-dict `:` type($value)";
  
  let hasVerifier = 1;
}

def AppleGPU_AddPtrOp : AppleGPU_Op<"addptr",
    [Pure, AllTypesMatch<["ptr", "result"]>]> {
  let summary = "Moves a pointer by a number of elements";
  let description = [{
    Returns `ptr` moved by `offset` elements of its pointee type, which may
    be negative: MSL's `ptr + offset`, and Triton's `tt.addptr` for one
    thread.

    ```mlir
    %q = applegpu.addptr %p, %i : !applegpu.ptr<f32, device>, i32
    ```
  }];

  let arguments = (ins AppleGPU_PtrType:$ptr, AnyTypeOf<[I32, I64]>:$offset);
  let results = (outs AppleGPU_PtrType:$result);

  let assemblyFormat =
      "$ptr `,` $offset attr-dict `:` qualified(type($ptr)) `,` type($offset)";
}

def AppleGPU_LoadOp : AppleGPU_Op<"load", [
    TypesMatchWith<"result type is the pointee type", "ptr", "result",
                   "::llvm::cast<PtrType>($_self).getPointee()">]> {
  let summary = "Reads one value through a pointer";
  let description = [{
    Reads the value `ptr` points to: MSL's `*ptr`. The result type is the
    pointer's pointee type.

    ```mlir
    %v = applegpu.load %p : !applegpu.ptr<f32, device>
    ```
  }];

  let arguments = (ins Arg<AppleGPU_PtrType, "", [MemRead]>:$ptr);
  let results = (outs AnyType:$result);

  let assemblyFormat = "$ptr attr-dict `:` qualified(type($ptr))";
}

def AppleGPU_StoreOp : AppleGPU_Op<"store", [
    TypesMatchWith<"value type is the pointee type", "ptr", "value",
                   "::llvm::cast<PtrType>($_self).getPointee()">]> {
  let summary = "Writes one value through a pointer";
  let description = [{
    Writes `value` where `ptr` points: MSL's `*ptr = value`. The value's
    type is the pointer's pointee type.

    ```mlir
    applegpu.store %v, %p : !applegpu.ptr<f32, device>
    ```
  }];

  let arguments = (ins AnyType:$value,
                       Arg<AppleGPU_PtrType, "", [MemWrite]>:$ptr);

  let assemblyFormat = "$value `,` $ptr attr-dict `:` qualified(type($ptr))";
}

#endif // APPLEGPU_OPS
