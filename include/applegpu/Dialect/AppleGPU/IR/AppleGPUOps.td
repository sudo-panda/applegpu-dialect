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

def AppleGPU_LoadOp : AppleGPU_Op<"load"> {
  let summary = "Reads a value or a vector through a pointer";
  let description = [{
    Reads the value `ptr` points to, MSL's `*ptr`, or, with a vector result
    of 2 or 4 elements, that many adjacent values starting there, as MSL's
    `*(device float4 *)ptr` does. The result is the pointer's pointee type
    or a vector of 2 or 4 of it. A vector access needs `ptr` aligned to the
    vector's size, as MSL's vector types do.

    ```mlir
    %v = applegpu.load %p : !applegpu.ptr<f32, device> -> f32
    %w = applegpu.load %p : !applegpu.ptr<f32, device> -> vector<4xf32>
    ```
  }];

  let arguments = (ins Arg<AppleGPU_PtrType, "", [MemRead]>:$ptr);
  let results = (outs AnyType:$result);

  let assemblyFormat =
      "$ptr attr-dict `:` qualified(type($ptr)) `->` type($result)";
  let hasVerifier = 1;
}

def AppleGPU_StoreOp : AppleGPU_Op<"store"> {
  let summary = "Writes a value or a vector through a pointer";
  let description = [{
    Writes `value` where `ptr` points, MSL's `*ptr = value`, or, for a
    vector of 2 or 4 elements, writes them to that many adjacent places
    starting there. The value is the pointer's pointee type or a vector of
    2 or 4 of it. A vector access needs `ptr` aligned to the vector's size,
    as MSL's vector types do.

    ```mlir
    applegpu.store %v, %p : f32, !applegpu.ptr<f32, device>
    applegpu.store %w, %p : vector<4xf32>, !applegpu.ptr<f32, device>
    ```
  }];

  let arguments = (ins AnyType:$value,
                       Arg<AppleGPU_PtrType, "", [MemWrite]>:$ptr);

  let assemblyFormat = "$value `,` $ptr attr-dict `:` type($value) `,` "
                       "qualified(type($ptr))";
  let hasVerifier = 1;
}

#endif // APPLEGPU_OPS
