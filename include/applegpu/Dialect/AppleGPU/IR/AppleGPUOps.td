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

def AppleGPU_IntToPtrOp : AppleGPU_Op<"int_to_ptr", [Pure]> {
  let summary = "Turns a 64-bit address into a device pointer";
  let description = [{
    Reinterprets the 64-bit GPU address `address` as a pointer into device
    memory, as MSL's `reinterpret_cast<device float *>(address)` does, and
    as Triton's `tt.int_to_ptr` does for pointer tables. Only `device`
    pointers have such an address.

    ```mlir
    %p = applegpu.int_to_ptr %a : i64 -> !applegpu.ptr<f32, device>
    ```
  }];

  let arguments = (ins I64:$address);
  let results = (outs AppleGPU_PtrType:$result);

  let assemblyFormat = "$address attr-dict `:` type($address) `->` "
                       "qualified(type($result))";
  let hasVerifier = 1;
}

def AppleGPU_PtrToIntOp : AppleGPU_Op<"ptr_to_int", [Pure]> {
  let summary = "Turns a device pointer into its 64-bit address";
  let description = [{
    The 64-bit GPU address of the device pointer `ptr`, as MSL's
    `reinterpret_cast<ulong>(ptr)` gives it. Only `device` pointers have
    such an address.

    ```mlir
    %a = applegpu.ptr_to_int %p : !applegpu.ptr<f32, device> -> i64
    ```
  }];

  let arguments = (ins AppleGPU_PtrType:$ptr);
  let results = (outs I64:$address);

  let assemblyFormat = "$ptr attr-dict `:` qualified(type($ptr)) `->` "
                       "type($address)";
  let hasVerifier = 1;
}

def AppleGPU_PtrCastOp : AppleGPU_Op<"ptr_cast", [Pure]> {
  let summary = "Reinterprets a pointer as one to another pointee type";
  let description = [{
    The address `ptr` holds, as a pointer to the result's pointee type in
    the same address space: MSL's
    `reinterpret_cast<threadgroup float *>(ptr)`, and Triton's `tt.bitcast`
    between pointers. Accesses through the result need the address aligned
    to its pointee, as MSL does.

    After `applegpu.addptr` on an `i8` pointer, it gives a typed pointer at
    a byte offset, so one `i8` buffer from `applegpu.threadgroup_alloc`,
    whose start is aligned for any access, can hold values of several
    types.

    ```mlir
    %b = applegpu.addptr %buf, %offset : !applegpu.ptr<i8, threadgroup>, i32
    %p = applegpu.ptr_cast %b
        : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<f32, threadgroup>
    ```
  }];

  let arguments = (ins AppleGPU_PtrType:$ptr);
  let results = (outs AppleGPU_PtrType:$result);

  let assemblyFormat = "$ptr attr-dict `:` qualified(type($ptr)) `->` "
                       "qualified(type($result))";
  let hasVerifier = 1;
}

def AppleGPU_AtomicRMWOp : AppleGPU_Op<"atomic_rmw", [
    TypesMatchWith<"value type is the pointee type", "ptr", "value",
                   "::llvm::cast<PtrType>($_self).getPointee()">,
    TypesMatchWith<"result type is the pointee type", "ptr", "result",
                   "::llvm::cast<PtrType>($_self).getPointee()">]> {
  let summary = "Atomically reads, combines and writes one value";
  let description = [{
    Atomically combines the value `ptr` points to with `value` as `kind`
    says, stores the outcome there, and returns the old value: MSL's
    `atomic_fetch_<kind>_explicit(ptr, value, memory_order_relaxed)`, and
    Triton's `tt.atomic_rmw` for one element. The order is relaxed, the only
    one MSL's atomic functions take. An `applegpu.fence` before it makes it
    a release, and one after it an acquire.

    The pointee is `i32`, `i64` or `f32`, MSL's atomic types. On `f32` only
    `add` and `exch` apply. `max` and `min` compare as signed, `umax` and
    `umin` as unsigned. Which kinds MSL supports for each type and address
    space is left to the emitter to check.

    ```mlir
    %old = applegpu.atomic_rmw <kind> %p, %v : !applegpu.ptr<f32, device>
    ```
  }];

  let arguments = (ins AppleGPU_AtomicRMWKind:$kind,
                       Arg<AppleGPU_PtrType, "", [MemRead, MemWrite]>:$ptr,
                       AnyType:$value);
  let results = (outs AnyType:$result);

  let assemblyFormat =
      "$kind $ptr `,` $value attr-dict `:` qualified(type($ptr))";
  let hasVerifier = 1;
}

def AppleGPU_FenceOp : AppleGPU_Op<"fence"> {
  let summary = "Orders this thread's device memory accesses";
  let description = [{
    Orders this thread's accesses to device memory before the op against
    those after it, as the threads of `scope` see them: its threadgroup or
    the whole device. It is a sequentially consistent fence, so both an
    acquire and a release fence: MSL's
    `atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
    thread_scope_device)`.

    It has no acquire or release form, since `torch.mps.compile_shader`
    compiles Metal 4.0, which has only this fence. It declares no memory
    effects, so that passes neither move nor remove it.

    ```mlir
    applegpu.fence device
    ```
  }];

  let arguments = (ins AppleGPU_ThreadScope:$scope);

  let assemblyFormat = "$scope attr-dict";
}

def AppleGPU_ThreadgroupAllocOp : AppleGPU_Op<"threadgroup_alloc"> {
  let summary = "Allocates threadgroup memory for the kernel";
  let description = [{
    Reserves `count` values of the result's pointee type in threadgroup
    memory, shared by the threads of a threadgroup, and returns a pointer
    to the first: MSL's `threadgroup float buf[1024];`. The first value is
    aligned to 32 bytes, the size of the widest access (a vector of four
    64-bit values), whatever the pointee, so an access at an offset that
    is a multiple of its size is aligned, also through `applegpu.ptr_cast`.
    MSL declares such arrays only in kernel functions, not in the functions
    they call. The op must be directly in a `gpu.func` kernel's body, not in
    a loop or branch, since the memory is reserved once for the whole kernel.

    ```mlir
    %buf = applegpu.threadgroup_alloc 1024 : !applegpu.ptr<f32, threadgroup>
    ```
  }];

  let arguments = (ins ConfinedAttr<I64Attr, [IntPositive]>:$count);
  let results = (outs AppleGPU_PtrType:$result);

  let assemblyFormat = "$count attr-dict `:` qualified(type($result))";
  let hasVerifier = 1;
}

def AppleGPU_SimdgroupLoadOp : AppleGPU_Op<"simdgroup_load"> {
  let summary = "Loads an 8x8 matrix into a SIMD-group";
  let description = [{
    Reads an 8x8 matrix from memory into the SIMD-group's threads: MSL's
    `simdgroup_load(result, ptr, stride, 0, transpose)`. Row `r` starts
    `r * stride` elements after `ptr`; with `transpose`, the matrix is read
    transposed (row `r` of memory becomes column `r`). All threads of the
    SIMD-group run it together. The pointee is the matrix's element type.

    ```mlir
    %m = applegpu.simdgroup_load %p, %stride
        : !applegpu.ptr<f32, threadgroup> -> !applegpu.simdgroup_matrix<8x8xf32>
    ```
  }];

  let arguments = (ins Arg<AppleGPU_PtrType, "", [MemRead]>:$ptr,
                       I64:$stride, UnitAttr:$transpose);
  let results = (outs AppleGPU_SimdgroupMatrixType:$result);

  let assemblyFormat = "$ptr `,` $stride (`transpose` $transpose^)? attr-dict "
                       "`:` qualified(type($ptr)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def AppleGPU_SimdgroupStoreOp : AppleGPU_Op<"simdgroup_store"> {
  let summary = "Stores an 8x8 matrix held by a SIMD-group";
  let description = [{
    Writes the SIMD-group's 8x8 matrix `value` to memory: MSL's
    `simdgroup_store(value, ptr, stride, 0, transpose)`. Row `r` starts
    `r * stride` elements after `ptr`; with `transpose`, the matrix is
    written transposed. All threads of the SIMD-group run it together. The
    pointee is the matrix's element type.

    ```mlir
    applegpu.simdgroup_store %m, %p, %stride
        : !applegpu.simdgroup_matrix<8x8xf32>, !applegpu.ptr<f32, threadgroup>
    ```
  }];

  let arguments = (ins AppleGPU_SimdgroupMatrixType:$value,
                       Arg<AppleGPU_PtrType, "", [MemWrite]>:$ptr,
                       I64:$stride, UnitAttr:$transpose);

  let assemblyFormat =
      "$value `,` $ptr `,` $stride (`transpose` $transpose^)? attr-dict `:` "
      "qualified(type($value)) `,` qualified(type($ptr))";
  let hasVerifier = 1;
}

def AppleGPU_SimdgroupMultiplyAccumulateOp
    : AppleGPU_Op<"simdgroup_multiply_accumulate", [
        NoMemoryEffect, AllTypesMatch<["a", "b"]>,
        AllTypesMatch<["c", "result"]>]> {
  let summary = "Multiplies two 8x8 matrices and adds a third";
  let description = [{
    Returns `a * b + c` for the SIMD-group's 8x8 matrices: MSL's
    `simdgroup_multiply_accumulate(result, a, b, c)`. `a` and `b` share an
    element type; `c` and the result have the accumulator's, which may
    differ (`f16` inputs with an `f32` accumulator). All threads of the
    SIMD-group run it together, so it has no memory effects but is not
    speculatable: moving it into a branch could leave threads out.

    ```mlir
    %d = applegpu.simdgroup_multiply_accumulate %a, %b, %c
        : !applegpu.simdgroup_matrix<8x8xf16>,
          !applegpu.simdgroup_matrix<8x8xf16>
          -> !applegpu.simdgroup_matrix<8x8xf32>
    ```
  }];

  let arguments = (ins AppleGPU_SimdgroupMatrixType:$a,
                       AppleGPU_SimdgroupMatrixType:$b,
                       AppleGPU_SimdgroupMatrixType:$c);
  let results = (outs AppleGPU_SimdgroupMatrixType:$result);

  let assemblyFormat = "$a `,` $b `,` $c attr-dict `:` qualified(type($a)) "
                       "`,` qualified(type($b)) `->` qualified(type($result))";
}

def AppleGPU_ThreadElementsOp : AppleGPU_Op<"thread_elements", [Pure]> {
  let summary = "This thread's two elements of an 8x8 matrix";
  let description = [{
    Returns the 2 elements of the SIMD-group's matrix `matrix` that this
    thread holds: elements 0 and 1 of MSL's `matrix.thread_elements()`, a
    64-element vector. Their positions in the matrix are the fragment layout
    (the Triton plugin's `#apple_tt.simdgroup_mma`): elements 0 and 1 are
    adjacent in one row.

    ```mlir
    %v = applegpu.thread_elements %m
        : !applegpu.simdgroup_matrix<8x8xf32> -> vector<2xf32>
    ```
  }];

  let arguments = (ins AppleGPU_SimdgroupMatrixType:$matrix);
  let results = (outs VectorOfLengthAndType<[2], [F16, BF16, F32]>:$result);

  let assemblyFormat = "$matrix attr-dict `:` qualified(type($matrix)) `->` "
                       "type($result)";
  let hasVerifier = 1;
}

def AppleGPU_FromThreadElementsOp : AppleGPU_Op<"from_thread_elements",
    [Pure]> {
  let summary = "Builds an 8x8 matrix from each thread's two elements";
  let description = [{
    Builds the SIMD-group's matrix in which this thread holds `elements`, at
    the positions of the fragment layout: elements 0 and 1 of MSL's
    `thread_elements()` on a new matrix, set to `elements`. Values computed
    in registers reach a `simdgroup_multiply_accumulate` this way, without
    going through memory.

    ```mlir
    %m = applegpu.from_thread_elements %v
        : vector<2xf32> -> !applegpu.simdgroup_matrix<8x8xf32>
    ```
  }];

  let arguments =
      (ins VectorOfLengthAndType<[2], [F16, BF16, F32]>:$elements);
  let results = (outs AppleGPU_SimdgroupMatrixType:$result);

  let assemblyFormat = "$elements attr-dict `:` type($elements) `->` "
                       "qualified(type($result))";
  let hasVerifier = 1;
}

#endif // APPLEGPU_OPS
