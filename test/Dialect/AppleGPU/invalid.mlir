// RUN: applegpu-opt %s -split-input-file -verify-diagnostics

func.func @outside_kernel(%x: f32) -> f32 {
  // expected-error @+1 {{must be inside a gpu.func kernel}}
  %0 = applegpu.simdgroup_sum %x : f32
  return %0 : f32
}

// -----

// expected-error @+1 {{pointee must be i8, i16, i32, i64, f16, bf16 or f32, got 'i1'}}
func.func private @bool_pointee(!applegpu.ptr<i1, device>)

// -----

// expected-error @+1 {{pointee must be i8, i16, i32, i64, f16, bf16 or f32, got 'f64'}}
func.func private @double_pointee(!applegpu.ptr<f64, device>)

// -----

// expected-error @+1 {{pointee must be i8, i16, i32, i64, f16, bf16 or f32, got 'vector<4xf32>'}}
func.func private @vector_pointee(!applegpu.ptr<vector<4xf32>, device>)

// -----

// expected-error @+2 {{to be one of: device, threadgroup}}
// expected-error @+1 {{failed to parse AppleGPU_PtrType parameter 'addressSpace'}}
func.func private @unknown_space(!applegpu.ptr<f32, constant>)

// -----

func.func @addptr_offset_type(%p: !applegpu.ptr<f32, device>, %i: i16) {
  // expected-error @+1 {{operand #1 must be 32-bit signless integer or 64-bit signless integer, but got 'i16'}}
  %q = applegpu.addptr %p, %i : !applegpu.ptr<f32, device>, i16
  return
}

// -----

func.func @addptr_result_type(%p: !applegpu.ptr<f32, device>, %i: i32) {
  // expected-error @+1 {{all of {ptr, result} have same type}}
  %q = "applegpu.addptr"(%p, %i) : (!applegpu.ptr<f32, device>, i32) -> !applegpu.ptr<f16, device>
  return
}

// -----

func.func @addptr_not_a_pointer(%p: f32, %i: i32) {
  // expected-error @+1 {{operand #0 must be a pointer to scalars in an MSL address space, but got 'f32'}}
  %q = "applegpu.addptr"(%p, %i) : (f32, i32) -> f32
  return
}

// -----

func.func @load_result_type(%p: !applegpu.ptr<f32, device>) {
  // expected-error @+1 {{result must be the pointee type 'f32' or a vector of 2 or 4 of it, got 'f16'}}
  %v = "applegpu.load"(%p) : (!applegpu.ptr<f32, device>) -> f16
  return
}

// -----

func.func @load_not_a_pointer(%p: f32) {
  // expected-error @+1 {{pointer to scalars in an MSL address space, but got 'f32'}}
  %v = "applegpu.load"(%p) : (f32) -> f32
  return
}

// -----

func.func @store_value_type(%p: !applegpu.ptr<f32, device>, %x: f16) {
  // expected-error @+1 {{value must be the pointee type 'f32' or a vector of 2 or 4 of it, got 'f16'}}
  "applegpu.store"(%x, %p) : (f16, !applegpu.ptr<f32, device>) -> ()
  return
}

// -----

// MSL has no vector type of 8 elements.
func.func @load_vector_size(%p: !applegpu.ptr<f16, device>) {
  // expected-error @+1 {{result must be the pointee type 'f16' or a vector of 2 or 4 of it, got 'vector<8xf16>'}}
  %v = applegpu.load %p : !applegpu.ptr<f16, device> -> vector<8xf16>
  return
}

// -----

// MSL's 3-element vectors are not an access width.
func.func @load_vector_of_three(%p: !applegpu.ptr<f32, device>) {
  // expected-error @+1 {{result must be the pointee type 'f32' or a vector of 2 or 4 of it, got 'vector<3xf32>'}}
  %v = applegpu.load %p : !applegpu.ptr<f32, device> -> vector<3xf32>
  return
}

// -----

func.func @store_vector_element_type(%p: !applegpu.ptr<f16, device>, %v: vector<4xf32>) {
  // expected-error @+1 {{value must be the pointee type 'f16' or a vector of 2 or 4 of it, got 'vector<4xf32>'}}
  applegpu.store %v, %p : vector<4xf32>, !applegpu.ptr<f16, device>
  return
}

// -----

// Threadgroup memory has no 64-bit GPU address.
func.func @int_to_threadgroup_ptr(%a: i64) {
  // expected-error @+1 {{needs a device pointer, got '!applegpu.ptr<f16, threadgroup>'}}
  %p = applegpu.int_to_ptr %a : i64 -> !applegpu.ptr<f16, threadgroup>
  return
}

// -----

func.func @threadgroup_ptr_to_int(%p: !applegpu.ptr<f16, threadgroup>) {
  // expected-error @+1 {{needs a device pointer, got '!applegpu.ptr<f16, threadgroup>'}}
  %a = applegpu.ptr_to_int %p : !applegpu.ptr<f16, threadgroup> -> i64
  return
}

// -----

// A cast keeps the address space: MSL's reinterpret_cast cannot move a
// pointer between them.
func.func @ptr_cast_address_space(%p: !applegpu.ptr<i8, threadgroup>) {
  // expected-error @+1 {{must keep the address space, got '!applegpu.ptr<i8, threadgroup>' -> '!applegpu.ptr<f32, device>'}}
  %q = applegpu.ptr_cast %p : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<f32, device>
  return
}

// -----

func.func @int_to_ptr_width(%a: i32) {
  // expected-error @+1 {{operand #0 must be 64-bit signless integer, but got 'i32'}}
  %p = "applegpu.int_to_ptr"(%a) : (i32) -> !applegpu.ptr<f16, device>
  return
}

// -----

func.func @atomic_float_max(%p: !applegpu.ptr<f32, device>, %x: f32) {
  // expected-error @+1 {{'max' needs an integer pointee, got 'f32'}}
  %0 = applegpu.atomic_rmw max %p, %x : !applegpu.ptr<f32, device>
  return
}

// -----

// MSL has no atomic half.
func.func @atomic_half(%p: !applegpu.ptr<f16, device>, %x: f16) {
  // expected-error @+1 {{pointee must be i32, i64 or f32, got 'f16'}}
  %0 = applegpu.atomic_rmw add %p, %x : !applegpu.ptr<f16, device>
  return
}

// -----

func.func @atomic_unknown_kind(%p: !applegpu.ptr<i32, device>, %i: i32) {
  // expected-error @+1 {{expected string or keyword containing one of the following enum values for attribute 'kind'}}
  %0 = applegpu.atomic_rmw sub %p, %i : !applegpu.ptr<i32, device>
  return
}

// -----

func.func @atomic_value_type(%p: !applegpu.ptr<i32, device>, %l: i64) {
  // expected-error @+1 {{failed to verify that value type is the pointee type}}
  %0 = "applegpu.atomic_rmw"(%p, %l) <{kind = 0 : i32}> : (!applegpu.ptr<i32, device>, i64) -> i32
  return
}

// -----

gpu.module @kernels {
  gpu.func @alloc_device() kernel {
    // expected-error @+1 {{must return a threadgroup pointer, got '!applegpu.ptr<f32, device>'}}
    %b = applegpu.threadgroup_alloc 256 : !applegpu.ptr<f32, device>
    gpu.return
  }
}

// -----

gpu.module @kernels {
  gpu.func @alloc_empty() kernel {
    // expected-error @+1 {{attribute 'count' failed to satisfy constraint: 64-bit signless integer attribute whose value is positive}}
    %b = applegpu.threadgroup_alloc 0 : !applegpu.ptr<f32, threadgroup>
    gpu.return
  }
}

// -----

// MSL declares threadgroup arrays at the kernel's top level only.
gpu.module @kernels {
  gpu.func @alloc_nested() kernel {
    memref.alloca_scope {
      // expected-error @+1 {{must be directly in a gpu.func kernel's body}}
      %b = applegpu.threadgroup_alloc 4 : !applegpu.ptr<f32, threadgroup>
    }
    gpu.return
  }
}

// -----

gpu.module @kernels {
  gpu.func @alloc_in_helper() {
    // expected-error @+1 {{must be directly in a gpu.func kernel's body}}
    %b = applegpu.threadgroup_alloc 4 : !applegpu.ptr<f32, threadgroup>
    gpu.return
  }
}

// -----

// MSL's simdgroup_matrix is 8x8 only.
// expected-error @+1 {{simdgroup_matrix is 8x8, got 16x8}}
func.func private @matrix_shape(!applegpu.simdgroup_matrix<16x8xf32>)

// -----

// expected-error @+1 {{element type must be f16, bf16 or f32, got 'i32'}}
func.func private @matrix_element(!applegpu.simdgroup_matrix<8x8xi32>)

// -----

// expected-error @+1 {{expected rows x cols, got 3 dimensions}}
func.func private @matrix_rank(!applegpu.simdgroup_matrix<8x8x8xf32>)

// -----

// expected-error @+1 {{expected static shape}}
func.func private @matrix_dynamic(!applegpu.simdgroup_matrix<?x8xf32>)

// -----

func.func @matrix_load_type(%p: !applegpu.ptr<f32, device>, %s: i64) {
  // expected-error @+1 {{pointee 'f32' must be the matrix's element type 'f16'}}
  %m = applegpu.simdgroup_load %p, %s : !applegpu.ptr<f32, device> -> !applegpu.simdgroup_matrix<8x8xf16>
  return
}

// -----

func.func @matrix_store_type(%m: !applegpu.simdgroup_matrix<8x8xbf16>, %p: !applegpu.ptr<f16, device>, %s: i64) {
  // expected-error @+1 {{pointee 'f16' must be the matrix's element type 'bf16'}}
  applegpu.simdgroup_store %m, %p, %s : !applegpu.simdgroup_matrix<8x8xbf16>, !applegpu.ptr<f16, device>
  return
}

// -----

func.func @matrix_stride_type(%p: !applegpu.ptr<f32, device>, %s: i32) {
  // expected-error @+1 {{operand #1 must be 64-bit signless integer, but got 'i32'}}
  %m = "applegpu.simdgroup_load"(%p, %s) : (!applegpu.ptr<f32, device>, i32) -> !applegpu.simdgroup_matrix<8x8xf32>
  return
}

// -----

func.func @mma_input_types(%a: !applegpu.simdgroup_matrix<8x8xf16>, %b: !applegpu.simdgroup_matrix<8x8xbf16>, %c: !applegpu.simdgroup_matrix<8x8xf32>) {
  // expected-error @+1 {{failed to verify that all of {a, b} have same type}}
  %d = applegpu.simdgroup_multiply_accumulate %a, %b, %c : !applegpu.simdgroup_matrix<8x8xf16>, !applegpu.simdgroup_matrix<8x8xbf16> -> !applegpu.simdgroup_matrix<8x8xf32>
  return
}

// -----

func.func @mma_accumulator_types(%a: !applegpu.simdgroup_matrix<8x8xf16>, %c: !applegpu.simdgroup_matrix<8x8xf32>) {
  // expected-error @+1 {{failed to verify that all of {c, result} have same type}}
  %d = "applegpu.simdgroup_multiply_accumulate"(%a, %a, %c) : (!applegpu.simdgroup_matrix<8x8xf16>, !applegpu.simdgroup_matrix<8x8xf16>, !applegpu.simdgroup_matrix<8x8xf32>) -> !applegpu.simdgroup_matrix<8x8xf16>
  return
}

// -----

func.func @mma_not_a_matrix(%a: f32, %c: !applegpu.simdgroup_matrix<8x8xf32>) {
  // expected-error @+1 {{operand #0 must be an 8x8 matrix held by the 32 threads of a SIMD-group, but got 'f32'}}
  %d = "applegpu.simdgroup_multiply_accumulate"(%a, %a, %c) : (f32, f32, !applegpu.simdgroup_matrix<8x8xf32>) -> !applegpu.simdgroup_matrix<8x8xf32>
  return
}

// -----

func.func @thread_elements_type(%m: !applegpu.simdgroup_matrix<8x8xf16>) {
  // expected-error @+1 {{elements 'vector<2xf32>' must be of the matrix's element type 'f16'}}
  %v = applegpu.thread_elements %m : !applegpu.simdgroup_matrix<8x8xf16> -> vector<2xf32>
  return
}

// -----

// Each thread holds exactly 2 of the 64 elements.
func.func @thread_elements_count(%m: !applegpu.simdgroup_matrix<8x8xf16>) {
  // expected-error @+1 {{must be vector of 16-bit float or bfloat16 type or 32-bit float values of length 2, but got 'vector<4xf16>'}}
  %v = applegpu.thread_elements %m : !applegpu.simdgroup_matrix<8x8xf16> -> vector<4xf16>
  return
}

// -----

func.func @from_thread_elements_type(%v: vector<2xf32>) {
  // expected-error @+1 {{elements 'vector<2xf32>' must be of the matrix's element type 'f16'}}
  %m = applegpu.from_thread_elements %v : vector<2xf32> -> !applegpu.simdgroup_matrix<8x8xf16>
  return
}
