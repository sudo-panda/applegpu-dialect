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
