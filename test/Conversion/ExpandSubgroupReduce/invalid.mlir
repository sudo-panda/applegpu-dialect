// Checks that applegpu-expand-subgroup-reduce rejects, with one error, a
// cluster that does not fit in a SIMD-group of 32 lanes: its size times its
// stride is above 32, or its stride is 32 or more.
// RUN: applegpu-opt %s --applegpu-expand-subgroup-reduce -split-input-file -verify-diagnostics

func.func @too_large(%x: f32) -> f32 {
  // expected-error @+1 {{cluster of size 64 and stride 1 does not fit in a SIMD-group of 32 lanes}}
  %r = gpu.subgroup_reduce add %x cluster(size = 64) : (f32) -> f32
  return %r : f32
}

// -----

func.func @too_wide(%x: f32) -> f32 {
  // expected-error @+1 {{cluster of size 32 and stride 2 does not fit in a SIMD-group of 32 lanes}}
  %r = gpu.subgroup_reduce add %x cluster(size = 32, stride = 2) : (f32) -> f32
  return %r : f32
}

// -----

func.func @stride_too_large(%x: f32) -> f32 {
  // expected-error @+1 {{cluster of size 1 and stride 32 does not fit in a SIMD-group of 32 lanes}}
  %r = gpu.subgroup_reduce add %x cluster(size = 1, stride = 32) : (f32) -> f32
  return %r : f32
}
