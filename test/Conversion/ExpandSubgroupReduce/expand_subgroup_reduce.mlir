// Checks which gpu.subgroup_reduce ops applegpu-expand-subgroup-reduce
// expands into gpu.shuffle xor butterflies, and which it leaves for the
// emitter. A cluster of size s and stride t takes the offsets t, 2t, ... up to
// s*t/2, each a shuffle of width 32: lanes i and i xor offset then hold parts
// of the same cluster.
// RUN: applegpu-opt %s --applegpu-expand-subgroup-reduce | FileCheck %s

// Offsets 1, 2 and 4 for a cluster of 8 lanes.
func.func @clustered_add(%x: f32) -> f32 {
  %r = gpu.subgroup_reduce add %x cluster(size = 8) : (f32) -> f32
  return %r : f32
}
// CHECK-LABEL: func.func @clustered_add(
// CHECK-SAME: %[[X:.*]]: f32)
// CHECK-NEXT: %[[C1:.*]] = arith.constant 1 : i32
// CHECK-NEXT: %[[W0:.*]] = arith.constant 32 : i32
// CHECK-NEXT: %[[S0:.*]], %{{.*}} = gpu.shuffle xor %[[X]], %[[C1]], %[[W0]] : f32
// CHECK-NEXT: %[[A0:.*]] = arith.addf %[[X]], %[[S0]] : f32
// CHECK-NEXT: %[[C2:.*]] = arith.constant 2 : i32
// CHECK-NEXT: %[[W1:.*]] = arith.constant 32 : i32
// CHECK-NEXT: %[[S1:.*]], %{{.*}} = gpu.shuffle xor %[[A0]], %[[C2]], %[[W1]] : f32
// CHECK-NEXT: %[[A1:.*]] = arith.addf %[[A0]], %[[S1]] : f32
// CHECK-NEXT: %[[C4:.*]] = arith.constant 4 : i32
// CHECK-NEXT: %[[W2:.*]] = arith.constant 32 : i32
// CHECK-NEXT: %[[S2:.*]], %{{.*}} = gpu.shuffle xor %[[A1]], %[[C4]], %[[W2]] : f32
// CHECK-NEXT: %[[A2:.*]] = arith.addf %[[A1]], %[[S2]] : f32
// CHECK-NEXT: return %[[A2]] : f32

// The other tests check the shuffles' offsets and width by the names of
// their constants, such as %c8_i32 and %c32_i32_0.

// Lane bits 3 and 4: offsets 8 and 16.
func.func @strided_add(%x: f32) -> f32 {
  %r = gpu.subgroup_reduce add %x cluster(size = 4, stride = 8) : (f32) -> f32
  return %r : f32
}
// CHECK-LABEL: func.func @strided_add(
// CHECK-SAME: %[[X:.*]]: f32)
// CHECK: %[[S0:.*]], %{{.*}} = gpu.shuffle xor %[[X]], %c8_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[A0:.*]] = arith.addf %[[X]], %[[S0]] : f32
// CHECK: %[[S1:.*]], %{{.*}} = gpu.shuffle xor %[[A0]], %c16_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[A1:.*]] = arith.addf %[[A0]], %[[S1]] : f32
// CHECK-NEXT: return %[[A1]] : f32

// MSL's simd_min and simd_max skip NaN lanes, so minimumf and maximumf, which
// return a NaN, expand even across the whole SIMD-group: offsets 1 to 16.
func.func @minimumf(%x: f32) -> f32 {
  %r = gpu.subgroup_reduce minimumf %x : (f32) -> f32
  return %r : f32
}
// CHECK-LABEL: func.func @minimumf(
// CHECK-SAME: %[[X:.*]]: f32)
// CHECK: %[[S0:.*]], %{{.*}} = gpu.shuffle xor %[[X]], %c1_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[M0:.*]] = arith.minimumf %[[X]], %[[S0]] : f32
// CHECK: %[[S1:.*]], %{{.*}} = gpu.shuffle xor %[[M0]], %c2_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[M1:.*]] = arith.minimumf %[[M0]], %[[S1]] : f32
// CHECK: %[[S2:.*]], %{{.*}} = gpu.shuffle xor %[[M1]], %c4_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[M2:.*]] = arith.minimumf %[[M1]], %[[S2]] : f32
// CHECK: %[[S3:.*]], %{{.*}} = gpu.shuffle xor %[[M2]], %c8_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[M3:.*]] = arith.minimumf %[[M2]], %[[S3]] : f32
// CHECK: %[[S4:.*]], %{{.*}} = gpu.shuffle xor %[[M3]], %c16_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[M4:.*]] = arith.minimumf %[[M3]], %[[S4]] : f32
// CHECK-NEXT: return %[[M4]] : f32

func.func @maximumf(%x: f32) -> f32 {
  %r = gpu.subgroup_reduce maximumf %x : (f32) -> f32
  return %r : f32
}
// CHECK-LABEL: func.func @maximumf(
// CHECK-SAME: %[[X:.*]]: f32)
// CHECK: %[[S0:.*]], %{{.*}} = gpu.shuffle xor %[[X]], %c1_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[M0:.*]] = arith.maximumf %[[X]], %[[S0]] : f32
// CHECK: %[[S1:.*]], %{{.*}} = gpu.shuffle xor %[[M0]], %c2_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[M1:.*]] = arith.maximumf %[[M0]], %[[S1]] : f32
// CHECK: %[[S2:.*]], %{{.*}} = gpu.shuffle xor %[[M1]], %c4_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[M2:.*]] = arith.maximumf %[[M1]], %[[S2]] : f32
// CHECK: %[[S3:.*]], %{{.*}} = gpu.shuffle xor %[[M2]], %c8_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[M3:.*]] = arith.maximumf %[[M2]], %[[S3]] : f32
// CHECK: %[[S4:.*]], %{{.*}} = gpu.shuffle xor %[[M3]], %c16_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[M4:.*]] = arith.maximumf %[[M3]], %[[S4]] : f32
// CHECK-NEXT: return %[[M4]] : f32

// Offsets 1 and 2 for a cluster of 4 lanes.
func.func @clustered_maxnumf(%x: f32) -> f32 {
  %r = gpu.subgroup_reduce maxnumf %x cluster(size = 4) : (f32) -> f32
  return %r : f32
}
// CHECK-LABEL: func.func @clustered_maxnumf(
// CHECK-SAME: %[[X:.*]]: f32)
// CHECK: %[[S0:.*]], %{{.*}} = gpu.shuffle xor %[[X]], %c1_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[M0:.*]] = arith.maxnumf %[[X]], %[[S0]] : f32
// CHECK: %[[S1:.*]], %{{.*}} = gpu.shuffle xor %[[M0]], %c2_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f32
// CHECK-NEXT: %[[M1:.*]] = arith.maxnumf %[[M0]], %[[S1]] : f32
// CHECK-NEXT: return %[[M1]] : f32

// Lane bit 4: offset 16.
func.func @clustered_maxsi(%x: i32) -> i32 {
  %r = gpu.subgroup_reduce maxsi %x cluster(size = 2, stride = 16) : (i32) -> i32
  return %r : i32
}
// CHECK-LABEL: func.func @clustered_maxsi(
// CHECK-SAME: %[[X:.*]]: i32)
// CHECK: %[[S0:.*]], %{{.*}} = gpu.shuffle xor %[[X]], %c16_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : i32
// CHECK-NEXT: %[[M0:.*]] = arith.maxsi %[[X]], %[[S0]] : i32
// CHECK-NEXT: return %[[M0]] : i32

// A reduction across the whole SIMD-group, also as a cluster of 32, is MSL's
// simd_sum, simd_max and so on, so it stays for the emitter.
func.func @whole_simdgroup(%x: f32, %h: f16, %i: i32)
    -> (f32, f32, f32, f16, i32, i32, i32) {
  %0 = gpu.subgroup_reduce add %x : (f32) -> f32
  %1 = gpu.subgroup_reduce add %x cluster(size = 32) : (f32) -> f32
  %2 = gpu.subgroup_reduce maxnumf %x : (f32) -> f32
  %3 = gpu.subgroup_reduce minnumf %h : (f16) -> f16
  %4 = gpu.subgroup_reduce maxsi %i : (i32) -> i32
  %5 = gpu.subgroup_reduce minui %i : (i32) -> i32
  %6 = gpu.subgroup_reduce xor %i : (i32) -> i32
  return %0, %1, %2, %3, %4, %5, %6 : f32, f32, f32, f16, i32, i32, i32
}
// CHECK-LABEL: func.func @whole_simdgroup(
// CHECK-NOT: gpu.shuffle
// CHECK: gpu.subgroup_reduce add %{{.*}} : (f32) -> f32
// CHECK-NEXT: gpu.subgroup_reduce add %{{.*}} cluster(size = 32) : (f32) -> f32
// CHECK-NEXT: gpu.subgroup_reduce maxnumf %{{.*}} : (f32) -> f32
// CHECK-NEXT: gpu.subgroup_reduce minnumf %{{.*}} : (f16) -> f16
// CHECK-NEXT: gpu.subgroup_reduce maxsi %{{.*}} : (i32) -> i32
// CHECK-NEXT: gpu.subgroup_reduce minui %{{.*}} : (i32) -> i32
// CHECK-NEXT: gpu.subgroup_reduce xor %{{.*}} : (i32) -> i32
// CHECK-NOT: gpu.shuffle
// CHECK: return

// f16, i16 and i8 are shuffled as they are; an i1 is extended to an i8 for
// its shuffle and truncated back.
func.func @narrow(%h: f16, %s: i16, %b: i8, %p: i1) -> (f16, i16, i8, i1) {
  %0 = gpu.subgroup_reduce add %h cluster(size = 2) : (f16) -> f16
  %1 = gpu.subgroup_reduce maxui %s cluster(size = 2) : (i16) -> i16
  %2 = gpu.subgroup_reduce add %b cluster(size = 2) : (i8) -> i8
  %3 = gpu.subgroup_reduce xor %p cluster(size = 2) : (i1) -> i1
  return %0, %1, %2, %3 : f16, i16, i8, i1
}
// CHECK-LABEL: func.func @narrow(
// CHECK-SAME: %[[H:[^:]*]]: f16, %[[S:[^:]*]]: i16, %[[B:[^:]*]]: i8, %[[P:[^:]*]]: i1)
// CHECK-NOT: arith.extui
// CHECK: %[[SH:.*]], %{{.*}} = gpu.shuffle xor %[[H]], %c1_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : f16
// CHECK-NEXT: %[[RH:.*]] = arith.addf %[[H]], %[[SH]] : f16
// CHECK: %[[SS:.*]], %{{.*}} = gpu.shuffle xor %[[S]], %c1_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : i16
// CHECK-NEXT: %[[RS:.*]] = arith.maxui %[[S]], %[[SS]] : i16
// CHECK: %[[SB:.*]], %{{.*}} = gpu.shuffle xor %[[B]], %c1_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : i8
// CHECK-NEXT: %[[RB:.*]] = arith.addi %[[B]], %[[SB]] : i8
// CHECK: %[[PB:.*]] = arith.bitcast %[[P]] : i1 to i1
// CHECK-NEXT: %[[PX:.*]] = arith.extui %[[PB]] : i1 to i8
// CHECK: %[[SP:.*]], %{{.*}} = gpu.shuffle xor %[[PX]], %c1_i32{{[_0-9]*}}, %c32_i32{{[_0-9]*}} : i8
// CHECK-NEXT: %[[ST:.*]] = arith.trunci %[[SP]] : i8 to i1
// CHECK-NEXT: %[[SPB:.*]] = arith.bitcast %[[ST]] : i1 to i1
// CHECK-NEXT: %[[RP:.*]] = arith.xori %[[P]], %[[SPB]] : i1
// CHECK-NEXT: return %[[RH]], %[[RS]], %[[RB]], %[[RP]] : f16, i16, i8, i1

// Vectors and 64-bit values are left unchanged, clustered or not, for the
// emitter, which rejects these.
func.func @unchanged(%h: vector<2xf16>, %v: vector<4xf32>, %l: i64, %d: f64)
    -> (vector<2xf16>, vector<4xf32>, vector<4xf32>, i64, f64) {
  %0 = gpu.subgroup_reduce add %h cluster(size = 2) : (vector<2xf16>) -> vector<2xf16>
  %1 = gpu.subgroup_reduce add %v cluster(size = 4, stride = 8) : (vector<4xf32>) -> vector<4xf32>
  %2 = gpu.subgroup_reduce maximumf %v : (vector<4xf32>) -> vector<4xf32>
  %3 = gpu.subgroup_reduce add %l cluster(size = 8) : (i64) -> i64
  %4 = gpu.subgroup_reduce minimumf %d : (f64) -> f64
  return %0, %1, %2, %3, %4 : vector<2xf16>, vector<4xf32>, vector<4xf32>, i64, f64
}
// CHECK-LABEL: func.func @unchanged(
// CHECK-NOT: gpu.shuffle
// CHECK: gpu.subgroup_reduce add %{{.*}} cluster(size = 2) : (vector<2xf16>) -> vector<2xf16>
// CHECK-NEXT: gpu.subgroup_reduce add %{{.*}} cluster(size = 4, stride = 8) : (vector<4xf32>) -> vector<4xf32>
// CHECK-NEXT: gpu.subgroup_reduce maximumf %{{.*}} : (vector<4xf32>) -> vector<4xf32>
// CHECK-NEXT: gpu.subgroup_reduce add %{{.*}} cluster(size = 8) : (i64) -> i64
// CHECK-NEXT: gpu.subgroup_reduce minimumf %{{.*}} : (f64) -> f64
// CHECK-NOT: gpu.shuffle
// CHECK: return
