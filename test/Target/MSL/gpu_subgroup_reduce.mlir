// Checks that gpu.subgroup_reduce over the whole SIMD-group prints as MSL's
// reduction for its kind. Each reduction takes float, half, integers of at
// most 32 bits, and vectors of them.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @float_kinds(%f: f32, %h: f16) kernel {
      // add is simd_sum, mul simd_product, minnumf simd_min and maxnumf
      // simd_max.
      %add = gpu.subgroup_reduce add %f : (f32) -> f32
      %mul = gpu.subgroup_reduce mul %f : (f32) -> f32
      %min = gpu.subgroup_reduce minnumf %f : (f32) -> f32
      %max = gpu.subgroup_reduce maxnumf %f : (f32) -> f32
      // CHECK-LABEL: kernel void float_kinds(
      // CHECK: uint3 bid
      // CHECK-NEXT: float v0 = simd_sum(arg0);
      // CHECK-NEXT: float v1 = simd_product(arg0);
      // CHECK-NEXT: float v2 = simd_min(arg0);
      // CHECK-NEXT: float v3 = simd_max(arg0);

      // A cluster of size 32 and stride 1 is the whole SIMD-group. The
      // uniform attribute changes nothing.
      %cluster = gpu.subgroup_reduce add %f cluster(size = 32) : (f32) -> f32
      %uniform = gpu.subgroup_reduce maxnumf %f uniform : (f32) -> f32
      // CHECK-NEXT: float v4 = simd_sum(arg0);
      // CHECK-NEXT: float v5 = simd_max(arg0);

      %hadd = gpu.subgroup_reduce add %h : (f16) -> f16
      %hmin = gpu.subgroup_reduce minnumf %h : (f16) -> f16
      %v = vector.from_elements %f, %f, %f, %f : vector<4xf32>
      %vadd = gpu.subgroup_reduce add %v : (vector<4xf32>) -> vector<4xf32>
      %vmax = gpu.subgroup_reduce maxnumf %v : (vector<4xf32>) -> vector<4xf32>
      %hv = vector.from_elements %h, %h : vector<2xf16>
      %hvmul = gpu.subgroup_reduce mul %hv : (vector<2xf16>) -> vector<2xf16>
      gpu.return
      // CHECK-NEXT: half v6 = simd_sum(arg1);
      // CHECK-NEXT: half v7 = simd_min(arg1);
      // CHECK-NEXT: float4 v8 = float4(arg0, arg0, arg0, arg0);
      // CHECK-NEXT: float4 v9 = simd_sum(v8);
      // CHECK-NEXT: float4 v10 = simd_max(v8);
      // CHECK-NEXT: half2 v11 = half2(arg1, arg1);
      // CHECK-NEXT: half2 v12 = simd_product(v11);
      // CHECK-NEXT: return;
    }
  }
}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @integer_kinds(%i: i32, %c: i8, %s: i16) kernel {
      // minui and maxui are simd_min and simd_max on MSL's unsigned type.
      // minsi and maxsi read the value as signed with as_type, and convert
      // the result back. and, or and xor are simd_and, simd_or and simd_xor.
      %add = gpu.subgroup_reduce add %i : (i32) -> i32
      %mul = gpu.subgroup_reduce mul %i : (i32) -> i32
      %minui = gpu.subgroup_reduce minui %i : (i32) -> i32
      %minsi = gpu.subgroup_reduce minsi %i : (i32) -> i32
      %maxui = gpu.subgroup_reduce maxui %i : (i32) -> i32
      %maxsi = gpu.subgroup_reduce maxsi %i : (i32) -> i32
      %and = gpu.subgroup_reduce and %i : (i32) -> i32
      %or = gpu.subgroup_reduce or %i : (i32) -> i32
      %xor = gpu.subgroup_reduce xor %i : (i32) -> i32
      // CHECK-LABEL: kernel void integer_kinds(
      // CHECK: uint3 bid
      // CHECK-NEXT: uint v0 = simd_sum(arg0);
      // CHECK-NEXT: uint v1 = simd_product(arg0);
      // CHECK-NEXT: uint v2 = simd_min(arg0);
      // CHECK-NEXT: uint v3 = as_type<uint>(simd_min(as_type<int>(arg0)));
      // CHECK-NEXT: uint v4 = simd_max(arg0);
      // CHECK-NEXT: uint v5 = as_type<uint>(simd_max(as_type<int>(arg0)));
      // CHECK-NEXT: uint v6 = simd_and(arg0);
      // CHECK-NEXT: uint v7 = simd_or(arg0);
      // CHECK-NEXT: uint v8 = simd_xor(arg0);

      %cadd = gpu.subgroup_reduce add %c : (i8) -> i8
      %cmin = gpu.subgroup_reduce minsi %c : (i8) -> i8
      %sxor = gpu.subgroup_reduce xor %s : (i16) -> i16
      %smax = gpu.subgroup_reduce maxsi %s : (i16) -> i16
      %v = vector.from_elements %i, %i, %i, %i : vector<4xi32>
      %vand = gpu.subgroup_reduce and %v : (vector<4xi32>) -> vector<4xi32>
      %vmin = gpu.subgroup_reduce minsi %v : (vector<4xi32>) -> vector<4xi32>
      %cv = vector.from_elements %c, %c : vector<2xi8>
      %cvmax = gpu.subgroup_reduce maxsi %cv : (vector<2xi8>) -> vector<2xi8>
      gpu.return
      // CHECK-NEXT: uchar v9 = simd_sum(arg1);
      // CHECK-NEXT: uchar v10 = as_type<uchar>(simd_min(as_type<char>(arg1)));
      // CHECK-NEXT: ushort v11 = simd_xor(arg2);
      // CHECK-NEXT: ushort v12 = as_type<ushort>(simd_max(as_type<short>(arg2)));
      // CHECK-NEXT: uint4 v13 = uint4(arg0, arg0, arg0, arg0);
      // CHECK-NEXT: uint4 v14 = simd_and(v13);
      // CHECK-NEXT: uint4 v15 = as_type<uint4>(simd_min(as_type<int4>(v13)));
      // CHECK-NEXT: uchar2 v16 = uchar2(arg1, arg1);
      // CHECK-NEXT: uchar2 v17 = as_type<uchar2>(simd_max(as_type<char2>(v16)));
      // CHECK-NEXT: return;
    }
  }
}
