// Checks that gpu.shuffle across the whole SIMD-group (a constant width of
// 32) with a constant offset prints as MSL's shuffle for its mode. The
// offset's variable is the shuffle's ushort mask, delta or lane.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @shuffles(%a: f32, %h: f16, %c: i8, %s: i16, %i: i32) kernel {
      // xor is simd_shuffle_xor, down simd_shuffle_down, up simd_shuffle_up
      // and idx simd_shuffle.
      %c5 = arith.constant 5 : i32
      %c32 = arith.constant 32 : i32
      %f = arith.addf %a, %a : f32
      %xor, %v0 = gpu.shuffle xor %f, %c5, %c32 : f32
      %down, %v1 = gpu.shuffle down %f, %c5, %c32 : f32
      %up, %v2 = gpu.shuffle up %f, %c5, %c32 : f32
      %idx, %v3 = gpu.shuffle idx %f, %c5, %c32 : f32
      // CHECK-LABEL: kernel void shuffles(
      // CHECK: uint3 bid
      // CHECK-NEXT: uint v0 = 5u;
      // CHECK-NEXT: uint v1 = 32u;
      // CHECK-NEXT: float v2 = arg0 + arg0;
      // CHECK-NEXT: float v3 = simd_shuffle_xor(v2, v0);
      // CHECK-NEXT: float v4 = simd_shuffle_down(v2, v0);
      // CHECK-NEXT: float v5 = simd_shuffle_up(v2, v0);
      // CHECK-NEXT: float v6 = simd_shuffle(v2, v0);

      // Each shuffle also takes half, integers of at most 32 bits, and
      // vectors of them.
      %hx, %v4 = gpu.shuffle xor %h, %c5, %c32 : f16
      %cd, %v5 = gpu.shuffle down %c, %c5, %c32 : i8
      %su, %v6 = gpu.shuffle up %s, %c5, %c32 : i16
      %ii, %v7 = gpu.shuffle idx %i, %c5, %c32 : i32
      %vec = vector.from_elements %f, %f, %f, %f : vector<4xf32>
      %vx, %v8 = gpu.shuffle xor %vec, %c5, %c32 : vector<4xf32>
      gpu.return
      // CHECK-NEXT: half v7 = simd_shuffle_xor(arg1, v0);
      // CHECK-NEXT: uchar v8 = simd_shuffle_down(arg2, v0);
      // CHECK-NEXT: ushort v9 = simd_shuffle_up(arg3, v0);
      // CHECK-NEXT: uint v10 = simd_shuffle(arg4, v0);
      // CHECK-NEXT: float4 v11 = float4(v2, v2, v2, v2);
      // CHECK-NEXT: float4 v12 = simd_shuffle_xor(v11, v0);
      // CHECK-NEXT: return;
    }
  }
}
