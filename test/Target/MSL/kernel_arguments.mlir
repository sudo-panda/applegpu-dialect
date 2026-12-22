// Checks how the MSL emitter declares a kernel's arguments: each in the
// [[buffer(i)]] slot of its position, a device pointer as a device buffer and
// a scalar as a constant reference.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    // Buffers of each element type, then scalars of each type. Integers are
    // MSL's unsigned types.
    gpu.func @arguments(%f32: !applegpu.ptr<f32, device>,
                        %f16: !applegpu.ptr<f16, device>,
                        %bf16: !applegpu.ptr<bf16, device>,
                        %i8: !applegpu.ptr<i8, device>,
                        %i16: !applegpu.ptr<i16, device>,
                        %i32: !applegpu.ptr<i32, device>,
                        %i64: !applegpu.ptr<i64, device>,
                        %n: i32, %m: i64, %x: f32, %h: f16, %flag: i1) kernel {
      gpu.return
    }
    // CHECK-LABEL: kernel void arguments(
    // CHECK-NEXT: device float* buf0 {{\[\[}}buffer(0)]],
    // CHECK-NEXT: device half* buf1 {{\[\[}}buffer(1)]],
    // CHECK-NEXT: device bfloat* buf2 {{\[\[}}buffer(2)]],
    // CHECK-NEXT: device uchar* buf3 {{\[\[}}buffer(3)]],
    // CHECK-NEXT: device ushort* buf4 {{\[\[}}buffer(4)]],
    // CHECK-NEXT: device uint* buf5 {{\[\[}}buffer(5)]],
    // CHECK-NEXT: device ulong* buf6 {{\[\[}}buffer(6)]],
    // CHECK-NEXT: constant uint& arg7 {{\[\[}}buffer(7)]],
    // CHECK-NEXT: constant ulong& arg8 {{\[\[}}buffer(8)]],
    // CHECK-NEXT: constant float& arg9 {{\[\[}}buffer(9)]],
    // CHECK-NEXT: constant half& arg10 {{\[\[}}buffer(10)]],
    // CHECK-NEXT: constant bool& arg11 {{\[\[}}buffer(11)]],
    // CHECK-NEXT: uint3 tid {{\[\[}}thread_position_in_threadgroup]],
    // CHECK-NEXT: uint3 bid {{\[\[}}threadgroup_position_in_grid]]) {
    // CHECK-NEXT: return;
    // CHECK-NEXT: }

    // 31 arguments fill Metal's 31 slots: the last one takes buffer(30),
    // the highest slot that Metal's compiler accepts.
    gpu.func @most_arguments(
        %a0: i32, %a1: i32, %a2: i32, %a3: i32, %a4: i32, %a5: i32, %a6: i32, %a7: i32,
        %a8: i32, %a9: i32, %a10: i32, %a11: i32, %a12: i32, %a13: i32, %a14: i32, %a15: i32,
        %a16: i32, %a17: i32, %a18: i32, %a19: i32, %a20: i32, %a21: i32, %a22: i32, %a23: i32,
        %a24: i32, %a25: i32, %a26: i32, %a27: i32, %a28: i32, %a29: i32,
        %a30: !applegpu.ptr<f32, device>) kernel {
      gpu.return
    }
    // CHECK-LABEL: kernel void most_arguments(
    // CHECK-NEXT: constant uint& arg0 {{\[\[}}buffer(0)]],
    // CHECK:      constant uint& arg29 {{\[\[}}buffer(29)]],
    // CHECK-NEXT: device float* buf30 {{\[\[}}buffer(30)]],
    // CHECK-NEXT: uint3 tid {{\[\[}}thread_position_in_threadgroup]],
  }
}
