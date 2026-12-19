// scf.for as an MSL for. Each loop-carried value is one variable, declared
// before the loop with its initial value, assigned at the end of each
// iteration and read after the loop as the loop's result; a value that the
// yield moves to a later position is copied before the assignments. The
// bounds are compared as signed through as_type, or as unsigned with
// unsignedCmp.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s --strict-whitespace < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    // A loop without loop-carried values, on i32.
    // CHECK-LABEL: kernel void fill(
    // CHECK:      {{^}}  uint v1 = 1u;
    // CHECK-NEXT: {{^}}  for (uint v2 = v0; as_type<int>(v2) < as_type<int>(arg1); v2 += v1) {
    // CHECK-NEXT: {{^}}    device float* v3 = buf0 + as_type<int>(v2);
    // CHECK-NEXT: {{^}}    *v3 = arg2;
    // CHECK-NEXT: {{^}}  }
    // CHECK-NEXT: {{^}}  return;
    gpu.func @fill(%x: !applegpu.ptr<f32, device>, %n: i32, %a: f32) kernel {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      scf.for %i = %c0 to %n step %c1 : i32 {
        %p = applegpu.addptr %x, %i : !applegpu.ptr<f32, device>, i32
        applegpu.store %a, %p : f32, !applegpu.ptr<f32, device>
      }
      gpu.return
    }

    // An accumulation on index, through an scf.if in the loop.
    // CHECK-LABEL: kernel void sum(
    // CHECK:      {{^}}  float v2 = 0.0f;
    // CHECK-NEXT: {{^}}  float v3 = v2;
    // CHECK-NEXT: {{^}}  for (uint v4 = v0; as_type<int>(v4) < as_type<int>(arg1); v4 += v1) {
    // CHECK-NEXT: {{^}}    uint v5 = v4;
    // CHECK-NEXT: {{^}}    device float* v6 = buf0 + as_type<int>(v5);
    // CHECK-NEXT: {{^}}    float v7 = *v6;
    // CHECK-NEXT: {{^}}    bool v8 = v7 > v2;
    // CHECK-NEXT: {{^}}    float v9;
    // CHECK-NEXT: {{^}}    if (v8) {
    // CHECK-NEXT: {{^}}      float v10 = v3 + v7;
    // CHECK-NEXT: {{^}}      v9 = v10;
    // CHECK-NEXT: {{^}}    } else {
    // CHECK-NEXT: {{^}}      v9 = v3;
    // CHECK-NEXT: {{^}}    }
    // CHECK-NEXT: {{^}}    v3 = v9;
    // CHECK-NEXT: {{^}}  }
    // CHECK-NEXT: {{^}}  *buf0 = v3;
    // CHECK-NEXT: {{^}}  return;
    gpu.func @sum(%x: !applegpu.ptr<f32, device>, %n: index) kernel {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %zero = arith.constant 0.0 : f32
      %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (f32) {
        %o = arith.index_cast %i : index to i32
        %p = applegpu.addptr %x, %o : !applegpu.ptr<f32, device>, i32
        %l = applegpu.load %p : !applegpu.ptr<f32, device> -> f32
        %positive = arith.cmpf ogt, %l, %zero : f32
        %next = scf.if %positive -> (f32) {
          %t = arith.addf %acc, %l : f32
          scf.yield %t : f32
        } else {
          scf.yield %acc : f32
        }
        scf.yield %next : f32
      }
      applegpu.store %s, %x : f32, !applegpu.ptr<f32, device>
      gpu.return
    }

    // A yield that swaps %u and %v and keeps %z, on i64: %v moves to an
    // earlier position and needs no copy, %u moves to a later one and is
    // copied to v8, and %z is not assigned.
    // CHECK-LABEL: kernel void swap(
    // CHECK:      {{^}}  float v2 = arg2;
    // CHECK-NEXT: {{^}}  float v3 = arg3;
    // CHECK-NEXT: {{^}}  float v4 = arg4;
    // CHECK-NEXT: {{^}}  float v5 = arg2;
    // CHECK-NEXT: {{^}}  for (ulong v6 = v0; as_type<long>(v6) < as_type<long>(arg1); v6 += v1) {
    // CHECK-NEXT: {{^}}    float v7 = v2 + v4;
    // CHECK-NEXT: {{^}}    float v8 = v2;
    // CHECK-NEXT: {{^}}    v2 = v3;
    // CHECK-NEXT: {{^}}    v3 = v8;
    // CHECK-NEXT: {{^}}    v4 = v7;
    // CHECK-NEXT: {{^}}  }
    // CHECK-NEXT: {{^}}  float v9 = v3 + v5;
    gpu.func @swap(%x: !applegpu.ptr<f32, device>, %n: i64, %a: f32,
                   %b: f32, %c: f32) kernel {
      %c0 = arith.constant 0 : i64
      %c2 = arith.constant 2 : i64
      %r:4 = scf.for %i = %c0 to %n step %c2
          iter_args(%u = %a, %v = %b, %w = %c, %z = %a)
          -> (f32, f32, f32, f32) : i64 {
        %s = arith.addf %u, %w : f32
        scf.yield %v, %u, %s, %z : f32, f32, f32, f32
      }
      %t = arith.addf %r#1, %r#3 : f32
      applegpu.store %t, %x : f32, !applegpu.ptr<f32, device>
      gpu.return
    }

    // An unsigned loop around a signed one, whose result the outer loop
    // yields.
    // CHECK-LABEL: kernel void nested(
    // CHECK:      {{^}}  uint v2 = v0;
    // CHECK-NEXT: {{^}}  for (uint v3 = v0; v3 < arg1; v3 += v1) {
    // CHECK-NEXT: {{^}}    uint v4 = v2;
    // CHECK-NEXT: {{^}}    for (uint v5 = v0; as_type<int>(v5) < as_type<int>(v3); v5 += v1) {
    // CHECK-NEXT: {{^}}      uint v6 = v4 + v5;
    // CHECK-NEXT: {{^}}      v4 = v6;
    // CHECK-NEXT: {{^}}    }
    // CHECK-NEXT: {{^}}    v2 = v4;
    // CHECK-NEXT: {{^}}  }
    // CHECK-NEXT: {{^}}  *buf0 = v2;
    gpu.func @nested(%x: !applegpu.ptr<i32, device>, %n: i32) kernel {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %total = scf.for unsigned %i = %c0 to %n step %c1
          iter_args(%acc = %c0) -> (i32) : i32 {
        %inner = scf.for %j = %c0 to %i step %c1
            iter_args(%k = %acc) -> (i32) : i32 {
          %next = arith.addi %k, %j : i32
          scf.yield %next : i32
        }
        scf.yield %inner : i32
      }
      applegpu.store %total, %x : i32, !applegpu.ptr<i32, device>
      gpu.return
    }
  }
}
