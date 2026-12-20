// scf.while as an MSL while (true): the before region, a break when
// scf.condition's condition is false, then the after region. Each
// before-region argument is one variable, declared before the loop with its
// initial value and assigned at the end of each iteration; a value that the
// yield moves to a later position is copied before the assignments. Each
// value scf.condition forwards is one variable, declared before the loop and
// assigned before the break, except a before-region argument forwarded at one
// position only, which is read from that argument's variable.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s --strict-whitespace < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    // A do-while: the before region computes the next value and tests it,
    // and the after region only yields what scf.condition forwards.
    // CHECK-LABEL: kernel void halvings(
    // CHECK:      {{^}}  uint v4 = arg1;
    // CHECK-NEXT: {{^}}  float v5 = v2;
    // CHECK-NEXT: {{^}}  uint v6;
    // CHECK-NEXT: {{^}}  float v7;
    // CHECK-NEXT: {{^}}  while (true) {
    // CHECK-NEXT: {{^}}    uint v8 = v4 >> v1;
    // CHECK-NEXT: {{^}}    float v9 = v5 + v3;
    // CHECK-NEXT: {{^}}    bool v10 = v8 != v0;
    // CHECK-NEXT: {{^}}    v6 = v8;
    // CHECK-NEXT: {{^}}    v7 = v9;
    // CHECK-NEXT: {{^}}    if (!v10) break;
    // CHECK-NEXT: {{^}}    v4 = v6;
    // CHECK-NEXT: {{^}}    v5 = v7;
    // CHECK-NEXT: {{^}}  }
    // CHECK-NEXT: {{^}}  *buf0 = v7;
    // CHECK-NEXT: {{^}}  return;
    gpu.func @halvings(%x: !applegpu.ptr<f32, device>, %n: i32) kernel {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %zero = arith.constant 0.0 : f32
      %one = arith.constant 1.0 : f32
      %r:2 = scf.while (%m = %n, %k = %zero) : (i32, f32) -> (i32, f32) {
        %half = arith.shrui %m, %c1 : i32
        %next = arith.addf %k, %one : f32
        %more = arith.cmpi ne, %half, %c0 : i32
        scf.condition(%more) %half, %next : i32, f32
      } do {
      ^bb0(%h: i32, %s: f32):
        scf.yield %h, %s : i32, f32
      }
      applegpu.store %r#1, %x : f32, !applegpu.ptr<f32, device>
      gpu.return
    }

    // A binary search with the test before the first iteration, as in vLLM's
    // find_seq_idx: the last index in [0, n) whose element is at most the
    // target. scf.condition forwards the before-region arguments unchanged,
    // so the after region and the result read their variables.
    // CHECK-LABEL: kernel void search(
    // CHECK:      {{^}}  uint v2 = v0;
    // CHECK-NEXT: {{^}}  uint v3 = arg1;
    // CHECK-NEXT: {{^}}  while (true) {
    // CHECK-NEXT: {{^}}    bool v4 = as_type<int>(v2) < as_type<int>(v3);
    // CHECK-NEXT: {{^}}    if (!v4) break;
    // CHECK-NEXT: {{^}}    uint v5 = v2 + v3;
    // CHECK-NEXT: {{^}}    uint v6 = v5 >> v1;
    // CHECK-NEXT: {{^}}    device float* v7 = buf0 + as_type<int>(v6);
    // CHECK-NEXT: {{^}}    float v8 = *v7;
    // CHECK-NEXT: {{^}}    bool v9 = v8 <= arg2;
    // CHECK-NEXT: {{^}}    uint v10;
    // CHECK-NEXT: {{^}}    uint v11;
    // CHECK-NEXT: {{^}}    if (v9) {
    // CHECK-NEXT: {{^}}      uint v12 = v6 + v1;
    // CHECK-NEXT: {{^}}      v10 = v12;
    // CHECK-NEXT: {{^}}      v11 = v3;
    // CHECK-NEXT: {{^}}    } else {
    // CHECK-NEXT: {{^}}      v10 = v2;
    // CHECK-NEXT: {{^}}      v11 = v6;
    // CHECK-NEXT: {{^}}    }
    // CHECK-NEXT: {{^}}    v2 = v10;
    // CHECK-NEXT: {{^}}    v3 = v11;
    // CHECK-NEXT: {{^}}  }
    // CHECK-NEXT: {{^}}  uint v13 = v2 - v1;
    gpu.func @search(%x: !applegpu.ptr<f32, device>, %n: i32, %target: f32,
                     %out: !applegpu.ptr<i32, device>) kernel {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %r:2 = scf.while (%left = %c0, %right = %n) : (i32, i32) -> (i32, i32) {
        %more = arith.cmpi slt, %left, %right : i32
        scf.condition(%more) %left, %right : i32, i32
      } do {
      ^bb0(%l: i32, %h: i32):
        %sum = arith.addi %l, %h : i32
        %mid = arith.shrui %sum, %c1 : i32
        %p = applegpu.addptr %x, %mid : !applegpu.ptr<f32, device>, i32
        %v = applegpu.load %p : !applegpu.ptr<f32, device> -> f32
        %below = arith.cmpf ole, %v, %target : f32
        %nl, %nh = scf.if %below -> (i32, i32) {
          %up = arith.addi %mid, %c1 : i32
          scf.yield %up, %h : i32, i32
        } else {
          scf.yield %l, %mid : i32, i32
        }
        scf.yield %nl, %nh : i32, i32
      }
      %index = arith.subi %r#0, %c1 : i32
      applegpu.store %index, %out : i32, !applegpu.ptr<i32, device>
      gpu.return
    }

    // scf.condition forwards a different count and different types than the
    // before region has: the pointer argument in another position, the
    // element loaded through it, and the counter twice, which needs its own
    // variables. A pointer is a loop-carried value like any other.
    // CHECK-LABEL: kernel void walk(
    // CHECK:      {{^}}  uint v2 = v0;
    // CHECK-NEXT: {{^}}  device float* v3 = buf0;
    // CHECK-NEXT: {{^}}  float v4;
    // CHECK-NEXT: {{^}}  uint v5;
    // CHECK-NEXT: {{^}}  uint v6;
    // CHECK-NEXT: {{^}}  while (true) {
    // CHECK-NEXT: {{^}}    float v7 = *v3;
    // CHECK-NEXT: {{^}}    bool v8 = v7 > arg2;
    // CHECK-NEXT: {{^}}    v4 = v7;
    // CHECK-NEXT: {{^}}    v5 = v2;
    // CHECK-NEXT: {{^}}    v6 = v2;
    // CHECK-NEXT: {{^}}    if (!v8) break;
    // CHECK-NEXT: {{^}}    device float* v9 = v3 + as_type<int>(v1);
    // CHECK-NEXT: {{^}}    uint v10 = v6 + v1;
    // CHECK-NEXT: {{^}}    v2 = v10;
    // CHECK-NEXT: {{^}}    v3 = v9;
    // CHECK-NEXT: {{^}}  }
    // CHECK-NEXT: {{^}}  *buf1 = v4;
    gpu.func @walk(%x: !applegpu.ptr<f32, device>, %y: !applegpu.ptr<f32, device>,
                   %limit: f32) kernel {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %r:4 = scf.while (%i = %c0, %p = %x)
          : (i32, !applegpu.ptr<f32, device>)
          -> (f32, i32, !applegpu.ptr<f32, device>, i32) {
        %v = applegpu.load %p : !applegpu.ptr<f32, device> -> f32
        %more = arith.cmpf ogt, %v, %limit : f32
        scf.condition(%more) %v, %i, %p, %i
            : f32, i32, !applegpu.ptr<f32, device>, i32
      } do {
      ^bb0(%v: f32, %i0: i32, %q: !applegpu.ptr<f32, device>, %i1: i32):
        %next = applegpu.addptr %q, %c1 : !applegpu.ptr<f32, device>, i32
        %j = arith.addi %i1, %c1 : i32
        scf.yield %j, %next : i32, !applegpu.ptr<f32, device>
      }
      applegpu.store %r#0, %y : f32, !applegpu.ptr<f32, device>
      gpu.return
    }

    // An after region that swaps %u and %v and keeps %z, on f32 values that
    // scf.condition forwards unchanged: %v moves to an earlier position and
    // needs no copy, %u moves to a later one and is copied, and %z is not
    // assigned.
    // CHECK-LABEL: kernel void swap(
    // CHECK:      {{^}}  float v0 = arg1;
    // CHECK-NEXT: {{^}}  float v1 = arg2;
    // CHECK-NEXT: {{^}}  float v2 = arg1;
    // CHECK-NEXT: {{^}}  while (true) {
    // CHECK-NEXT: {{^}}    bool v3 = v0 < v1;
    // CHECK-NEXT: {{^}}    if (!v3) break;
    // CHECK-NEXT: {{^}}    float v4 = v0;
    // CHECK-NEXT: {{^}}    v0 = v1;
    // CHECK-NEXT: {{^}}    v1 = v4;
    // CHECK-NEXT: {{^}}  }
    // CHECK-NEXT: {{^}}  float v5 = v1 + v2;
    gpu.func @swap(%x: !applegpu.ptr<f32, device>, %a: f32, %b: f32) kernel {
      %r:3 = scf.while (%u = %a, %v = %b, %z = %a) : (f32, f32, f32) -> (f32, f32, f32) {
        %less = arith.cmpf olt, %u, %v : f32
        scf.condition(%less) %u, %v, %z : f32, f32, f32
      } do {
      ^bb0(%u1: f32, %v1: f32, %z1: f32):
        scf.yield %v1, %u1, %z1 : f32, f32, f32
      }
      %t = arith.addf %r#1, %r#2 : f32
      applegpu.store %t, %x : f32, !applegpu.ptr<f32, device>
      gpu.return
    }
  }
}
