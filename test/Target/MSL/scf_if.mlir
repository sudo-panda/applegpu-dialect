// Checks that scf.if prints as an MSL if, with each branch indented one
// level deeper. The RUN line checks the indentation with --strict-whitespace.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s --strict-whitespace < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @branches(%x: !applegpu.ptr<f32, device>, %n: i32, %a: f32) kernel {
      // The results are declared before the if, and assigned at the end of
      // each branch.
      %tid = gpu.thread_id x
      %t = arith.index_cast %tid : index to i32
      %mask = arith.cmpi slt, %t, %n : i32
      %zero = arith.constant 0.0 : f32
      %v:2 = scf.if %mask -> (f32, f32) {
        %l = applegpu.load %x : !applegpu.ptr<f32, device> -> f32
        scf.yield %l, %a : f32, f32
      } else {
        scf.yield %zero, %zero : f32, f32
      }
      // CHECK-LABEL: kernel void branches(
      // CHECK:      {{^}}  bool v2 = as_type<int>(v1) < as_type<int>(arg1);
      // CHECK-NEXT: {{^}}  float v3 = 0.0f;
      // CHECK-NEXT: {{^}}  float v4;
      // CHECK-NEXT: {{^}}  float v5;
      // CHECK-NEXT: {{^}}  if (v2) {
      // CHECK-NEXT: {{^}}    float v6 = *buf0;
      // CHECK-NEXT: {{^}}    v4 = v6;
      // CHECK-NEXT: {{^}}    v5 = arg2;
      // CHECK-NEXT: {{^}}  } else {
      // CHECK-NEXT: {{^}}    v4 = v3;
      // CHECK-NEXT: {{^}}    v5 = v3;
      // CHECK-NEXT: {{^}}  }

      // An if without results or else branch, nested in another.
      scf.if %mask {
        scf.if %mask {
          applegpu.store %v#1, %x : f32, !applegpu.ptr<f32, device>
        }
      }
      gpu.return
      // CHECK-NEXT: {{^}}  if (v2) {
      // CHECK-NEXT: {{^}}    if (v2) {
      // CHECK-NEXT: {{^}}      *buf0 = v5;
      // CHECK-NEXT: {{^}}    }
      // CHECK-NEXT: {{^}}  }
      // CHECK-NEXT: {{^}}  return;
      // CHECK-NEXT: {{^}}}
    }
  }
}
