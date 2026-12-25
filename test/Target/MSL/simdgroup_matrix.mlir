// Checks that the simdgroup_matrix ops print as MSL's SIMD-group matrix
// functions, on float, half and bfloat matrices in device and threadgroup
// memory.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @matrices(%f: !applegpu.ptr<f32, device>,
                       %g: !applegpu.ptr<bf16, device>) kernel {
      // simdgroup_load fills a matrix declared before it. A transposing load
      // passes the origin 0 and true after the stride.
      %s = arith.constant 8 : i64
      %t = applegpu.threadgroup_alloc 64 : !applegpu.ptr<f16, threadgroup>
      %a = applegpu.simdgroup_load %f, %s
          : !applegpu.ptr<f32, device> -> !applegpu.simdgroup_matrix<8x8xf32>
      %at = applegpu.simdgroup_load %f, %s transpose
          : !applegpu.ptr<f32, device> -> !applegpu.simdgroup_matrix<8x8xf32>
      %h = applegpu.simdgroup_load %t, %s
          : !applegpu.ptr<f16, threadgroup>
            -> !applegpu.simdgroup_matrix<8x8xf16>
      %b = applegpu.simdgroup_load %g, %s
          : !applegpu.ptr<bf16, device> -> !applegpu.simdgroup_matrix<8x8xbf16>
      // CHECK-LABEL: kernel void matrices(
      // CHECK: uint3 bid
      // CHECK-NEXT: ulong v0 = 8ul;
      // CHECK-NEXT: alignas(32) threadgroup half v1[64];
      // CHECK-NEXT: threadgroup half* v2 = v1;
      // CHECK-NEXT: simdgroup_matrix<float, 8, 8> v3;
      // CHECK-NEXT: simdgroup_load(v3, buf0, v0);
      // CHECK-NEXT: simdgroup_matrix<float, 8, 8> v4;
      // CHECK-NEXT: simdgroup_load(v4, buf0, v0, 0, true);
      // CHECK-NEXT: simdgroup_matrix<half, 8, 8> v5;
      // CHECK-NEXT: simdgroup_load(v5, v2, v0);
      // CHECK-NEXT: simdgroup_matrix<bfloat, 8, 8> v6;
      // CHECK-NEXT: simdgroup_load(v6, buf1, v0);

      // simdgroup_multiply_accumulate also fills a matrix declared before it.
      %d = applegpu.simdgroup_multiply_accumulate %a, %at, %a
          : !applegpu.simdgroup_matrix<8x8xf32>,
            !applegpu.simdgroup_matrix<8x8xf32>
            -> !applegpu.simdgroup_matrix<8x8xf32>
      %mixed = applegpu.simdgroup_multiply_accumulate %h, %h, %d
          : !applegpu.simdgroup_matrix<8x8xf16>,
            !applegpu.simdgroup_matrix<8x8xf16>
            -> !applegpu.simdgroup_matrix<8x8xf32>
      %bd = applegpu.simdgroup_multiply_accumulate %b, %b, %b
          : !applegpu.simdgroup_matrix<8x8xbf16>,
            !applegpu.simdgroup_matrix<8x8xbf16>
            -> !applegpu.simdgroup_matrix<8x8xbf16>
      // CHECK-NEXT: simdgroup_matrix<float, 8, 8> v7;
      // CHECK-NEXT: simdgroup_multiply_accumulate(v7, v3, v4, v3);
      // CHECK-NEXT: simdgroup_matrix<float, 8, 8> v8;
      // CHECK-NEXT: simdgroup_multiply_accumulate(v8, v5, v5, v7);
      // CHECK-NEXT: simdgroup_matrix<bfloat, 8, 8> v9;
      // CHECK-NEXT: simdgroup_multiply_accumulate(v9, v6, v6, v6);

      // A transposing store passes the origin 0 and true too.
      applegpu.simdgroup_store %mixed, %f, %s
          : !applegpu.simdgroup_matrix<8x8xf32>, !applegpu.ptr<f32, device>
      applegpu.simdgroup_store %mixed, %f, %s transpose
          : !applegpu.simdgroup_matrix<8x8xf32>, !applegpu.ptr<f32, device>
      applegpu.simdgroup_store %h, %t, %s transpose
          : !applegpu.simdgroup_matrix<8x8xf16>,
            !applegpu.ptr<f16, threadgroup>
      applegpu.simdgroup_store %bd, %g, %s
          : !applegpu.simdgroup_matrix<8x8xbf16>, !applegpu.ptr<bf16, device>
      // CHECK-NEXT: simdgroup_store(v8, buf0, v0);
      // CHECK-NEXT: simdgroup_store(v8, buf0, v0, 0, true);
      // CHECK-NEXT: simdgroup_store(v5, v2, v0, 0, true);
      // CHECK-NEXT: simdgroup_store(v9, buf1, v0);

      // thread_elements and from_thread_elements copy elements 0 and 1 of
      // MSL's thread_elements(), the thread's two.
      %e = applegpu.thread_elements %h
          : !applegpu.simdgroup_matrix<8x8xf16> -> vector<2xf16>
      %r = applegpu.from_thread_elements %e
          : vector<2xf16> -> !applegpu.simdgroup_matrix<8x8xf16>
      applegpu.simdgroup_store %r, %t, %s
          : !applegpu.simdgroup_matrix<8x8xf16>,
            !applegpu.ptr<f16, threadgroup>
      gpu.return
      // CHECK-NEXT: half2 v10 = half2(v5.thread_elements()[0], v5.thread_elements()[1]);
      // CHECK-NEXT: simdgroup_matrix<half, 8, 8> v11;
      // CHECK-NEXT: v11.thread_elements()[0] = v10[0];
      // CHECK-NEXT: v11.thread_elements()[1] = v10[1];
      // CHECK-NEXT: simdgroup_store(v11, v2, v0);
      // CHECK-NEXT: return;
    }
  }
}
