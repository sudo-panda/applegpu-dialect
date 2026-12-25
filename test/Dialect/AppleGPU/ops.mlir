// Checks that each applegpu type and op prints in a form that parses back:
// the second applegpu-opt reads what the first prints.
// RUN: applegpu-opt %s | applegpu-opt | FileCheck %s

module attributes {gpu.container_module} {
  gpu.module @kernels {
    // Pointers to each pointee in both address spaces.
    gpu.func @pointers(%f32: !applegpu.ptr<f32, device>,
                       %f16: !applegpu.ptr<f16, threadgroup>,
                       %bf16: !applegpu.ptr<bf16, device>,
                       %i8: !applegpu.ptr<i8, device>,
                       %i16: !applegpu.ptr<i16, threadgroup>,
                       %i32: !applegpu.ptr<i32, device>,
                       %i64: !applegpu.ptr<i64, threadgroup>) kernel {
      gpu.return
    }
    // CHECK-LABEL: gpu.func @pointers
    // CHECK-SAME: !applegpu.ptr<f32, device>
    // CHECK-SAME: !applegpu.ptr<f16, threadgroup>
    // CHECK-SAME: !applegpu.ptr<bf16, device>
    // CHECK-SAME: !applegpu.ptr<i8, device>
    // CHECK-SAME: !applegpu.ptr<i16, threadgroup>
    // CHECK-SAME: !applegpu.ptr<i32, device>
    // CHECK-SAME: !applegpu.ptr<i64, threadgroup>

    gpu.func @addptr(%p: !applegpu.ptr<f32, device>, %i: i32, %j: i64) kernel {
      %q = applegpu.addptr %p, %i : !applegpu.ptr<f32, device>, i32
      %r = applegpu.addptr %q, %j : !applegpu.ptr<f32, device>, i64
      gpu.return
    }
    // CHECK-LABEL: gpu.func @addptr
    // CHECK: applegpu.addptr %{{.*}}, %{{.*}} : !applegpu.ptr<f32, device>, i32
    // CHECK: applegpu.addptr %{{.*}}, %{{.*}} : !applegpu.ptr<f32, device>, i64

    gpu.func @load_store(%p: !applegpu.ptr<f32, device>, %q: !applegpu.ptr<i8, threadgroup>) kernel {
      %v = applegpu.load %p : !applegpu.ptr<f32, device> -> f32
      applegpu.store %v, %p : f32, !applegpu.ptr<f32, device>
      %b = applegpu.load %q : !applegpu.ptr<i8, threadgroup> -> i8
      applegpu.store %b, %q : i8, !applegpu.ptr<i8, threadgroup>
      gpu.return
    }
    // CHECK-LABEL: gpu.func @load_store
    // CHECK: %[[V:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f32, device> -> f32
    // CHECK: applegpu.store %[[V]], %{{.*}} : f32, !applegpu.ptr<f32, device>
    // CHECK: %[[B:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<i8, threadgroup> -> i8
    // CHECK: applegpu.store %[[B]], %{{.*}} : i8, !applegpu.ptr<i8, threadgroup>

    // Vectors of 2 and 4 adjacent elements.
    gpu.func @vector_load_store(%p: !applegpu.ptr<f32, device>, %q: !applegpu.ptr<f16, threadgroup>) kernel {
      %v = applegpu.load %p : !applegpu.ptr<f32, device> -> vector<4xf32>
      applegpu.store %v, %p : vector<4xf32>, !applegpu.ptr<f32, device>
      %h = applegpu.load %q : !applegpu.ptr<f16, threadgroup> -> vector<2xf16>
      applegpu.store %h, %q : vector<2xf16>, !applegpu.ptr<f16, threadgroup>
      gpu.return
    }
    // CHECK-LABEL: gpu.func @vector_load_store
    // CHECK: %[[V4:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f32, device> -> vector<4xf32>
    // CHECK: applegpu.store %[[V4]], %{{.*}} : vector<4xf32>, !applegpu.ptr<f32, device>
    // CHECK: %[[V2:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<f16, threadgroup> -> vector<2xf16>
    // CHECK: applegpu.store %[[V2]], %{{.*}} : vector<2xf16>, !applegpu.ptr<f16, threadgroup>

    // A pointer read from a table of 64-bit addresses, and back.
    gpu.func @pointer_table(%table: !applegpu.ptr<i64, device>) kernel {
      %a = applegpu.load %table : !applegpu.ptr<i64, device> -> i64
      %p = applegpu.int_to_ptr %a : i64 -> !applegpu.ptr<f16, device>
      %b = applegpu.ptr_to_int %p : !applegpu.ptr<f16, device> -> i64
      gpu.return
    }
    // CHECK-LABEL: gpu.func @pointer_table
    // CHECK: %[[A:.*]] = applegpu.load %{{.*}} : !applegpu.ptr<i64, device> -> i64
    // CHECK: %[[P:.*]] = applegpu.int_to_ptr %[[A]] : i64 -> !applegpu.ptr<f16, device>
    // CHECK: applegpu.ptr_to_int %[[P]] : !applegpu.ptr<f16, device> -> i64

    // A pointer to another pointee: an f32 at a byte offset into a
    // threadgroup buffer of bytes, and a device pointer read as i16.
    gpu.func @ptr_cast(%x: f32, %h: !applegpu.ptr<f16, device>) kernel {
      %buf = applegpu.threadgroup_alloc 64 : !applegpu.ptr<i8, threadgroup>
      %c16 = arith.constant 16 : i32
      %b = applegpu.addptr %buf, %c16 : !applegpu.ptr<i8, threadgroup>, i32
      %f = applegpu.ptr_cast %b : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<f32, threadgroup>
      applegpu.store %x, %f : f32, !applegpu.ptr<f32, threadgroup>
      %i = applegpu.ptr_cast %h : !applegpu.ptr<f16, device> -> !applegpu.ptr<i16, device>
      gpu.return
    }
    // CHECK-LABEL: gpu.func @ptr_cast
    // CHECK: %[[BUF:.*]] = applegpu.threadgroup_alloc 64 : !applegpu.ptr<i8, threadgroup>
    // CHECK: %[[B:.*]] = applegpu.addptr %[[BUF]], %{{.*}} : !applegpu.ptr<i8, threadgroup>, i32
    // CHECK: %[[F:.*]] = applegpu.ptr_cast %[[B]] : !applegpu.ptr<i8, threadgroup> -> !applegpu.ptr<f32, threadgroup>
    // CHECK: applegpu.store %{{.*}}, %[[F]] : f32, !applegpu.ptr<f32, threadgroup>
    // CHECK: applegpu.ptr_cast %{{.*}} : !applegpu.ptr<f16, device> -> !applegpu.ptr<i16, device>

    // Every kind on i32, and the ones f32 and i64 allow.
    gpu.func @atomics(%p: !applegpu.ptr<i32, device>, %i: i32,
                      %f: !applegpu.ptr<f32, threadgroup>, %g: !applegpu.ptr<f32, device>, %x: f32,
                      %l: !applegpu.ptr<i64, device>, %j: i64) kernel {
      %0 = applegpu.atomic_rmw add %p, %i : !applegpu.ptr<i32, device>
      %1 = applegpu.atomic_rmw and %p, %i : !applegpu.ptr<i32, device>
      %2 = applegpu.atomic_rmw or %p, %i : !applegpu.ptr<i32, device>
      %3 = applegpu.atomic_rmw xor %p, %i : !applegpu.ptr<i32, device>
      %4 = applegpu.atomic_rmw max %p, %i : !applegpu.ptr<i32, device>
      %5 = applegpu.atomic_rmw min %p, %i : !applegpu.ptr<i32, device>
      %6 = applegpu.atomic_rmw umax %p, %i : !applegpu.ptr<i32, device>
      %7 = applegpu.atomic_rmw umin %p, %i : !applegpu.ptr<i32, device>
      %8 = applegpu.atomic_rmw exch %p, %i : !applegpu.ptr<i32, device>
      %9 = applegpu.atomic_rmw add %f, %x : !applegpu.ptr<f32, threadgroup>
      %10 = applegpu.atomic_rmw exch %g, %x : !applegpu.ptr<f32, device>
      %11 = applegpu.atomic_rmw umax %l, %j : !applegpu.ptr<i64, device>
      gpu.return
    }
    // CHECK-LABEL: gpu.func @atomics
    // CHECK-COUNT-9: applegpu.atomic_rmw {{add|and|or|xor|max|min|umax|umin|exch}} %{{.*}}, %{{.*}} : !applegpu.ptr<i32, device>
    // CHECK: applegpu.atomic_rmw add %{{.*}}, %{{.*}} : !applegpu.ptr<f32, threadgroup>
    // CHECK: applegpu.atomic_rmw exch %{{.*}}, %{{.*}} : !applegpu.ptr<f32, device>
    // CHECK: applegpu.atomic_rmw umax %{{.*}}, %{{.*}} : !applegpu.ptr<i64, device>

    // A fence for each thread scope.
    gpu.func @fences() kernel {
      applegpu.fence threadgroup
      applegpu.fence device
      gpu.return
    }
    // CHECK-LABEL: gpu.func @fences
    // CHECK: applegpu.fence threadgroup
    // CHECK-NEXT: applegpu.fence device

    gpu.func @threadgroup_memory(%x: f32) kernel {
      %buf = applegpu.threadgroup_alloc 256 : !applegpu.ptr<f32, threadgroup>
      applegpu.store %x, %buf : f32, !applegpu.ptr<f32, threadgroup>
      gpu.return
    }
    // CHECK-LABEL: gpu.func @threadgroup_memory
    // CHECK: %[[BUF:.*]] = applegpu.threadgroup_alloc 256 : !applegpu.ptr<f32, threadgroup>
    // CHECK: applegpu.store %{{.*}}, %[[BUF]] : f32, !applegpu.ptr<f32, threadgroup>

    gpu.func @simdgroup_matrices(%a: !applegpu.simdgroup_matrix<8x8xf32>,
                                 %b: !applegpu.simdgroup_matrix<8x8xf16>,
                                 %c: !applegpu.simdgroup_matrix<8x8xbf16>) kernel {
      gpu.return
    }
    // CHECK-LABEL: gpu.func @simdgroup_matrices
    // CHECK-SAME: !applegpu.simdgroup_matrix<8x8xf32>
    // CHECK-SAME: !applegpu.simdgroup_matrix<8x8xf16>
    // CHECK-SAME: !applegpu.simdgroup_matrix<8x8xbf16>

    gpu.func @simdgroup_load_store(%t: !applegpu.ptr<f32, threadgroup>, %d: !applegpu.ptr<f16, device>, %stride: i64) kernel {
      %m = applegpu.simdgroup_load %t, %stride : !applegpu.ptr<f32, threadgroup> -> !applegpu.simdgroup_matrix<8x8xf32>
      %n = applegpu.simdgroup_load %d, %stride transpose : !applegpu.ptr<f16, device> -> !applegpu.simdgroup_matrix<8x8xf16>
      applegpu.simdgroup_store %m, %t, %stride : !applegpu.simdgroup_matrix<8x8xf32>, !applegpu.ptr<f32, threadgroup>
      applegpu.simdgroup_store %n, %d, %stride transpose : !applegpu.simdgroup_matrix<8x8xf16>, !applegpu.ptr<f16, device>
      gpu.return
    }
    // CHECK-LABEL: gpu.func @simdgroup_load_store
    // CHECK: %[[M:.*]] = applegpu.simdgroup_load %{{.*}}, %{{.*}} : !applegpu.ptr<f32, threadgroup> -> !applegpu.simdgroup_matrix<8x8xf32>
    // CHECK: %[[T:.*]] = applegpu.simdgroup_load %{{.*}}, %{{.*}} transpose : !applegpu.ptr<f16, device> -> !applegpu.simdgroup_matrix<8x8xf16>
    // CHECK: applegpu.simdgroup_store %[[M]], %{{.*}}, %{{.*}} : !applegpu.simdgroup_matrix<8x8xf32>, !applegpu.ptr<f32, threadgroup>
    // CHECK: applegpu.simdgroup_store %[[T]], %{{.*}}, %{{.*}} transpose : !applegpu.simdgroup_matrix<8x8xf16>, !applegpu.ptr<f16, device>

    // f16 inputs with an f32 accumulator, and all-f32.
    gpu.func @simdgroup_multiply_accumulate(%a: !applegpu.simdgroup_matrix<8x8xf16>,
                                            %b: !applegpu.simdgroup_matrix<8x8xf16>,
                                            %c: !applegpu.simdgroup_matrix<8x8xf32>) kernel {
      %d = applegpu.simdgroup_multiply_accumulate %a, %b, %c : !applegpu.simdgroup_matrix<8x8xf16>, !applegpu.simdgroup_matrix<8x8xf16> -> !applegpu.simdgroup_matrix<8x8xf32>
      %e = applegpu.simdgroup_multiply_accumulate %d, %d, %d : !applegpu.simdgroup_matrix<8x8xf32>, !applegpu.simdgroup_matrix<8x8xf32> -> !applegpu.simdgroup_matrix<8x8xf32>
      gpu.return
    }
    // CHECK-LABEL: gpu.func @simdgroup_multiply_accumulate
    // CHECK: applegpu.simdgroup_multiply_accumulate %{{.*}}, %{{.*}}, %{{.*}} : !applegpu.simdgroup_matrix<8x8xf16>, !applegpu.simdgroup_matrix<8x8xf16> -> !applegpu.simdgroup_matrix<8x8xf32>
    // CHECK: applegpu.simdgroup_multiply_accumulate %{{.*}}, %{{.*}}, %{{.*}} : !applegpu.simdgroup_matrix<8x8xf32>, !applegpu.simdgroup_matrix<8x8xf32> -> !applegpu.simdgroup_matrix<8x8xf32>

    // A thread's two elements out of a matrix, and a matrix built from them.
    gpu.func @thread_elements(%m: !applegpu.simdgroup_matrix<8x8xf32>, %b: !applegpu.simdgroup_matrix<8x8xbf16>) kernel {
      %v = applegpu.thread_elements %m : !applegpu.simdgroup_matrix<8x8xf32> -> vector<2xf32>
      %n = applegpu.from_thread_elements %v : vector<2xf32> -> !applegpu.simdgroup_matrix<8x8xf32>
      %w = applegpu.thread_elements %b : !applegpu.simdgroup_matrix<8x8xbf16> -> vector<2xbf16>
      gpu.return
    }
    // CHECK-LABEL: gpu.func @thread_elements
    // CHECK: %[[V:.*]] = applegpu.thread_elements %{{.*}} : !applegpu.simdgroup_matrix<8x8xf32> -> vector<2xf32>
    // CHECK: applegpu.from_thread_elements %[[V]] : vector<2xf32> -> !applegpu.simdgroup_matrix<8x8xf32>
    // CHECK: applegpu.thread_elements %{{.*}} : !applegpu.simdgroup_matrix<8x8xbf16> -> vector<2xbf16>
  }
}
