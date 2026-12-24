// Checks that applegpu.atomic_rmw prints as MSL's atomic function for its
// kind and pointee, on the pointer cast to MSL's atomic type, with
// memory_order_relaxed, and that applegpu.fence prints as
// atomic_thread_fence. xcrun metal checks that each function exists for its
// atomic type and address space.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @atomics(%p: !applegpu.ptr<i32, device>, %i: i32,
                      %f: !applegpu.ptr<f32, device>, %x: f32,
                      %l: !applegpu.ptr<i64, device>, %j: i64) kernel {
      // A fence orders device memory for the threads of its scope, with the
      // sequentially consistent order.
      applegpu.fence device
      // CHECK-LABEL: kernel void atomics(
      // CHECK: uint3 bid
      // CHECK-NEXT: atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

      // i32 kinds on atomic_uint, with unused results, which get no
      // variable. umax and umin are MSL's max and min on the unsigned type.
      %0 = applegpu.atomic_rmw add %p, %i : !applegpu.ptr<i32, device>
      %1 = applegpu.atomic_rmw and %p, %i : !applegpu.ptr<i32, device>
      %2 = applegpu.atomic_rmw or %p, %i : !applegpu.ptr<i32, device>
      %3 = applegpu.atomic_rmw xor %p, %i : !applegpu.ptr<i32, device>
      %4 = applegpu.atomic_rmw umax %p, %i : !applegpu.ptr<i32, device>
      %5 = applegpu.atomic_rmw umin %p, %i : !applegpu.ptr<i32, device>
      %6 = applegpu.atomic_rmw exch %p, %i : !applegpu.ptr<i32, device>
      // CHECK-NEXT: atomic_fetch_add_explicit((device atomic_uint*)buf0, arg1, memory_order_relaxed);
      // CHECK-NEXT: atomic_fetch_and_explicit((device atomic_uint*)buf0, arg1, memory_order_relaxed);
      // CHECK-NEXT: atomic_fetch_or_explicit((device atomic_uint*)buf0, arg1, memory_order_relaxed);
      // CHECK-NEXT: atomic_fetch_xor_explicit((device atomic_uint*)buf0, arg1, memory_order_relaxed);
      // CHECK-NEXT: atomic_fetch_max_explicit((device atomic_uint*)buf0, arg1, memory_order_relaxed);
      // CHECK-NEXT: atomic_fetch_min_explicit((device atomic_uint*)buf0, arg1, memory_order_relaxed);
      // CHECK-NEXT: atomic_exchange_explicit((device atomic_uint*)buf0, arg1, memory_order_relaxed);

      // Signed max and min on atomic_int: the value passes through as_type,
      // since i32 is MSL's uint.
      %7 = applegpu.atomic_rmw max %p, %i : !applegpu.ptr<i32, device>
      %8 = applegpu.atomic_rmw min %p, %i : !applegpu.ptr<i32, device>
      // CHECK-NEXT: atomic_fetch_max_explicit((device atomic_int*)buf0, as_type<int>(arg1), memory_order_relaxed);
      // CHECK-NEXT: atomic_fetch_min_explicit((device atomic_int*)buf0, as_type<int>(arg1), memory_order_relaxed);

      // A used result is a variable of the pointee's type. A signed max's
      // old value passes back through as_type.
      %9 = applegpu.atomic_rmw add %p, %i : !applegpu.ptr<i32, device>
      %10 = applegpu.atomic_rmw max %p, %9 : !applegpu.ptr<i32, device>
      applegpu.store %10, %p : i32, !applegpu.ptr<i32, device>
      // CHECK-NEXT: uint v0 = atomic_fetch_add_explicit((device atomic_uint*)buf0, arg1, memory_order_relaxed);
      // CHECK-NEXT: uint v1 = as_type<uint>(atomic_fetch_max_explicit((device atomic_int*)buf0, as_type<int>(v0), memory_order_relaxed));
      // CHECK-NEXT: *buf0 = v1;

      // i32 atomics in threadgroup memory too.
      %t = applegpu.threadgroup_alloc 32 : !applegpu.ptr<i32, threadgroup>
      %11 = applegpu.atomic_rmw add %t, %i : !applegpu.ptr<i32, threadgroup>
      // CHECK: atomic_fetch_add_explicit((threadgroup atomic_uint*)v3, arg1, memory_order_relaxed);

      // f32 add and exch on atomic_float, in device memory.
      %12 = applegpu.atomic_rmw add %f, %x : !applegpu.ptr<f32, device>
      %13 = applegpu.atomic_rmw exch %f, %12 : !applegpu.ptr<f32, device>
      // CHECK-NEXT: float v4 = atomic_fetch_add_explicit((device atomic_float*)buf2, arg3, memory_order_relaxed);
      // CHECK-NEXT: atomic_exchange_explicit((device atomic_float*)buf2, v4, memory_order_relaxed);

      // i64 umax and umin on atomic_ulong, whose functions return nothing.
      %14 = applegpu.atomic_rmw umax %l, %j : !applegpu.ptr<i64, device>
      %15 = applegpu.atomic_rmw umin %l, %j : !applegpu.ptr<i64, device>
      // CHECK-NEXT: atomic_max_explicit((device atomic_ulong*)buf4, arg5, memory_order_relaxed);
      // CHECK-NEXT: atomic_min_explicit((device atomic_ulong*)buf4, arg5, memory_order_relaxed);

      // A fence for the threads of the threadgroup.
      applegpu.fence threadgroup
      // CHECK-NEXT: atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup);
      gpu.return
    }
  }
}
