// Checks that gpu.barrier prints as MSL's threadgroup_barrier, with the
// mem_flags of its memfence list: mem_threadgroup for workgroup and
// mem_device for global.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @barriers() kernel {
      // Without memfence, a barrier orders all the memory a kernel accesses,
      // device and threadgroup. So does the explicit default scope,
      // workgroup.
      gpu.barrier
      gpu.barrier scope <workgroup>
      // CHECK-LABEL: kernel void barriers(
      // CHECK: uint3 bid
      // CHECK-NEXT: threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      // CHECK-NEXT: threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

      gpu.barrier memfence [#gpu.address_space<workgroup>]
      gpu.barrier memfence [#gpu.address_space<global>]
      // CHECK-NEXT: threadgroup_barrier(mem_flags::mem_threadgroup);
      // CHECK-NEXT: threadgroup_barrier(mem_flags::mem_device);

      // Both address spaces give both flags, device first, in either order.
      gpu.barrier memfence [#gpu.address_space<workgroup>, #gpu.address_space<global>]
      gpu.barrier memfence [#gpu.address_space<global>, #gpu.address_space<workgroup>]
      // CHECK-NEXT: threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      // CHECK-NEXT: threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

      // An empty list orders no memory.
      gpu.barrier memfence []
      gpu.return
      // CHECK-NEXT: threadgroup_barrier(mem_flags::mem_none);
      // CHECK-NEXT: return;
    }
  }
}
