// gpu.barrier is MSL's threadgroup_barrier, with mem_flags from its memfence
// list: mem_threadgroup for workgroup, mem_device for global, both (device
// first, in any list order) for both, and mem_none for an empty list. Without
// memfence it orders all the memory a kernel accesses, device and
// threadgroup; so does an explicit workgroup scope, the default.
// RUN: applegpu-translate %s --mlir-to-msl > %t.metal
// RUN: FileCheck %s < %t.metal
// RUN: %if metal %{ xcrun -sdk macosx metal -c %t.metal -o %t.air %}

// CHECK-LABEL: kernel void barriers(
// CHECK: uint3 bid
// CHECK-NEXT: threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
// CHECK-NEXT: threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
// CHECK-NEXT: threadgroup_barrier(mem_flags::mem_threadgroup);
// CHECK-NEXT: threadgroup_barrier(mem_flags::mem_device);
// CHECK-NEXT: threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
// CHECK-NEXT: threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
// CHECK-NEXT: threadgroup_barrier(mem_flags::mem_none);
// CHECK-NEXT: return;
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @barriers() kernel {
      gpu.barrier
      gpu.barrier scope <workgroup>
      gpu.barrier memfence [#gpu.address_space<workgroup>]
      gpu.barrier memfence [#gpu.address_space<global>]
      gpu.barrier memfence [#gpu.address_space<workgroup>, #gpu.address_space<global>]
      gpu.barrier memfence [#gpu.address_space<global>, #gpu.address_space<workgroup>]
      gpu.barrier memfence []
      gpu.return
    }
  }
}
