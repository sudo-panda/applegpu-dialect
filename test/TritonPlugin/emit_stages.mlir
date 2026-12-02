// test/runners/triton_to_ttgir.py --emit on vector add, compiled in Triton's
// process with the plugin: the per-thread IR of convert_triton_to_applegpu,
// which applegpu-opt verifies, and the MSL of apple_emit_msl, which is what
// applegpu-translate prints from that IR.
//
// RUN: %triton_to_ttgir %S/../Integration/Triton/vector_add.py add_kernel \
// RUN:   --signature 'x_ptr=*fp32,y_ptr=*fp32,out_ptr=*fp32,n=i32' \
// RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
// RUN:   --emit applegpu > %t.mlir
// RUN: FileCheck %s --check-prefix=IR < %t.mlir
// RUN: applegpu-opt %t.mlir > /dev/null
//
// RUN: %triton_to_ttgir %S/../Integration/Triton/vector_add.py add_kernel \
// RUN:   --signature 'x_ptr=*fp32,y_ptr=*fp32,out_ptr=*fp32,n=i32' \
// RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
// RUN:   --emit msl > %t.metal
// RUN: FileCheck %s --check-prefix=MSL < %t.metal
// RUN: applegpu-translate --mlir-to-msl %t.mlir | diff %t.metal -
//
// With n a multiple of 16, the mask is the same for a thread's 4 elements,
// so each access is one float4.
// RUN: %triton_to_ttgir %S/../Integration/Triton/vector_add.py add_kernel \
// RUN:   --signature 'x_ptr=*fp32,y_ptr=*fp32,out_ptr=*fp32,n=i32' \
// RUN:   --constexpr BLOCK=512 --num-warps 4 --plugin %apple_triton_plugin \
// RUN:   --divisible n --emit msl | FileCheck %s --check-prefix=VEC

// n is not known to be a multiple of 16, so the mask may change within a
// thread's 4 elements and each is loaded and stored alone.
// IR: gpu.func @add_kernel(%x_ptr: !applegpu.ptr<f32, device>{{.*}}, %y_ptr: !applegpu.ptr<f32, device>{{.*}}, %out_ptr: !applegpu.ptr<f32, device>{{.*}}, %n: i32{{.*}}) kernel attributes {known_block_size = array<i32: 128, 1, 1>}
// IR-COUNT-8: applegpu.load %{{.*}} : !applegpu.ptr<f32, device> -> f32
// IR-COUNT-4: applegpu.store %{{.*}}, %{{.*}} : f32, !applegpu.ptr<f32, device>
// IR-NOT: vector<

// MSL: kernel void add_kernel(
// MSL-NEXT: device float* buf0 {{\[\[}}buffer(0)]],
// MSL-NEXT: device float* buf1 {{\[\[}}buffer(1)]],
// MSL-NEXT: device float* buf2 {{\[\[}}buffer(2)]],
// MSL-NEXT: constant uint& arg3 {{\[\[}}buffer(3)]],
// MSL-NOT: float4

// VEC: kernel void add_kernel(
// VEC-COUNT-2: float4 {{v[0-9]+}} = *(device float4*){{v[0-9]+}};
// VEC: *(device float4*){{v[0-9]+}} = {{v[0-9]+}};
