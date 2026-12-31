// Checks that the MSL emitter fails with an error on each op or type that it
// cannot print, and never prints a guess.
// RUN: applegpu-translate %s --mlir-to-msl -split-input-file -verify-diagnostics > /dev/null

// A kernel gets threadgroup memory from applegpu.threadgroup_alloc, not as
// an argument.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    // expected-error @+1 {{unsupported kernel argument type '!applegpu.ptr<f32, threadgroup>'}}
    gpu.func @threadgroup_pointer(%p: !applegpu.ptr<f32, threadgroup>) kernel {
      gpu.return
    }
  }
}

// -----

// MSL has no double.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    // expected-error @+1 {{unsupported kernel argument type 'f64'}}
    gpu.func @double(%x: f64) kernel {
      gpu.return
    }
  }
}

// -----

// A buffer argument is a plain pointer, so only a 1-D memref can be one.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    // expected-error @+1 {{unsupported kernel argument type 'memref<4x4xf32>'}}
    gpu.func @memref_2d(%m: memref<4x4xf32>) kernel {
      gpu.return
    }
  }
}

// -----

// Each argument takes one [[buffer(i)]] slot, and Metal has 31 of them,
// buffer(0) to buffer(30). So 32 arguments leave one without a slot.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    // expected-error @+1 {{kernel needs 32 buffer slots, one for each argument, but Metal has only 31}}
    gpu.func @too_many_arguments(
        %a0: i32, %a1: i32, %a2: i32, %a3: i32, %a4: i32, %a5: i32, %a6: i32, %a7: i32,
        %a8: i32, %a9: i32, %a10: i32, %a11: i32, %a12: i32, %a13: i32, %a14: i32, %a15: i32,
        %a16: i32, %a17: i32, %a18: i32, %a19: i32, %a20: i32, %a21: i32, %a22: i32, %a23: i32,
        %a24: i32, %a25: i32, %a26: i32, %a27: i32, %a28: i32, %a29: i32, %a30: i32, %a31: i32) kernel {
      gpu.return
    }
  }
}

// -----

// An operation the emitter has no case for.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @printf() kernel {
      // expected-error @+1 {{MSL emitter does not support this operation yet}}
      gpu.printf "hello"
      gpu.return
    }
  }
}

// -----

// MSL's threadgroup_barrier has no memory flag for private memory.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @fence_private() kernel {
      // expected-error @+1 {{unsupported memory fence on #gpu.address_space<private>}}
      gpu.barrier memfence [#gpu.address_space<workgroup>, #gpu.address_space<private>]
      gpu.return
    }
  }
}

// -----

// Nor for constant memory.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @fence_constant() kernel {
      // expected-error @+1 {{unsupported memory fence on #gpu.address_space<constant>}}
      gpu.barrier memfence [#gpu.address_space<constant>]
      gpu.return
    }
  }
}

// -----

// Only barriers across the threadgroup are printed.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @subgroup_barrier() kernel {
      // expected-error @+1 {{unsupported barrier scope 'subgroup'}}
      gpu.barrier scope <subgroup>
      gpu.return
    }
  }
}

// -----

// Apple GPUs have no threadgroup clusters.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @cluster_barrier() kernel {
      // expected-error @+1 {{unsupported barrier scope 'cluster'}}
      gpu.barrier scope <cluster>
      gpu.return
    }
  }
}

// -----

// i1 has no wrapping addition in MSL: bool + bool is an int.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @bool_add(%p: i1, %q: i1) kernel {
      // expected-error @+1 {{unsupported integer type 'i1'}}
      %r = arith.addi %p, %q : i1
      gpu.return
    }
  }
}

// -----

// MSL promotes i16 to int, whose overflow is undefined.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @short_mul(%a: i16) kernel {
      // expected-error @+1 {{unsupported integer type 'i16'}}
      %r = arith.muli %a, %a : i16
      gpu.return
    }
  }
}

// -----

// index is 32 bits wide in MSL.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @wide_index() kernel {
      // expected-error @+1 {{index constant does not fit in 32 bits}}
      %c = arith.constant 5000000000 : index
      gpu.return
    }
  }
}

// -----

// Integer casts print only between index, i32 and i64, like integer
// arithmetic.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @short_cast(%a: i16) kernel {
      // expected-error @+1 {{unsupported cast from 'i16' to 'index'}}
      %i = arith.index_cast %a : i16 to index
      gpu.return
    }
  }
}

// -----

// A sign-extended true is all ones, not MSL's conversion of true to 1.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @bool_extsi(%p: i1) kernel {
      // expected-error @+1 {{unsupported cast from 'i1' to 'i32'}}
      %i = arith.extsi %p : i1 to i32
      gpu.return
    }
  }
}

// -----

// Truncating to i1 keeps the low bit, while MSL's conversion to bool
// compares with zero.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @bool_trunci(%a: i32) kernel {
      // expected-error @+1 {{unsupported cast from 'i32' to 'i1'}}
      %p = arith.trunci %a : i32 to i1
      gpu.return
    }
  }
}

// -----

// MSL's conversion rounds only to nearest, ties to even.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @truncf_toward_zero(%a: f32) kernel {
      // expected-error @+1 {{unsupported rounding mode 'toward_zero'}}
      %h = arith.truncf %a toward_zero : f32 to f16
      gpu.return
    }
  }
}

// -----

// MSL has no scalar 8-bit float type.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @truncf_fp8(%a: f32) kernel {
      // expected-error @+1 {{unsupported cast from 'f32' to 'f8E4M3FN'}}
      %q = arith.truncf %a : f32 to f8E4M3FN
      gpu.return
    }
  }
}

// -----

// arith.sitofp reads an i1 true as -1, while MSL converts true to 1.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @bool_sitofp(%p: i1) kernel {
      // expected-error @+1 {{unsupported cast from 'i1' to 'f32'}}
      %f = arith.sitofp %p : i1 to f32
      gpu.return
    }
  }
}

// -----

// i8 and i16 do not convert to a float, because no GPU test checks MSL's
// conversion of them.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @short_uitofp(%a: i16) kernel {
      // expected-error @+1 {{unsupported cast from 'i16' to 'f32'}}
      %f = arith.uitofp %a : i16 to f32
      gpu.return
    }
  }
}

// -----

// MSL has no double.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @sitofp_double(%a: i32) kernel {
      // expected-error @+1 {{unsupported cast from 'i32' to 'f64'}}
      %d = arith.sitofp %a : i32 to f64
      gpu.return
    }
  }
}

// -----

// arith.fptoui gives 0 for 0.5, while MSL's bool(0.5) is true.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @fptoui_bool(%x: f32) kernel {
      // expected-error @+1 {{unsupported cast from 'f32' to 'i1'}}
      %p = arith.fptoui %x : f32 to i1
      gpu.return
    }
  }
}

// -----

// Floats do not convert to i8 and i16, because no GPU test checks MSL's
// conversion to them.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @fptosi_short(%x: f32) kernel {
      // expected-error @+1 {{unsupported cast from 'f32' to 'i16'}}
      %a = arith.fptosi %x : f32 to i16
      gpu.return
    }
  }
}

// -----

// MSL has no double.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @double_constant() kernel {
      // expected-error @+1 {{unsupported constant type 'f64'}}
      %c = arith.constant 1.0 : f64
      gpu.return
    }
  }
}

// -----

// i1 has no order in MSL that matches arith's signed one, where true is -1.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @bool_less(%p: i1, %q: i1) kernel {
      // expected-error @+1 {{unsupported integer type 'i1'}}
      %r = arith.cmpi slt, %p, %q : i1
      gpu.return
    }
  }
}

// -----

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @dynamic_extract(%x: !applegpu.ptr<f32, device>, %i: index) kernel {
      %v = applegpu.load %x : !applegpu.ptr<f32, device> -> vector<4xf32>
      // expected-error @+1 {{only constant positions in 1-D vectors are supported}}
      %e = vector.extract %v[%i] : f32 from vector<4xf32>
      gpu.return
    }
  }
}

// -----

// MSL's vectors hold at most 4 elements.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @wide_vector(%a: f32) kernel {
      // expected-error @+1 {{unsupported result type 'vector<8xf32>'}}
      %v = vector.from_elements %a, %a, %a, %a, %a, %a, %a, %a : vector<8xf32>
      gpu.return
    }
  }
}

// -----

// MSL's one-argument vector constructor copies only a scalar into every
// element. Given a vector, it converts the vector element by element.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @broadcast_vector(%x: !applegpu.ptr<f32, device>) kernel {
      %v = applegpu.load %x : !applegpu.ptr<f32, device> -> vector<4xf32>
      // expected-error @+1 {{only broadcasts of a scalar into a 1-D vector are supported}}
      %w = vector.broadcast %v : vector<4xf32> to vector<4xf32>
      gpu.return
    }
  }
}

// -----

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @vector_add(%x: !applegpu.ptr<f32, device>) kernel {
      %v = applegpu.load %x : !applegpu.ptr<f32, device> -> vector<4xf32>
      // expected-error @+1 {{unsupported float type 'vector<4xf32>'}}
      %w = arith.addf %v, %v : vector<4xf32>
      gpu.return
    }
  }
}

// -----

// MSL's vectors hold at most 4 elements, so an scf.if cannot return 8.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @wide_if(%p: i1, %a: f32) kernel {
      // expected-error @+1 {{unsupported result type 'vector<8xf32>'}}
      %r = scf.if %p -> (vector<8xf32>) {
        %v = vector.from_elements %a, %a, %a, %a, %a, %a, %a, %a : vector<8xf32>
        scf.yield %v : vector<8xf32>
      } else {
        %w = vector.from_elements %a, %a, %a, %a, %a, %a, %a, %a : vector<8xf32>
        scf.yield %w : vector<8xf32>
      }
      gpu.return
    }
  }
}

// -----

// MSL promotes i16 to int, whose overflow is undefined.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @short_loop(%n: i16) kernel {
      %c0 = arith.constant 0 : i16
      %c1 = arith.constant 1 : i16
      // expected-error @+1 {{unsupported induction variable type 'i16'}}
      scf.for %i = %c0 to %n step %c1 : i16 {
      }
      gpu.return
    }
  }
}

// -----

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @memref_loop(%m: memref<4xf32>, %n: index) kernel {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      // expected-error @+1 {{unsupported loop-carried type 'memref<4xf32>'}}
      %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %m) -> (memref<4xf32>) {
        scf.yield %a : memref<4xf32>
      }
      gpu.return
    }
  }
}

// -----

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @memref_while(%m: memref<4xf32>, %p: i1) kernel {
      // expected-error @+1 {{unsupported loop-carried type 'memref<4xf32>'}}
      %r = scf.while (%a = %m) : (memref<4xf32>) -> memref<4xf32> {
        scf.condition(%p) %a : memref<4xf32>
      } do {
      ^bb0(%b: memref<4xf32>):
        scf.yield %b : memref<4xf32>
      }
      gpu.return
    }
  }
}

// -----

// A value scf.condition forwards that is not a before-region argument needs a
// variable of its own.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @memref_while_result(%m: memref<4xf32>, %p: i1) kernel {
      // expected-error @+1 {{unsupported result type 'memref<4xf32>'}}
      %r = scf.while : () -> memref<4xf32> {
        scf.condition(%p) %m : memref<4xf32>
      } do {
      ^bb0(%b: memref<4xf32>):
        scf.yield
      }
      gpu.return
    }
  }
}

// -----

// MSL has no bfloat math functions.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @bfloat_exp(%g: bf16) kernel {
      // expected-error @+1 {{unsupported float type 'bf16'}}
      %e = math.exp %g : bf16
      gpu.return
    }
  }
}

// -----

// MSL has no erf function.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @erf(%a: f32) kernel {
      // expected-error @+1 {{MSL emitter does not support this operation yet}}
      %e = math.erf %a : f32
      gpu.return
    }
  }
}

// -----

// MSL has no bfloat fmax or fmin.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @bfloat_maxnumf(%g: bf16) kernel {
      // expected-error @+1 {{unsupported float type 'bf16'}}
      %m = arith.maxnumf %g, %g : bf16
      gpu.return
    }
  }
}

// -----

// MSL has no maximum that propagates NaN and puts -0.0 below +0.0.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @maximumf(%a: f32, %b: f32) kernel {
      // expected-error @+1 {{MSL emitter does not support this operation yet}}
      %m = arith.maximumf %a, %b : f32
      gpu.return
    }
  }
}

// -----

// Nor such a minimum.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @minimumf(%a: f32, %b: f32) kernel {
      // expected-error @+1 {{MSL emitter does not support this operation yet}}
      %m = arith.minimumf %a, %b : f32
      gpu.return
    }
  }
}

// -----

// MSL shuffles across the whole SIMD-group, 32 lanes.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @narrow_shuffle(%a: f32) kernel {
      %c1 = arith.constant 1 : i32
      %c16 = arith.constant 16 : i32
      // expected-error @+1 {{only shuffles of constant width 32, the whole SIMD-group, are supported}}
      %r, %valid = gpu.shuffle xor %a, %c1, %c16 : f32
      gpu.return
    }
  }
}

// -----

// MSL needs the delta to be the same in every lane, which only a constant
// shows.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @variable_offset(%a: f32, %d: i32) kernel {
      %c32 = arith.constant 32 : i32
      // expected-error @+1 {{only constant shuffle offsets from 0 to 31 are supported}}
      %r, %valid = gpu.shuffle down %a, %d, %c32 : f32
      gpu.return
    }
  }
}

// -----

// simd_shuffle's lane must exist.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @lane_out_of_range(%a: f32) kernel {
      %c32 = arith.constant 32 : i32
      // expected-error @+1 {{only constant shuffle offsets from 0 to 31 are supported}}
      %r, %valid = gpu.shuffle idx %a, %c32, %c32 : f32
      gpu.return
    }
  }
}

// -----

// valid would need the lane's index, which kernels do not declare.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @shuffle_valid(%a: f32) kernel {
      %c1 = arith.constant 1 : i32
      %c32 = arith.constant 32 : i32
      // expected-error @+1 {{unsupported use of the shuffle's valid result}}
      %r, %valid = gpu.shuffle up %a, %c1, %c32 : f32
      %s = arith.select %valid, %r, %a : f32
      gpu.return
    }
  }
}

// -----

// MSL shuffles no bool, bfloat or long.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @bfloat_shuffle(%g: bf16) kernel {
      %c1 = arith.constant 1 : i32
      %c32 = arith.constant 32 : i32
      // expected-error @+1 {{unsupported shuffle type 'bf16'}}
      %r, %valid = gpu.shuffle xor %g, %c1, %c32 : bf16
      gpu.return
    }
  }
}

// -----

// MSL reduces across the whole SIMD-group, 32 lanes, never in clusters.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @clustered_reduce(%a: f32) kernel {
      // expected-error @+1 {{only reductions over the whole SIMD-group, without a cluster or with a cluster of size 32 and stride 1, are supported}}
      %r = gpu.subgroup_reduce add %a cluster(size = 16) : (f32) -> f32
      gpu.return
    }
  }
}

// -----

// Nor across lanes with a stride.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @strided_reduce(%a: f32) kernel {
      // expected-error @+1 {{only reductions over the whole SIMD-group, without a cluster or with a cluster of size 32 and stride 1, are supported}}
      %r = gpu.subgroup_reduce add %a cluster(size = 32, stride = 2) : (f32) -> f32
      gpu.return
    }
  }
}

// -----

// simd_min skips NaN lanes, where minimumf gives NaN if any lane is NaN.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @minimumf_reduce(%a: f32) kernel {
      // expected-error @+1 {{unsupported reduction kind 'minimumf'}}
      %r = gpu.subgroup_reduce minimumf %a : (f32) -> f32
      gpu.return
    }
  }
}

// -----

// So does simd_max for maximumf.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @maximumf_reduce(%a: f32) kernel {
      // expected-error @+1 {{unsupported reduction kind 'maximumf'}}
      %r = gpu.subgroup_reduce maximumf %a : (f32) -> f32
      gpu.return
    }
  }
}

// -----

// MSL reduces no bool or bfloat.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @bfloat_reduce(%g: bf16) kernel {
      // expected-error @+1 {{unsupported subgroup_reduce type 'bf16'}}
      %r = gpu.subgroup_reduce add %g : (bf16) -> bf16
      gpu.return
    }
  }
}

// -----

// MSL reduces no long.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @long_reduce(%l: i64) kernel {
      // expected-error @+1 {{unsupported subgroup_reduce type 'i64'}}
      %r = gpu.subgroup_reduce maxsi %l : (i64) -> i64
      gpu.return
    }
  }
}

// -----

// MSL has a threadgroup atomic_float only from Metal 4.1, which
// torch.mps.compile_shader does not compile.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @threadgroup_float_atomic(%x: f32) kernel {
      %t = applegpu.threadgroup_alloc 32 : !applegpu.ptr<f32, threadgroup>
      // expected-error @+1 {{MSL has no atomic 'add' through '!applegpu.ptr<f32, threadgroup>'}}
      %0 = applegpu.atomic_rmw add %t, %x : !applegpu.ptr<f32, threadgroup>
      gpu.return
    }
  }
}

// -----

// MSL's 64-bit atomics are only max and min on atomic_ulong.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @long_add(%l: !applegpu.ptr<i64, device>, %j: i64) kernel {
      // expected-error @+1 {{MSL has no atomic 'add' through '!applegpu.ptr<i64, device>'}}
      %0 = applegpu.atomic_rmw add %l, %j : !applegpu.ptr<i64, device>
      gpu.return
    }
  }
}

// -----

// MSL has no signed 64-bit atomic type.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @long_signed_max(%l: !applegpu.ptr<i64, device>, %j: i64) kernel {
      // expected-error @+1 {{MSL has no atomic 'max' through '!applegpu.ptr<i64, device>'}}
      %0 = applegpu.atomic_rmw max %l, %j : !applegpu.ptr<i64, device>
      gpu.return
    }
  }
}

// -----

// They return nothing, so their old value cannot be used.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @long_max_result(%l: !applegpu.ptr<i64, device>, %j: i64) kernel {
      // expected-error @+1 {{MSL's 64-bit atomics return nothing, but the result is used}}
      %0 = applegpu.atomic_rmw umax %l, %j : !applegpu.ptr<i64, device>
      applegpu.store %0, %l : i64, !applegpu.ptr<i64, device>
      gpu.return
    }
  }
}
