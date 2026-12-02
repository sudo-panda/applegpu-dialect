// What the MSL emitter cannot print fails with an error, never a guess.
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

module attributes {gpu.container_module} {
  gpu.module @kernels {
    // expected-error @+1 {{unsupported kernel argument type 'memref<4x4xf32>'}}
    gpu.func @memref_2d(%m: memref<4x4xf32>) kernel {
      gpu.return
    }
  }
}

// -----

// An operation the emitter has no case for.
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @barrier() kernel {
      // expected-error @+1 {{MSL emitter does not support this operation yet}}
      gpu.barrier
      gpu.return
    }
  }
}
