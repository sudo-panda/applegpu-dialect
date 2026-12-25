// Checks that lit lists the Triton tests only with Triton support
// (APPLEGPU_ENABLE_TRITON on), even when Triton is missing: lit then reports
// them as unsupported. Each run only lists the tests (--show-tests). A test
// that needs no Triton, such as Dialect/AppleGPU/ops.mlir, is listed in both.
// RUN: %lit --show-tests -D applegpu_enable_triton=0 %applegpu_test_dir \
// RUN:   | FileCheck %s --check-prefix=OFF
// RUN: %lit --show-tests -D applegpu_enable_triton=1 %applegpu_test_dir \
// RUN:   | FileCheck %s --check-prefix=ON

// OFF: APPLEGPU :: Dialect/AppleGPU/ops.mlir
// OFF-NOT: Triton/
// OFF-NOT: TritonPlugin/

// ON: APPLEGPU :: Integration/Triton/vector_add.py
// ON: APPLEGPU :: Triton/plugin_extend_with.py
// ON: APPLEGPU :: TritonPlugin/commandline.mlir
