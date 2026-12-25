// Checks that applegpu-opt registers the applegpu dialect.
// RUN: applegpu-opt --show-dialects | FileCheck %s
// CHECK: Available Dialects:
// CHECK-SAME: applegpu
