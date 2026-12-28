// RUN: rocmlir-opt -rock-fma-wave-split-k="split-k=4 num-warps=8" --split-input-file %s | FileCheck %s
// RUN: rocmlir-opt -rock-fma-wave-split-k="split-k=4 num-warps=8" -convert-triton-to-tritongpu="target=hip:gfx1201 num-warps=8 threads-per-warp=32" -rock-fma-wave-split-k-layout --split-input-file %s | FileCheck %s --check-prefix=LAYOUT
// RUN: rocmlir-opt -rock-fma-wave-split-k="split-k=4 num-warps=8" -convert-triton-to-tritongpu="target=hip:gfx1201 num-warps=8 threads-per-warp=32" -rock-fma-wave-split-k-layout -tritongpu-remove-layout-conversions --split-input-file %s | FileCheck %s --check-prefix=PINNED
// RUN: rocmlir-opt -rock-fma-wave-split-k="split-k=4 num-warps=2" --split-input-file %s | FileCheck %s --check-prefix=SKIP
// RUN: rocmlir-opt -rock-fma-wave-split-k --split-input-file %s | FileCheck %s --check-prefix=SKIP

// SKIP-LABEL: tt.func @split
// SKIP-NOT: rock.wave_split_k
// SKIP-NOT: tt.reduce

// The zero-initialized f32 accumulator becomes [S, M, N], the dot is batched
// over S slices of K, and the slices are summed once after the loop.

// CHECK-LABEL: tt.func @split
//       CHECK:   %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4x32x16xf32>
//       CHECK:   %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[ZERO]]) -> (tensor<4x32x16xf32>)
//       CHECK:     %[[A:.*]] = tt.reshape %{{.*}} : tensor<32x32xf32> -> tensor<32x4x8xf32>
//       CHECK:     %[[AT:.*]] = tt.trans %[[A]] {order = array<i32: 1, 0, 2>} : tensor<32x4x8xf32> -> tensor<4x32x8xf32>
//       CHECK:     %[[B:.*]] = tt.reshape %{{.*}} : tensor<32x16xf32> -> tensor<4x8x16xf32>
//       CHECK:     %[[D:.*]] = tt.dot %[[AT]], %[[B]], %[[ACC]] {rock.wave_split_k = 4 : i64} : tensor<4x32x8xf32> * tensor<4x8x16xf32> -> tensor<4x32x16xf32>
//       CHECK:     scf.yield %[[D]]
//       CHECK:   %[[SUM:.*]] = "tt.reduce"(%[[LOOP]]) <{axis = 0 : i32}>
//       CHECK:     arith.addf
//       CHECK:   tt.return %[[SUM]] : tensor<32x16xf32>

// LAYOUT: #[[$SPLIT:.*]] = #ttg.blocked<{sizePerThread = [1, 2, 2], threadsPerWarp = [1, 4, 8], warpsPerCTA = [4, 2, 1], order = [2, 1, 0]}>
// LAYOUT-LABEL: tt.func @split
//       LAYOUT:   tt.dot {{.*}} -> tensor<4x32x16xf32, #[[$SPLIT]]>

// Each thread holds all 4 partials of its outputs when they are summed, and
// remove-layout-conversions keeps it that way.

// PINNED-DAG: #[[$DOT:.*]] = #ttg.blocked<{sizePerThread = [1, 2, 2], threadsPerWarp = [1, 4, 8], warpsPerCTA = [4, 2, 1], order = [2, 1, 0]}>
// PINNED-DAG: #[[$LOCAL:.*]] = #ttg.blocked<{sizePerThread = [4, 1, 2], threadsPerWarp = [1, 4, 8], warpsPerCTA = [1, 8, 1], order = [2, 1, 0]}>
// PINNED-LABEL: tt.func @split
//       PINNED:   %[[LOOP:.*]] = scf.for
//       PINNED:   %[[PART:.*]] = ttg.convert_layout %[[LOOP]] : tensor<4x32x16xf32, #[[$DOT]]> -> tensor<4x32x16xf32, #[[$LOCAL]]>
//       PINNED:   %[[PIN:.*]] = tt.reshape %[[PART]] efficient_layout : tensor<4x32x16xf32, #[[$LOCAL]]> -> tensor<4x1x32x16xf32
//       PINNED:   "tt.reduce"(%[[PIN]]) <{axis = 0 : i32}>
tt.func @split(%a: tensor<32x32xf32>, %b: tensor<32x16xf32>, %n: i32) -> tensor<32x16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.000000e+00> : tensor<32x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x16xf32>) : i32 {
    %d = tt.dot %a, %b, %acc : tensor<32x32xf32> * tensor<32x16xf32> -> tensor<32x16xf32>
    scf.yield %d : tensor<32x16xf32>
  }
  tt.return %r : tensor<32x16xf32>
}

// -----

// CHECK-LABEL: tt.func @chain
// CHECK: %[[BOTH:.*]]:2 = scf.for unsigned {{.*}} -> (i32, tensor<4x32x16xf32>)
// CHECK: %[[FIRST:.*]] = tt.dot {{.*}}rock.wave_split_k = 4
// CHECK: %[[LAST:.*]] = tt.dot {{.*}}, %[[FIRST]] {{.*}}rock.wave_split_k = 4
// CHECK: scf.yield %{{.*}}, %[[LAST]] : i32, tensor<4x32x16xf32>
// CHECK: %[[TOTAL:.*]] = "tt.reduce"(%[[BOTH]]#1)
// CHECK: tt.return %[[BOTH]]#0, %[[TOTAL]] : i32, tensor<32x16xf32>
tt.func @chain(%a: tensor<32x32xf32>, %b: tensor<32x16xf32>, %n: i32) -> (i32, tensor<32x16xf32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.0> : tensor<32x16xf32>
  %r:2 = scf.for unsigned %i = %c0 to %n step %c1 iter_args(%count = %c0, %acc = %zero) -> (i32, tensor<32x16xf32>) : i32 {
    %next = arith.addi %count, %c1 : i32
    %first = tt.dot %a, %b, %acc : tensor<32x32xf32> * tensor<32x16xf32> -> tensor<32x16xf32>
    %last = tt.dot %a, %b, %first : tensor<32x32xf32> * tensor<32x16xf32> -> tensor<32x16xf32>
    scf.yield %next, %last : i32, tensor<32x16xf32>
  }
  tt.return %r#0, %r#1 : i32, tensor<32x16xf32>
}

// -----

// CHECK-LABEL: tt.func @nonzero
// CHECK-NOT: rock.wave_split_k
// CHECK-NOT: tt.reduce
tt.func @nonzero(%a: tensor<32x32xf32>, %b: tensor<32x16xf32>, %n: i32) -> tensor<32x16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %one = arith.constant dense<1.0> : tensor<32x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %one) -> (tensor<32x16xf32>) : i32 {
    %d = tt.dot %a, %b, %acc : tensor<32x32xf32> * tensor<32x16xf32> -> tensor<32x16xf32>
    scf.yield %d : tensor<32x16xf32>
  }
  tt.return %r : tensor<32x16xf32>
}

// -----

// Fewer outputs than threads: the sum keeps its default layout.

// CHECK-LABEL: tt.func @small_tile
// LAYOUT-LABEL: tt.func @small_tile
//       LAYOUT:   tt.dot {{.*}}rock.wave_split_k = 4
//   LAYOUT-NOT:   efficient_layout
//       LAYOUT:   tt.return
tt.func @small_tile(%a: tensor<8x32xf32>, %b: tensor<32x16xf32>, %n: i32) -> tensor<8x16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.000000e+00> : tensor<8x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<8x16xf32>) : i32 {
    %d = tt.dot %a, %b, %acc : tensor<8x32xf32> * tensor<32x16xf32> -> tensor<8x16xf32>
    scf.yield %d : tensor<8x16xf32>
  }
  tt.return %r : tensor<8x16xf32>
}

// -----

// K = 2 is not divisible by the split: the loop is left alone.

// CHECK-LABEL: tt.func @k_not_divisible
//   CHECK-NOT:   tt.reshape
//   CHECK-NOT:   tt.reduce
tt.func @k_not_divisible(%a: tensor<32x2xf32>, %b: tensor<2x16xf32>, %n: i32) -> tensor<32x16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.000000e+00> : tensor<32x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x16xf32>) : i32 {
    %d = tt.dot %a, %b, %acc : tensor<32x2xf32> * tensor<2x16xf32> -> tensor<32x16xf32>
    scf.yield %d : tensor<32x16xf32>
  }
  tt.return %r : tensor<32x16xf32>
}

// -----

// f16 dots use a matrix instruction: the loop is left alone.

// CHECK-LABEL: tt.func @f16
//   CHECK-NOT:   tt.reduce
tt.func @f16(%a: tensor<32x32xf16>, %b: tensor<32x16xf16>, %n: i32) -> tensor<32x16xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %zero = arith.constant dense<0.000000e+00> : tensor<32x16xf32>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x16xf32>) : i32 {
    %d = tt.dot %a, %b, %acc : tensor<32x32xf16> * tensor<32x16xf16> -> tensor<32x16xf32>
    scf.yield %d : tensor<32x16xf32>
  }
  tt.return %r : tensor<32x16xf32>
}
