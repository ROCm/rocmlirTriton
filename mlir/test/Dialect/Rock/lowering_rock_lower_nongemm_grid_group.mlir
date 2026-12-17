// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// A map tiled in 2-D can walk its grid in groups of row blocks, so the tiles
// in flight read longer runs of the transposed input. `gridGroupSize = 0`
// leaves the size to the lowering, which groups only kernels whose buffers
// outgrow the last-level cache (32 MiB on gfx1151) and aims for 2 KiB of the
// transposed input per group.

// RUN: rocmlir-opt -split-input-file -rock-lower-nongemm-to-blockwise=arch=gfx1151 -mlir-print-local-scope %s | FileCheck %s

// 2048 x 2048 f32 is 48 MiB across its three buffers. Its 64 row blocks of
// 32 rows go in groups of 16: 16 * 32 rows * 4 bytes = 2 KiB.
// CHECK-LABEL: func.func @auto_group_past_the_cache
// CHECK-SAME: rock.grid_size = 4096 : i32
// CHECK-SAME: rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 32, colsPerBlock = 32, gridGroupSize = 16>
// CHECK: rock.load_marker {{.*}} views [{{.*}}Merge{4, 64, 16} ["bid"] at [0] -> ["group", "col_block", "row_in_group"]{{.*}}Unmerge{4, 16, 32} ["group", "row_in_group", "row_iter"] at [0, 2, 3] -> ["row"]{{.*}}Unmerge{64, 32} ["col_block", "col_iter"] at [1, 4] -> ["col"]
#big_in = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 2048 + d1)> by [<Unmerge{2048, 2048} ["a", "b"] at [0, 1] -> ["flat"] at [0]>] bounds = [2048, 2048] -> [4194304]>
#big_swap = #rock.transform_map<affine_map<(d0, d1) -> (d1, d0)> by [<PassThrough ["b", "a"] at [0, 1] -> ["b", "a"] at [1, 0]>] bounds = [2048, 2048] -> [2048, 2048]>
#big_flat = #rock.transform_map<affine_map<(d0) -> (d0 floordiv 2048, d0 mod 2048)> by [<Merge{2048, 2048} ["flat"] at [0] -> ["b", "a"] at [0, 1]>] bounds = [4194304] -> [2048, 2048]>

func.func @auto_group_past_the_cache(%arg0: tensor<4194304xf32>, %arg1: tensor<4194304xf32>, %arg2: tensor<4194304xf32>) -> tensor<4194304xf32> attributes {rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg0 by #big_in : tensor<4194304xf32> to tensor<2048x2048xf32>
  %1 = rock.transform %0 by #big_swap : tensor<2048x2048xf32> to tensor<2048x2048xf32>
  %2 = rock.transform %1 by #big_flat : tensor<2048x2048xf32> to tensor<4194304xf32>
  %3 = arith.addf %2, %arg1 : tensor<4194304xf32>
  %4 = rock.store %3 to %arg2 by set : tensor<4194304xf32> -> tensor<4194304xf32> to tensor<4194304xf32>
  return %4 : tensor<4194304xf32>
}

// -----

// 1280 rows of 4096 f32 is 60 MiB, but its 40 row blocks do not split into
// groups of 16, so they go in the largest size below that divides them, 10.
// CHECK-LABEL: func.func @auto_group_largest_divisor
// CHECK-SAME: rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 32, colsPerBlock = 32, gridGroupSize = 10>
// CHECK: rock.load_marker {{.*}}Merge{4, 128, 10} ["bid"] at [0] -> ["group", "col_block", "row_in_group"]
#odd_in = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 1280 + d1)> by [<Unmerge{4096, 1280} ["a", "b"] at [0, 1] -> ["flat"] at [0]>] bounds = [4096, 1280] -> [5242880]>
#odd_swap = #rock.transform_map<affine_map<(d0, d1) -> (d1, d0)> by [<PassThrough ["b", "a"] at [0, 1] -> ["b", "a"] at [1, 0]>] bounds = [1280, 4096] -> [4096, 1280]>
#odd_flat = #rock.transform_map<affine_map<(d0) -> (d0 floordiv 4096, d0 mod 4096)> by [<Merge{1280, 4096} ["flat"] at [0] -> ["b", "a"] at [0, 1]>] bounds = [5242880] -> [1280, 4096]>

func.func @auto_group_largest_divisor(%arg0: tensor<5242880xf32>, %arg1: tensor<5242880xf32>, %arg2: tensor<5242880xf32>) -> tensor<5242880xf32> attributes {rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg0 by #odd_in : tensor<5242880xf32> to tensor<4096x1280xf32>
  %1 = rock.transform %0 by #odd_swap : tensor<4096x1280xf32> to tensor<1280x4096xf32>
  %2 = rock.transform %1 by #odd_flat : tensor<1280x4096xf32> to tensor<5242880xf32>
  %3 = arith.addf %2, %arg1 : tensor<5242880xf32>
  %4 = rock.store %3 to %arg2 by set : tensor<5242880xf32> -> tensor<5242880xf32> to tensor<5242880xf32>
  return %4 : tensor<5242880xf32>
}

// -----

// 1024 x 1024 f32 is 12 MiB, which the cache holds, so the walk stays plain
// and the attribute keeps its default.
// CHECK-LABEL: func.func @no_group_inside_the_cache
// CHECK-SAME: rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 32, colsPerBlock = 32>
// CHECK: rock.load_marker {{.*}}Merge{32, 32} ["bid"] at [0] -> ["row_block", "col_block"]
#small_in = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 1024 + d1)> by [<Unmerge{1024, 1024} ["a", "b"] at [0, 1] -> ["flat"] at [0]>] bounds = [1024, 1024] -> [1048576]>
#small_swap = #rock.transform_map<affine_map<(d0, d1) -> (d1, d0)> by [<PassThrough ["b", "a"] at [0, 1] -> ["b", "a"] at [1, 0]>] bounds = [1024, 1024] -> [1024, 1024]>
#small_flat = #rock.transform_map<affine_map<(d0) -> (d0 floordiv 1024, d0 mod 1024)> by [<Merge{1024, 1024} ["flat"] at [0] -> ["b", "a"] at [0, 1]>] bounds = [1048576] -> [1024, 1024]>

func.func @no_group_inside_the_cache(%arg0: tensor<1048576xf32>, %arg1: tensor<1048576xf32>, %arg2: tensor<1048576xf32>) -> tensor<1048576xf32> attributes {rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg0 by #small_in : tensor<1048576xf32> to tensor<1024x1024xf32>
  %1 = rock.transform %0 by #small_swap : tensor<1024x1024xf32> to tensor<1024x1024xf32>
  %2 = rock.transform %1 by #small_flat : tensor<1024x1024xf32> to tensor<1048576xf32>
  %3 = arith.addf %2, %arg1 : tensor<1048576xf32>
  %4 = rock.store %3 to %arg2 by set : tensor<1048576xf32> -> tensor<1048576xf32> to tensor<1048576xf32>
  return %4 : tensor<1048576xf32>
}

// -----

// A pinned group is used whatever the size; here it takes the 32 row blocks
// of a kernel the cache holds four at a time.
// CHECK-LABEL: func.func @pinned_group
// CHECK-SAME: gridGroupSize = 4
// CHECK: rock.load_marker {{.*}}Merge{8, 32, 4} ["bid"] at [0] -> ["group", "col_block", "row_in_group"]
#pin_in = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 1024 + d1)> by [<Unmerge{1024, 1024} ["a", "b"] at [0, 1] -> ["flat"] at [0]>] bounds = [1024, 1024] -> [1048576]>
#pin_swap = #rock.transform_map<affine_map<(d0, d1) -> (d1, d0)> by [<PassThrough ["b", "a"] at [0, 1] -> ["b", "a"] at [1, 0]>] bounds = [1024, 1024] -> [1024, 1024]>
#pin_flat = #rock.transform_map<affine_map<(d0) -> (d0 floordiv 1024, d0 mod 1024)> by [<Merge{1024, 1024} ["flat"] at [0] -> ["b", "a"] at [0, 1]>] bounds = [1048576] -> [1024, 1024]>

func.func @pinned_group(%arg0: tensor<1048576xf32>, %arg1: tensor<1048576xf32>, %arg2: tensor<1048576xf32>) -> tensor<1048576xf32> attributes {rock.kernel, rock.nongemm, rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 32, colsPerBlock = 32, gridGroupSize = 4>} {
  %0 = rock.transform %arg0 by #pin_in : tensor<1048576xf32> to tensor<1024x1024xf32>
  %1 = rock.transform %0 by #pin_swap : tensor<1024x1024xf32> to tensor<1024x1024xf32>
  %2 = rock.transform %1 by #pin_flat : tensor<1024x1024xf32> to tensor<1048576xf32>
  %3 = arith.addf %2, %arg1 : tensor<1048576xf32>
  %4 = rock.store %3 to %arg2 by set : tensor<1048576xf32> -> tensor<1048576xf32> to tensor<1048576xf32>
  return %4 : tensor<1048576xf32>
}

// -----

// A pinned group of 1 keeps the plain walk even past the cache.
// CHECK-LABEL: func.func @pinned_no_group_past_the_cache
// CHECK-SAME: gridGroupSize = 1
// CHECK: rock.load_marker {{.*}}Merge{64, 64} ["bid"] at [0] -> ["row_block", "col_block"]
#off_in = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 2048 + d1)> by [<Unmerge{2048, 2048} ["a", "b"] at [0, 1] -> ["flat"] at [0]>] bounds = [2048, 2048] -> [4194304]>
#off_swap = #rock.transform_map<affine_map<(d0, d1) -> (d1, d0)> by [<PassThrough ["b", "a"] at [0, 1] -> ["b", "a"] at [1, 0]>] bounds = [2048, 2048] -> [2048, 2048]>
#off_flat = #rock.transform_map<affine_map<(d0) -> (d0 floordiv 2048, d0 mod 2048)> by [<Merge{2048, 2048} ["flat"] at [0] -> ["b", "a"] at [0, 1]>] bounds = [4194304] -> [2048, 2048]>

func.func @pinned_no_group_past_the_cache(%arg0: tensor<4194304xf32>, %arg1: tensor<4194304xf32>, %arg2: tensor<4194304xf32>) -> tensor<4194304xf32> attributes {rock.kernel, rock.nongemm, rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 32, colsPerBlock = 32, gridGroupSize = 1>} {
  %0 = rock.transform %arg0 by #off_in : tensor<4194304xf32> to tensor<2048x2048xf32>
  %1 = rock.transform %0 by #off_swap : tensor<2048x2048xf32> to tensor<2048x2048xf32>
  %2 = rock.transform %1 by #off_flat : tensor<2048x2048xf32> to tensor<4194304xf32>
  %3 = arith.addf %2, %arg1 : tensor<4194304xf32>
  %4 = rock.store %3 to %arg2 by set : tensor<4194304xf32> -> tensor<4194304xf32> to tensor<4194304xf32>
  return %4 : tensor<4194304xf32>
}
