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

// 2048 rows of 4000 f32 is ~94 MiB. Its transposed stride (8 KiB) is a
// multiple of the 4 KiB DRAM interleave window while its output stride
// (16000 B) is not a multiple of 2 KiB, so it takes the full 4 KiB run:
// 32 * 32 rows * 4 bytes = 4 KiB.
// CHECK-LABEL: func.func @auto_group_full_interleave_non_conflicting_output
// CHECK-SAME: rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 32, colsPerBlock = 32, gridGroupSize = 32>
// CHECK: rock.load_marker {{.*}}Merge{2, 125, 32} ["bid"] at [0] -> ["group", "col_block", "row_in_group"]
#full_in = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 2048 + d1)> by [<Unmerge{4000, 2048} ["a", "b"] at [0, 1] -> ["flat"] at [0]>] bounds = [4000, 2048] -> [8192000]>
#full_swap = #rock.transform_map<affine_map<(d0, d1) -> (d1, d0)> by [<PassThrough ["b", "a"] at [0, 1] -> ["b", "a"] at [1, 0]>] bounds = [2048, 4000] -> [4000, 2048]>
#full_flat = #rock.transform_map<affine_map<(d0) -> (d0 floordiv 4000, d0 mod 4000)> by [<Merge{2048, 4000} ["flat"] at [0] -> ["b", "a"] at [0, 1]>] bounds = [8192000] -> [2048, 4000]>

func.func @auto_group_full_interleave_non_conflicting_output(%arg0: tensor<8192000xf32>, %arg1: tensor<8192000xf32>, %arg2: tensor<8192000xf32>) -> tensor<8192000xf32> attributes {rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg0 by #full_in : tensor<8192000xf32> to tensor<4000x2048xf32>
  %1 = rock.transform %0 by #full_swap : tensor<4000x2048xf32> to tensor<2048x4000xf32>
  %2 = rock.transform %1 by #full_flat : tensor<2048x4000xf32> to tensor<8192000xf32>
  %3 = arith.addf %2, %arg1 : tensor<8192000xf32>
  %4 = rock.store %3 to %arg2 by set : tensor<8192000xf32> -> tensor<8192000xf32> to tensor<8192000xf32>
  return %4 : tensor<8192000xf32>
}

// -----

// 2400 rows of 4096 f32 is 112.5 MiB (past the 32 MiB cache), but its
// transposed stride (9600 B) is not a multiple of 2 KiB, so the plain walk
// already spreads across DRAM channels and stays ungrouped.
// CHECK-LABEL: func.func @no_group_non_aligned_stride
// CHECK-SAME: rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 32, colsPerBlock = 32>
// CHECK: rock.load_marker {{.*}}Merge{75, 128} ["bid"] at [0] -> ["row_block", "col_block"]
#unaligned_in = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 2400 + d1)> by [<Unmerge{4096, 2400} ["a", "b"] at [0, 1] -> ["flat"] at [0]>] bounds = [4096, 2400] -> [9830400]>
#unaligned_swap = #rock.transform_map<affine_map<(d0, d1) -> (d1, d0)> by [<PassThrough ["b", "a"] at [0, 1] -> ["b", "a"] at [1, 0]>] bounds = [2400, 4096] -> [4096, 2400]>
#unaligned_flat = #rock.transform_map<affine_map<(d0) -> (d0 floordiv 4096, d0 mod 4096)> by [<Merge{2400, 4096} ["flat"] at [0] -> ["b", "a"] at [0, 1]>] bounds = [9830400] -> [2400, 4096]>

func.func @no_group_non_aligned_stride(%arg0: tensor<9830400xf32>, %arg1: tensor<9830400xf32>, %arg2: tensor<9830400xf32>) -> tensor<9830400xf32> attributes {rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg0 by #unaligned_in : tensor<9830400xf32> to tensor<4096x2400xf32>
  %1 = rock.transform %0 by #unaligned_swap : tensor<4096x2400xf32> to tensor<2400x4096xf32>
  %2 = rock.transform %1 by #unaligned_flat : tensor<2400x4096xf32> to tensor<9830400xf32>
  %3 = arith.addf %2, %arg1 : tensor<9830400xf32>
  %4 = rock.store %3 to %arg2 by set : tensor<9830400xf32> -> tensor<9830400xf32> to tensor<9830400xf32>
  return %4 : tensor<9830400xf32>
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

// -----
// 4-D permute of a 1 x 2048 x 2048 x 2 f32 tensor (32 MiB per buffer). The
// transposed input steps 16 KiB between output columns, and the output's row
// stride is 16 KiB too, so both conflict and the 2 KiB half-window is the
// target. Each transposed run is the trailing pair of f32s, 8 bytes, so a row
// block of 32 rows reads 256 bytes and 2 KiB / 256 B = 8 row blocks per group.
// CHECK-LABEL: func.func @auto_group_4d_permute
// CHECK-SAME: rock.grid_size = 8192 : i32
// CHECK-SAME: rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 32, colsPerBlock = 32, gridGroupSize = 8>
// CHECK: rock.load_marker {{.*}} views [{{.*}}Merge{8, 128, 8} ["bid"] at [0] -> ["group", "col_block", "row_in_group"]
func.func @auto_group_4d_permute(%arg0: tensor<8388608xf32>, %arg1: tensor<8388608xf32>, %arg2: tensor<8388608xf32>) -> tensor<8388608xf32> attributes {rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg0 by <affine_map<(d0, d1, d2, d3) -> ((d1 * 2048 + d2) * 2 + d3)> by [<Unmerge{2048, 2048, 2} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 2048, 2048, 2] -> [8388608]> : tensor<8388608xf32> to tensor<1x2048x2048x2xf32>
  %1 = rock.transform %arg1 by <affine_map<(d0, d1, d2, d3) -> ((d1 * 2048 + d2) * 2 + d3)> by [<Unmerge{2048, 2048, 2} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 2048, 2048, 2] -> [8388608]> : tensor<8388608xf32> to tensor<1x2048x2048x2xf32>
  %2 = rock.transform %0 by <affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)> by [<PassThrough ["dim0", "dim2", "dim1", "dim3"] at [0, 1, 2, 3] -> ["dim0", "dim2", "dim1", "dim3"] at [0, 2, 1, 3]>] bounds = [1, 2048, 2048, 2] -> [1, 2048, 2048, 2]> : tensor<1x2048x2048x2xf32> to tensor<1x2048x2048x2xf32>
  %3 = rock.transform %2 by <affine_map<(d0) -> (0, d0 floordiv 4096, (d0 mod 4096) floordiv 2, d0 mod 2)> by [<Merge{1, 2048, 2048, 2} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [8388608] -> [1, 2048, 2048, 2]> : tensor<1x2048x2048x2xf32> to tensor<8388608xf32>
  %4 = rock.transform %1 by <affine_map<(d0) -> (0, d0 floordiv 4096, (d0 mod 4096) floordiv 2, d0 mod 2)> by [<Merge{1, 2048, 2048, 2} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [8388608] -> [1, 2048, 2048, 2]> : tensor<1x2048x2048x2xf32> to tensor<8388608xf32>
  %5 = arith.addf %3, %4 : tensor<8388608xf32>
  %6 = rock.store %5 to %arg2 by set : tensor<8388608xf32> -> tensor<8388608xf32> to tensor<8388608xf32>
  return %6 : tensor<8388608xf32>
}

// -----
// 3-D batched transpose of 16 x 1024 x 320 f32 (20 MiB per buffer, so the
// footprint is past the cache). Its transposed input steps 1280 bytes between
// output columns, which is not a multiple of the 2 KiB stride threshold, so
// the plain walk is kept.
// CHECK-LABEL: func.func @no_group_3d_batched_non_aligned_stride
// CHECK-SAME: rock.grid_size = 5120 : i32
// CHECK-SAME: rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 32, colsPerBlock = 32>
// CHECK: rock.load_marker {{.*}} views [{{.*}}Merge{160, 32} ["bid"] at [0] -> ["row_block", "col_block"]
func.func @no_group_3d_batched_non_aligned_stride(%arg0: tensor<5242880xf32>, %arg1: tensor<5242880xf32>, %arg2: tensor<5242880xf32>) -> tensor<5242880xf32> attributes {rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg0 by <affine_map<(d0, d1, d2) -> ((d0 * 1024 + d1) * 320 + d2)> by [<Unmerge{16, 1024, 320} ["exp0", "exp1", "exp2"] at [0, 1, 2] -> ["dim0"] at [0]>] bounds = [16, 1024, 320] -> [5242880]> : tensor<5242880xf32> to tensor<16x1024x320xf32>
  %1 = rock.transform %arg1 by <affine_map<(d0, d1, d2) -> ((d0 * 320 + d1) * 1024 + d2)> by [<Unmerge{16, 320, 1024} ["exp0", "exp1", "exp2"] at [0, 1, 2] -> ["dim0"] at [0]>] bounds = [16, 320, 1024] -> [5242880]> : tensor<5242880xf32> to tensor<16x320x1024xf32>
  %2 = rock.transform %0 by <affine_map<(d0, d1, d2) -> (d0, d2, d1)> by [<PassThrough ["dim0", "dim2", "dim1"] at [0, 1, 2] -> ["dim0", "dim2", "dim1"] at [0, 2, 1]>] bounds = [16, 320, 1024] -> [16, 1024, 320]> : tensor<16x1024x320xf32> to tensor<16x320x1024xf32>
  %3 = rock.transform %2 by <affine_map<(d0) -> (d0 floordiv 327680, (d0 floordiv 1024) mod 320, d0 mod 1024)> by [<Merge{16, 320, 1024} ["dim0"] at [0] -> ["col0", "col1", "col2"] at [0, 1, 2]>] bounds = [5242880] -> [16, 320, 1024]> : tensor<16x320x1024xf32> to tensor<5242880xf32>
  %4 = rock.transform %1 by <affine_map<(d0) -> (d0 floordiv 327680, (d0 floordiv 1024) mod 320, d0 mod 1024)> by [<Merge{16, 320, 1024} ["dim0"] at [0] -> ["col0", "col1", "col2"] at [0, 1, 2]>] bounds = [5242880] -> [16, 320, 1024]> : tensor<16x320x1024xf32> to tensor<5242880xf32>
  %5 = arith.addf %3, %4 : tensor<5242880xf32>
  %6 = rock.store %5 to %arg2 by set : tensor<5242880xf32> -> tensor<5242880xf32> to tensor<5242880xf32>
  return %6 : tensor<5242880xf32>
}
