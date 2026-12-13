// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The tile shape this pass picks is the whole schedule: `tritongpu-coalesce`
// derives the blocked layout of the load from it, and that layout is what
// decides whether the `tt.reduce` it feeds combines in registers, across the
// lanes of a wave, or through LDS. These tests therefore check the tile, which
// shows up as the result type of the `rock.load_marker`, and the grid size.
//
// With the default 4 waves of 64 lanes, a thread wants `128 / elementBits`
// elements, so the tile is `colsPerBlock = nextPow2(N)` by
// `rowsPerBlock = 256 * vecWidth / colsPerBlock`.

// RUN: rocmlir-opt -split-input-file -rock-lower-nongemm-to-blockwise=arch=gfx942 -mlir-print-local-scope %s | FileCheck %s

// A row long enough to fill the workgroup on its own: one row per workgroup,
// and the reduction has to cross all four waves through LDS.
#long_view = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 1024 + d1)> by [<Unmerge{8, 1024} ["row", "col"] at [0, 1] -> ["flat"] at [0]>] bounds = [8, 1024] -> [8192]>
#long_drop = #rock.transform_map<affine_map<(d0) -> (d0, 0)> by [<Merge{8, 1} ["row"] at [0] -> ["d0", "d1"] at [0, 1]>] bounds = [8] -> [8, 1]>

// CHECK-LABEL: func.func @long_rows
// CHECK-SAME: rock.grid_size = 8 : i32
// CHECK: %[[BID:.*]] = tt.get_program_id x
// CHECK: %[[TILE:.*]] = rock.load_marker {{.*}}[%[[BID]]] {{.*}} -> tensor<1x1024xf32>
// CHECK: %[[RED:.*]] = rock.blockwise_reduce sum %[[TILE]] {axis = 1 : index} : tensor<1x1024xf32> -> tensor<1xf32>
// CHECK: rock.store_marker %[[RED]] {{.*}}[%[[BID]]] : tensor<1xf32> -> tensor<8xf32>
// CHECK-NOT: rock.reduce
func.func @long_rows(%arg0: tensor<8192xf32>, %out: tensor<8xf32>) -> tensor<8xf32>
    attributes {rock.kernel, rock.nongemm} {
  %a = rock.transform %arg0 by #long_view : tensor<8192xf32> to tensor<8x1024xf32>
  %0 = rock.reduce sum %a {axis = 1 : index} : tensor<8x1024xf32> -> tensor<8x1xf32>
  %1 = rock.transform %0 by #long_drop : tensor<8x1xf32> to tensor<8xf32>
  %2 = rock.store %1 to %out by set : tensor<8xf32> -> tensor<8xf32> to tensor<8xf32>
  return %2 : tensor<8xf32>
}

// -----

// A short row leaves most of a workgroup idle, so the tile takes 64 rows at a
// time instead. Only four lanes then share a reduction, which Triton can do
// with a pair of DPP steps and no LDS.
#short_view = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 16 + d1)> by [<Unmerge{4096, 16} ["row", "col"] at [0, 1] -> ["flat"] at [0]>] bounds = [4096, 16] -> [65536]>
#short_drop = #rock.transform_map<affine_map<(d0) -> (d0, 0)> by [<Merge{4096, 1} ["row"] at [0] -> ["d0", "d1"] at [0, 1]>] bounds = [4096] -> [4096, 1]>

// CHECK-LABEL: func.func @short_rows
// CHECK-SAME: rock.grid_size = 64 : i32
// CHECK: rock.load_marker {{.*}} -> tensor<64x16xf32>
// CHECK: rock.blockwise_reduce sum {{.*}} : tensor<64x16xf32> -> tensor<64xf32>
func.func @short_rows(%arg0: tensor<65536xf32>, %out: tensor<4096xf32>) -> tensor<4096xf32>
    attributes {rock.kernel, rock.nongemm} {
  %a = rock.transform %arg0 by #short_view : tensor<65536xf32> to tensor<4096x16xf32>
  %0 = rock.reduce sum %a {axis = 1 : index} : tensor<4096x16xf32> -> tensor<4096x1xf32>
  %1 = rock.transform %0 by #short_drop : tensor<4096x1xf32> to tensor<4096xf32>
  %2 = rock.store %1 to %out by set : tensor<4096xf32> -> tensor<4096xf32> to tensor<4096xf32>
  return %2 : tensor<4096xf32>
}

// -----

// Twice as many f16 values fit in the 128-bit load a lane wants, so the same
// row length takes twice the rows per workgroup.
#f16_view = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 1024 + d1)> by [<Unmerge{8, 1024} ["row", "col"] at [0, 1] -> ["flat"] at [0]>] bounds = [8, 1024] -> [8192]>
#f16_drop = #rock.transform_map<affine_map<(d0) -> (d0, 0)> by [<Merge{8, 1} ["row"] at [0] -> ["d0", "d1"] at [0, 1]>] bounds = [8] -> [8, 1]>

// CHECK-LABEL: func.func @half_precision
// CHECK-SAME: rock.grid_size = 4 : i32
// CHECK: rock.load_marker {{.*}} -> tensor<2x1024xf16>
func.func @half_precision(%arg0: tensor<8192xf16>, %out: tensor<8xf16>) -> tensor<8xf16>
    attributes {rock.kernel, rock.nongemm} {
  %a = rock.transform %arg0 by #f16_view : tensor<8192xf16> to tensor<8x1024xf16>
  %0 = rock.reduce sum %a {axis = 1 : index} : tensor<8x1024xf16> -> tensor<8x1xf16>
  %1 = rock.transform %0 by #f16_drop : tensor<8x1xf16> to tensor<8xf16>
  %2 = rock.store %1 to %out by set : tensor<8xf16> -> tensor<8xf16> to tensor<8xf16>
  return %2 : tensor<8xf16>
}

// -----

// Neither extent is a power of two, so both axes of the tile are padded. The
// padded lanes read as zero, the identity of the sum, and the padded rows are
// masked off on the store side.
#pad_view = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 300 + d1)> by [<Unmerge{100, 300} ["row", "col"] at [0, 1] -> ["flat"] at [0]>] bounds = [100, 300] -> [30000]>
#pad_drop = #rock.transform_map<affine_map<(d0) -> (d0, 0)> by [<Merge{100, 1} ["row"] at [0] -> ["d0", "d1"] at [0, 1]>] bounds = [100] -> [100, 1]>

// CHECK-LABEL: func.func @padded_both_axes
// CHECK-SAME: rock.grid_size = 50 : i32
// CHECK: rock.transform {{.*}}Pad{0, 0, 0, 212}
// CHECK: rock.load_marker {{.*}} -> tensor<2x512xf32>
// CHECK: rock.blockwise_reduce sum {{.*}} : tensor<2x512xf32> -> tensor<2xf32>
func.func @padded_both_axes(%arg0: tensor<30000xf32>, %out: tensor<100xf32>) -> tensor<100xf32>
    attributes {rock.kernel, rock.nongemm} {
  %a = rock.transform %arg0 by #pad_view : tensor<30000xf32> to tensor<100x300xf32>
  %0 = rock.reduce sum %a {axis = 1 : index} : tensor<100x300xf32> -> tensor<100x1xf32>
  %1 = rock.transform %0 by #pad_drop : tensor<100x1xf32> to tensor<100xf32>
  %2 = rock.store %1 to %out by set : tensor<100xf32> -> tensor<100xf32> to tensor<100xf32>
  return %2 : tensor<100xf32>
}

// -----

// A rank-3 input reduces over its last axis, with the leading axes merged into
// the rows the grid is spread over.
#rank3_view = #rock.transform_map<affine_map<(d0, d1, d2) -> ((d0 * 4 + d1) * 512 + d2)> by [<Unmerge{2, 4, 512} ["b", "row", "col"] at [0, 1, 2] -> ["flat"] at [0]>] bounds = [2, 4, 512] -> [4096]>
#rank3_drop = #rock.transform_map<affine_map<(d0) -> (d0 floordiv 4, d0 mod 4, 0)> by [<Merge{2, 4, 1} ["row"] at [0] -> ["d0", "d1", "d2"] at [0, 1, 2]>] bounds = [8] -> [2, 4, 1]>

// CHECK-LABEL: func.func @rank3
// CHECK-SAME: rock.grid_size = 4 : i32
// CHECK: rock.transform {{.*}}Merge{2, 4}
// CHECK: rock.load_marker {{.*}} -> tensor<2x512xf32>
func.func @rank3(%arg0: tensor<4096xf32>, %out: tensor<8xf32>) -> tensor<8xf32>
    attributes {rock.kernel, rock.nongemm} {
  %a = rock.transform %arg0 by #rank3_view : tensor<4096xf32> to tensor<2x4x512xf32>
  %0 = rock.reduce sum %a {axis = 2 : index} : tensor<2x4x512xf32> -> tensor<2x4x1xf32>
  %1 = rock.transform %0 by #rank3_drop : tensor<2x4x1xf32> to tensor<8xf32>
  %2 = rock.store %1 to %out by set : tensor<8xf32> -> tensor<8xf32> to tensor<8xf32>
  return %2 : tensor<8xf32>
}

// -----

// A schedule already on the op is honoured rather than recomputed, so a test
// (or a future tuner) can pin a tile the heuristic would not have chosen.
#pinned_view = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 1024 + d1)> by [<Unmerge{8, 1024} ["row", "col"] at [0, 1] -> ["flat"] at [0]>] bounds = [8, 1024] -> [8192]>
#pinned_drop = #rock.transform_map<affine_map<(d0) -> (d0, 0)> by [<Merge{8, 1} ["row"] at [0] -> ["d0", "d1"] at [0, 1]>] bounds = [8] -> [8, 1]>

// CHECK-LABEL: func.func @pinned_params
// CHECK-SAME: rock.grid_size = 2 : i32
// CHECK: rock.load_marker {{.*}} -> tensor<4x1024xf32>
func.func @pinned_params(%arg0: tensor<8192xf32>, %out: tensor<8xf32>) -> tensor<8xf32>
    attributes {rock.kernel, rock.nongemm,
                rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 4, colsPerBlock = 1024, numWaves = 4, numStages = 2>} {
  %a = rock.transform %arg0 by #pinned_view : tensor<8192xf32> to tensor<8x1024xf32>
  %0 = rock.reduce sum %a {axis = 1 : index} : tensor<8x1024xf32> -> tensor<8x1xf32>
  %1 = rock.transform %0 by #pinned_drop : tensor<8x1xf32> to tensor<8xf32>
  %2 = rock.store %1 to %out by set : tensor<8xf32> -> tensor<8xf32> to tensor<8xf32>
  return %2 : tensor<8xf32>
}

// -----

// The elementwise ops feeding the reduction are retyped onto the tile, with
// one load per leaf input.
#fused_view = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 1024 + d1)> by [<Unmerge{8, 1024} ["row", "col"] at [0, 1] -> ["flat"] at [0]>] bounds = [8, 1024] -> [8192]>
#fused_drop = #rock.transform_map<affine_map<(d0) -> (d0, 0)> by [<Merge{8, 1} ["row"] at [0] -> ["d0", "d1"] at [0, 1]>] bounds = [8] -> [8, 1]>

// CHECK-LABEL: func.func @pre_reduce_fusion
// CHECK: %[[A:.*]] = rock.load_marker {{.*}} -> tensor<1x1024xf32>
// CHECK: %[[B:.*]] = rock.load_marker {{.*}} -> tensor<1x1024xf32>
// CHECK: %[[SUM:.*]] = arith.addf {{.*}} : tensor<1x1024xf32>
// CHECK: rock.blockwise_reduce sum %[[SUM]]
func.func @pre_reduce_fusion(%arg0: tensor<8192xf32>, %arg1: tensor<8192xf32>, %out: tensor<8xf32>) -> tensor<8xf32>
    attributes {rock.kernel, rock.nongemm} {
  %a = rock.transform %arg0 by #fused_view : tensor<8192xf32> to tensor<8x1024xf32>
  %b = rock.transform %arg1 by #fused_view : tensor<8192xf32> to tensor<8x1024xf32>
  %s = arith.addf %a, %b : tensor<8x1024xf32>
  %0 = rock.reduce sum %s {axis = 1 : index} : tensor<8x1024xf32> -> tensor<8x1xf32>
  %1 = rock.transform %0 by #fused_drop : tensor<8x1xf32> to tensor<8xf32>
  %2 = rock.store %1 to %out by set : tensor<8xf32> -> tensor<8xf32> to tensor<8xf32>
  return %2 : tensor<8xf32>
}

// -----

// A function without the reduce marker belongs to another pipeline and is
// left alone.
// CHECK-LABEL: func.func @not_a_reduce_kernel
// CHECK: rock.reduce
// CHECK-NOT: rock.blockwise_reduce
func.func @not_a_reduce_kernel(%arg0: tensor<8x1024xf32>) -> tensor<8x1xf32> {
  %0 = rock.reduce sum %arg0 {axis = 1 : index} : tensor<8x1024xf32> -> tensor<8x1xf32>
  return %0 : tensor<8x1xf32>
}

// -----

// A reduction wider than a workgroup can hold in registers is summed a tile at
// a time, so the accumulator and the number of cross-lane reductions stay the
// same whatever the reduced extent is. The elementwise ops move into the loop,
// since the tile they read is only defined there.
#wide_view = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 8192 + d1)> by [<Unmerge{4, 8192} ["row", "col"] at [0, 1] -> ["flat"] at [0]>] bounds = [4, 8192] -> [32768]>
#wide_drop = #rock.transform_map<affine_map<(d0) -> (d0, 0)> by [<Merge{4, 1} ["row"] at [0] -> ["d0", "d1"] at [0, 1]>] bounds = [4] -> [4, 1]>

// CHECK-LABEL: func.func @looped
// CHECK-SAME: rock.grid_size = 4 : i32
// CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<1x2048xf32>
// CHECK-DAG: %[[LB:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[UB:.*]] = arith.constant 4 : i32
// CHECK-DAG: %[[STEP:.*]] = arith.constant 1 : i32
// CHECK: %[[LOOP:.*]] = scf.for %[[IV:.*]] = %[[LB]] to %[[UB]] step %[[STEP]] iter_args(%[[ACC:.*]] = %[[ZERO]]) -> (tensor<1x2048xf32>)
// CHECK:   %[[A:.*]] = rock.load_marker {{.*}}[%{{.*}}, %[[IV]]] {{.*}} -> tensor<1x2048xf32>
// CHECK:   %[[B:.*]] = rock.load_marker {{.*}}[%{{.*}}, %[[IV]]] {{.*}} -> tensor<1x2048xf32>
// CHECK:   %[[FUSED:.*]] = arith.addf {{.*}} : tensor<1x2048xf32>
// CHECK:   %[[NEXT:.*]] = arith.addf %[[ACC]], %[[FUSED]] : tensor<1x2048xf32>
// CHECK:   scf.yield %[[NEXT]]
// CHECK: rock.blockwise_reduce sum %[[LOOP]] {axis = 1 : index} : tensor<1x2048xf32> -> tensor<1xf32>
// CHECK-NOT: rock.blockwise_reduce
func.func @looped(%arg0: tensor<32768xf32>, %arg1: tensor<32768xf32>, %out: tensor<4xf32>) -> tensor<4xf32>
    attributes {rock.kernel, rock.nongemm} {
  %a = rock.transform %arg0 by #wide_view : tensor<32768xf32> to tensor<4x8192xf32>
  %b = rock.transform %arg1 by #wide_view : tensor<32768xf32> to tensor<4x8192xf32>
  %s = arith.addf %a, %b : tensor<4x8192xf32>
  %0 = rock.reduce sum %s {axis = 1 : index} : tensor<4x8192xf32> -> tensor<4x1xf32>
  %1 = rock.transform %0 by #wide_drop : tensor<4x1xf32> to tensor<4xf32>
  %2 = rock.store %1 to %out by set : tensor<4xf32> -> tensor<4xf32> to tensor<4xf32>
  return %2 : tensor<4xf32>
}

// -----

// The loop count does not have to divide the reduced extent: the axis is
// padded out to a whole number of tiles, and the tail lanes read as zero.
#odd_view = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 5000 + d1)> by [<Unmerge{2, 5000} ["row", "col"] at [0, 1] -> ["flat"] at [0]>] bounds = [2, 5000] -> [10000]>
#odd_drop = #rock.transform_map<affine_map<(d0) -> (d0, 0)> by [<Merge{2, 1} ["row"] at [0] -> ["d0", "d1"] at [0, 1]>] bounds = [2] -> [2, 1]>

// CHECK-LABEL: func.func @looped_padded
// CHECK: rock.transform {{.*}}Pad{0, 0, 0, 1144}{{.*}} to tensor<2x6144xf32>
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step
// CHECK-SAME: iter_args(%{{.*}} = %{{.*}}) -> (tensor<1x2048xf32>)
func.func @looped_padded(%arg0: tensor<10000xf32>, %out: tensor<2xf32>) -> tensor<2xf32>
    attributes {rock.kernel, rock.nongemm} {
  %a = rock.transform %arg0 by #odd_view : tensor<10000xf32> to tensor<2x5000xf32>
  %0 = rock.reduce sum %a {axis = 1 : index} : tensor<2x5000xf32> -> tensor<2x1xf32>
  %1 = rock.transform %0 by #odd_drop : tensor<2x1xf32> to tensor<2xf32>
  %2 = rock.store %1 to %out by set : tensor<2xf32> -> tensor<2xf32> to tensor<2xf32>
  return %2 : tensor<2xf32>
}

// -----

// A pinned tile narrower than the reduction asks for the loop explicitly,
// even though the whole reduction would have fitted in one tile.
#pin_view = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 1024 + d1)> by [<Unmerge{8, 1024} ["row", "col"] at [0, 1] -> ["flat"] at [0]>] bounds = [8, 1024] -> [8192]>
#pin_drop = #rock.transform_map<affine_map<(d0) -> (d0, 0)> by [<Merge{8, 1} ["row"] at [0] -> ["d0", "d1"] at [0, 1]>] bounds = [8] -> [8, 1]>

// CHECK-LABEL: func.func @pinned_params_force_loop
// CHECK: %[[UB:.*]] = arith.constant 4 : i32
// CHECK: scf.for %{{.*}} to %[[UB]]
// CHECK-SAME: -> (tensor<1x256xf32>)
func.func @pinned_params_force_loop(%arg0: tensor<8192xf32>, %out: tensor<8xf32>) -> tensor<8xf32>
    attributes {rock.kernel, rock.nongemm,
                rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 1, colsPerBlock = 256, numWaves = 4, numStages = 2>} {
  %a = rock.transform %arg0 by #pin_view : tensor<8192xf32> to tensor<8x1024xf32>
  %0 = rock.reduce sum %a {axis = 1 : index} : tensor<8x1024xf32> -> tensor<8x1xf32>
  %1 = rock.transform %0 by #pin_drop : tensor<8x1xf32> to tensor<8xf32>
  %2 = rock.store %1 to %out by set : tensor<8xf32> -> tensor<8xf32> to tensor<8xf32>
  return %2 : tensor<8xf32>
}

// -----

// A kernel with no reduce is a map: one row holding every element, so the
// whole tile budget goes to the columns and `rowsPerBlock` is 1. At f32 on a
// 64-lane wave that budget is `4 waves * 64 lanes * 4 elements = 1024`, which
// this input exceeds, so the grid takes four blocks of 1024 rather than a
// loop: the chunks of a map are independent.
// CHECK-LABEL: func.func @map_tiled_by_the_grid
// CHECK-SAME: rock.grid_size = 4 : i32
// CHECK-SAME: rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 1, colsPerBlock = 1024>
// CHECK: %[[BID:.*]] = tt.get_program_id x
// CHECK-DAG: %[[A:.*]] = rock.load_marker %arg0 views {{.*}}[%[[BID]]] {{.*}} -> tensor<1024xf32>
// CHECK-DAG: %[[B:.*]] = rock.load_marker %arg1 views {{.*}}[%[[BID]]] {{.*}} -> tensor<1024xf32>
// CHECK: %[[ADD:.*]] = arith.addf {{.*}} : tensor<1024xf32>
// CHECK: %[[SM:.*]] = rock.store_marker %[[ADD]] {{.*}}[%[[BID]]] : tensor<1024xf32> -> tensor<4096xf32>
// CHECK: rock.store %[[SM]]
// CHECK-NOT: scf.for
func.func @map_tiled_by_the_grid(%arg0: tensor<4096xf32>, %arg1: tensor<4096xf32>, %dest: tensor<4096xf32>) -> tensor<4096xf32>
    attributes {rock.kernel, rock.nongemm} {
  %0 = arith.addf %arg0, %arg1 : tensor<4096xf32>
  %1 = rock.store %0 to %dest by set : tensor<4096xf32> -> tensor<4096xf32> to tensor<4096xf32>
  return %1 : tensor<4096xf32>
}

// -----

// A map smaller than a whole tile shrinks to fit it, rather than padding a
// full tile's worth of masked lanes it has no work for. One block runs, with
// the inputs and the destination padded up to the power of two the tile has
// to be.
// CHECK-LABEL: func.func @map_padded_to_one_tile
// CHECK-SAME: rock.grid_size = 1 : i32
// CHECK-SAME: colsPerBlock = 16
// CHECK-DAG: rock.transform %arg0 by {{.*}}Pad{0, 4}
// CHECK-DAG: rock.transform %arg1 by {{.*}}Pad{0, 4}
// CHECK: arith.addf {{.*}} : tensor<16xf32>
// CHECK: rock.store {{.*}} : tensor<16xf32> -> tensor<12xf32> to tensor<16xf32>
func.func @map_padded_to_one_tile(%arg0: tensor<12xf32>, %arg1: tensor<12xf32>, %dest: tensor<12xf32>) -> tensor<12xf32>
    attributes {rock.kernel, rock.nongemm} {
  %0 = arith.addf %arg0, %arg1 : tensor<12xf32>
  %1 = rock.store %0 to %dest by set : tensor<12xf32> -> tensor<12xf32> to tensor<12xf32>
  return %1 : tensor<12xf32>
}

// -----

// A multi-dimensional map is flattened: the grid covers its elements, not its
// shape.
// CHECK-LABEL: func.func @map_flattens_a_2d_kernel
// CHECK-SAME: rock.grid_size = 2 : i32
// CHECK-DAG: rock.transform %arg0 by {{.*}}Merge{8, 256}
// CHECK: rock.load_marker {{.*}} -> tensor<1024xf32>
// CHECK: math.absf {{.*}} : tensor<1024xf32>
func.func @map_flattens_a_2d_kernel(%arg0: tensor<8x256xf32>, %dest: tensor<8x256xf32>) -> tensor<8x256xf32>
    attributes {rock.kernel, rock.nongemm} {
  %0 = math.absf %arg0 : tensor<8x256xf32>
  %1 = rock.store %0 to %dest by set : tensor<8x256xf32> -> tensor<8x256xf32> to tensor<8x256xf32>
  return %1 : tensor<8x256xf32>
}

// -----

// The tile is sized against the widest type the kernel touches, so these f16
// inputs get the f32 result's 1024-element tile rather than the 2048 their
// own width would ask for: a thread holding 2048 f16 values holds just as
// many f32 ones after the extend.
// CHECK-LABEL: func.func @map_sized_by_the_widest_type
// CHECK-SAME: colsPerBlock = 1024
// CHECK: rock.load_marker {{.*}} -> tensor<1024xf16>
// CHECK: arith.extf {{.*}} : tensor<1024xf16> to tensor<1024xf32>
func.func @map_sized_by_the_widest_type(%arg0: tensor<4096xf16>, %dest: tensor<4096xf32>) -> tensor<4096xf32>
    attributes {rock.kernel, rock.nongemm} {
  %0 = arith.extf %arg0 : tensor<4096xf16> to tensor<4096xf32>
  %1 = rock.store %0 to %dest by set : tensor<4096xf32> -> tensor<4096xf32> to tensor<4096xf32>
  return %1 : tensor<4096xf32>
}

// -----

// A function without the marker belongs to another pipeline and is left
// alone, reduce or no reduce.
// CHECK-LABEL: func.func @unmarked_map
// CHECK-NOT: rock.grid_size
// CHECK-NOT: tt.get_program_id
func.func @unmarked_map(%arg0: tensor<256xf32>, %dest: tensor<256xf32>) -> tensor<256xf32>
    attributes {rock.kernel} {
  %0 = math.absf %arg0 : tensor<256xf32>
  %1 = rock.store %0 to %dest by set : tensor<256xf32> -> tensor<256xf32> to tensor<256xf32>
  return %1 : tensor<256xf32>
}

// -----

// A `Broadcast` along the reduced axis, the shape `x - mean` takes once the
// mean has been reduced out of it. Every lane of a row reads the same element
// of that input, which is uniform rather than strided: it says nothing about
// the tile, which the input that does vary along the axis decides. One load
// marker is still emitted per leaf, each on its own view.
#bcast_in = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 512 + d1)> by [<Unmerge{4, 512} ["row", "col"] at [0, 1] -> ["flat"] at [0]>] bounds = [4, 512] -> [2048]>
#bcast_rows = #rock.transform_map<affine_map<(d0, d1) -> (d0)> by [<Unmerge{4} ["row"] at [0] -> ["flat"] at [0]>, <AddDim{1} ["unit"] at [1] -> [] at []>] bounds = [4, 1] -> [4]>
#bcast_spread = #rock.transform_map<affine_map<(d0, d1) -> (d0, 0)> by [<PassThrough ["row"] at [0] -> ["row"] at [0]>, <Broadcast{1} ["col"] at [1] -> ["col"] at [1]>] bounds = [4, 512] -> [4, 1]>
#bcast_drop = #rock.transform_map<affine_map<(d0) -> (d0, 0)> by [<Merge{4, 1} ["row"] at [0] -> ["d0", "d1"] at [0, 1]>] bounds = [4] -> [4, 1]>

// CHECK-LABEL: func.func @broadcast_along_reduced_axis
// CHECK-SAME: rock.grid_size = 2 : i32
// CHECK-DAG: rock.load_marker {{.*}} -> tensor<2x512xf32>
// CHECK-DAG: rock.load_marker {{.*}} -> tensor<2x512xf32>
// CHECK: arith.subf {{.*}} : tensor<2x512xf32>
// CHECK: rock.blockwise_reduce sum {{.*}} : tensor<2x512xf32> -> tensor<2xf32>
func.func @broadcast_along_reduced_axis(%arg0: tensor<2048xf32>, %arg1: tensor<4xf32>, %out: tensor<4xf32>) -> tensor<4xf32>
    attributes {rock.kernel, rock.nongemm} {
  %a = rock.transform %arg0 by #bcast_in : tensor<2048xf32> to tensor<4x512xf32>
  %r = rock.transform %arg1 by #bcast_rows : tensor<4xf32> to tensor<4x1xf32>
  %b = rock.transform %r by #bcast_spread : tensor<4x1xf32> to tensor<4x512xf32>
  %s = arith.subf %a, %b : tensor<4x512xf32>
  %0 = rock.reduce sum %s {axis = 1 : index} : tensor<4x512xf32> -> tensor<4x1xf32>
  %1 = rock.transform %0 by #bcast_drop : tensor<4x1xf32> to tensor<4xf32>
  %2 = rock.store %1 to %out by set : tensor<4xf32> -> tensor<4xf32> to tensor<4xf32>
  return %2 : tensor<4xf32>
}

// -----

// Two outputs of one size share the grid, the tile and the load of the input
// they both read; each gets its own store marker and padded destination.
// CHECK-LABEL: func.func @map_two_outputs
// CHECK-SAME: rock.grid_size = 4 : i32
// CHECK: %[[BID:.*]] = tt.get_program_id x
// CHECK: %[[A:.*]] = rock.load_marker %arg0 {{.*}}[%[[BID]]] {{.*}} -> tensor<1024xf32>
// CHECK-NOT: rock.load_marker
// CHECK-DAG: %[[ABS:.*]] = math.absf %[[A]] : tensor<1024xf32>
// CHECK-DAG: %[[EXP:.*]] = math.exp %[[A]] : tensor<1024xf32>
// CHECK-DAG: %[[SM0:.*]] = rock.store_marker %[[ABS]] {{.*}}[%[[BID]]] : tensor<1024xf32> -> tensor<4096xf32>
// CHECK-DAG: %[[SM1:.*]] = rock.store_marker %[[EXP]] {{.*}}[%[[BID]]] : tensor<1024xf32> -> tensor<4096xf32>
// CHECK-DAG: rock.store %[[SM0]] to %arg1
// CHECK-DAG: rock.store %[[SM1]] to %arg2
func.func @map_two_outputs(%arg0: tensor<4096xf32>, %d0: tensor<4096xf32>, %d1: tensor<4096xf32>)
    -> (tensor<4096xf32>, tensor<4096xf32>) attributes {rock.kernel, rock.nongemm} {
  %0 = math.absf %arg0 : tensor<4096xf32>
  %1 = math.exp %arg0 : tensor<4096xf32>
  %2 = rock.store %0 to %d0 by set : tensor<4096xf32> -> tensor<4096xf32> to tensor<4096xf32>
  %3 = rock.store %1 to %d1 by set : tensor<4096xf32> -> tensor<4096xf32> to tensor<4096xf32>
  return %2, %3 : tensor<4096xf32>, tensor<4096xf32>
}

// -----

// A value and its transpose differ in shape but not in size, which is all
// one grid over the flattened elements asks for. Each destination is
// flattened through its own shape.
#swap_out = #rock.transform_map<affine_map<(d0, d1) -> (d1, d0)> by [<PassThrough ["col", "row"] at [0, 1] -> ["col", "row"] at [1, 0]>] bounds = [128, 32] -> [32, 128]>

// CHECK-LABEL: func.func @map_output_and_its_transpose
// CHECK-SAME: rock.grid_size = 4 : i32
// CHECK-DAG: %[[D0:.*]] = rock.transform %arg1 by {{.*}}Merge{32, 128}
// CHECK-DAG: %[[D1:.*]] = rock.transform %arg2 by {{.*}}Merge{128, 32}
// CHECK-DAG: %[[SM0:.*]] = rock.store_marker {{.*}} : tensor<1024xf32> -> tensor<4096xf32>
// CHECK-DAG: %[[SM1:.*]] = rock.store_marker {{.*}} : tensor<1024xf32> -> tensor<4096xf32>
// CHECK-DAG: rock.store %[[SM0]] to %[[D0]]
// CHECK-DAG: rock.store %[[SM1]] to %[[D1]]
func.func @map_output_and_its_transpose(%arg0: tensor<32x128xf32>, %d0: tensor<32x128xf32>, %d1: tensor<128x32xf32>)
    -> (tensor<32x128xf32>, tensor<128x32xf32>) attributes {rock.kernel, rock.nongemm} {
  %t = rock.transform %arg0 by #swap_out : tensor<32x128xf32> to tensor<128x32xf32>
  %0 = math.absf %arg0 : tensor<32x128xf32>
  %1 = math.absf %t : tensor<128x32xf32>
  %2 = rock.store %0 to %d0 by set : tensor<32x128xf32> -> tensor<32x128xf32> to tensor<32x128xf32>
  %3 = rock.store %1 to %d1 by set : tensor<128x32xf32> -> tensor<128x32xf32> to tensor<128x32xf32>
  return %2, %3 : tensor<32x128xf32>, tensor<128x32xf32>
}

// -----

// Outputs of different sizes still share one grid, sized by the largest. The
// smaller one and its inputs are padded out to the same 4096 elements, so
// the padding masks its loads and its store down to the 256 it has: the
// first block writes them and the other three write nothing.
// CHECK-LABEL: func.func @map_outputs_of_different_sizes
// CHECK-SAME: rock.grid_size = 4 : i32
// CHECK-SAME: colsPerBlock = 1024
// CHECK-DAG: %[[SMALL_IN:.*]] = rock.transform %arg0 by {{.*}}Pad{0, 3840}{{.*}} : tensor<256xf32> to tensor<4096xf32>
// CHECK-DAG: %[[SMALL_OUT:.*]] = rock.transform %arg2 by {{.*}}Pad{0, 3840}{{.*}} : tensor<256xf32> to tensor<4096xf32>
// CHECK-DAG: rock.load_marker %[[SMALL_IN]] {{.*}} : tensor<4096xf32> -> tensor<1024xf32>
// CHECK-DAG: rock.load_marker %arg1 {{.*}} : tensor<4096xf32> -> tensor<1024xf32>
// CHECK-DAG: %[[ABS:.*]] = math.absf {{.*}} : tensor<1024xf32>
// CHECK-DAG: %[[EXP:.*]] = math.exp {{.*}} : tensor<1024xf32>
// CHECK-DAG: %[[SM0:.*]] = rock.store_marker %[[ABS]] {{.*}} : tensor<1024xf32> -> tensor<4096xf32>
// CHECK-DAG: %[[SM1:.*]] = rock.store_marker %[[EXP]] {{.*}} : tensor<1024xf32> -> tensor<4096xf32>
// CHECK-DAG: rock.store %[[SM0]] to %[[SMALL_OUT]] by set : tensor<4096xf32> -> tensor<256xf32> to tensor<4096xf32>
// CHECK-DAG: rock.store %[[SM1]] to %arg3 by set : tensor<4096xf32> -> tensor<4096xf32> to tensor<4096xf32>
func.func @map_outputs_of_different_sizes(%arg0: tensor<256xf32>, %arg1: tensor<4096xf32>, %d0: tensor<256xf32>, %d1: tensor<4096xf32>)
    -> (tensor<256xf32>, tensor<4096xf32>) attributes {rock.kernel, rock.nongemm} {
  %0 = math.absf %arg0 : tensor<256xf32>
  %1 = math.exp %arg1 : tensor<4096xf32>
  %2 = rock.store %0 to %d0 by set : tensor<256xf32> -> tensor<256xf32> to tensor<256xf32>
  %3 = rock.store %1 to %d1 by set : tensor<4096xf32> -> tensor<4096xf32> to tensor<4096xf32>
  return %2, %3 : tensor<256xf32>, tensor<4096xf32>
}

// -----

// A map that reads an input through a transpose is tiled in 2-D. The flat
// result is viewed as rows of 64, the step that moves the transposed input on
// by one element, so that input is contiguous down a column of the tile while
// the result and the other input are contiguous along a row. The grid covers
// both axes: four blocks of rows by two of columns.
// CHECK-LABEL: func.func @map_follows_a_transposed_input
// CHECK-SAME: rock.grid_size = 8 : i32
// CHECK-SAME: rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 32, colsPerBlock = 32>
// CHECK: %[[BID:.*]] = tt.get_program_id x
// CHECK: %[[DEST:.*]] = rock.transform %arg2 by {{.*}}Unmerge{128, 64} ["row", "col"]
// The rows group the dimensions each input was flattened from, rather than
// splitting its flat index again.
// CHECK: %[[B:.*]] = rock.transform {{.*}}Merge{1, 8, 16} ["row"] at [0]{{.*}}PassThrough ["col"] at [1]{{.*}} to tensor<128x64xf32>
// CHECK: rock.load_marker %[[B]] views [{{.*}}Merge{4, 2} ["bid"] at [0] -> ["row_block", "col_block"]{{.*}}Unmerge{4, 32} ["row_block", "row_iter"] at [0, 2] -> ["row"]{{.*}}Unmerge{2, 32} ["col_block", "col_iter"] at [1, 3] -> ["col"]{{.*}}][%[[BID]]] {cacheModifier = #rock<CacheModifier none>} : tensor<128x64xf32> -> tensor<32x32xf32>
// CHECK: rock.load_marker {{.*}}[%[[BID]]] {cacheModifier = #rock<CacheModifier none>} : tensor<128x64xf32> -> tensor<32x32xf32>
// CHECK: %[[ADD:.*]] = arith.addf {{.*}} : tensor<32x32xf32>
// CHECK: %[[SM:.*]] = rock.store_marker %[[ADD]] {{.*}}[%[[BID]]] : tensor<32x32xf32> -> tensor<128x64xf32>
// CHECK: rock.store %[[SM]] to %[[DEST]]
#nhwc_0 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> ((d1 * 8 + d2) * 16 + d3)> by [<Unmerge{64, 8, 16} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 64, 8, 16] -> [8192]>
#nhwc_1 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> ((d1 * 16 + d2) * 64 + d3)> by [<Unmerge{8, 16, 64} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 8, 16, 64] -> [8192]>
#nhwc_2 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)> by [<PassThrough ["dim0", "dim2", "dim3", "dim1"] at [0, 1, 2, 3] -> ["dim0", "dim2", "dim3", "dim1"] at [0, 2, 3, 1]>] bounds = [1, 8, 16, 64] -> [1, 64, 8, 16]>
#nhwc_3 = #rock.transform_map<affine_map<(d0) -> (0, d0 floordiv 1024, (d0 floordiv 64) mod 16, d0 mod 64)> by [<Merge{1, 8, 16, 64} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [8192] -> [1, 8, 16, 64]>

func.func @map_follows_a_transposed_input(%arg0: tensor<8192xf32>, %arg1: tensor<8192xf32>, %arg2: tensor<8192xf32>) -> tensor<8192xf32> attributes {rock.arch = "gfx942", rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg0 by #nhwc_0 : tensor<8192xf32> to tensor<1x64x8x16xf32>
  %1 = rock.transform %arg1 by #nhwc_1 : tensor<8192xf32> to tensor<1x8x16x64xf32>
  %2 = rock.transform %0 by #nhwc_2 : tensor<1x64x8x16xf32> to tensor<1x8x16x64xf32>
  %3 = rock.transform %2 by #nhwc_3 : tensor<1x8x16x64xf32> to tensor<8192xf32>
  %4 = rock.transform %1 by #nhwc_3 : tensor<1x8x16x64xf32> to tensor<8192xf32>
  %5 = arith.addf %3, %4 : tensor<8192xf32>
  %6 = rock.store %5 to %arg2 by set : tensor<8192xf32> -> tensor<8192xf32> to tensor<8192xf32>
  return %6 : tensor<8192xf32>
}

// -----

// A schedule pinned to one row is honoured: the map stays on the flat tile
// even though it reads a transposed input. That input is strided along the
// tile and is not streamed; the contiguous one still is.
// CHECK-LABEL: func.func @map_pinned_flat_with_a_transposed_input
// CHECK-SAME: rock.grid_size = 8 : i32
// CHECK-DAG: rock.load_marker {{.*}}{cacheModifier = #rock<CacheModifier none>} : tensor<8192xf32> -> tensor<1024xf32>
// CHECK-DAG: rock.load_marker {{.*}}{cacheModifier = #rock<CacheModifier cs>} : tensor<8192xf32> -> tensor<1024xf32>
// CHECK: rock.store_marker {{.*}} : tensor<1024xf32> -> tensor<8192xf32>
#pinflat_0 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> ((d1 * 8 + d2) * 16 + d3)> by [<Unmerge{64, 8, 16} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 64, 8, 16] -> [8192]>
#pinflat_1 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> ((d1 * 16 + d2) * 64 + d3)> by [<Unmerge{8, 16, 64} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 8, 16, 64] -> [8192]>
#pinflat_2 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)> by [<PassThrough ["dim0", "dim2", "dim3", "dim1"] at [0, 1, 2, 3] -> ["dim0", "dim2", "dim3", "dim1"] at [0, 2, 3, 1]>] bounds = [1, 8, 16, 64] -> [1, 64, 8, 16]>
#pinflat_3 = #rock.transform_map<affine_map<(d0) -> (0, d0 floordiv 1024, (d0 floordiv 64) mod 16, d0 mod 64)> by [<Merge{1, 8, 16, 64} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [8192] -> [1, 8, 16, 64]>

func.func @map_pinned_flat_with_a_transposed_input(%arg0: tensor<8192xf32>, %arg1: tensor<8192xf32>, %arg2: tensor<8192xf32>) -> tensor<8192xf32> attributes {rock.arch = "gfx942", rock.kernel, rock.nongemm, rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 1, colsPerBlock = 1024>} {
  %0 = rock.transform %arg0 by #pinflat_0 : tensor<8192xf32> to tensor<1x64x8x16xf32>
  %1 = rock.transform %arg1 by #pinflat_1 : tensor<8192xf32> to tensor<1x8x16x64xf32>
  %2 = rock.transform %0 by #pinflat_2 : tensor<1x64x8x16xf32> to tensor<1x8x16x64xf32>
  %3 = rock.transform %2 by #pinflat_3 : tensor<1x8x16x64xf32> to tensor<8192xf32>
  %4 = rock.transform %1 by #pinflat_3 : tensor<1x8x16x64xf32> to tensor<8192xf32>
  %5 = arith.addf %3, %4 : tensor<8192xf32>
  %6 = rock.store %5 to %arg2 by set : tensor<8192xf32> -> tensor<8192xf32> to tensor<8192xf32>
  return %6 : tensor<8192xf32>
}

// -----

// A pinned schedule with rows is validated against the 2-D view and used as
// its tile.
// CHECK-LABEL: func.func @map_pinned_2d_tile
// CHECK-SAME: rock.grid_size = 8 : i32
// CHECK-SAME: rowsPerBlock = 16, colsPerBlock = 64
// CHECK: rock.load_marker {{.*}} : tensor<128x64xf32> -> tensor<16x64xf32>
#pin2d_0 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> ((d1 * 8 + d2) * 16 + d3)> by [<Unmerge{64, 8, 16} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 64, 8, 16] -> [8192]>
#pin2d_1 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> ((d1 * 16 + d2) * 64 + d3)> by [<Unmerge{8, 16, 64} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 8, 16, 64] -> [8192]>
#pin2d_2 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)> by [<PassThrough ["dim0", "dim2", "dim3", "dim1"] at [0, 1, 2, 3] -> ["dim0", "dim2", "dim3", "dim1"] at [0, 2, 3, 1]>] bounds = [1, 8, 16, 64] -> [1, 64, 8, 16]>
#pin2d_3 = #rock.transform_map<affine_map<(d0) -> (0, d0 floordiv 1024, (d0 floordiv 64) mod 16, d0 mod 64)> by [<Merge{1, 8, 16, 64} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [8192] -> [1, 8, 16, 64]>

func.func @map_pinned_2d_tile(%arg0: tensor<8192xf32>, %arg1: tensor<8192xf32>, %arg2: tensor<8192xf32>) -> tensor<8192xf32> attributes {rock.arch = "gfx942", rock.kernel, rock.nongemm, rock.nongemm_params = #rock.nongemm_params<rowsPerBlock = 16, colsPerBlock = 64>} {
  %0 = rock.transform %arg0 by #pin2d_0 : tensor<8192xf32> to tensor<1x64x8x16xf32>
  %1 = rock.transform %arg1 by #pin2d_1 : tensor<8192xf32> to tensor<1x8x16x64xf32>
  %2 = rock.transform %0 by #pin2d_2 : tensor<1x64x8x16xf32> to tensor<1x8x16x64xf32>
  %3 = rock.transform %2 by #pin2d_3 : tensor<1x8x16x64xf32> to tensor<8192xf32>
  %4 = rock.transform %1 by #pin2d_3 : tensor<1x8x16x64xf32> to tensor<8192xf32>
  %5 = arith.addf %3, %4 : tensor<8192xf32>
  %6 = rock.store %5 to %arg2 by set : tensor<8192xf32> -> tensor<8192xf32> to tensor<8192xf32>
  return %6 : tensor<8192xf32>
}

// -----

// Neither axis has to divide the tile: 40 rows of 24 pad out to the 64 x 32
// that two blocks of rows cover, on the inputs and the destination alike.
// CHECK-LABEL: func.func @map_2d_padded_on_both_axes
// CHECK-SAME: rock.grid_size = 2 : i32
// CHECK-SAME: rowsPerBlock = 32, colsPerBlock = 32
// CHECK-DAG: rock.transform {{.*}}Pad{0, 24, 0, 8}{{.*}} : tensor<40x24xf32> to tensor<64x32xf32>
// CHECK: rock.load_marker {{.*}} : tensor<64x32xf32> -> tensor<32x32xf32>
// CHECK: rock.store {{.*}} : tensor<64x32xf32> -> tensor<960xf32> to tensor<64x32xf32>
#pad2d_0 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> ((d1 * 5 + d2) * 8 + d3)> by [<Unmerge{24, 5, 8} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 24, 5, 8] -> [960]>
#pad2d_1 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)> by [<PassThrough ["dim0", "dim2", "dim3", "dim1"] at [0, 1, 2, 3] -> ["dim0", "dim2", "dim3", "dim1"] at [0, 2, 3, 1]>] bounds = [1, 5, 8, 24] -> [1, 24, 5, 8]>
#pad2d_2 = #rock.transform_map<affine_map<(d0) -> (0, d0 floordiv 192, (d0 floordiv 24) mod 8, d0 mod 24)> by [<Merge{1, 5, 8, 24} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [960] -> [1, 5, 8, 24]>

func.func @map_2d_padded_on_both_axes(%arg0: tensor<960xf32>, %arg1: tensor<960xf32>) -> tensor<960xf32> attributes {rock.arch = "gfx942", rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg0 by #pad2d_0 : tensor<960xf32> to tensor<1x24x5x8xf32>
  %1 = rock.transform %0 by #pad2d_1 : tensor<1x24x5x8xf32> to tensor<1x5x8x24xf32>
  %2 = rock.transform %1 by #pad2d_2 : tensor<1x5x8x24xf32> to tensor<960xf32>
  %3 = math.absf %2 : tensor<960xf32>
  %4 = rock.store %3 to %arg1 by set : tensor<960xf32> -> tensor<960xf32> to tensor<960xf32>
  return %4 : tensor<960xf32>
}

// -----

// Elements narrower than 32 bits get the 64 x 64 tile.
// CHECK-LABEL: func.func @map_2d_half_precision
// CHECK-SAME: rock.grid_size = 4 : i32
// CHECK-SAME: rowsPerBlock = 64, colsPerBlock = 64
// CHECK: rock.load_marker {{.*}} : tensor<128x128xf16> -> tensor<64x64xf16>
#half2d_0 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> ((d1 * 8 + d2) * 16 + d3)> by [<Unmerge{128, 8, 16} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 128, 8, 16] -> [16384]>
#half2d_1 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)> by [<PassThrough ["dim0", "dim2", "dim3", "dim1"] at [0, 1, 2, 3] -> ["dim0", "dim2", "dim3", "dim1"] at [0, 2, 3, 1]>] bounds = [1, 8, 16, 128] -> [1, 128, 8, 16]>
#half2d_2 = #rock.transform_map<affine_map<(d0) -> (0, d0 floordiv 2048, (d0 floordiv 128) mod 16, d0 mod 128)> by [<Merge{1, 8, 16, 128} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [16384] -> [1, 8, 16, 128]>

func.func @map_2d_half_precision(%arg0: tensor<16384xf16>, %arg1: tensor<16384xf16>) -> tensor<16384xf16> attributes {rock.arch = "gfx942", rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg0 by #half2d_0 : tensor<16384xf16> to tensor<1x128x8x16xf16>
  %1 = rock.transform %0 by #half2d_1 : tensor<1x128x8x16xf16> to tensor<1x8x16x128xf16>
  %2 = rock.transform %1 by #half2d_2 : tensor<1x8x16x128xf16> to tensor<16384xf16>
  %3 = math.absf %2 : tensor<16384xf16>
  %4 = rock.store %3 to %arg1 by set : tensor<16384xf16> -> tensor<16384xf16> to tensor<16384xf16>
  return %4 : tensor<16384xf16>
}

// -----

// Inputs transposed in different ways cannot all be contiguous in one tile,
// so the row length that covers the most bytes wins. Two inputs want rows of
// 1024 against one that wants 64: the result becomes 8 rows of 1024, and the
// tile takes all 8.
// CHECK-LABEL: func.func @map_2d_inputs_vote_by_bytes
// CHECK-SAME: rock.grid_size = 32 : i32
// CHECK-SAME: rowsPerBlock = 8, colsPerBlock = 32
// CHECK: rock.transform %arg3 by {{.*}}Unmerge{8, 1024} ["row", "col"]
// CHECK: rock.load_marker {{.*}} : tensor<8x1024xf32> -> tensor<8x32xf32>
#vote_0 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> ((d1 * 8 + d2) * 16 + d3)> by [<Unmerge{64, 8, 16} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 64, 8, 16] -> [8192]>
#vote_1 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> ((d1 * 64 + d2) * 8 + d3)> by [<Unmerge{16, 64, 8} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 16, 64, 8] -> [8192]>
#vote_2 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)> by [<PassThrough ["dim0", "dim2", "dim3", "dim1"] at [0, 1, 2, 3] -> ["dim0", "dim2", "dim3", "dim1"] at [0, 2, 3, 1]>] bounds = [1, 8, 16, 64] -> [1, 64, 8, 16]>
#vote_3 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)> by [<PassThrough ["dim0", "dim3", "dim1", "dim2"] at [0, 1, 2, 3] -> ["dim0", "dim3", "dim1", "dim2"] at [0, 3, 1, 2]>] bounds = [1, 8, 16, 64] -> [1, 16, 64, 8]>
#vote_4 = #rock.transform_map<affine_map<(d0) -> (0, d0 floordiv 1024, (d0 floordiv 64) mod 16, d0 mod 64)> by [<Merge{1, 8, 16, 64} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [8192] -> [1, 8, 16, 64]>

func.func @map_2d_inputs_vote_by_bytes(%arg0: tensor<8192xf32>, %arg1: tensor<8192xf32>, %arg2: tensor<8192xf32>, %arg3: tensor<8192xf32>) -> tensor<8192xf32> attributes {rock.arch = "gfx942", rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg0 by #vote_0 : tensor<8192xf32> to tensor<1x64x8x16xf32>
  %1 = rock.transform %arg1 by #vote_1 : tensor<8192xf32> to tensor<1x16x64x8xf32>
  %2 = rock.transform %arg2 by #vote_1 : tensor<8192xf32> to tensor<1x16x64x8xf32>
  %3 = rock.transform %0 by #vote_2 : tensor<1x64x8x16xf32> to tensor<1x8x16x64xf32>
  %4 = rock.transform %1 by #vote_3 : tensor<1x16x64x8xf32> to tensor<1x8x16x64xf32>
  %5 = rock.transform %2 by #vote_3 : tensor<1x16x64x8xf32> to tensor<1x8x16x64xf32>
  %6 = rock.transform %3 by #vote_4 : tensor<1x8x16x64xf32> to tensor<8192xf32>
  %7 = rock.transform %4 by #vote_4 : tensor<1x8x16x64xf32> to tensor<8192xf32>
  %8 = arith.addf %6, %7 : tensor<8192xf32>
  %9 = rock.transform %5 by #vote_4 : tensor<1x8x16x64xf32> to tensor<8192xf32>
  %10 = arith.addf %8, %9 : tensor<8192xf32>
  %11 = rock.store %10 to %arg3 by set : tensor<8192xf32> -> tensor<8192xf32> to tensor<8192xf32>
  return %11 : tensor<8192xf32>
}

// -----

// Several outputs share the 2-D tile as they share the flat one: the stores
// take the same tile view, each onto its own destination viewed as rows.
// CHECK-LABEL: func.func @map_2d_two_outputs
// CHECK-SAME: rock.grid_size = 8 : i32
// CHECK-SAME: rowsPerBlock = 32, colsPerBlock = 32
// CHECK-DAG: %[[D0:.*]] = rock.transform %arg2 by {{.*}}Unmerge{128, 64} ["row", "col"]
// CHECK-DAG: %[[D1:.*]] = rock.transform %arg3 by {{.*}}Unmerge{128, 64} ["row", "col"]
// CHECK-DAG: %[[SM0:.*]] = rock.store_marker {{.*}} : tensor<32x32xf32> -> tensor<128x64xf32>
// CHECK-DAG: %[[SM1:.*]] = rock.store_marker {{.*}} : tensor<32x32xf32> -> tensor<128x64xf32>
// CHECK-DAG: rock.store %[[SM0]] to %[[D0]]
// CHECK-DAG: rock.store %[[SM1]] to %[[D1]]
#two2d_0 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> ((d1 * 8 + d2) * 16 + d3)> by [<Unmerge{64, 8, 16} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 64, 8, 16] -> [8192]>
#two2d_1 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> ((d1 * 16 + d2) * 64 + d3)> by [<Unmerge{8, 16, 64} ["exp1", "exp2", "exp3"] at [1, 2, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 8, 16, 64] -> [8192]>
#two2d_2 = #rock.transform_map<affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)> by [<PassThrough ["dim0", "dim2", "dim3", "dim1"] at [0, 1, 2, 3] -> ["dim0", "dim2", "dim3", "dim1"] at [0, 2, 3, 1]>] bounds = [1, 8, 16, 64] -> [1, 64, 8, 16]>
#two2d_3 = #rock.transform_map<affine_map<(d0) -> (0, d0 floordiv 1024, (d0 floordiv 64) mod 16, d0 mod 64)> by [<Merge{1, 8, 16, 64} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>] bounds = [8192] -> [1, 8, 16, 64]>

func.func @map_2d_two_outputs(%arg0: tensor<8192xf32>, %arg1: tensor<8192xf32>, %arg2: tensor<8192xf32>, %arg3: tensor<8192xf32>) -> (tensor<8192xf32>, tensor<8192xf32>) attributes {rock.arch = "gfx942", rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg0 by #two2d_0 : tensor<8192xf32> to tensor<1x64x8x16xf32>
  %1 = rock.transform %arg1 by #two2d_1 : tensor<8192xf32> to tensor<1x8x16x64xf32>
  %2 = rock.transform %0 by #two2d_2 : tensor<1x64x8x16xf32> to tensor<1x8x16x64xf32>
  %3 = rock.transform %2 by #two2d_3 : tensor<1x8x16x64xf32> to tensor<8192xf32>
  %4 = math.absf %3 : tensor<8192xf32>
  %5 = rock.transform %1 by #two2d_3 : tensor<1x8x16x64xf32> to tensor<8192xf32>
  %6 = arith.addf %4, %5 : tensor<8192xf32>
  %7 = rock.store %4 to %arg2 by set : tensor<8192xf32> -> tensor<8192xf32> to tensor<8192xf32>
  %8 = rock.store %6 to %arg3 by set : tensor<8192xf32> -> tensor<8192xf32> to tensor<8192xf32>
  return %7, %8 : tensor<8192xf32>, tensor<8192xf32>
}

// -----

// A smaller output rides along in the 2-D tile of a larger one. The matrix
// decides the rows of 64; the 64-element row is one such row, padded out to
// the 128 the grid covers, so the padding again masks it to what it has.
// CHECK-LABEL: func.func @map_2d_outputs_of_different_sizes
// CHECK-SAME: rock.grid_size = 8 : i32
// CHECK-SAME: rowsPerBlock = 32, colsPerBlock = 32
// CHECK-DAG: %[[BIG:.*]] = rock.transform %arg3 by {{.*}}Unmerge{128, 64} ["row", "col"]
// CHECK-DAG: %[[ROW:.*]] = rock.transform %arg2 by {{.*}}Unmerge{1, 64} ["row", "col"]
// CHECK-DAG: %[[SMALL:.*]] = rock.transform %[[ROW]] by {{.*}}Pad{0, 127, 0, 0}{{.*}} : tensor<1x64xf32> to tensor<128x64xf32>
// CHECK-DAG: rock.store {{.*}} to %[[SMALL]] by set : tensor<128x64xf32> -> tensor<64xf32> to tensor<128x64xf32>
// CHECK-DAG: rock.store {{.*}} to %[[BIG]] by set : tensor<128x64xf32> -> tensor<8192xf32> to tensor<128x64xf32>
#sizes2d_0 = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 128 + d1)> by [<Unmerge{64, 128} ["exp0", "exp1"] at [0, 1] -> ["dim0"] at [0]>] bounds = [64, 128] -> [8192]>
#sizes2d_1 = #rock.transform_map<affine_map<(d0, d1) -> (d1)> by [<Unmerge{64} ["exp1"] at [1] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 64] -> [64]>
#sizes2d_2 = #rock.transform_map<affine_map<(d0, d1) -> (0, d1)> by [<Broadcast{1} ["dim0"] at [0] -> ["dim0"] at [0]>, <PassThrough ["dim1"] at [1] -> ["dim1"] at [1]>] bounds = [128, 64] -> [1, 64]>
#sizes2d_3 = #rock.transform_map<affine_map<(d0) -> (d0 floordiv 64, d0 mod 64)> by [<Merge{128, 64} ["dim0"] at [0] -> ["col0", "col1"] at [0, 1]>] bounds = [8192] -> [128, 64]>
#sizes2d_4 = #rock.transform_map<affine_map<(d0, d1) -> (d1, d0)> by [<PassThrough ["dim1", "dim0"] at [0, 1] -> ["dim1", "dim0"] at [1, 0]>] bounds = [128, 64] -> [64, 128]>

func.func @map_2d_outputs_of_different_sizes(%arg0: tensor<64xf32>, %arg1: tensor<8192xf32>, %arg2: tensor<64xf32>, %arg3: tensor<8192xf32>) -> (tensor<64xf32>, tensor<8192xf32>) attributes {rock.arch = "gfx942", rock.kernel, rock.nongemm} {
  %0 = rock.transform %arg1 by #sizes2d_0 : tensor<8192xf32> to tensor<64x128xf32>
  %1 = rock.transform %arg0 by #sizes2d_1 : tensor<64xf32> to tensor<1x64xf32>
  %2 = rock.transform %1 by #sizes2d_2 : tensor<1x64xf32> to tensor<128x64xf32>
  %3 = rock.transform %2 by #sizes2d_3 : tensor<128x64xf32> to tensor<8192xf32>
  %4 = math.absf %3 : tensor<8192xf32>
  %5 = math.absf %arg0 : tensor<64xf32>
  %6 = rock.transform %0 by #sizes2d_4 : tensor<64x128xf32> to tensor<128x64xf32>
  %7 = rock.transform %6 by #sizes2d_3 : tensor<128x64xf32> to tensor<8192xf32>
  %8 = arith.addf %4, %7 : tensor<8192xf32>
  %9 = rock.store %5 to %arg2 by set : tensor<64xf32> -> tensor<64xf32> to tensor<64xf32>
  %10 = rock.store %8 to %arg3 by set : tensor<8192xf32> -> tensor<8192xf32> to tensor<8192xf32>
  return %9, %10 : tensor<64xf32>, tensor<8192xf32>
}
