// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Cache modifier of the loads of a map in rock-lower-nongemm-to-blockwise.
//
// An input is streamed (CacheModifier cs) only when no other workgroup reads
// the cache lines a tile loads: it has to read each element once and be
// contiguous over the whole tile. A broadcast input rereads memory, and a
// transposed one makes the tile 2-D, whose rows are runs too short to keep
// neighbouring workgroups off each other's lines, so neither is streamed.

// RUN: rocmlir-opt -split-input-file -rock-lower-nongemm-to-blockwise=arch=gfx942 -mlir-print-local-scope %s | FileCheck %s

#unflat = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 64 + d1)> by [<Unmerge{64, 64} ["row", "col"] at [0, 1] -> ["flat"] at [0]>] bounds = [64, 64] -> [4096]>
#swap = #rock.transform_map<affine_map<(d0, d1) -> (d1, d0)> by [<PassThrough ["col", "row"] at [0, 1] -> ["col", "row"] at [1, 0]>] bounds = [64, 64] -> [64, 64]>
#flat = #rock.transform_map<affine_map<(d0) -> (d0 floordiv 64, d0 mod 64)> by [<Merge{64, 64} ["flat"] at [0] -> ["row", "col"] at [0, 1]>] bounds = [4096] -> [64, 64]>

// CHECK-LABEL: func.func @transposed_input_is_not_streamed
// CHECK: rock.load_marker {{.*}}{cacheModifier = #rock<CacheModifier none>} : tensor<64x64xf32> -> tensor<32x32xf32>
func.func @transposed_input_is_not_streamed(%arg0: tensor<4096xf32>, %dest: tensor<4096xf32>) -> tensor<4096xf32>
    attributes {rock.kernel, rock.nongemm} {
  %a = rock.transform %arg0 by #unflat : tensor<4096xf32> to tensor<64x64xf32>
  %t = rock.transform %a by #swap : tensor<64x64xf32> to tensor<64x64xf32>
  %f = rock.transform %t by #flat : tensor<64x64xf32> to tensor<4096xf32>
  %0 = math.absf %f : tensor<4096xf32>
  %1 = rock.store %0 to %dest by set : tensor<4096xf32> -> tensor<4096xf32> to tensor<4096xf32>
  return %1 : tensor<4096xf32>
}

// -----

#row_in = #rock.transform_map<affine_map<(d0, d1) -> (d1)> by [<Unmerge{64} ["col"] at [1] -> ["flat"] at [0]>, <AddDim{1} ["unit"] at [0] -> [] at []>] bounds = [1, 64] -> [64]>
#spread = #rock.transform_map<affine_map<(d0, d1) -> (0, d1)> by [<Broadcast{1} ["row"] at [0] -> ["row"] at [0]>, <PassThrough ["col"] at [1] -> ["col"] at [1]>] bounds = [64, 64] -> [1, 64]>
#flat = #rock.transform_map<affine_map<(d0) -> (d0 floordiv 64, d0 mod 64)> by [<Merge{64, 64} ["flat"] at [0] -> ["row", "col"] at [0, 1]>] bounds = [4096] -> [64, 64]>

// CHECK-LABEL: func.func @broadcast_input_is_not_streamed
// CHECK: rock.load_marker {{.*}}{cacheModifier = #rock<CacheModifier none>} : tensor<4096xf32> -> tensor<1024xf32>
func.func @broadcast_input_is_not_streamed(%arg0: tensor<64xf32>, %dest: tensor<4096xf32>) -> tensor<4096xf32>
    attributes {rock.kernel, rock.nongemm} {
  %r = rock.transform %arg0 by #row_in : tensor<64xf32> to tensor<1x64xf32>
  %b = rock.transform %r by #spread : tensor<1x64xf32> to tensor<64x64xf32>
  %f = rock.transform %b by #flat : tensor<64x64xf32> to tensor<4096xf32>
  %0 = math.absf %f : tensor<4096xf32>
  %1 = rock.store %0 to %dest by set : tensor<4096xf32> -> tensor<4096xf32> to tensor<4096xf32>
  return %1 : tensor<4096xf32>
}

// -----

#unflat = #rock.transform_map<affine_map<(d0, d1) -> (d0 * 64 + d1)> by [<Unmerge{64, 64} ["row", "col"] at [0, 1] -> ["flat"] at [0]>] bounds = [64, 64] -> [4096]>
#flat = #rock.transform_map<affine_map<(d0) -> (d0 floordiv 64, d0 mod 64)> by [<Merge{64, 64} ["flat"] at [0] -> ["row", "col"] at [0, 1]>] bounds = [4096] -> [64, 64]>

// A reshape there and back moves nothing, so the input is still contiguous.
// CHECK-LABEL: func.func @contiguous_input_is_streamed
// CHECK: rock.load_marker {{.*}}{cacheModifier = #rock<CacheModifier cs>} : tensor<4096xf32> -> tensor<1024xf32>
func.func @contiguous_input_is_streamed(%arg0: tensor<4096xf32>, %dest: tensor<4096xf32>) -> tensor<4096xf32>
    attributes {rock.kernel, rock.nongemm} {
  %a = rock.transform %arg0 by #unflat : tensor<4096xf32> to tensor<64x64xf32>
  %f = rock.transform %a by #flat : tensor<64x64xf32> to tensor<4096xf32>
  %0 = math.absf %f : tensor<4096xf32>
  %1 = rock.store %0 to %dest by set : tensor<4096xf32> -> tensor<4096xf32> to tensor<4096xf32>
  return %1 : tensor<4096xf32>
}

// -----

// Padding the last tile out does not make the argument any less contiguous.
// CHECK-LABEL: func.func @padded_argument_is_streamed
// CHECK: rock.load_marker {{.*}}{cacheModifier = #rock<CacheModifier cs>} : tensor<4096xf32> -> tensor<1024xf32>
func.func @padded_argument_is_streamed(%arg0: tensor<4000xf32>, %dest: tensor<4000xf32>) -> tensor<4000xf32>
    attributes {rock.kernel, rock.nongemm} {
  %0 = math.absf %arg0 : tensor<4000xf32>
  %1 = rock.store %0 to %dest by set : tensor<4000xf32> -> tensor<4000xf32> to tensor<4000xf32>
  return %1 : tensor<4000xf32>
}
