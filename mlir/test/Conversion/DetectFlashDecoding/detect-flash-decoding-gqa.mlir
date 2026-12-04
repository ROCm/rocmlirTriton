// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// GQA + flash decoding, as tosa-to-rock leaves it (see
// TosaToRock/tosa-to-rock-attention-gqa-splitkv.mlir). 4 q heads, 2 kv heads,
// kv length 8 split into 2 chunks:
//   Q:   group 8 = 1 * 4 heads * 2 splits     (broadcast 1 -> 2 at dim 2)
//   K/V: group 4 = 1 * 2 kv heads * 2 splits  (repeat already dropped)
// K/V's group merge is {batch, num_heads, splitKV}, so splitKV = 2 is found from
// Q, K and V, and taking it back out gives Q 4 x 1 x 4 and K/V with all 8 positions.

// REQUIRES: asserts
// RUN: rocmlir-opt --rock-detect-flash-decoding --debug-only=rock-detect-flash-decoding %s 2>&1 | FileCheck %s --check-prefix=CHECK-DEBUG
// RUN: rocmlir-opt --rock-detect-flash-decoding -verify-diagnostics %s | FileCheck %s --check-prefix=CHECK-IR

// CHECK-DEBUG: Q: Found 5D Broadcast at dim 2, splitKV = 2
// CHECK-DEBUG: K: Found Merge{1, 2, 2}, splitKV = 2
// CHECK-DEBUG: V: Found Merge{1, 2, 2}, splitKV = 2
// CHECK-DEBUG: Flash decoding detected: splitKV = 2, dimensionality = 5D

// CHECK-IR-LABEL: func.func @mlir_attention_gqa_splitkv(
// CHECK-IR: rock.attention{
// CHECK-IR-NEXT: qk = %{{.*}} * %{{.*}} : tensor<4x1x4xf16>, tensor<2x4x8xf16>
// CHECK-IR-NEXT: lastValidKVIndex = (%{{.*}} : tensor<4xi32>)
// CHECK-IR: softmax(qk) * %{{.*}} : tensor<2x8x4xf16>
// CHECK-IR: numHeadsKV = 2 : i32, numHeadsQ = 4 : i32, preSoftmaxHasSplitKVTransforms = true
// CHECK-IR-SAME: splitKV = 2 : i32
module {
  func.func @mlir_attention_gqa_splitkv(%arg0: tensor<24xf16>, %arg1: tensor<64xf16>, %arg2: tensor<64xf16>, %arg3: tensor<1xi32>) -> (tensor<32xf16>, tensor<8xf32>) attributes {rock.arch = "gfx942", rock.kernel = "mixr", rock.num_cu = 304 : i64} {
    %0 = tosa.const  values(dense<5.000000e-01> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
    %1 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %2 = rock.transform %arg0 by <affine_map<(d0, d1, d2, d3) -> (d1 * 4 + d3)> by [<Unmerge{6, 4} ["exp1", "exp3"] at [1, 3] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>, <AddDim{1} ["unit2"] at [2] -> [] at []>] bounds = [1, 6, 1, 4] -> [24]> : tensor<24xf16> to tensor<1x6x1x4xf16>
    %3 = rock.transform %arg2 by <affine_map<(d0, d1, d2, d3, d4, d5) -> (((d1 * 2 + d3) * 4 + d4) * 4 + d5)> by [<Unmerge{2, 2, 4, 4} ["exp1", "exp3", "exp4", "exp5"] at [1, 3, 4, 5] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>, <AddDim{1} ["unit2"] at [2] -> [] at []>] bounds = [1, 2, 1, 2, 4, 4] -> [64]> : tensor<64xf16> to tensor<1x2x1x2x4x4xf16>
    %4 = rock.transform %3 by <affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d5, d4)> by [<PassThrough ["dim0", "dim1", "dim2", "dim3", "dim5", "dim4"] at [0, 1, 2, 3, 4, 5] -> ["dim0", "dim1", "dim2", "dim3", "dim5", "dim4"] at [0, 1, 2, 3, 5, 4]>] bounds = [1, 2, 1, 2, 4, 4] -> [1, 2, 1, 2, 4, 4]> : tensor<1x2x1x2x4x4xf16> to tensor<1x2x1x2x4x4xf16>
    %5 = rock.transform %4 by <affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, 0, d3, d4, d5)> by [<PassThrough ["dim0"] at [0] -> ["dim0"] at [0]>, <PassThrough ["dim1"] at [1] -> ["dim1"] at [1]>, <Broadcast{1} ["dim2"] at [2] -> ["dim2"] at [2]>, <PassThrough ["dim3"] at [3] -> ["dim3"] at [3]>, <PassThrough ["dim4"] at [4] -> ["dim4"] at [4]>, <PassThrough ["dim5"] at [5] -> ["dim5"] at [5]>] bounds = [1, 2, 2, 2, 4, 4] -> [1, 2, 1, 2, 4, 4]> : tensor<1x2x1x2x4x4xf16> to tensor<1x2x2x2x4x4xf16>
    %6 = rock.transform %arg1 by <affine_map<(d0, d1, d2, d3, d4, d5) -> (((d1 * 2 + d3) * 4 + d4) * 4 + d5)> by [<Unmerge{2, 2, 4, 4} ["exp1", "exp3", "exp4", "exp5"] at [1, 3, 4, 5] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>, <AddDim{1} ["unit2"] at [2] -> [] at []>] bounds = [1, 2, 1, 2, 4, 4] -> [64]> : tensor<64xf16> to tensor<1x2x1x2x4x4xf16>
    %7 = rock.transform %6 by <affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, 0, d3, d4, d5)> by [<PassThrough ["dim0"] at [0] -> ["dim0"] at [0]>, <PassThrough ["dim1"] at [1] -> ["dim1"] at [1]>, <Broadcast{1} ["dim2"] at [2] -> ["dim2"] at [2]>, <PassThrough ["dim3"] at [3] -> ["dim3"] at [3]>, <PassThrough ["dim4"] at [4] -> ["dim4"] at [4]>, <PassThrough ["dim5"] at [5] -> ["dim5"] at [5]>] bounds = [1, 2, 2, 2, 4, 4] -> [1, 2, 1, 2, 4, 4]> : tensor<1x2x1x2x4x4xf16> to tensor<1x2x2x2x4x4xf16>
    %8 = rock.transform %2 by <affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)> by [<Slice{0, 1, 0, 4, 0, 1, 0, 4} ["dim0_sliced", "dim1_sliced", "dim2_sliced", "dim3_sliced"] at [0, 1, 2, 3] -> ["dim0", "dim1", "dim2", "dim3"] at [0, 1, 2, 3]>] bounds = [1, 4, 1, 4] -> [1, 6, 1, 4]> : tensor<1x6x1x4xf16> to tensor<1x4x1x4xf16>
    %9 = rock.transform %8 by <affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4)> by [<PassThrough ["dim0"] at [0] -> ["dim0"] at [0]>, <PassThrough ["dim1"] at [1] -> ["dim1"] at [1]>, <Unmerge{1} ["exp3"] at [3] -> ["dim2"] at [2]>, <PassThrough ["dim3"] at [4] -> ["dim3"] at [3]>, <AddDim{1} ["unit2"] at [2] -> [] at []>] bounds = [1, 4, 1, 1, 4] -> [1, 4, 1, 4]> : tensor<1x4x1x4xf16> to tensor<1x4x1x1x4xf16>
    %10 = rock.transform %9 by <affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, 0, d3, d4)> by [<PassThrough ["dim0"] at [0] -> ["dim0"] at [0]>, <PassThrough ["dim1"] at [1] -> ["dim1"] at [1]>, <Broadcast{1} ["dim2"] at [2] -> ["dim2"] at [2]>, <PassThrough ["dim3"] at [3] -> ["dim3"] at [3]>, <PassThrough ["dim4"] at [4] -> ["dim4"] at [4]>] bounds = [1, 4, 2, 1, 4] -> [1, 4, 1, 1, 4]> : tensor<1x4x1x1x4xf16> to tensor<1x4x2x1x4xf16>
    %11 = rock.transform %10 by <affine_map<(d0, d1, d2) -> (0, d0 floordiv 2, d0 mod 2, d1, d2)> by [<Merge{1, 4, 2} ["dim0"] at [0] -> ["col0", "col1", "col2"] at [0, 1, 2]>, <PassThrough ["dim1"] at [1] -> ["dim1"] at [3]>, <PassThrough ["dim2"] at [2] -> ["dim2"] at [4]>] bounds = [8, 1, 4] -> [1, 4, 2, 1, 4]> : tensor<1x4x2x1x4xf16> to tensor<8x1x4xf16>
    %12 = rock.transform %5 by <affine_map<(d0, d1, d2) -> (0, d0 floordiv 4, (d0 mod 4) floordiv 2, d0 mod 2, d1, d2)> by [<Merge{1, 2, 2, 2} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>, <PassThrough ["dim1"] at [1] -> ["dim1"] at [4]>, <PassThrough ["dim2"] at [2] -> ["dim2"] at [5]>] bounds = [8, 4, 4] -> [1, 2, 2, 2, 4, 4]> : tensor<1x2x2x2x4x4xf16> to tensor<8x4x4xf16>
    %13 = rock.transform %7 by <affine_map<(d0, d1, d2) -> (0, d0 floordiv 4, (d0 mod 4) floordiv 2, d0 mod 2, d1, d2)> by [<Merge{1, 2, 2, 2} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3"] at [0, 1, 2, 3]>, <PassThrough ["dim1"] at [1] -> ["dim1"] at [4]>, <PassThrough ["dim2"] at [2] -> ["dim2"] at [5]>] bounds = [8, 4, 4] -> [1, 2, 2, 2, 4, 4]> : tensor<1x2x2x2x4x4xf16> to tensor<8x4x4xf16>
    %14 = rock.transform %arg3 by <affine_map<(d0, d1) -> (d1)> by [<Unmerge{1} ["exp1"] at [1] -> ["dim0"] at [0]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 1] -> [1]> : tensor<1xi32> to tensor<1x1xi32>
    %15 = rock.transform %14 by <affine_map<(d0, d1) -> (d0, 0)> by [<PassThrough ["dim0"] at [0] -> ["dim0"] at [0]>, <Broadcast{1} ["dim1"] at [1] -> ["dim1"] at [1]>] bounds = [1, 8] -> [1, 1]> : tensor<1x1xi32> to tensor<1x8xi32>
    %16 = rock.transform %15 by <affine_map<(d0) -> (0, d0)> by [<Merge{1, 8} ["dim0"] at [0] -> ["col0", "col1"] at [0, 1]>] bounds = [8] -> [1, 8]> : tensor<1x8xi32> to tensor<8xi32>
    %17 = rock.transform %12 by <affine_map<(d0, d1, d2, d3, d4, d5) -> (((d0 * 2 + d1) * 2 + d2) * 2 + d3, d4, d5)> by [<Unmerge{1, 2, 2, 2} ["batch", "num_heads", "repeat", "splitKV"] at [0, 1, 2, 3] -> ["group"] at [0]>, <PassThrough ["dim0", "dim1"] at [4, 5] -> ["dim0", "dim1"] at [1, 2]>] bounds = [1, 2, 2, 2, 4, 4] -> [8, 4, 4]> : tensor<8x4x4xf16> to tensor<1x2x2x2x4x4xf16>
    %18 = rock.transform %17 by <affine_map<(d0, d1, d2) -> (0, d0 floordiv 2, 0, d0 mod 2, d1, d2)> by [<ConstDim{0, 2} [] at [] -> ["repeat"] at [2]>, <Merge{1, 2, 2} ["group"] at [0] -> ["batch", "num_heads", "splitKV"] at [0, 1, 3]>, <PassThrough ["dim0", "dim1"] at [1, 2] -> ["dim0", "dim1"] at [4, 5]>] bounds = [4, 4, 4] -> [1, 2, 2, 2, 4, 4]> : tensor<1x2x2x2x4x4xf16> to tensor<4x4x4xf16>
    %19 = rock.transform %13 by <affine_map<(d0, d1, d2, d3, d4, d5) -> (((d0 * 2 + d1) * 2 + d2) * 2 + d3, d4, d5)> by [<Unmerge{1, 2, 2, 2} ["batch", "num_heads", "repeat", "splitKV"] at [0, 1, 2, 3] -> ["group"] at [0]>, <PassThrough ["dim0", "dim1"] at [4, 5] -> ["dim0", "dim1"] at [1, 2]>] bounds = [1, 2, 2, 2, 4, 4] -> [8, 4, 4]> : tensor<8x4x4xf16> to tensor<1x2x2x2x4x4xf16>
    %20 = rock.transform %19 by <affine_map<(d0, d1, d2) -> (0, d0 floordiv 2, 0, d0 mod 2, d1, d2)> by [<ConstDim{0, 2} [] at [] -> ["repeat"] at [2]>, <Merge{1, 2, 2} ["group"] at [0] -> ["batch", "num_heads", "splitKV"] at [0, 1, 3]>, <PassThrough ["dim0", "dim1"] at [1, 2] -> ["dim0", "dim1"] at [4, 5]>] bounds = [4, 4, 4] -> [1, 2, 2, 2, 4, 4]> : tensor<1x2x2x2x4x4xf16> to tensor<4x4x4xf16>
    %result, %lse = rock.attention{
     qk = %11 * %18 : tensor<8x1x4xf16>, tensor<4x4x4xf16>
     lastValidKVIndex = (%16 : tensor<8xi32>)
     qk = elementwise {
    ^bb0(%arg4: tensor<8x1x4xf16>):
      %24 = rock.transform %arg4 by <affine_map<(d0, d1, d2, d3, d4) -> (d1 * 2 + d2, d3, d4)> by [<Unmerge{4, 2} ["exp1", "exp2"] at [1, 2] -> ["dim0"] at [0]>, <PassThrough ["dim1"] at [3] -> ["dim1"] at [1]>, <PassThrough ["dim2"] at [4] -> ["dim2"] at [2]>, <AddDim{1} ["unit0"] at [0] -> [] at []>] bounds = [1, 4, 2, 1, 4] -> [8, 1, 4]> : tensor<8x1x4xf16> to tensor<1x4x2x1x4xf16>
      %25 = tosa.cast %24 input_unsigned(false) : (tensor<1x4x2x1x4xf16>) -> tensor<1x4x2x1x4xf32>
      %26 = tosa.mul %25, %0, %1 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
      rock.yield %26 : tensor<1x4x2x1x4xf32>
    }
     softmax(qk) * %20 : tensor<4x4x4xf16>
    } {numHeadsKV = 2 : i32, numHeadsQ = 4 : i32, softmaxType = f32, splitKV = 1 : i32} -> tensor<8x1x4xf16>, tensor<8x1xf32>
    %21 = rock.transform %lse by <affine_map<(d0, d1, d2, d3, d4) -> (d1 * 2 + d2, d4)> by [<Unmerge{4, 2} ["exp1", "exp2"] at [1, 2] -> ["dim0"] at [0]>, <Unmerge{1} ["exp4"] at [4] -> ["dim1"] at [1]>, <AddDim{1} ["unit0"] at [0] -> [] at []>, <AddDim{1} ["unit3"] at [3] -> [] at []>] bounds = [1, 4, 2, 1, 1] -> [8, 1]> : tensor<8x1xf32> to tensor<1x4x2x1x1xf32>
    %22 = rock.transform %21 by <affine_map<(d0) -> (0, d0 floordiv 2, d0 mod 2, 0, 0)> by [<Merge{1, 4, 2, 1, 1} ["dim0"] at [0] -> ["col0", "col1", "col2", "col3", "col4"] at [0, 1, 2, 3, 4]>] bounds = [8] -> [1, 4, 2, 1, 1]> : tensor<1x4x2x1x1xf32> to tensor<8xf32>
    %23 = rock.transform %result by <affine_map<(d0) -> (d0 floordiv 4, 0, d0 mod 4)> by [<Merge{8, 1, 4} ["dim0"] at [0] -> ["col0", "col1", "col2"] at [0, 1, 2]>] bounds = [32] -> [8, 1, 4]> : tensor<8x1x4xf16> to tensor<32xf16>
    return %23, %22 : tensor<32xf16>, tensor<8xf32>
  }
}
