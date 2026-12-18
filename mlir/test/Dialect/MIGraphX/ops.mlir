// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: rocmlir-opt %s | FileCheck %s
// RUN: rocmlir-opt %s | rocmlir-opt | FileCheck %s
// RUN: rocmlir-opt -mlir-print-op-generic %s | rocmlir-opt | FileCheck %s

// CHECK-LABEL: func.func @migraphx_dot
// CHECK-NEXT: migraphx.dot 
func.func @migraphx_dot(%arg0: !migraphx.shaped<1x16x512xf4E2M1FN, 8192x512x1>, %arg1: !migraphx.shaped<1x512x16xf4E2M1FN, 8192x16x1>) -> !migraphx.shaped<1x16x16xf32, 256x16x1>  {
  %0 = migraphx.dot %arg0, %arg1 : <1x16x512xf4E2M1FN, 8192x512x1>, <1x512x16xf4E2M1FN, 8192x16x1> -> <1x16x16xf32, 256x16x1>
  return %0 : !migraphx.shaped<1x16x16xf32, 256x16x1>
}



// CHECK-LABEL: func.func @migraphx_quant_dot_scaled
// CHECK-NEXT: migraphx.quant_dot
func.func @migraphx_quant_dot_scaled(%arg0: !migraphx.shaped<1x16x512xf4E2M1FN, 8192x512x1>, %arg1: !migraphx.shaped<1x512x16xf4E2M1FN, 8192x16x1>, %arg2: !migraphx.shaped<1x16x512xf8E8M0FNU, 8192x512x1>, %arg3: !migraphx.shaped<1x512x16xf8E8M0FNU, 8192x16x1>) -> !migraphx.shaped<1x16x16xf32, 256x16x1>  {
 %0 = migraphx.quant_dot
      %arg0 scaled by %arg2,
      %arg1 scaled by %arg3
    : !migraphx.shaped<1x16x512xf4E2M1FN, 8192x512x1> scaled by
      !migraphx.shaped<1x16x512xf8E8M0FNU, 8192x512x1>,
      !migraphx.shaped<1x512x16xf4E2M1FN, 8192x16x1> scaled by
      !migraphx.shaped<1x512x16xf8E8M0FNU, 8192x16x1>
    -> !migraphx.shaped<1x16x16xf32, 256x16x1>
  return %0 : !migraphx.shaped<1x16x16xf32, 256x16x1>
}

// fp8 data with f32 scales times fp4 data with f8E4M3FN scales, in blocks of 16
// CHECK-LABEL: func.func @migraphx_quant_dot_scaled_mixed
// CHECK-NEXT: migraphx.quant_dot
// CHECK-SAME: {block_size = 16 : i64}
func.func @migraphx_quant_dot_scaled_mixed(%arg0: !migraphx.shaped<1x16x512xf8E4M3FN, 8192x512x1>, %arg1: !migraphx.shaped<1x512x16xf4E2M1FN, 8192x16x1>, %arg2: !migraphx.shaped<1x16x512xf32, 8192x512x1>, %arg3: !migraphx.shaped<1x512x16xf8E4M3FN, 8192x16x1>) -> !migraphx.shaped<1x16x16xf32, 256x16x1>  {
 %0 = migraphx.quant_dot
      %arg0 scaled by %arg2,
      %arg1 scaled by %arg3 {block_size = 16 : i64}
    : !migraphx.shaped<1x16x512xf8E4M3FN, 8192x512x1> scaled by
      !migraphx.shaped<1x16x512xf32, 8192x512x1>,
      !migraphx.shaped<1x512x16xf4E2M1FN, 8192x16x1> scaled by
      !migraphx.shaped<1x512x16xf8E4M3FN, 8192x16x1>
    -> !migraphx.shaped<1x16x16xf32, 256x16x1>
  return %0 : !migraphx.shaped<1x16x16xf32, 256x16x1>
}

// ---- migraphx.max ----

// CHECK-LABEL: func.func @migraphx_max
// CHECK-NEXT: migraphx.max
func.func @migraphx_max(%arg0: !migraphx.shaped<4x8xf32, 8x1>, %arg1: !migraphx.shaped<4x8xf32, 0x1>) -> !migraphx.shaped<4x8xf32, 8x1> {
  %0 = migraphx.max %arg0, %arg1 : <4x8xf32, 8x1>, <4x8xf32, 0x1> -> <4x8xf32, 8x1>
  return %0 : !migraphx.shaped<4x8xf32, 8x1>
}

// ---- migraphx.slice ----

// CHECK-LABEL: func.func @migraphx_slice_single_axis
// CHECK-NEXT: migraphx.slice
func.func @migraphx_slice_single_axis(%arg0: !migraphx.shaped<10x10xf32, 10x1>) -> !migraphx.shaped<4x10xf32, 10x1> {
  %0 = migraphx.slice %arg0 {axes = [0], starts = [2], ends = [6]} : <10x10xf32, 10x1> -> <4x10xf32, 10x1>
  return %0 : !migraphx.shaped<4x10xf32, 10x1>
}

// CHECK-LABEL: func.func @migraphx_slice_multi_axis
// CHECK-NEXT: migraphx.slice
func.func @migraphx_slice_multi_axis(%arg0: !migraphx.shaped<2x10x10xf32, 100x10x1>) -> !migraphx.shaped<2x3x6xf32, 100x10x1> {
  %0 = migraphx.slice %arg0 {axes = [2, 1], starts = [4, 1], ends = [10, 4]} : <2x10x10xf32, 100x10x1> -> <2x3x6xf32, 100x10x1>
  return %0 : !migraphx.shaped<2x3x6xf32, 100x10x1>
}

// CHECK-LABEL: func.func @migraphx_slice_full_extent
// CHECK-NEXT: migraphx.slice
func.func @migraphx_slice_full_extent(%arg0: !migraphx.shaped<10x10xf32, 10x1>) -> !migraphx.shaped<10x10xf32, 10x1> {
  %0 = migraphx.slice %arg0 {axes = [1], starts = [0], ends = [10]} : <10x10xf32, 10x1> -> <10x10xf32, 10x1>
  return %0 : !migraphx.shaped<10x10xf32, 10x1>
}

// CHECK-LABEL: func.func @migraphx_max_unit_zero_stride
// CHECK-NEXT: migraphx.max
func.func @migraphx_max_unit_zero_stride(%arg0: !migraphx.shaped<1xf32, 0>, %arg1: !migraphx.shaped<1xf32, 0>) -> !migraphx.shaped<1xf32, 0> {
  %0 = migraphx.max %arg0, %arg1 : <1xf32, 0>, <1xf32, 0> -> <1xf32, 0>
  return %0 : !migraphx.shaped<1xf32, 0>
}
