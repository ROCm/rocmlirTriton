// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// GQA + flash decoding (splitKV). 4 q heads, 2 kv heads (repeat 2), kv length 8
// split into 2 chunks of 4. MIGraphX folds batch, heads, repeat and splitKV into
// the group dimension of K/V:
//   K/V: 1 x 2 x 2 x 2 x D x N -> group = 1 * 2 * 2 * 2 = 8
// tosa-to-rock should still see GQA: drop the repeat (read index 0 only) and keep
// splitKV last in the group so rock-detect-flash-decoding can take it back out.

// RUN: sed s/##TOKEN_ARCH##/%arch/g %s | rocmlir-opt --tosa-to-rock --split-input-file -verify-diagnostics -o - | FileCheck %s

// group 8 -> batch x num_heads x repeat x splitKV
// CHECK: #[[$UNMERGE:transform_map[0-9]*]] = #rock.transform_map<{{.*}}<Unmerge{1, 2, 2, 2} ["batch", "num_heads", "repeat", "splitKV"] at [0, 1, 2, 3] -> ["group"] at [0]>
// Drop repeat, merge back with splitKV last
// CHECK: #[[$DROP:transform_map[0-9]*]] = #rock.transform_map<{{.*}}<ConstDim{0, 2} [] at [] -> ["repeat"] at [2]>, <Merge{1, 2, 2} ["group"] at [0] -> ["batch", "num_heads", "splitKV"] at [0, 1, 3]>
// CHECK-LABEL: func.func @mlir_attention_gqa_splitkv(
// CHECK: %[[K_UNMERGED:.*]] = rock.transform %{{.*}} by #[[$UNMERGE]] : tensor<8x4x4xf16> to tensor<1x2x2x2x4x4xf16>
// CHECK: %[[K:.*]] = rock.transform %[[K_UNMERGED]] by #[[$DROP]] : tensor<1x2x2x2x4x4xf16> to tensor<4x4x4xf16>
// CHECK: %[[V_UNMERGED:.*]] = rock.transform %{{.*}} by #[[$UNMERGE]] : tensor<8x4x4xf16> to tensor<1x2x2x2x4x4xf16>
// CHECK: %[[V:.*]] = rock.transform %[[V_UNMERGED]] by #[[$DROP]] : tensor<1x2x2x2x4x4xf16> to tensor<4x4x4xf16>
// CHECK: rock.attention{
// CHECK-NEXT: qk = %{{.*}} * %[[K]] : tensor<8x1x4xf16>, tensor<4x4x4xf16>
// CHECK: lastValidKVIndex
// CHECK: softmax(qk) * %[[V]] : tensor<4x4x4xf16>
// splitKV stays 1 here, rock-detect-flash-decoding sets it
// CHECK: numHeadsKV = 2 : i32, numHeadsQ = 4 : i32
// CHECK-SAME: splitKV = 1 : i32
func.func @mlir_attention_gqa_splitkv(%arg0: tensor<24xf16>, %arg1: tensor<64xf16>, %arg2: tensor<64xf16>, %arg3: tensor<1xi32>) -> (tensor<32xf16>, tensor<8xf32>) attributes {rock.arch = "##TOKEN_ARCH##", rock.kernel = "mixr", rock.num_cu = 304 : i64} {
  %0 = tosa.const_shape  values(dense<[1, 6, 1, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2, 3]] output_shape [1, 6, 1, 4] : tensor<24xf16> into tensor<1x6x1x4xf16>
  %1 = tosa.const_shape  values(dense<[1, 2, 8, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded_0 = tensor.expand_shape %arg1 [[0, 1, 2, 3]] output_shape [1, 2, 8, 4] : tensor<64xf16> into tensor<1x2x8x4xf16>
  %2 = tosa.const_shape  values(dense<[1, 2, 8, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded_1 = tensor.expand_shape %arg2 [[0, 1, 2, 3]] output_shape [1, 2, 8, 4] : tensor<64xf16> into tensor<1x2x8x4xf16>
  %3 = tosa.const  values(dense<[0, 1, 2, 3, 4, 5, 6, 7]> : tensor<8xi32>) : () -> tensor<8xi32>
  %4 = tosa.const  values(dense<0xFF800000> : tensor<1xf32>) : () -> tensor<1xf32>
  %5 = tosa.const  values(dense<5.000000e-01> : tensor<1xf32>) : () -> tensor<1xf32>
  %6 = tosa.const_shape  values(dense<[1, 2, 1, 2, 4, 4]> : tensor<6xindex>) : () -> !tosa.shape<6>
  %expanded_2 = tensor.expand_shape %arg2 [[0, 1, 2, 3, 4, 5]] output_shape [1, 2, 1, 2, 4, 4] : tensor<64xf16> into tensor<1x2x1x2x4x4xf16>
  %7 = tosa.transpose %expanded_2 perms([0, 1, 2, 3, 5, 4]) : (tensor<1x2x1x2x4x4xf16>) -> tensor<1x2x1x2x4x4xf16>
  %8 = tosa.const  values(dense<1.000000e+00> : tensor<1x2x2x2x4x4xf16>) : () -> tensor<1x2x2x2x4x4xf16>
  %9 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %10 = tosa.mul %7, %8, %9 : (tensor<1x2x1x2x4x4xf16>, tensor<1x2x2x2x4x4xf16>, tensor<1xi8>) -> tensor<1x2x2x2x4x4xf16>
  %11 = tosa.const_shape  values(dense<[1, 4, 2, 4, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %collapsed = tensor.collapse_shape %10 [[0], [1, 2], [3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<1x4x2x4x4xf16>
  %12 = tosa.const_shape  values(dense<[1, 2, 1, 2, 4, 4]> : tensor<6xindex>) : () -> !tosa.shape<6>
  %expanded_3 = tensor.expand_shape %arg1 [[0, 1, 2, 3, 4, 5]] output_shape [1, 2, 1, 2, 4, 4] : tensor<64xf16> into tensor<1x2x1x2x4x4xf16>
  %13 = tosa.const  values(dense<1.000000e+00> : tensor<1x2x2x2x4x4xf16>) : () -> tensor<1x2x2x2x4x4xf16>
  %14 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %15 = tosa.mul %expanded_3, %13, %14 : (tensor<1x2x1x2x4x4xf16>, tensor<1x2x2x2x4x4xf16>, tensor<1xi8>) -> tensor<1x2x2x2x4x4xf16>
  %16 = tosa.const_shape  values(dense<[1, 4, 2, 4, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %collapsed_4 = tensor.collapse_shape %15 [[0], [1, 2], [3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<1x4x2x4x4xf16>
  %extracted_slice = tensor.extract_slice %expanded[0, 0, 0, 0] [1, 4, 1, 4] [1, 1, 1, 1] : tensor<1x6x1x4xf16> to tensor<1x4x1x4xf16>
  %17 = tosa.const_shape  values(dense<[1, 4, 1, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_5 = tensor.expand_shape %extracted_slice [[0], [1], [2, 3], [4]] output_shape [1, 4, 1, 1, 4] : tensor<1x4x1x4xf16> into tensor<1x4x1x1x4xf16>
  %18 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x2x1x4xf16>) : () -> tensor<1x4x2x1x4xf16>
  %19 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %20 = tosa.mul %expanded_5, %18, %19 : (tensor<1x4x1x1x4xf16>, tensor<1x4x2x1x4xf16>, tensor<1xi8>) -> tensor<1x4x2x1x4xf16>
  %21 = tosa.const_shape  values(dense<[8, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_6 = tensor.collapse_shape %20 [[0, 1, 2], [3], [4]] : tensor<1x4x2x1x4xf16> into tensor<8x1x4xf16>
  %22 = tosa.const_shape  values(dense<[8, 4, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_7 = tensor.collapse_shape %10 [[0, 1, 2, 3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<8x4x4xf16>
  %23 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %24 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %25 = tosa.matmul %collapsed_6, %collapsed_7, %23, %24 {acc_type = f32} : (tensor<8x1x4xf16>, tensor<8x4x4xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<8x1x4xf16>
  %26 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_8 = tensor.expand_shape %25 [[0, 1, 2], [3], [4]] output_shape [1, 4, 2, 1, 4] : tensor<8x1x4xf16> into tensor<1x4x2x1x4xf16>
  %27 = tosa.cast %expanded_8 input_unsigned(false) : (tensor<1x4x2x1x4xf16>) -> tensor<1x4x2x1x4xf32>
  %28 = tosa.const  values(dense<5.000000e-01> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %29 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %30 = tosa.mul %27, %28, %29 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %31 = tosa.const  values(dense<1> : tensor<8xi32>) : () -> tensor<8xi32>
  %32 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %33 = tosa.mul %arg3, %31, %32 : (tensor<1xi32>, tensor<8xi32>, tensor<1xi8>) -> tensor<8xi32>
  %34 = tosa.greater %3, %33 : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi1>
  %35 = tosa.cast %34 input_unsigned(false) : (tensor<8xi1>) -> tensor<8xi32>
  %36 = tosa.cast %35 input_unsigned(false) : (tensor<8xi32>) -> tensor<8xi8>
  %37 = tosa.const_shape  values(dense<[2, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %expanded_9 = tensor.expand_shape %36 [[0, 1]] output_shape [2, 4] : tensor<8xi8> into tensor<2x4xi8>
  %38 = tosa.const_shape  values(dense<[2, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %expanded_10 = tensor.expand_shape %36 [[0, 1, 2]] output_shape [2, 1, 4] : tensor<8xi8> into tensor<2x1x4xi8>
  %39 = tosa.const_shape  values(dense<[1, 1, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_11 = tensor.expand_shape %36 [[0, 1, 2, 3, 4]] output_shape [1, 1, 2, 1, 4] : tensor<8xi8> into tensor<1x1x2x1x4xi8>
  %40 = tosa.const  values(dense<1> : tensor<1x4x2x1x4xi8>) : () -> tensor<1x4x2x1x4xi8>
  %41 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %42 = tosa.mul %expanded_11, %40, %41 : (tensor<1x1x2x1x4xi8>, tensor<1x4x2x1x4xi8>, tensor<1xi8>) -> tensor<1x4x2x1x4xi8>
  %43 = tosa.const  values(dense<0xFF800000> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %44 = tosa.cast %42 input_unsigned(false) : (tensor<1x4x2x1x4xi8>) -> tensor<1x4x2x1x4xi1>
  %45 = tosa.select %44, %43, %30 : (tensor<1x4x2x1x4xi1>, tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %46 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %47 = tosa.reduce_max %45 axis(4) : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x1xf32>
  %48 = tosa.const_shape  values(dense<[1, 4, 2, 1, 1]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %49 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %50 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %51 = tosa.mul %47, %49, %50 : (tensor<1x4x2x1x1xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %52 = tosa.sub %45, %51 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %53 = tosa.exp %52 : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %54 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %55 = tosa.reduce_sum %53 axis(4) : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x1xf32>
  %56 = tosa.const_shape  values(dense<[1, 4, 2, 1, 1]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %57 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %58 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %59 = tosa.mul %55, %57, %58 : (tensor<1x4x2x1x1xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %60 = tosa.reciprocal %59 : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %61 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %62 = tosa.mul %53, %60, %61 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %63 = tosa.cast %62 input_unsigned(false) : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf16>
  %64 = tosa.const_shape  values(dense<[8, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_12 = tensor.collapse_shape %63 [[0, 1, 2], [3], [4]] : tensor<1x4x2x1x4xf16> into tensor<8x1x4xf16>
  %65 = tosa.const_shape  values(dense<[8, 4, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_13 = tensor.collapse_shape %15 [[0, 1, 2, 3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<8x4x4xf16>
  %66 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %67 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %68 = tosa.matmul %collapsed_12, %collapsed_13, %66, %67 {acc_type = f32} : (tensor<8x1x4xf16>, tensor<8x4x4xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<8x1x4xf16>
  %69 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_14 = tensor.expand_shape %68 [[0, 1, 2], [3], [4]] output_shape [1, 4, 2, 1, 4] : tensor<8x1x4xf16> into tensor<1x4x2x1x4xf16>
  %70 = tosa.const_shape  values(dense<32> : tensor<1xindex>) : () -> !tosa.shape<1>
  %collapsed_15 = tensor.collapse_shape %68 [[0, 1, 2]] : tensor<8x1x4xf16> into tensor<32xf16>
  %71 = tosa.log %55 : (tensor<1x4x2x1x1xf32>) -> tensor<1x4x2x1x1xf32>
  %72 = tosa.add %47, %71 : (tensor<1x4x2x1x1xf32>, tensor<1x4x2x1x1xf32>) -> tensor<1x4x2x1x1xf32>
  %73 = tosa.const_shape  values(dense<8> : tensor<1xindex>) : () -> !tosa.shape<1>
  %collapsed_16 = tensor.collapse_shape %72 [[0, 1, 2, 3, 4]] : tensor<1x4x2x1x1xf32> into tensor<8xf32>
  return %collapsed_15, %collapsed_16 : tensor<32xf16>, tensor<8xf32>
}

// -----

// Same graph without the LSE output. rock-detect-flash-decoding needs the LSE, so
// it won't take splitKV back out of the group, and GQA would map q heads to the
// wrong chunks. So this has to fall back to non-GQA: K/V keep the repeat.
// CHECK-LABEL: func.func @mlir_attention_gqa_splitkv_no_lse(
// CHECK-NOT: "repeat"
// CHECK: rock.attention{
// CHECK-NEXT: qk = %{{.*}} * %{{.*}} : tensor<8x1x4xf16>, tensor<8x4x4xf16>
// The KV bound is peeled tentatively and its select is kept (marked) in the body.
// rock-detect-flash-decoding drops the bound again because it can't remove this
// split (see Conversion/DetectFlashDecoding/tentative-kv-peel-fallback.mlir).
// CHECK: lastValidKVIndex
// CHECK: tosa.select {{.*}}rock.kv_mask_select
// CHECK: softmax(qk) * %{{.*}} : tensor<8x4x4xf16>
// CHECK: numHeadsKV = 1 : i32, numHeadsQ = 1 : i32
func.func @mlir_attention_gqa_splitkv_no_lse(%arg0: tensor<24xf16>, %arg1: tensor<64xf16>, %arg2: tensor<64xf16>, %arg3: tensor<1xi32>) -> tensor<32xf16> attributes {rock.arch = "##TOKEN_ARCH##", rock.kernel = "mixr", rock.num_cu = 304 : i64} {
  %0 = tosa.const_shape  values(dense<[1, 6, 1, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2, 3]] output_shape [1, 6, 1, 4] : tensor<24xf16> into tensor<1x6x1x4xf16>
  %1 = tosa.const_shape  values(dense<[1, 2, 8, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded_0 = tensor.expand_shape %arg1 [[0, 1, 2, 3]] output_shape [1, 2, 8, 4] : tensor<64xf16> into tensor<1x2x8x4xf16>
  %2 = tosa.const_shape  values(dense<[1, 2, 8, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded_1 = tensor.expand_shape %arg2 [[0, 1, 2, 3]] output_shape [1, 2, 8, 4] : tensor<64xf16> into tensor<1x2x8x4xf16>
  %3 = tosa.const  values(dense<[0, 1, 2, 3, 4, 5, 6, 7]> : tensor<8xi32>) : () -> tensor<8xi32>
  %4 = tosa.const  values(dense<0xFF800000> : tensor<1xf32>) : () -> tensor<1xf32>
  %5 = tosa.const  values(dense<5.000000e-01> : tensor<1xf32>) : () -> tensor<1xf32>
  %6 = tosa.const_shape  values(dense<[1, 2, 1, 2, 4, 4]> : tensor<6xindex>) : () -> !tosa.shape<6>
  %expanded_2 = tensor.expand_shape %arg2 [[0, 1, 2, 3, 4, 5]] output_shape [1, 2, 1, 2, 4, 4] : tensor<64xf16> into tensor<1x2x1x2x4x4xf16>
  %7 = tosa.transpose %expanded_2 perms([0, 1, 2, 3, 5, 4]) : (tensor<1x2x1x2x4x4xf16>) -> tensor<1x2x1x2x4x4xf16>
  %8 = tosa.const  values(dense<1.000000e+00> : tensor<1x2x2x2x4x4xf16>) : () -> tensor<1x2x2x2x4x4xf16>
  %9 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %10 = tosa.mul %7, %8, %9 : (tensor<1x2x1x2x4x4xf16>, tensor<1x2x2x2x4x4xf16>, tensor<1xi8>) -> tensor<1x2x2x2x4x4xf16>
  %11 = tosa.const_shape  values(dense<[1, 4, 2, 4, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %collapsed = tensor.collapse_shape %10 [[0], [1, 2], [3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<1x4x2x4x4xf16>
  %12 = tosa.const_shape  values(dense<[1, 2, 1, 2, 4, 4]> : tensor<6xindex>) : () -> !tosa.shape<6>
  %expanded_3 = tensor.expand_shape %arg1 [[0, 1, 2, 3, 4, 5]] output_shape [1, 2, 1, 2, 4, 4] : tensor<64xf16> into tensor<1x2x1x2x4x4xf16>
  %13 = tosa.const  values(dense<1.000000e+00> : tensor<1x2x2x2x4x4xf16>) : () -> tensor<1x2x2x2x4x4xf16>
  %14 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %15 = tosa.mul %expanded_3, %13, %14 : (tensor<1x2x1x2x4x4xf16>, tensor<1x2x2x2x4x4xf16>, tensor<1xi8>) -> tensor<1x2x2x2x4x4xf16>
  %16 = tosa.const_shape  values(dense<[1, 4, 2, 4, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %collapsed_4 = tensor.collapse_shape %15 [[0], [1, 2], [3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<1x4x2x4x4xf16>
  %extracted_slice = tensor.extract_slice %expanded[0, 0, 0, 0] [1, 4, 1, 4] [1, 1, 1, 1] : tensor<1x6x1x4xf16> to tensor<1x4x1x4xf16>
  %17 = tosa.const_shape  values(dense<[1, 4, 1, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_5 = tensor.expand_shape %extracted_slice [[0], [1], [2, 3], [4]] output_shape [1, 4, 1, 1, 4] : tensor<1x4x1x4xf16> into tensor<1x4x1x1x4xf16>
  %18 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x2x1x4xf16>) : () -> tensor<1x4x2x1x4xf16>
  %19 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %20 = tosa.mul %expanded_5, %18, %19 : (tensor<1x4x1x1x4xf16>, tensor<1x4x2x1x4xf16>, tensor<1xi8>) -> tensor<1x4x2x1x4xf16>
  %21 = tosa.const_shape  values(dense<[8, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_6 = tensor.collapse_shape %20 [[0, 1, 2], [3], [4]] : tensor<1x4x2x1x4xf16> into tensor<8x1x4xf16>
  %22 = tosa.const_shape  values(dense<[8, 4, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_7 = tensor.collapse_shape %10 [[0, 1, 2, 3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<8x4x4xf16>
  %23 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %24 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %25 = tosa.matmul %collapsed_6, %collapsed_7, %23, %24 {acc_type = f32} : (tensor<8x1x4xf16>, tensor<8x4x4xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<8x1x4xf16>
  %26 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_8 = tensor.expand_shape %25 [[0, 1, 2], [3], [4]] output_shape [1, 4, 2, 1, 4] : tensor<8x1x4xf16> into tensor<1x4x2x1x4xf16>
  %27 = tosa.cast %expanded_8 input_unsigned(false) : (tensor<1x4x2x1x4xf16>) -> tensor<1x4x2x1x4xf32>
  %28 = tosa.const  values(dense<5.000000e-01> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %29 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %30 = tosa.mul %27, %28, %29 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %31 = tosa.const  values(dense<1> : tensor<8xi32>) : () -> tensor<8xi32>
  %32 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %33 = tosa.mul %arg3, %31, %32 : (tensor<1xi32>, tensor<8xi32>, tensor<1xi8>) -> tensor<8xi32>
  %34 = tosa.greater %3, %33 : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi1>
  %35 = tosa.cast %34 input_unsigned(false) : (tensor<8xi1>) -> tensor<8xi32>
  %36 = tosa.cast %35 input_unsigned(false) : (tensor<8xi32>) -> tensor<8xi8>
  %37 = tosa.const_shape  values(dense<[2, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %expanded_9 = tensor.expand_shape %36 [[0, 1]] output_shape [2, 4] : tensor<8xi8> into tensor<2x4xi8>
  %38 = tosa.const_shape  values(dense<[2, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %expanded_10 = tensor.expand_shape %36 [[0, 1, 2]] output_shape [2, 1, 4] : tensor<8xi8> into tensor<2x1x4xi8>
  %39 = tosa.const_shape  values(dense<[1, 1, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_11 = tensor.expand_shape %36 [[0, 1, 2, 3, 4]] output_shape [1, 1, 2, 1, 4] : tensor<8xi8> into tensor<1x1x2x1x4xi8>
  %40 = tosa.const  values(dense<1> : tensor<1x4x2x1x4xi8>) : () -> tensor<1x4x2x1x4xi8>
  %41 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %42 = tosa.mul %expanded_11, %40, %41 : (tensor<1x1x2x1x4xi8>, tensor<1x4x2x1x4xi8>, tensor<1xi8>) -> tensor<1x4x2x1x4xi8>
  %43 = tosa.const  values(dense<0xFF800000> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %44 = tosa.cast %42 input_unsigned(false) : (tensor<1x4x2x1x4xi8>) -> tensor<1x4x2x1x4xi1>
  %45 = tosa.select %44, %43, %30 : (tensor<1x4x2x1x4xi1>, tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %46 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %47 = tosa.reduce_max %45 axis(4) : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x1xf32>
  %48 = tosa.const_shape  values(dense<[1, 4, 2, 1, 1]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %49 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %50 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %51 = tosa.mul %47, %49, %50 : (tensor<1x4x2x1x1xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %52 = tosa.sub %45, %51 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %53 = tosa.exp %52 : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %54 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %55 = tosa.reduce_sum %53 axis(4) : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x1xf32>
  %56 = tosa.const_shape  values(dense<[1, 4, 2, 1, 1]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %57 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %58 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %59 = tosa.mul %55, %57, %58 : (tensor<1x4x2x1x1xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %60 = tosa.reciprocal %59 : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %61 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %62 = tosa.mul %53, %60, %61 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %63 = tosa.cast %62 input_unsigned(false) : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf16>
  %64 = tosa.const_shape  values(dense<[8, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_12 = tensor.collapse_shape %63 [[0, 1, 2], [3], [4]] : tensor<1x4x2x1x4xf16> into tensor<8x1x4xf16>
  %65 = tosa.const_shape  values(dense<[8, 4, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_13 = tensor.collapse_shape %15 [[0, 1, 2, 3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<8x4x4xf16>
  %66 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %67 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %68 = tosa.matmul %collapsed_12, %collapsed_13, %66, %67 {acc_type = f32} : (tensor<8x1x4xf16>, tensor<8x4x4xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<8x1x4xf16>
  %69 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_14 = tensor.expand_shape %68 [[0, 1, 2], [3], [4]] output_shape [1, 4, 2, 1, 4] : tensor<8x1x4xf16> into tensor<1x4x2x1x4xf16>
  %70 = tosa.const_shape  values(dense<32> : tensor<1xindex>) : () -> !tosa.shape<1>
  %collapsed_15 = tensor.collapse_shape %68 [[0, 1, 2]] : tensor<8x1x4xf16> into tensor<32xf16>
  return %collapsed_15 : tensor<32xf16>
}

// -----

// Same graph with Q concatenated over splitKV instead of broadcast. Each chunk
// gets real Q data, so rock-detect-flash-decoding has no broadcast to read
// splitKV from. Fall back to non-GQA.
// CHECK-LABEL: func.func @mlir_attention_gqa_splitkv_q_not_broadcast(
// CHECK-NOT: "repeat"
// CHECK: rock.attention{
// CHECK-NEXT: qk = %{{.*}} * %{{.*}} : tensor<8x1x4xf16>, tensor<8x4x4xf16>
// The KV bound is peeled tentatively and its select is kept (marked) in the body.
// rock-detect-flash-decoding drops the bound again because it can't remove this
// split (see Conversion/DetectFlashDecoding/tentative-kv-peel-fallback.mlir).
// CHECK: lastValidKVIndex
// CHECK: tosa.select {{.*}}rock.kv_mask_select
// CHECK: numHeadsKV = 1 : i32, numHeadsQ = 1 : i32
func.func @mlir_attention_gqa_splitkv_q_not_broadcast(%arg0: tensor<24xf16>, %arg1: tensor<64xf16>, %arg2: tensor<64xf16>, %arg3: tensor<1xi32>) -> (tensor<32xf16>, tensor<8xf32>) attributes {rock.arch = "##TOKEN_ARCH##", rock.kernel = "mixr", rock.num_cu = 304 : i64} {
  %0 = tosa.const_shape  values(dense<[1, 6, 1, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2, 3]] output_shape [1, 6, 1, 4] : tensor<24xf16> into tensor<1x6x1x4xf16>
  %1 = tosa.const_shape  values(dense<[1, 2, 8, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded_0 = tensor.expand_shape %arg1 [[0, 1, 2, 3]] output_shape [1, 2, 8, 4] : tensor<64xf16> into tensor<1x2x8x4xf16>
  %2 = tosa.const_shape  values(dense<[1, 2, 8, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded_1 = tensor.expand_shape %arg2 [[0, 1, 2, 3]] output_shape [1, 2, 8, 4] : tensor<64xf16> into tensor<1x2x8x4xf16>
  %3 = tosa.const  values(dense<[0, 1, 2, 3, 4, 5, 6, 7]> : tensor<8xi32>) : () -> tensor<8xi32>
  %4 = tosa.const  values(dense<0xFF800000> : tensor<1xf32>) : () -> tensor<1xf32>
  %5 = tosa.const  values(dense<5.000000e-01> : tensor<1xf32>) : () -> tensor<1xf32>
  %6 = tosa.const_shape  values(dense<[1, 2, 1, 2, 4, 4]> : tensor<6xindex>) : () -> !tosa.shape<6>
  %expanded_2 = tensor.expand_shape %arg2 [[0, 1, 2, 3, 4, 5]] output_shape [1, 2, 1, 2, 4, 4] : tensor<64xf16> into tensor<1x2x1x2x4x4xf16>
  %7 = tosa.transpose %expanded_2 perms([0, 1, 2, 3, 5, 4]) : (tensor<1x2x1x2x4x4xf16>) -> tensor<1x2x1x2x4x4xf16>
  %8 = tosa.const  values(dense<1.000000e+00> : tensor<1x2x2x2x4x4xf16>) : () -> tensor<1x2x2x2x4x4xf16>
  %9 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %10 = tosa.mul %7, %8, %9 : (tensor<1x2x1x2x4x4xf16>, tensor<1x2x2x2x4x4xf16>, tensor<1xi8>) -> tensor<1x2x2x2x4x4xf16>
  %11 = tosa.const_shape  values(dense<[1, 4, 2, 4, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %collapsed = tensor.collapse_shape %10 [[0], [1, 2], [3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<1x4x2x4x4xf16>
  %12 = tosa.const_shape  values(dense<[1, 2, 1, 2, 4, 4]> : tensor<6xindex>) : () -> !tosa.shape<6>
  %expanded_3 = tensor.expand_shape %arg1 [[0, 1, 2, 3, 4, 5]] output_shape [1, 2, 1, 2, 4, 4] : tensor<64xf16> into tensor<1x2x1x2x4x4xf16>
  %13 = tosa.const  values(dense<1.000000e+00> : tensor<1x2x2x2x4x4xf16>) : () -> tensor<1x2x2x2x4x4xf16>
  %14 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %15 = tosa.mul %expanded_3, %13, %14 : (tensor<1x2x1x2x4x4xf16>, tensor<1x2x2x2x4x4xf16>, tensor<1xi8>) -> tensor<1x2x2x2x4x4xf16>
  %16 = tosa.const_shape  values(dense<[1, 4, 2, 4, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %collapsed_4 = tensor.collapse_shape %15 [[0], [1, 2], [3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<1x4x2x4x4xf16>
  %extracted_slice = tensor.extract_slice %expanded[0, 0, 0, 0] [1, 4, 1, 4] [1, 1, 1, 1] : tensor<1x6x1x4xf16> to tensor<1x4x1x4xf16>
  %17 = tosa.const_shape  values(dense<[1, 4, 1, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_5 = tensor.expand_shape %extracted_slice [[0], [1], [2, 3], [4]] output_shape [1, 4, 1, 1, 4] : tensor<1x4x1x4xf16> into tensor<1x4x1x1x4xf16>
  %18 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x2x1x4xf16>) : () -> tensor<1x4x2x1x4xf16>
  %19 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %20 = tosa.concat %expanded_5, %expanded_5 axis(2) : (tensor<1x4x1x1x4xf16>, tensor<1x4x1x1x4xf16>) -> tensor<1x4x2x1x4xf16>
  %21 = tosa.const_shape  values(dense<[8, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_6 = tensor.collapse_shape %20 [[0, 1, 2], [3], [4]] : tensor<1x4x2x1x4xf16> into tensor<8x1x4xf16>
  %22 = tosa.const_shape  values(dense<[8, 4, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_7 = tensor.collapse_shape %10 [[0, 1, 2, 3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<8x4x4xf16>
  %23 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %24 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %25 = tosa.matmul %collapsed_6, %collapsed_7, %23, %24 {acc_type = f32} : (tensor<8x1x4xf16>, tensor<8x4x4xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<8x1x4xf16>
  %26 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_8 = tensor.expand_shape %25 [[0, 1, 2], [3], [4]] output_shape [1, 4, 2, 1, 4] : tensor<8x1x4xf16> into tensor<1x4x2x1x4xf16>
  %27 = tosa.cast %expanded_8 input_unsigned(false) : (tensor<1x4x2x1x4xf16>) -> tensor<1x4x2x1x4xf32>
  %28 = tosa.const  values(dense<5.000000e-01> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %29 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %30 = tosa.mul %27, %28, %29 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %31 = tosa.const  values(dense<1> : tensor<8xi32>) : () -> tensor<8xi32>
  %32 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %33 = tosa.mul %arg3, %31, %32 : (tensor<1xi32>, tensor<8xi32>, tensor<1xi8>) -> tensor<8xi32>
  %34 = tosa.greater %3, %33 : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi1>
  %35 = tosa.cast %34 input_unsigned(false) : (tensor<8xi1>) -> tensor<8xi32>
  %36 = tosa.cast %35 input_unsigned(false) : (tensor<8xi32>) -> tensor<8xi8>
  %37 = tosa.const_shape  values(dense<[2, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %expanded_9 = tensor.expand_shape %36 [[0, 1]] output_shape [2, 4] : tensor<8xi8> into tensor<2x4xi8>
  %38 = tosa.const_shape  values(dense<[2, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %expanded_10 = tensor.expand_shape %36 [[0, 1, 2]] output_shape [2, 1, 4] : tensor<8xi8> into tensor<2x1x4xi8>
  %39 = tosa.const_shape  values(dense<[1, 1, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_11 = tensor.expand_shape %36 [[0, 1, 2, 3, 4]] output_shape [1, 1, 2, 1, 4] : tensor<8xi8> into tensor<1x1x2x1x4xi8>
  %40 = tosa.const  values(dense<1> : tensor<1x4x2x1x4xi8>) : () -> tensor<1x4x2x1x4xi8>
  %41 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %42 = tosa.mul %expanded_11, %40, %41 : (tensor<1x1x2x1x4xi8>, tensor<1x4x2x1x4xi8>, tensor<1xi8>) -> tensor<1x4x2x1x4xi8>
  %43 = tosa.const  values(dense<0xFF800000> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %44 = tosa.cast %42 input_unsigned(false) : (tensor<1x4x2x1x4xi8>) -> tensor<1x4x2x1x4xi1>
  %45 = tosa.select %44, %43, %30 : (tensor<1x4x2x1x4xi1>, tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %46 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %47 = tosa.reduce_max %45 axis(4) : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x1xf32>
  %48 = tosa.const_shape  values(dense<[1, 4, 2, 1, 1]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %49 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %50 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %51 = tosa.mul %47, %49, %50 : (tensor<1x4x2x1x1xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %52 = tosa.sub %45, %51 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %53 = tosa.exp %52 : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %54 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %55 = tosa.reduce_sum %53 axis(4) : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x1xf32>
  %56 = tosa.const_shape  values(dense<[1, 4, 2, 1, 1]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %57 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %58 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %59 = tosa.mul %55, %57, %58 : (tensor<1x4x2x1x1xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %60 = tosa.reciprocal %59 : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %61 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %62 = tosa.mul %53, %60, %61 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %63 = tosa.cast %62 input_unsigned(false) : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf16>
  %64 = tosa.const_shape  values(dense<[8, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_12 = tensor.collapse_shape %63 [[0, 1, 2], [3], [4]] : tensor<1x4x2x1x4xf16> into tensor<8x1x4xf16>
  %65 = tosa.const_shape  values(dense<[8, 4, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_13 = tensor.collapse_shape %15 [[0, 1, 2, 3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<8x4x4xf16>
  %66 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %67 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %68 = tosa.matmul %collapsed_12, %collapsed_13, %66, %67 {acc_type = f32} : (tensor<8x1x4xf16>, tensor<8x4x4xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<8x1x4xf16>
  %69 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_14 = tensor.expand_shape %68 [[0, 1, 2], [3], [4]] output_shape [1, 4, 2, 1, 4] : tensor<8x1x4xf16> into tensor<1x4x2x1x4xf16>
  %70 = tosa.const_shape  values(dense<32> : tensor<1xindex>) : () -> !tosa.shape<1>
  %collapsed_15 = tensor.collapse_shape %68 [[0, 1, 2]] : tensor<8x1x4xf16> into tensor<32xf16>
  %71 = tosa.log %55 : (tensor<1x4x2x1x1xf32>) -> tensor<1x4x2x1x1xf32>
  %72 = tosa.add %47, %71 : (tensor<1x4x2x1x1xf32>, tensor<1x4x2x1x1xf32>) -> tensor<1x4x2x1x1xf32>
  %73 = tosa.const_shape  values(dense<8> : tensor<1xindex>) : () -> !tosa.shape<1>
  %collapsed_16 = tensor.collapse_shape %72 [[0, 1, 2, 3, 4]] : tensor<1x4x2x1x1xf32> into tensor<8xf32>
  return %collapsed_15, %collapsed_16 : tensor<32xf16>, tensor<8xf32>
}

// -----

// Same graph with Q multiplied by 2 instead of 1 over splitKV. That's not a
// broadcast either, so fall back to non-GQA.
// CHECK-LABEL: func.func @mlir_attention_gqa_splitkv_q_scaled(
// CHECK-NOT: "repeat"
// CHECK: rock.attention{
// CHECK-NEXT: qk = %{{.*}} * %{{.*}} : tensor<8x1x4xf16>, tensor<8x4x4xf16>
// The KV bound is peeled tentatively and its select is kept (marked) in the body.
// rock-detect-flash-decoding drops the bound again because it can't remove this
// split (see Conversion/DetectFlashDecoding/tentative-kv-peel-fallback.mlir).
// CHECK: lastValidKVIndex
// CHECK: tosa.select {{.*}}rock.kv_mask_select
// CHECK: numHeadsKV = 1 : i32, numHeadsQ = 1 : i32
func.func @mlir_attention_gqa_splitkv_q_scaled(%arg0: tensor<24xf16>, %arg1: tensor<64xf16>, %arg2: tensor<64xf16>, %arg3: tensor<1xi32>) -> (tensor<32xf16>, tensor<8xf32>) attributes {rock.arch = "##TOKEN_ARCH##", rock.kernel = "mixr", rock.num_cu = 304 : i64} {
  %0 = tosa.const_shape  values(dense<[1, 6, 1, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2, 3]] output_shape [1, 6, 1, 4] : tensor<24xf16> into tensor<1x6x1x4xf16>
  %1 = tosa.const_shape  values(dense<[1, 2, 8, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded_0 = tensor.expand_shape %arg1 [[0, 1, 2, 3]] output_shape [1, 2, 8, 4] : tensor<64xf16> into tensor<1x2x8x4xf16>
  %2 = tosa.const_shape  values(dense<[1, 2, 8, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded_1 = tensor.expand_shape %arg2 [[0, 1, 2, 3]] output_shape [1, 2, 8, 4] : tensor<64xf16> into tensor<1x2x8x4xf16>
  %3 = tosa.const  values(dense<[0, 1, 2, 3, 4, 5, 6, 7]> : tensor<8xi32>) : () -> tensor<8xi32>
  %4 = tosa.const  values(dense<0xFF800000> : tensor<1xf32>) : () -> tensor<1xf32>
  %5 = tosa.const  values(dense<5.000000e-01> : tensor<1xf32>) : () -> tensor<1xf32>
  %6 = tosa.const_shape  values(dense<[1, 2, 1, 2, 4, 4]> : tensor<6xindex>) : () -> !tosa.shape<6>
  %expanded_2 = tensor.expand_shape %arg2 [[0, 1, 2, 3, 4, 5]] output_shape [1, 2, 1, 2, 4, 4] : tensor<64xf16> into tensor<1x2x1x2x4x4xf16>
  %7 = tosa.transpose %expanded_2 perms([0, 1, 2, 3, 5, 4]) : (tensor<1x2x1x2x4x4xf16>) -> tensor<1x2x1x2x4x4xf16>
  %8 = tosa.const  values(dense<1.000000e+00> : tensor<1x2x2x2x4x4xf16>) : () -> tensor<1x2x2x2x4x4xf16>
  %9 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %10 = tosa.mul %7, %8, %9 : (tensor<1x2x1x2x4x4xf16>, tensor<1x2x2x2x4x4xf16>, tensor<1xi8>) -> tensor<1x2x2x2x4x4xf16>
  %11 = tosa.const_shape  values(dense<[1, 4, 2, 4, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %collapsed = tensor.collapse_shape %10 [[0], [1, 2], [3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<1x4x2x4x4xf16>
  %12 = tosa.const_shape  values(dense<[1, 2, 1, 2, 4, 4]> : tensor<6xindex>) : () -> !tosa.shape<6>
  %expanded_3 = tensor.expand_shape %arg1 [[0, 1, 2, 3, 4, 5]] output_shape [1, 2, 1, 2, 4, 4] : tensor<64xf16> into tensor<1x2x1x2x4x4xf16>
  %13 = tosa.const  values(dense<1.000000e+00> : tensor<1x2x2x2x4x4xf16>) : () -> tensor<1x2x2x2x4x4xf16>
  %14 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %15 = tosa.mul %expanded_3, %13, %14 : (tensor<1x2x1x2x4x4xf16>, tensor<1x2x2x2x4x4xf16>, tensor<1xi8>) -> tensor<1x2x2x2x4x4xf16>
  %16 = tosa.const_shape  values(dense<[1, 4, 2, 4, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %collapsed_4 = tensor.collapse_shape %15 [[0], [1, 2], [3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<1x4x2x4x4xf16>
  %extracted_slice = tensor.extract_slice %expanded[0, 0, 0, 0] [1, 4, 1, 4] [1, 1, 1, 1] : tensor<1x6x1x4xf16> to tensor<1x4x1x4xf16>
  %17 = tosa.const_shape  values(dense<[1, 4, 1, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_5 = tensor.expand_shape %extracted_slice [[0], [1], [2, 3], [4]] output_shape [1, 4, 1, 1, 4] : tensor<1x4x1x4xf16> into tensor<1x4x1x1x4xf16>
  %18 = tosa.const  values(dense<2.000000e+00> : tensor<1x4x2x1x4xf16>) : () -> tensor<1x4x2x1x4xf16>
  %19 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %20 = tosa.mul %expanded_5, %18, %19 : (tensor<1x4x1x1x4xf16>, tensor<1x4x2x1x4xf16>, tensor<1xi8>) -> tensor<1x4x2x1x4xf16>
  %21 = tosa.const_shape  values(dense<[8, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_6 = tensor.collapse_shape %20 [[0, 1, 2], [3], [4]] : tensor<1x4x2x1x4xf16> into tensor<8x1x4xf16>
  %22 = tosa.const_shape  values(dense<[8, 4, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_7 = tensor.collapse_shape %10 [[0, 1, 2, 3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<8x4x4xf16>
  %23 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %24 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %25 = tosa.matmul %collapsed_6, %collapsed_7, %23, %24 {acc_type = f32} : (tensor<8x1x4xf16>, tensor<8x4x4xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<8x1x4xf16>
  %26 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_8 = tensor.expand_shape %25 [[0, 1, 2], [3], [4]] output_shape [1, 4, 2, 1, 4] : tensor<8x1x4xf16> into tensor<1x4x2x1x4xf16>
  %27 = tosa.cast %expanded_8 input_unsigned(false) : (tensor<1x4x2x1x4xf16>) -> tensor<1x4x2x1x4xf32>
  %28 = tosa.const  values(dense<5.000000e-01> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %29 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %30 = tosa.mul %27, %28, %29 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %31 = tosa.const  values(dense<1> : tensor<8xi32>) : () -> tensor<8xi32>
  %32 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %33 = tosa.mul %arg3, %31, %32 : (tensor<1xi32>, tensor<8xi32>, tensor<1xi8>) -> tensor<8xi32>
  %34 = tosa.greater %3, %33 : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi1>
  %35 = tosa.cast %34 input_unsigned(false) : (tensor<8xi1>) -> tensor<8xi32>
  %36 = tosa.cast %35 input_unsigned(false) : (tensor<8xi32>) -> tensor<8xi8>
  %37 = tosa.const_shape  values(dense<[2, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %expanded_9 = tensor.expand_shape %36 [[0, 1]] output_shape [2, 4] : tensor<8xi8> into tensor<2x4xi8>
  %38 = tosa.const_shape  values(dense<[2, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %expanded_10 = tensor.expand_shape %36 [[0, 1, 2]] output_shape [2, 1, 4] : tensor<8xi8> into tensor<2x1x4xi8>
  %39 = tosa.const_shape  values(dense<[1, 1, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_11 = tensor.expand_shape %36 [[0, 1, 2, 3, 4]] output_shape [1, 1, 2, 1, 4] : tensor<8xi8> into tensor<1x1x2x1x4xi8>
  %40 = tosa.const  values(dense<1> : tensor<1x4x2x1x4xi8>) : () -> tensor<1x4x2x1x4xi8>
  %41 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %42 = tosa.mul %expanded_11, %40, %41 : (tensor<1x1x2x1x4xi8>, tensor<1x4x2x1x4xi8>, tensor<1xi8>) -> tensor<1x4x2x1x4xi8>
  %43 = tosa.const  values(dense<0xFF800000> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %44 = tosa.cast %42 input_unsigned(false) : (tensor<1x4x2x1x4xi8>) -> tensor<1x4x2x1x4xi1>
  %45 = tosa.select %44, %43, %30 : (tensor<1x4x2x1x4xi1>, tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %46 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %47 = tosa.reduce_max %45 axis(4) : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x1xf32>
  %48 = tosa.const_shape  values(dense<[1, 4, 2, 1, 1]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %49 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %50 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %51 = tosa.mul %47, %49, %50 : (tensor<1x4x2x1x1xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %52 = tosa.sub %45, %51 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %53 = tosa.exp %52 : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %54 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %55 = tosa.reduce_sum %53 axis(4) : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x1xf32>
  %56 = tosa.const_shape  values(dense<[1, 4, 2, 1, 1]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %57 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x2x1x4xf32>) : () -> tensor<1x4x2x1x4xf32>
  %58 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %59 = tosa.mul %55, %57, %58 : (tensor<1x4x2x1x1xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %60 = tosa.reciprocal %59 : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf32>
  %61 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %62 = tosa.mul %53, %60, %61 : (tensor<1x4x2x1x4xf32>, tensor<1x4x2x1x4xf32>, tensor<1xi8>) -> tensor<1x4x2x1x4xf32>
  %63 = tosa.cast %62 input_unsigned(false) : (tensor<1x4x2x1x4xf32>) -> tensor<1x4x2x1x4xf16>
  %64 = tosa.const_shape  values(dense<[8, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_12 = tensor.collapse_shape %63 [[0, 1, 2], [3], [4]] : tensor<1x4x2x1x4xf16> into tensor<8x1x4xf16>
  %65 = tosa.const_shape  values(dense<[8, 4, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_13 = tensor.collapse_shape %15 [[0, 1, 2, 3], [4], [5]] : tensor<1x2x2x2x4x4xf16> into tensor<8x4x4xf16>
  %66 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %67 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %68 = tosa.matmul %collapsed_12, %collapsed_13, %66, %67 {acc_type = f32} : (tensor<8x1x4xf16>, tensor<8x4x4xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<8x1x4xf16>
  %69 = tosa.const_shape  values(dense<[1, 4, 2, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_14 = tensor.expand_shape %68 [[0, 1, 2], [3], [4]] output_shape [1, 4, 2, 1, 4] : tensor<8x1x4xf16> into tensor<1x4x2x1x4xf16>
  %70 = tosa.const_shape  values(dense<32> : tensor<1xindex>) : () -> !tosa.shape<1>
  %collapsed_15 = tensor.collapse_shape %68 [[0, 1, 2]] : tensor<8x1x4xf16> into tensor<32xf16>
  %71 = tosa.log %55 : (tensor<1x4x2x1x1xf32>) -> tensor<1x4x2x1x1xf32>
  %72 = tosa.add %47, %71 : (tensor<1x4x2x1x1xf32>, tensor<1x4x2x1x1xf32>) -> tensor<1x4x2x1x1xf32>
  %73 = tosa.const_shape  values(dense<8> : tensor<1xindex>) : () -> !tosa.shape<1>
  %collapsed_16 = tensor.collapse_shape %72 [[0, 1, 2, 3, 4]] : tensor<1x4x2x1x1xf32> into tensor<8xf32>
  return %collapsed_15, %collapsed_16 : tensor<32xf16>, tensor<8xf32>
}

// -----

// kv length 12 split into 3 chunks of 4. rock-detect-flash-decoding only takes
// power of 2 splits, so fall back to non-GQA.
// CHECK-LABEL: func.func @mlir_attention_gqa_splitkv_non_pow2(
// CHECK-NOT: "repeat"
// CHECK: rock.attention{
// CHECK-NEXT: qk = %{{.*}} * %{{.*}} : tensor<12x1x4xf16>, tensor<12x4x4xf16>
// The KV bound is peeled tentatively and its select is kept (marked) in the body.
// rock-detect-flash-decoding drops the bound again because it can't remove this
// split (see Conversion/DetectFlashDecoding/tentative-kv-peel-fallback.mlir).
// CHECK: lastValidKVIndex
// CHECK: tosa.select {{.*}}rock.kv_mask_select
// CHECK: numHeadsKV = 1 : i32, numHeadsQ = 1 : i32
func.func @mlir_attention_gqa_splitkv_non_pow2(%arg0: tensor<24xf16>, %arg1: tensor<96xf16>, %arg2: tensor<96xf16>, %arg3: tensor<1xi32>) -> (tensor<48xf16>, tensor<12xf32>) attributes {rock.arch = "##TOKEN_ARCH##", rock.kernel = "mixr", rock.num_cu = 304 : i64} {
  %0 = tosa.const_shape  values(dense<[1, 6, 1, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2, 3]] output_shape [1, 6, 1, 4] : tensor<24xf16> into tensor<1x6x1x4xf16>
  %1 = tosa.const_shape  values(dense<[1, 2, 12, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded_0 = tensor.expand_shape %arg1 [[0, 1, 2, 3]] output_shape [1, 2, 12, 4] : tensor<96xf16> into tensor<1x2x12x4xf16>
  %2 = tosa.const_shape  values(dense<[1, 2, 12, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %expanded_1 = tensor.expand_shape %arg2 [[0, 1, 2, 3]] output_shape [1, 2, 12, 4] : tensor<96xf16> into tensor<1x2x12x4xf16>
  %3 = tosa.const  values(dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]> : tensor<12xi32>) : () -> tensor<12xi32>
  %4 = tosa.const  values(dense<0xFF800000> : tensor<1xf32>) : () -> tensor<1xf32>
  %5 = tosa.const  values(dense<5.000000e-01> : tensor<1xf32>) : () -> tensor<1xf32>
  %6 = tosa.const_shape  values(dense<[1, 2, 1, 3, 4, 4]> : tensor<6xindex>) : () -> !tosa.shape<6>
  %expanded_2 = tensor.expand_shape %arg2 [[0, 1, 2, 3, 4, 5]] output_shape [1, 2, 1, 3, 4, 4] : tensor<96xf16> into tensor<1x2x1x3x4x4xf16>
  %7 = tosa.transpose %expanded_2 perms([0, 1, 2, 3, 5, 4]) : (tensor<1x2x1x3x4x4xf16>) -> tensor<1x2x1x3x4x4xf16>
  %8 = tosa.const  values(dense<1.000000e+00> : tensor<1x2x2x3x4x4xf16>) : () -> tensor<1x2x2x3x4x4xf16>
  %9 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %10 = tosa.mul %7, %8, %9 : (tensor<1x2x1x3x4x4xf16>, tensor<1x2x2x3x4x4xf16>, tensor<1xi8>) -> tensor<1x2x2x3x4x4xf16>
  %11 = tosa.const_shape  values(dense<[1, 4, 3, 4, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %collapsed = tensor.collapse_shape %10 [[0], [1, 2], [3], [4], [5]] : tensor<1x2x2x3x4x4xf16> into tensor<1x4x3x4x4xf16>
  %12 = tosa.const_shape  values(dense<[1, 2, 1, 3, 4, 4]> : tensor<6xindex>) : () -> !tosa.shape<6>
  %expanded_3 = tensor.expand_shape %arg1 [[0, 1, 2, 3, 4, 5]] output_shape [1, 2, 1, 3, 4, 4] : tensor<96xf16> into tensor<1x2x1x3x4x4xf16>
  %13 = tosa.const  values(dense<1.000000e+00> : tensor<1x2x2x3x4x4xf16>) : () -> tensor<1x2x2x3x4x4xf16>
  %14 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %15 = tosa.mul %expanded_3, %13, %14 : (tensor<1x2x1x3x4x4xf16>, tensor<1x2x2x3x4x4xf16>, tensor<1xi8>) -> tensor<1x2x2x3x4x4xf16>
  %16 = tosa.const_shape  values(dense<[1, 4, 3, 4, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %collapsed_4 = tensor.collapse_shape %15 [[0], [1, 2], [3], [4], [5]] : tensor<1x2x2x3x4x4xf16> into tensor<1x4x3x4x4xf16>
  %extracted_slice = tensor.extract_slice %expanded[0, 0, 0, 0] [1, 4, 1, 4] [1, 1, 1, 1] : tensor<1x6x1x4xf16> to tensor<1x4x1x4xf16>
  %17 = tosa.const_shape  values(dense<[1, 4, 1, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_5 = tensor.expand_shape %extracted_slice [[0], [1], [2, 3], [4]] output_shape [1, 4, 1, 1, 4] : tensor<1x4x1x4xf16> into tensor<1x4x1x1x4xf16>
  %18 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x3x1x4xf16>) : () -> tensor<1x4x3x1x4xf16>
  %19 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %20 = tosa.mul %expanded_5, %18, %19 : (tensor<1x4x1x1x4xf16>, tensor<1x4x3x1x4xf16>, tensor<1xi8>) -> tensor<1x4x3x1x4xf16>
  %21 = tosa.const_shape  values(dense<[12, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_6 = tensor.collapse_shape %20 [[0, 1, 2], [3], [4]] : tensor<1x4x3x1x4xf16> into tensor<12x1x4xf16>
  %22 = tosa.const_shape  values(dense<[12, 4, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_7 = tensor.collapse_shape %10 [[0, 1, 2, 3], [4], [5]] : tensor<1x2x2x3x4x4xf16> into tensor<12x4x4xf16>
  %23 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %24 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %25 = tosa.matmul %collapsed_6, %collapsed_7, %23, %24 {acc_type = f32} : (tensor<12x1x4xf16>, tensor<12x4x4xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<12x1x4xf16>
  %26 = tosa.const_shape  values(dense<[1, 4, 3, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_8 = tensor.expand_shape %25 [[0, 1, 2], [3], [4]] output_shape [1, 4, 3, 1, 4] : tensor<12x1x4xf16> into tensor<1x4x3x1x4xf16>
  %27 = tosa.cast %expanded_8 input_unsigned(false) : (tensor<1x4x3x1x4xf16>) -> tensor<1x4x3x1x4xf32>
  %28 = tosa.const  values(dense<5.000000e-01> : tensor<1x4x3x1x4xf32>) : () -> tensor<1x4x3x1x4xf32>
  %29 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %30 = tosa.mul %27, %28, %29 : (tensor<1x4x3x1x4xf32>, tensor<1x4x3x1x4xf32>, tensor<1xi8>) -> tensor<1x4x3x1x4xf32>
  %31 = tosa.const  values(dense<1> : tensor<12xi32>) : () -> tensor<12xi32>
  %32 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %33 = tosa.mul %arg3, %31, %32 : (tensor<1xi32>, tensor<12xi32>, tensor<1xi8>) -> tensor<12xi32>
  %34 = tosa.greater %3, %33 : (tensor<12xi32>, tensor<12xi32>) -> tensor<12xi1>
  %35 = tosa.cast %34 input_unsigned(false) : (tensor<12xi1>) -> tensor<12xi32>
  %36 = tosa.cast %35 input_unsigned(false) : (tensor<12xi32>) -> tensor<12xi8>
  %37 = tosa.const_shape  values(dense<[3, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %expanded_9 = tensor.expand_shape %36 [[0, 1]] output_shape [3, 4] : tensor<12xi8> into tensor<3x4xi8>
  %38 = tosa.const_shape  values(dense<[3, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %expanded_10 = tensor.expand_shape %36 [[0, 1, 2]] output_shape [3, 1, 4] : tensor<12xi8> into tensor<3x1x4xi8>
  %39 = tosa.const_shape  values(dense<[1, 1, 3, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_11 = tensor.expand_shape %36 [[0, 1, 2, 3, 4]] output_shape [1, 1, 3, 1, 4] : tensor<12xi8> into tensor<1x1x3x1x4xi8>
  %40 = tosa.const  values(dense<1> : tensor<1x4x3x1x4xi8>) : () -> tensor<1x4x3x1x4xi8>
  %41 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %42 = tosa.mul %expanded_11, %40, %41 : (tensor<1x1x3x1x4xi8>, tensor<1x4x3x1x4xi8>, tensor<1xi8>) -> tensor<1x4x3x1x4xi8>
  %43 = tosa.const  values(dense<0xFF800000> : tensor<1x4x3x1x4xf32>) : () -> tensor<1x4x3x1x4xf32>
  %44 = tosa.cast %42 input_unsigned(false) : (tensor<1x4x3x1x4xi8>) -> tensor<1x4x3x1x4xi1>
  %45 = tosa.select %44, %43, %30 : (tensor<1x4x3x1x4xi1>, tensor<1x4x3x1x4xf32>, tensor<1x4x3x1x4xf32>) -> tensor<1x4x3x1x4xf32>
  %46 = tosa.const_shape  values(dense<[1, 4, 3, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %47 = tosa.reduce_max %45 axis(4) : (tensor<1x4x3x1x4xf32>) -> tensor<1x4x3x1x1xf32>
  %48 = tosa.const_shape  values(dense<[1, 4, 3, 1, 1]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %49 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x3x1x4xf32>) : () -> tensor<1x4x3x1x4xf32>
  %50 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %51 = tosa.mul %47, %49, %50 : (tensor<1x4x3x1x1xf32>, tensor<1x4x3x1x4xf32>, tensor<1xi8>) -> tensor<1x4x3x1x4xf32>
  %52 = tosa.sub %45, %51 : (tensor<1x4x3x1x4xf32>, tensor<1x4x3x1x4xf32>) -> tensor<1x4x3x1x4xf32>
  %53 = tosa.exp %52 : (tensor<1x4x3x1x4xf32>) -> tensor<1x4x3x1x4xf32>
  %54 = tosa.const_shape  values(dense<[1, 4, 3, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %55 = tosa.reduce_sum %53 axis(4) : (tensor<1x4x3x1x4xf32>) -> tensor<1x4x3x1x1xf32>
  %56 = tosa.const_shape  values(dense<[1, 4, 3, 1, 1]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %57 = tosa.const  values(dense<1.000000e+00> : tensor<1x4x3x1x4xf32>) : () -> tensor<1x4x3x1x4xf32>
  %58 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %59 = tosa.mul %55, %57, %58 : (tensor<1x4x3x1x1xf32>, tensor<1x4x3x1x4xf32>, tensor<1xi8>) -> tensor<1x4x3x1x4xf32>
  %60 = tosa.reciprocal %59 : (tensor<1x4x3x1x4xf32>) -> tensor<1x4x3x1x4xf32>
  %61 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %62 = tosa.mul %53, %60, %61 : (tensor<1x4x3x1x4xf32>, tensor<1x4x3x1x4xf32>, tensor<1xi8>) -> tensor<1x4x3x1x4xf32>
  %63 = tosa.cast %62 input_unsigned(false) : (tensor<1x4x3x1x4xf32>) -> tensor<1x4x3x1x4xf16>
  %64 = tosa.const_shape  values(dense<[12, 1, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_12 = tensor.collapse_shape %63 [[0, 1, 2], [3], [4]] : tensor<1x4x3x1x4xf16> into tensor<12x1x4xf16>
  %65 = tosa.const_shape  values(dense<[12, 4, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %collapsed_13 = tensor.collapse_shape %15 [[0, 1, 2, 3], [4], [5]] : tensor<1x2x2x3x4x4xf16> into tensor<12x4x4xf16>
  %66 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %67 = tosa.const  values(dense<0.000000e+00> : tensor<1xf16>) : () -> tensor<1xf16>
  %68 = tosa.matmul %collapsed_12, %collapsed_13, %66, %67 {acc_type = f32} : (tensor<12x1x4xf16>, tensor<12x4x4xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<12x1x4xf16>
  %69 = tosa.const_shape  values(dense<[1, 4, 3, 1, 4]> : tensor<5xindex>) : () -> !tosa.shape<5>
  %expanded_14 = tensor.expand_shape %68 [[0, 1, 2], [3], [4]] output_shape [1, 4, 3, 1, 4] : tensor<12x1x4xf16> into tensor<1x4x3x1x4xf16>
  %70 = tosa.const_shape  values(dense<48> : tensor<1xindex>) : () -> !tosa.shape<1>
  %collapsed_15 = tensor.collapse_shape %68 [[0, 1, 2]] : tensor<12x1x4xf16> into tensor<48xf16>
  %71 = tosa.log %55 : (tensor<1x4x3x1x1xf32>) -> tensor<1x4x3x1x1xf32>
  %72 = tosa.add %47, %71 : (tensor<1x4x3x1x1xf32>, tensor<1x4x3x1x1xf32>) -> tensor<1x4x3x1x1xf32>
  %73 = tosa.const_shape  values(dense<12> : tensor<1xindex>) : () -> !tosa.shape<1>
  %collapsed_16 = tensor.collapse_shape %72 [[0, 1, 2, 3, 4]] : tensor<1x4x3x1x1xf32> into tensor<12xf32>
  return %collapsed_15, %collapsed_16 : tensor<48xf16>, tensor<12xf32>
}
