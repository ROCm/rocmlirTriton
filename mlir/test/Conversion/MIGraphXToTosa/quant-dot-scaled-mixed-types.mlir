// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: rocmlir-driver --kernel-pipeline=migraphx %s | FileCheck %s

//===----------------------------------------------------------------------===//
// Scaled migraphx.quant_dot with mixed fp8/fp4 data, f8E4M3FN scales or
// blocks of 16 (the block of the scales' broadcast), which tosa.matmul_t_block_scaled can't express, lowered to the
// rocmlir scaled_matmul custom op (and on to rock.gemm by TosaToRock).
//===----------------------------------------------------------------------===//

// fp8 data with f32 (MX) scales times fp4 data with f8E4M3FN scales: the f32
// scales become f8E8M0FNU, the f8E4M3FN scales are kept, and each operand keeps
// its own element type.
// CHECK-LABEL: quant_dot_fp8_fp4_e4m3_scales
// CHECK: %[[SCALE_A:.*]] = tosa.cast %{{.*}} : (tensor<1x64x4xf32>) -> tensor<1x64x4xf8E8M0FNU>
// CHECK-NOT: tosa.cast
// CHECK: tosa.custom %{{.*}}, %[[SCALE_A]], %{{.*}}, %{{.*}} operator_name("scaled_matmul") domain_name("rocmlir")
// CHECK-SAME: block_size = 32 : i64
// CHECK-SAME: (tensor<1x64x128xf8E4M3FN>, tensor<1x64x4xf8E8M0FNU>, tensor<1x64x128xf4E2M1FN>, tensor<1x64x4xf8E4M3FN>)
func.func @quant_dot_fp8_fp4_e4m3_scales(
    %a: !migraphx.shaped<1x64x128xf8E4M3FN, 8192x128x1>,
    %b: !migraphx.shaped<1x128x64xf4E2M1FN, 8192x64x1>,
    %sa: !migraphx.shaped<1x64x128xf32, 8192x128x1>,
    %sb: !migraphx.shaped<1x128x64xf8E4M3FN, 8192x64x1>
) -> !migraphx.shaped<1x64x64xf32, 4096x64x1> attributes {rock.kernel} {
  %0 = migraphx.quant_dot %a scaled by %sa, %b scaled by %sb
    : <1x64x128xf8E4M3FN, 8192x128x1> scaled by !migraphx.shaped<1x64x128xf32, 8192x128x1>,
      <1x128x64xf4E2M1FN, 8192x64x1> scaled by !migraphx.shaped<1x128x64xf8E4M3FN, 8192x64x1>
    -> <1x64x64xf32, 4096x64x1>
  return %0 : !migraphx.shaped<1x64x64xf32, 4096x64x1>
}

// fp4 data with f8E4M3FN scales on both sides, in blocks of 16.
// CHECK-LABEL: quant_dot_fp4_e4m3_scales_block16
// CHECK-NOT: tosa.cast
// CHECK: tosa.custom {{.*}} operator_name("scaled_matmul") domain_name("rocmlir")
// CHECK-SAME: block_size = 16 : i64
// CHECK-SAME: (tensor<1x64x128xf4E2M1FN>, tensor<1x64x8xf8E4M3FN>, tensor<1x64x128xf4E2M1FN>, tensor<1x64x8xf8E4M3FN>)
func.func @quant_dot_fp4_e4m3_scales_block16(
    %a: !migraphx.shaped<1x64x128xf4E2M1FN, 8192x128x1>,
    %b: !migraphx.shaped<1x128x64xf4E2M1FN, 8192x64x1>,
    %sa: !migraphx.shaped<1x64x8x1xf8E4M3FN, 512x8x1x1>,
    %sb: !migraphx.shaped<1x8x1x64xf8E4M3FN, 512x64x64x1>
) -> !migraphx.shaped<1x64x64xf32, 4096x64x1> attributes {rock.kernel} {
  %sa_b = migraphx.multibroadcast %sa {out_lens = [1, 64, 8, 16]} : <1x64x8x1xf8E4M3FN, 512x8x1x1> -> <1x64x8x16xf8E4M3FN, 512x8x1x0>
  %sa_f = migraphx.reshape %sa_b {dims = [1, 64, 128]} : <1x64x8x16xf8E4M3FN, 512x8x1x0> -> <1x64x128xf8E4M3FN, 8192x128x1>
  %sb_b = migraphx.multibroadcast %sb {out_lens = [1, 8, 16, 64]} : <1x8x1x64xf8E4M3FN, 512x64x64x1> -> <1x8x16x64xf8E4M3FN, 512x64x0x1>
  %sb_f = migraphx.reshape %sb_b {dims = [1, 128, 64]} : <1x8x16x64xf8E4M3FN, 512x64x0x1> -> <1x128x64xf8E4M3FN, 8192x64x1>
  %0 = migraphx.quant_dot %a scaled by %sa_f, %b scaled by %sb_f
    : <1x64x128xf4E2M1FN, 8192x128x1> scaled by !migraphx.shaped<1x64x128xf8E4M3FN, 8192x128x1>,
      <1x128x64xf4E2M1FN, 8192x64x1> scaled by !migraphx.shaped<1x128x64xf8E4M3FN, 8192x64x1>
    -> <1x64x64xf32, 4096x64x1>
  return %0 : !migraphx.shaped<1x64x64xf32, 4096x64x1>
}

// MXFP8 (fp8 data, f32 scales cast to f8E8M0FNU) in blocks of 16.
// CHECK-LABEL: quant_dot_fp8_block16
// CHECK: tosa.custom {{.*}} operator_name("scaled_matmul") domain_name("rocmlir")
// CHECK-SAME: block_size = 16 : i64
// CHECK-SAME: (tensor<1x64x128xf8E4M3FN>, tensor<1x64x8xf8E8M0FNU>, tensor<1x64x128xf8E4M3FN>, tensor<1x64x8xf8E8M0FNU>)
func.func @quant_dot_fp8_block16(
    %a: !migraphx.shaped<1x64x128xf8E4M3FN, 8192x128x1>,
    %b: !migraphx.shaped<1x128x64xf8E4M3FN, 8192x64x1>,
    %sa: !migraphx.shaped<1x64x8x1xf32, 512x8x1x1>,
    %sb: !migraphx.shaped<1x8x1x64xf32, 512x64x64x1>
) -> !migraphx.shaped<1x64x64xf32, 4096x64x1> attributes {rock.kernel} {
  %sa_b = migraphx.multibroadcast %sa {out_lens = [1, 64, 8, 16]} : <1x64x8x1xf32, 512x8x1x1> -> <1x64x8x16xf32, 512x8x1x0>
  %sa_f = migraphx.reshape %sa_b {dims = [1, 64, 128]} : <1x64x8x16xf32, 512x8x1x0> -> <1x64x128xf32, 8192x128x1>
  %sb_b = migraphx.multibroadcast %sb {out_lens = [1, 8, 16, 64]} : <1x8x1x64xf32, 512x64x64x1> -> <1x8x16x64xf32, 512x64x0x1>
  %sb_f = migraphx.reshape %sb_b {dims = [1, 128, 64]} : <1x8x16x64xf32, 512x64x0x1> -> <1x128x64xf32, 8192x64x1>
  %0 = migraphx.quant_dot %a scaled by %sa_f, %b scaled by %sb_f
    : <1x64x128xf8E4M3FN, 8192x128x1> scaled by !migraphx.shaped<1x64x128xf32, 8192x128x1>,
      <1x128x64xf8E4M3FN, 8192x64x1> scaled by !migraphx.shaped<1x128x64xf32, 8192x64x1>
    -> <1x64x64xf32, 4096x64x1>
  return %0 : !migraphx.shaped<1x64x64xf32, 4096x64x1>
}

// MXFP8 in blocks of 32 (one data type, f8E8M0FNU scales) still uses
// tosa.matmul_t_block_scaled.
// CHECK-LABEL: quant_dot_fp8_block32
// CHECK-NOT: tosa.custom
// CHECK: tosa.matmul_t_block_scaled {{.*}}block_size<BLOCK_SIZE_32>
func.func @quant_dot_fp8_block32(
    %a: !migraphx.shaped<1x64x128xf8E4M3FN, 8192x128x1>,
    %b: !migraphx.shaped<1x128x64xf8E4M3FN, 8192x64x1>,
    %sa: !migraphx.shaped<1x64x128xf32, 8192x128x1>,
    %sb: !migraphx.shaped<1x128x64xf32, 8192x64x1>
) -> !migraphx.shaped<1x64x64xf32, 4096x64x1> attributes {rock.kernel} {
  %0 = migraphx.quant_dot %a scaled by %sa, %b scaled by %sb
    : <1x64x128xf8E4M3FN, 8192x128x1> scaled by !migraphx.shaped<1x64x128xf32, 8192x128x1>,
      <1x128x64xf8E4M3FN, 8192x64x1> scaled by !migraphx.shaped<1x128x64xf32, 8192x64x1>
    -> <1x64x64xf32, 4096x64x1>
  return %0 : !migraphx.shaped<1x64x64xf32, 4096x64x1>
}

// MXFP4 (fp4 data, f8E8M0FNU scales) in blocks of 16 needs the custom op too,
// since tosa.matmul_t_block_scaled only takes blocks of 32.
// CHECK-LABEL: quant_dot_fp4_e8m0_block16
// CHECK: tosa.custom {{.*}} operator_name("scaled_matmul") domain_name("rocmlir")
// CHECK-SAME: block_size = 16 : i64
// CHECK-SAME: (tensor<1x64x128xf4E2M1FN>, tensor<1x64x8xf8E8M0FNU>, tensor<1x64x128xf4E2M1FN>, tensor<1x64x8xf8E8M0FNU>)
func.func @quant_dot_fp4_e8m0_block16(
    %a: !migraphx.shaped<1x64x128xf4E2M1FN, 8192x128x1>,
    %b: !migraphx.shaped<1x128x64xf4E2M1FN, 8192x64x1>,
    %sa: !migraphx.shaped<1x64x8x1xf8E8M0FNU, 512x8x1x1>,
    %sb: !migraphx.shaped<1x8x1x64xf8E8M0FNU, 512x64x64x1>
) -> !migraphx.shaped<1x64x64xf32, 4096x64x1> attributes {rock.kernel} {
  %sa_b = migraphx.multibroadcast %sa {out_lens = [1, 64, 8, 16]} : <1x64x8x1xf8E8M0FNU, 512x8x1x1> -> <1x64x8x16xf8E8M0FNU, 512x8x1x0>
  %sa_f = migraphx.reshape %sa_b {dims = [1, 64, 128]} : <1x64x8x16xf8E8M0FNU, 512x8x1x0> -> <1x64x128xf8E8M0FNU, 8192x128x1>
  %sb_b = migraphx.multibroadcast %sb {out_lens = [1, 8, 16, 64]} : <1x8x1x64xf8E8M0FNU, 512x64x64x1> -> <1x8x16x64xf8E8M0FNU, 512x64x0x1>
  %sb_f = migraphx.reshape %sb_b {dims = [1, 128, 64]} : <1x8x16x64xf8E8M0FNU, 512x64x0x1> -> <1x128x64xf8E8M0FNU, 8192x64x1>
  %0 = migraphx.quant_dot %a scaled by %sa_f, %b scaled by %sb_f
    : <1x64x128xf4E2M1FN, 8192x128x1> scaled by !migraphx.shaped<1x64x128xf8E8M0FNU, 8192x128x1>,
      <1x128x64xf4E2M1FN, 8192x64x1> scaled by !migraphx.shaped<1x128x64xf8E8M0FNU, 8192x64x1>
    -> <1x64x64xf32, 4096x64x1>
  return %0 : !migraphx.shaped<1x64x64xf32, 4096x64x1>
}

// f8E5M2 data is a different type from f4E2M1FN data, so it also needs the
// custom op.
// CHECK-LABEL: quant_dot_fp8_e5m2_fp4
// CHECK: tosa.custom {{.*}} operator_name("scaled_matmul") domain_name("rocmlir")
// CHECK-SAME: block_size = 32 : i64
// CHECK-SAME: (tensor<1x64x128xf8E5M2>, tensor<1x64x4xf8E8M0FNU>, tensor<1x64x128xf4E2M1FN>, tensor<1x64x4xf8E8M0FNU>)
func.func @quant_dot_fp8_e5m2_fp4(
    %a: !migraphx.shaped<1x64x128xf8E5M2, 8192x128x1>,
    %b: !migraphx.shaped<1x128x64xf4E2M1FN, 8192x64x1>,
    %sa: !migraphx.shaped<1x64x128xf32, 8192x128x1>,
    %sb: !migraphx.shaped<1x128x64xf32, 8192x64x1>
) -> !migraphx.shaped<1x64x64xf32, 4096x64x1> attributes {rock.kernel} {
  %0 = migraphx.quant_dot %a scaled by %sa, %b scaled by %sb
    : <1x64x128xf8E5M2, 8192x128x1> scaled by !migraphx.shaped<1x64x128xf32, 8192x128x1>,
      <1x128x64xf4E2M1FN, 8192x64x1> scaled by !migraphx.shaped<1x128x64xf32, 8192x64x1>
    -> <1x64x64xf32, 4096x64x1>
  return %0 : !migraphx.shaped<1x64x64xf32, 4096x64x1>
}

// Scales in blocks of 16 for A and 32 for B can both be read in blocks of 16.
// CHECK-LABEL: quant_dot_fp4_e8m0_blocks_16_and_32
// CHECK: tosa.custom {{.*}} operator_name("scaled_matmul") domain_name("rocmlir")
// CHECK-SAME: block_size = 16 : i64
// CHECK-SAME: (tensor<1x64x128xf4E2M1FN>, tensor<1x64x8xf8E8M0FNU>, tensor<1x64x128xf4E2M1FN>, tensor<1x64x8xf8E8M0FNU>)
func.func @quant_dot_fp4_e8m0_blocks_16_and_32(
    %a: !migraphx.shaped<1x64x128xf4E2M1FN, 8192x128x1>,
    %b: !migraphx.shaped<1x128x64xf4E2M1FN, 8192x64x1>,
    %sa: !migraphx.shaped<1x64x8x1xf8E8M0FNU, 512x8x1x1>,
    %sb: !migraphx.shaped<1x4x1x64xf8E8M0FNU, 256x64x64x1>
) -> !migraphx.shaped<1x64x64xf32, 4096x64x1> attributes {rock.kernel} {
  %sa_b = migraphx.multibroadcast %sa {out_lens = [1, 64, 8, 16]} : <1x64x8x1xf8E8M0FNU, 512x8x1x1> -> <1x64x8x16xf8E8M0FNU, 512x8x1x0>
  %sa_f = migraphx.reshape %sa_b {dims = [1, 64, 128]} : <1x64x8x16xf8E8M0FNU, 512x8x1x0> -> <1x64x128xf8E8M0FNU, 8192x128x1>
  %sb_b = migraphx.multibroadcast %sb {out_lens = [1, 4, 32, 64]} : <1x4x1x64xf8E8M0FNU, 256x64x64x1> -> <1x4x32x64xf8E8M0FNU, 256x64x0x1>
  %sb_f = migraphx.reshape %sb_b {dims = [1, 128, 64]} : <1x4x32x64xf8E8M0FNU, 256x64x0x1> -> <1x128x64xf8E8M0FNU, 8192x64x1>
  %0 = migraphx.quant_dot %a scaled by %sa_f, %b scaled by %sb_f
    : <1x64x128xf4E2M1FN, 8192x128x1> scaled by !migraphx.shaped<1x64x128xf8E8M0FNU, 8192x128x1>,
      <1x128x64xf4E2M1FN, 8192x64x1> scaled by !migraphx.shaped<1x128x64xf8E8M0FNU, 8192x64x1>
    -> <1x64x64xf32, 4096x64x1>
  return %0 : !migraphx.shaped<1x64x64xf32, 4096x64x1>
}

// Scales in blocks of 64 are read in blocks of 32, which a block of 64 holds.
// CHECK-LABEL: quant_dot_fp4_e8m0_block64
// CHECK: tosa.matmul_t_block_scaled {{.*}}block_size<BLOCK_SIZE_32>
func.func @quant_dot_fp4_e8m0_block64(
    %a: !migraphx.shaped<1x64x128xf4E2M1FN, 8192x128x1>,
    %b: !migraphx.shaped<1x128x64xf4E2M1FN, 8192x64x1>,
    %sa: !migraphx.shaped<1x64x2x1xf8E8M0FNU, 128x2x1x1>,
    %sb: !migraphx.shaped<1x2x1x64xf8E8M0FNU, 128x64x64x1>
) -> !migraphx.shaped<1x64x64xf32, 4096x64x1> attributes {rock.kernel} {
  %sa_b = migraphx.multibroadcast %sa {out_lens = [1, 64, 2, 64]} : <1x64x2x1xf8E8M0FNU, 128x2x1x1> -> <1x64x2x64xf8E8M0FNU, 128x2x1x0>
  %sa_f = migraphx.reshape %sa_b {dims = [1, 64, 128]} : <1x64x2x64xf8E8M0FNU, 128x2x1x0> -> <1x64x128xf8E8M0FNU, 8192x128x1>
  %sb_b = migraphx.multibroadcast %sb {out_lens = [1, 2, 64, 64]} : <1x2x1x64xf8E8M0FNU, 128x64x64x1> -> <1x2x64x64xf8E8M0FNU, 128x64x0x1>
  %sb_f = migraphx.reshape %sb_b {dims = [1, 128, 64]} : <1x2x64x64xf8E8M0FNU, 128x64x0x1> -> <1x128x64xf8E8M0FNU, 8192x64x1>
  %0 = migraphx.quant_dot %a scaled by %sa_f, %b scaled by %sb_f
    : <1x64x128xf4E2M1FN, 8192x128x1> scaled by !migraphx.shaped<1x64x128xf8E8M0FNU, 8192x128x1>,
      <1x128x64xf4E2M1FN, 8192x64x1> scaled by !migraphx.shaped<1x128x64xf8E8M0FNU, 8192x64x1>
    -> <1x64x64xf32, 4096x64x1>
  return %0 : !migraphx.shaped<1x64x64xf32, 4096x64x1>
}
