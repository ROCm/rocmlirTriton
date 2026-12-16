// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: rocmlir-opt --tosa-to-rock %s -o -| FileCheck %s

// The rocmlir scaled_matmul custom op (mixed fp8/fp4 data, f8E4M3FN scales,
// blocks of 16) becomes rock.gemm with B transposed.
module attributes {rock.arch = "amdgcn-amd-amdhsa:gfx1250"} {
// CHECK-LABEL: @scaled_matmul_fp8_fp4_e4m3
// CHECK: rock.gemm %{{.*}} scaled by %{{.*}} * tr %{{.*}} scaled by %{{.*}} {{.*}}quantBlockSize = 32
// CHECK-SAME: tensor<1x128x256xf8E4M3FN> scaled by tensor<1x128x8xf8E8M0FNU> * tensor<1x512x256xf4E2M1FN> scaled by tensor<1x512x8xf8E4M3FN>
func.func @scaled_matmul_fp8_fp4_e4m3(%a_data: tensor<1x128x256xf8E4M3FN>,
                                      %a_scale: tensor<1x128x8xf8E8M0FNU>,
                                      %b_data: tensor<1x512x256xf4E2M1FN>,
                                      %b_scale: tensor<1x512x8xf8E4M3FN>)
                                      -> tensor<1x128x512xf32> attributes {rock.kernel} {
  %result = tosa.custom %a_data, %a_scale, %b_data, %b_scale operator_name("scaled_matmul") domain_name("rocmlir") implementation_attrs("") {block_size = 32 : i64}
      : (tensor<1x128x256xf8E4M3FN>, tensor<1x128x8xf8E8M0FNU>, tensor<1x512x256xf4E2M1FN>, tensor<1x512x8xf8E4M3FN>)
      -> tensor<1x128x512xf32>
  return %result : tensor<1x128x512xf32>
}

// CHECK-LABEL: @scaled_matmul_block16
// CHECK: rock.gemm %{{.*}} scaled by %{{.*}} * tr %{{.*}} scaled by %{{.*}} {{.*}}quantBlockSize = 16
func.func @scaled_matmul_block16(%a_data: tensor<1x128x256xf4E2M1FN>,
                                 %a_scale: tensor<1x128x16xf8E8M0FNU>,
                                 %b_data: tensor<1x512x256xf4E2M1FN>,
                                 %b_scale: tensor<1x512x16xf8E8M0FNU>)
                                 -> tensor<1x128x512xf32> attributes {rock.kernel} {
  %result = tosa.custom %a_data, %a_scale, %b_data, %b_scale operator_name("scaled_matmul") domain_name("rocmlir") implementation_attrs("") {block_size = 16 : i64}
      : (tensor<1x128x256xf4E2M1FN>, tensor<1x128x16xf8E8M0FNU>, tensor<1x512x256xf4E2M1FN>, tensor<1x512x16xf8E8M0FNU>)
      -> tensor<1x128x512xf32>
  return %result : tensor<1x128x512xf32>
}

// The perf_config is kept and a split-K one prefills the output.
// CHECK-LABEL: @scaled_matmul_splitk
// CHECK-SAME: -> (tensor<1x128x512xf32> {rock.prefill = 0.000000e+00 : f32})
// CHECK: rock.gemm %{{.*}} scaled by %{{.*}} * tr %{{.*}} scaled by %{{.*}} {{.*}}perf_config = "gemm:v1:16,32,4,16,16,4,4,2,1,1,1"{{.*}}quantBlockSize = 16
func.func @scaled_matmul_splitk(%a_data: tensor<1x128x256xf4E2M1FN>,
                                %a_scale: tensor<1x128x16xf8E4M3FN>,
                                %b_data: tensor<1x512x256xf4E2M1FN>,
                                %b_scale: tensor<1x512x16xf8E4M3FN>)
                                -> tensor<1x128x512xf32> attributes {rock.kernel} {
  %result = tosa.custom %a_data, %a_scale, %b_data, %b_scale operator_name("scaled_matmul") domain_name("rocmlir") implementation_attrs("") {block_size = 16 : i64, perf_config = "gemm:v1:16,32,4,16,16,4,4,2,1,1,1"}
      : (tensor<1x128x256xf4E2M1FN>, tensor<1x128x16xf8E4M3FN>, tensor<1x512x256xf4E2M1FN>, tensor<1x512x16xf8E4M3FN>)
      -> tensor<1x128x512xf32>
  return %result : tensor<1x128x512xf32>
}
}
