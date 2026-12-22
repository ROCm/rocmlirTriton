// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: rocmlir-opt --tosa-to-rock %s -split-input-file -verify-diagnostics

func.func @scaled_matmul_no_block_size(%a_data: tensor<1x128x256xf4E2M1FN>,
                                       %a_scale: tensor<1x128x8xf8E8M0FNU>,
                                       %b_data: tensor<1x512x256xf4E2M1FN>,
                                       %b_scale: tensor<1x512x8xf8E8M0FNU>)
                                       -> tensor<1x128x512xf32> attributes {rock.kernel, rock.arch = "amdgcn-amd-amdhsa:gfx1250"} {
  // expected-error @+2 {{scaled_matmul needs a block_size attribute}}
  // expected-error @+1 {{failed to legalize operation 'tosa.custom' that was explicitly marked illegal}}
  %result = tosa.custom %a_data, %a_scale, %b_data, %b_scale operator_name("scaled_matmul") domain_name("rocmlir") implementation_attrs("")
      : (tensor<1x128x256xf4E2M1FN>, tensor<1x128x8xf8E8M0FNU>, tensor<1x512x256xf4E2M1FN>, tensor<1x512x8xf8E8M0FNU>)
      -> tensor<1x128x512xf32>
  return %result : tensor<1x128x512xf32>
}

// -----

func.func @scaled_matmul_wrong_scale_k(%a_data: tensor<1x128x256xf4E2M1FN>,
                                       %a_scale: tensor<1x128x8xf8E8M0FNU>,
                                       %b_data: tensor<1x512x256xf4E2M1FN>,
                                       %b_scale: tensor<1x512x8xf8E8M0FNU>)
                                       -> tensor<1x128x512xf32> attributes {rock.kernel, rock.arch = "amdgcn-amd-amdhsa:gfx1250"} {
  // expected-error @+2 {{scaled_matmul scales don't match K / block_size}}
  // expected-error @+1 {{failed to legalize operation 'tosa.custom' that was explicitly marked illegal}}
  %result = tosa.custom %a_data, %a_scale, %b_data, %b_scale operator_name("scaled_matmul") domain_name("rocmlir") implementation_attrs("") {block_size = 16 : i64}
      : (tensor<1x128x256xf4E2M1FN>, tensor<1x128x8xf8E8M0FNU>, tensor<1x512x256xf4E2M1FN>, tensor<1x512x8xf8E8M0FNU>)
      -> tensor<1x128x512xf32>
  return %result : tensor<1x128x512xf32>
}

// -----

func.func @scaled_matmul_not_3d(%a_data: tensor<128x256xf4E2M1FN>,
                                %a_scale: tensor<128x8xf8E8M0FNU>,
                                %b_data: tensor<512x256xf4E2M1FN>,
                                %b_scale: tensor<512x8xf8E8M0FNU>)
                                -> tensor<128x512xf32> attributes {rock.kernel, rock.arch = "amdgcn-amd-amdhsa:gfx1250"} {
  // expected-error @+2 {{scaled_matmul operands must be static 3-D tensors}}
  // expected-error @+1 {{failed to legalize operation 'tosa.custom' that was explicitly marked illegal}}
  %result = tosa.custom %a_data, %a_scale, %b_data, %b_scale operator_name("scaled_matmul") domain_name("rocmlir") implementation_attrs("") {block_size = 32 : i64}
      : (tensor<128x256xf4E2M1FN>, tensor<128x8xf8E8M0FNU>, tensor<512x256xf4E2M1FN>, tensor<512x8xf8E8M0FNU>)
      -> tensor<128x512xf32>
  return %result : tensor<128x512xf32>
}

// -----

func.func @scaled_matmul_zero_block_size(%a_data: tensor<1x128x256xf4E2M1FN>,
                                         %a_scale: tensor<1x128x8xf8E8M0FNU>,
                                         %b_data: tensor<1x512x256xf4E2M1FN>,
                                         %b_scale: tensor<1x512x8xf8E8M0FNU>)
                                         -> tensor<1x128x512xf32> attributes {rock.kernel, rock.arch = "amdgcn-amd-amdhsa:gfx1250"} {
  // expected-error @+2 {{scaled_matmul scales don't match K / block_size}}
  // expected-error @+1 {{failed to legalize operation 'tosa.custom' that was explicitly marked illegal}}
  %result = tosa.custom %a_data, %a_scale, %b_data, %b_scale operator_name("scaled_matmul") domain_name("rocmlir") implementation_attrs("") {block_size = 0 : i64}
      : (tensor<1x128x256xf4E2M1FN>, tensor<1x128x8xf8E8M0FNU>, tensor<1x512x256xf4E2M1FN>, tensor<1x512x8xf8E8M0FNU>)
      -> tensor<1x128x512xf32>
  return %result : tensor<1x128x512xf32>
}

// -----

func.func @scaled_matmul_three_operands(%a_data: tensor<1x128x256xf4E2M1FN>,
                                        %a_scale: tensor<1x128x8xf8E8M0FNU>,
                                        %b_data: tensor<1x512x256xf4E2M1FN>)
                                        -> tensor<1x128x512xf32> attributes {rock.kernel, rock.arch = "amdgcn-amd-amdhsa:gfx1250"} {
  // expected-error @+2 {{scaled_matmul takes 4 operands and gives 1 result}}
  // expected-error @+1 {{failed to legalize operation 'tosa.custom' that was explicitly marked illegal}}
  %result = tosa.custom %a_data, %a_scale, %b_data operator_name("scaled_matmul") domain_name("rocmlir") implementation_attrs("") {block_size = 32 : i64}
      : (tensor<1x128x256xf4E2M1FN>, tensor<1x128x8xf8E8M0FNU>, tensor<1x512x256xf4E2M1FN>)
      -> tensor<1x128x512xf32>
  return %result : tensor<1x128x512xf32>
}

// -----

func.func @scaled_matmul_unranked_result(%a_data: tensor<1x128x256xf4E2M1FN>,
                                         %a_scale: tensor<1x128x8xf8E8M0FNU>,
                                         %b_data: tensor<1x512x256xf4E2M1FN>,
                                         %b_scale: tensor<1x512x8xf8E8M0FNU>)
                                         -> tensor<*xf32> attributes {rock.kernel, rock.arch = "amdgcn-amd-amdhsa:gfx1250"} {
  // expected-error @+2 {{scaled_matmul result must be a ranked tensor}}
  // expected-error @+1 {{failed to legalize operation 'tosa.custom' that was explicitly marked illegal}}
  %result = tosa.custom %a_data, %a_scale, %b_data, %b_scale operator_name("scaled_matmul") domain_name("rocmlir") implementation_attrs("") {block_size = 32 : i64}
      : (tensor<1x128x256xf4E2M1FN>, tensor<1x128x8xf8E8M0FNU>, tensor<1x512x256xf4E2M1FN>, tensor<1x512x8xf8E8M0FNU>)
      -> tensor<*xf32>
  return %result : tensor<*xf32>
}
