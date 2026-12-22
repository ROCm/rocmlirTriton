// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: rocmlir-opt --migraphx-to-tosa -verify-diagnostics -split-input-file %s

// The block size of a scale is the factor its multibroadcast expands by.
// A is in blocks of 16 and B in blocks of 8, so no block size of 16 or 32 fits both.
func.func @quant_dot_block_sizes_have_no_common_size(
    %a: !migraphx.shaped<1x64x128xf4E2M1FN, 8192x128x1>,
    %b: !migraphx.shaped<1x128x64xf4E2M1FN, 8192x64x1>,
    %sa: !migraphx.shaped<1x64x8x1xf32, 512x8x1x1>,
    %sb: !migraphx.shaped<1x16x1x64xf32, 1024x64x64x1>
) -> !migraphx.shaped<1x64x64xf32, 4096x64x1> attributes {rock.kernel} {
  %sa_b = migraphx.multibroadcast %sa {out_lens = [1, 64, 8, 16]} : <1x64x8x1xf32, 512x8x1x1> -> <1x64x8x16xf32, 512x8x1x0>
  %sa_f = migraphx.reshape %sa_b {dims = [1, 64, 128]} : <1x64x8x16xf32, 512x8x1x0> -> <1x64x128xf32, 8192x128x1>
  %sb_b = migraphx.multibroadcast %sb {out_lens = [1, 16, 8, 64]} : <1x16x1x64xf32, 1024x64x64x1> -> <1x16x8x64xf32, 1024x64x0x1>
  %sb_f = migraphx.reshape %sb_b {dims = [1, 128, 64]} : <1x16x8x64xf32, 1024x64x0x1> -> <1x128x64xf32, 8192x64x1>
  // expected-error @+2 {{scales must repeat in blocks of 16 or 32, but they repeat in blocks of 8}}
  // expected-error @+1 {{failed to legalize operation 'migraphx.quant_dot' that was explicitly marked illegal}}
  %0 = migraphx.quant_dot %a scaled by %sa_f, %b scaled by %sb_f
    : <1x64x128xf4E2M1FN, 8192x128x1> scaled by !migraphx.shaped<1x64x128xf32, 8192x128x1>,
      <1x128x64xf4E2M1FN, 8192x64x1> scaled by !migraphx.shaped<1x128x64xf32, 8192x64x1>
    -> <1x64x64xf32, 4096x64x1>
  return %0 : !migraphx.shaped<1x64x64xf32, 4096x64x1>
}

// -----

// Blocks of 8 are not supported.
func.func @quant_dot_block_size_unsupported(
    %a: !migraphx.shaped<1x64x128xf4E2M1FN, 8192x128x1>,
    %b: !migraphx.shaped<1x128x64xf4E2M1FN, 8192x64x1>,
    %sa: !migraphx.shaped<1x64x16x1xf32, 1024x16x1x1>,
    %sb: !migraphx.shaped<1x16x1x64xf32, 1024x64x64x1>
) -> !migraphx.shaped<1x64x64xf32, 4096x64x1> attributes {rock.kernel} {
  %sa_b = migraphx.multibroadcast %sa {out_lens = [1, 64, 16, 8]} : <1x64x16x1xf32, 1024x16x1x1> -> <1x64x16x8xf32, 1024x16x1x0>
  %sa_f = migraphx.reshape %sa_b {dims = [1, 64, 128]} : <1x64x16x8xf32, 1024x16x1x0> -> <1x64x128xf32, 8192x128x1>
  %sb_b = migraphx.multibroadcast %sb {out_lens = [1, 16, 8, 64]} : <1x16x1x64xf32, 1024x64x64x1> -> <1x16x8x64xf32, 1024x64x0x1>
  %sb_f = migraphx.reshape %sb_b {dims = [1, 128, 64]} : <1x16x8x64xf32, 1024x64x0x1> -> <1x128x64xf32, 8192x64x1>
  // expected-error @+2 {{scales must repeat in blocks of 16 or 32, but they repeat in blocks of 8}}
  // expected-error @+1 {{failed to legalize operation 'migraphx.quant_dot' that was explicitly marked illegal}}
  %0 = migraphx.quant_dot %a scaled by %sa_f, %b scaled by %sb_f
    : <1x64x128xf4E2M1FN, 8192x128x1> scaled by !migraphx.shaped<1x64x128xf32, 8192x128x1>,
      <1x128x64xf4E2M1FN, 8192x64x1> scaled by !migraphx.shaped<1x128x64xf32, 8192x64x1>
    -> <1x64x64xf32, 4096x64x1>
  return %0 : !migraphx.shaped<1x64x64xf32, 4096x64x1>
}
