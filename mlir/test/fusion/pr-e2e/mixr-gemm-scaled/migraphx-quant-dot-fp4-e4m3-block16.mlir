// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: rocmlir-gen -fut mlir_quant_dot_fp4_e4m3_block16 --arch %arch --clone-harness %s | rocmlir-driver -host-pipeline=migraphx,highlevel -kernel-pipeline=migraphx,highlevel | rocmlir-gen -ph -fut mlir_quant_dot_fp4_e4m3_block16 --verifier clone - | rocmlir-driver -c | rocm-run | FileCheck %s
// CHECK: [1 1 1]

// fp4 data with f8E4M3FN scales on both sides, in blocks of 16. M is 16 because an E4M3 scale
// on a one-row A gives NaN (the open E4M3 M=1 bug, see GemmScaledWmmaScale32.toml).
module {
  func.func @mlir_quant_dot_fp4_e4m3_block16(%arg0: !migraphx.shaped<16x2048xf4E2M1FN, 2048x1>, %arg1: !migraphx.shaped<1000x2048xf4E2M1FN, 2048x1>, %arg2: !migraphx.shaped<16x128x1xf8E4M3FN, 128x1x1>, %arg3: !migraphx.shaped<128x1x1000xf8E4M3FN, 1x1x128>) -> !migraphx.shaped<16x1000xf32, 1000x1> attributes {rock.kernel} {
    %0 = migraphx.transpose %arg1 {permutation = [1, 0]} : <1000x2048xf4E2M1FN, 2048x1> -> <2048x1000xf4E2M1FN, 1x2048>
    %1 = migraphx.multibroadcast %arg2 {out_dyn_dims = [], out_lens = [16, 128, 16]} : <16x128x1xf8E4M3FN, 128x1x1> -> <16x128x16xf8E4M3FN, 128x1x0>
    %2 = migraphx.reshape %1 {dims = [16, 2048]} : <16x128x16xf8E4M3FN, 128x1x0> -> <16x2048xf8E4M3FN, 2048x1>
    %3 = migraphx.multibroadcast %arg3 {out_dyn_dims = [], out_lens = [128, 16, 1000]} : <128x1x1000xf8E4M3FN, 1x1x128> -> <128x16x1000xf8E4M3FN, 1x0x128>
    %4 = migraphx.reshape %3 {dims = [2048, 1000]} : <128x16x1000xf8E4M3FN, 1x0x128> -> <2048x1000xf8E4M3FN, 1000x1>
    %5 = migraphx.quant_dot %arg0 scaled by %2, %0 scaled by %4 {block_size = 16 : i64} : <16x2048xf4E2M1FN, 2048x1> scaled by !migraphx.shaped<16x2048xf8E4M3FN, 2048x1>, <2048x1000xf4E2M1FN, 1x2048> scaled by !migraphx.shaped<2048x1000xf8E4M3FN, 1000x1> -> <16x1000xf32, 1000x1>
    return %5 : !migraphx.shaped<16x1000xf32, 1000x1>
  }
}
