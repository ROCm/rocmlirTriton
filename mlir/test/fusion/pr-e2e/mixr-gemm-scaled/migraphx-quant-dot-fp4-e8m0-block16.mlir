// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: rocmlir-gen -fut mlir_quant_dot_fp4_e8m0_block16 --arch %arch --clone-harness %s | rocmlir-driver -host-pipeline=migraphx,highlevel -kernel-pipeline=migraphx,highlevel | rocmlir-gen -ph -fut mlir_quant_dot_fp4_e8m0_block16 --verifier clone - | rocmlir-driver -c | rocm-run | FileCheck %s
// CHECK: [1 1 1]

// MXFP4: fp4 data with f8E8M0FNU scales on both sides, in blocks of 16.
module {
  func.func @mlir_quant_dot_fp4_e8m0_block16(%arg0: !migraphx.shaped<1x2048xf4E2M1FN, 2048x1>, %arg1: !migraphx.shaped<1000x2048xf4E2M1FN, 2048x1>, %arg2: !migraphx.shaped<1x128x1xf8E8M0FNU, 128x1x1>, %arg3: !migraphx.shaped<128x1x1000xf8E8M0FNU, 1x1x128>) -> !migraphx.shaped<1x1000xf32, 1000x1> attributes {rock.kernel} {
    %0 = migraphx.transpose %arg1 {permutation = [1, 0]} : <1000x2048xf4E2M1FN, 2048x1> -> <2048x1000xf4E2M1FN, 1x2048>
    %1 = migraphx.multibroadcast %arg2 {out_dyn_dims = [], out_lens = [1, 128, 16]} : <1x128x1xf8E8M0FNU, 128x1x1> -> <1x128x16xf8E8M0FNU, 128x1x0>
    %2 = migraphx.reshape %1 {dims = [1, 2048]} : <1x128x16xf8E8M0FNU, 128x1x0> -> <1x2048xf8E8M0FNU, 2048x1>
    %3 = migraphx.multibroadcast %arg3 {out_dyn_dims = [], out_lens = [128, 16, 1000]} : <128x1x1000xf8E8M0FNU, 1x1x128> -> <128x16x1000xf8E8M0FNU, 1x0x128>
    %4 = migraphx.reshape %3 {dims = [2048, 1000]} : <128x16x1000xf8E8M0FNU, 1x0x128> -> <2048x1000xf8E8M0FNU, 1000x1>
    %5 = migraphx.quant_dot %arg0 scaled by %2, %0 scaled by %4 {block_size = 16 : i64} : <1x2048xf4E2M1FN, 2048x1> scaled by !migraphx.shaped<1x2048xf8E8M0FNU, 2048x1>, <2048x1000xf4E2M1FN, 1x2048> scaled by !migraphx.shaped<2048x1000xf8E8M0FNU, 1000x1> -> <1x1000xf32, 1000x1>
    return %5 : !migraphx.shaped<1x1000xf32, 1000x1>
  }
}
