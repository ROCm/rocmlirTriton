// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: sed s/##TOKEN_ARCH##/%arch/g %s | rocmlir-gen -fut test_fusion --arch %arch --clone-harness - | rocmlir-driver -host-pipeline highlevel -kernel-pipeline highlevel -arch %arch | rocmlir-gen -ph -print-results -fut test_fusion -rand 1 --verifier clone - | rocmlir-driver -c --nongemm -arch %arch | rocm-run | FileCheck %s --check-prefix=CLONE
//
// Two outputs of different sizes under a 2-D tile. The matrix reads a
// transposed input, so it decides the row length and the tile; the row that
// is broadcast into it rides along as a single padded row of that view, and
// only the blocks that cover it write it.

module {
// CLONE: [1 1 1]
// CLONE: [1 1 1]
  func.func @test_fusion(%arg0: tensor<255xf32>, %arg1: tensor<255xf32>, %arg2: tensor<255x63xf32>) -> (tensor<255xf32>, tensor<63x255xf32>) attributes {rock.kernel, rock.nongemm, rock.arch = "##TOKEN_ARCH##"} {
    %a = tosa.add %arg0, %arg1 : (tensor<255xf32>, tensor<255xf32>) -> tensor<255xf32>
    %s = tosa.const_shape  values(dense<[1, 255]> : tensor<2xindex>) : () -> !tosa.shape<2>
    %r = tosa.reshape %a, %s : (tensor<255xf32>, !tosa.shape<2>) -> tensor<1x255xf32>
    %t = tosa.transpose %arg2 perms([1, 0]) : (tensor<255x63xf32>) -> tensor<63x255xf32>
    %b = tosa.add %r, %t : (tensor<1x255xf32>, tensor<63x255xf32>) -> tensor<63x255xf32>
    return %a, %b : tensor<255xf32>, tensor<63x255xf32>
  }
}
