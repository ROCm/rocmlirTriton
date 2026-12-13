// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: sed s/##TOKEN_ARCH##/%arch/g %s | rocmlir-gen -fut test_fusion --arch %arch --clone-harness - | rocmlir-driver -host-pipeline highlevel -kernel-pipeline highlevel -arch %arch | rocmlir-gen -ph -print-results -fut test_fusion -rand 1 --verifier clone - | rocmlir-driver -c --nongemm -arch %arch | rocm-run | FileCheck %s --check-prefix=CLONE
//
// Two outputs of different sizes: a row, and that row broadcast over a
// matrix it is added to. The grid covers the matrix; the row is padded out to
// it, so only the first blocks write it and each element is written once.
// Neither extent divides the tile.

module {
// CLONE: [1 1 1]
// CLONE: [1 1 1]
  func.func @test_fusion(%arg0: tensor<255xf32>, %arg1: tensor<255xf32>, %arg2: tensor<63x255xf32>) -> (tensor<255xf32>, tensor<63x255xf32>) attributes {rock.kernel, rock.nongemm, rock.arch = "##TOKEN_ARCH##"} {
    %a = tosa.add %arg0, %arg1 : (tensor<255xf32>, tensor<255xf32>) -> tensor<255xf32>
    %s = tosa.const_shape  values(dense<[1, 255]> : tensor<2xindex>) : () -> !tosa.shape<2>
    %r = tosa.reshape %a, %s : (tensor<255xf32>, !tosa.shape<2>) -> tensor<1x255xf32>
    %b = tosa.add %r, %arg2 : (tensor<1x255xf32>, tensor<63x255xf32>) -> tensor<63x255xf32>
    return %a, %b : tensor<255xf32>, tensor<63x255xf32>
  }
}
