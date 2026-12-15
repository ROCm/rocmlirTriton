// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: sed s/##TOKEN_ARCH##/%arch/g %s | rocmlir-gen -fut test_fusion --arch %arch --clone-harness - | rocmlir-driver -host-pipeline highlevel -kernel-pipeline highlevel -arch %arch | rocmlir-gen -ph -print-results -fut test_fusion -rand 1 --verifier clone - | rocmlir-driver -c --nongemm -arch %arch | rocm-run | FileCheck %s --check-prefix=CLONE
//
// A map with two outputs, one the transpose of an intermediate value and one
// computed from it. They differ in shape but hold the same number of
// elements, so one grid over the flattened result writes both.

module {
// CLONE: [1 1 1]
// CLONE: [1 1 1]
  func.func @test_fusion(%arg0: tensor<1x16x32xf32>, %arg1: tensor<1x16x32xf32>, %arg2: tensor<1x32x16xf32>) -> (tensor<1x16x32xf32>, tensor<1x32x16xf32>) attributes {rock.kernel, rock.nongemm, rock.arch = "##TOKEN_ARCH##"} {
    %0 = tosa.add %arg0, %arg1 : (tensor<1x16x32xf32>, tensor<1x16x32xf32>) -> tensor<1x16x32xf32>
    %1 = tosa.transpose %0 perms([0, 2, 1]) : (tensor<1x16x32xf32>) -> tensor<1x32x16xf32>
    %2 = tosa.sub %1, %arg2 : (tensor<1x32x16xf32>, tensor<1x32x16xf32>) -> tensor<1x32x16xf32>
    return %0, %2 : tensor<1x16x32xf32>, tensor<1x32x16xf32>
  }
}
