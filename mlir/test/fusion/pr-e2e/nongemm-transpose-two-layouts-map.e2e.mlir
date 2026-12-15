// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: sed s/##TOKEN_ARCH##/%arch/g %s | rocmlir-gen -fut test_fusion --arch %arch --clone-harness - | rocmlir-driver -host-pipeline highlevel -kernel-pipeline highlevel -arch %arch | rocmlir-gen -ph -print-results -fut test_fusion -rand 1 --verifier clone - | rocmlir-driver -c --nongemm -arch %arch | rocm-run | FileCheck %s --check-prefix=CLONE
//
// Two inputs transposed in different ways and one that is not. One tile
// cannot make all three contiguous: it follows one of the transposed inputs
// and reads the other with a stride, which has to be just as correct.

module {
// CLONE: [1 1 1]
// CLONE-NEXT: Unranked Memref base
  func.func @test_fusion(%arg0: tensor<1x40x12x20xf32>, %arg1: tensor<1x20x40x12xf32>, %arg2: tensor<1x12x20x40xf32>) -> tensor<1x12x20x40xf32> attributes {rock.kernel, rock.nongemm, rock.arch = "##TOKEN_ARCH##"} {
    %a = tosa.transpose %arg0 perms([0, 2, 3, 1]) : (tensor<1x40x12x20xf32>) -> tensor<1x12x20x40xf32>
    %b = tosa.transpose %arg1 perms([0, 3, 1, 2]) : (tensor<1x20x40x12xf32>) -> tensor<1x12x20x40xf32>
    %0 = tosa.add %a, %b : (tensor<1x12x20x40xf32>, tensor<1x12x20x40xf32>) -> tensor<1x12x20x40xf32>
    %1 = tosa.sub %0, %arg2 : (tensor<1x12x20x40xf32>, tensor<1x12x20x40xf32>) -> tensor<1x12x20x40xf32>
    return %1 : tensor<1x12x20x40xf32>
  }
}
