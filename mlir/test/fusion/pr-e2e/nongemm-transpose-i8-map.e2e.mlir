// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: sed s/##TOKEN_ARCH##/%arch/g %s | rocmlir-gen -fut test_fusion --arch %arch --clone-harness - | rocmlir-driver -host-pipeline highlevel -kernel-pipeline highlevel -arch %arch | rocmlir-gen -ph -print-results -fut test_fusion -rand 1 --verifier clone - | rocmlir-driver -c --nongemm -arch %arch | rocm-run | FileCheck %s --check-prefix=CLONE
//
// An 8-bit map tiled in 2-D, with the innermost pair of dimensions left in
// place by the transpose: the input is contiguous two elements at a time.

module {
// CLONE: [1 1 1]
// CLONE-NEXT: Unranked Memref base
  func.func @test_fusion(%arg0: tensor<1x70x33x2xi8>, %arg1: tensor<1x33x70x2xi8>) -> tensor<1x33x70x2xi8> attributes {rock.kernel, rock.nongemm, rock.arch = "##TOKEN_ARCH##"} {
    %t = tosa.transpose %arg0 perms([0, 2, 1, 3]) : (tensor<1x70x33x2xi8>) -> tensor<1x33x70x2xi8>
    %0 = tosa.add %t, %arg1 : (tensor<1x33x70x2xi8>, tensor<1x33x70x2xi8>) -> tensor<1x33x70x2xi8>
    return %0 : tensor<1x33x70x2xi8>
  }
}
