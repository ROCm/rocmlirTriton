// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: sed s/##TOKEN_ARCH##/%arch/g %s | rocmlir-gen -fut test_fusion --arch %arch --clone-harness - | rocmlir-driver -host-pipeline highlevel -kernel-pipeline highlevel -arch %arch | rocmlir-gen -ph -print-results -fut test_fusion -rand 1 --verifier clone - | rocmlir-driver -c --nongemm -arch %arch | rocm-run | FileCheck %s --check-prefix=CLONE
//
// The 2-D tile of a 16-bit map, with a broadcast input next to the transposed
// one. The broadcast reads the same elements from every tile and has no say
// in the tile shape.

module {
// CLONE: [1 1 1]
// CLONE-NEXT: Unranked Memref base
  func.func @test_fusion(%arg0: tensor<1x96x16x24xf16>, %arg1: tensor<1x1x16x24xf16>) -> tensor<1x16x24x96xf16> attributes {rock.kernel, rock.nongemm, rock.arch = "##TOKEN_ARCH##"} {
    %0 = tosa.sub %arg0, %arg1 : (tensor<1x96x16x24xf16>, tensor<1x1x16x24xf16>) -> tensor<1x96x16x24xf16>
    %1 = tosa.transpose %0 perms([0, 2, 3, 1]) : (tensor<1x96x16x24xf16>) -> tensor<1x16x24x96xf16>
    %2 = tosa.abs %1 : (tensor<1x16x24x96xf16>) -> tensor<1x16x24x96xf16>
    return %2 : tensor<1x16x24x96xf16>
  }
}
