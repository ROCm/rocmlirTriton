// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// KV-cache flash decoding with GQA and a NON-power-of-2 split, as MIGraphX
// emits it: 4 q heads, 2 kv heads (repeat 2), head dim 64, kv length 384 split
// into S=3 chunks of 128. rock-detect-flash-decoding only removes a split whose
// count is a power of 2, so here the split stays in the graph (fallback path).
// The past length (input 3) decides where the last valid key is. Chunk s covers
// keys [128s, 128s+127]. Only P >= 256 is tested here: then no chunk is fully
// masked, so the CPU clone of this graph (the verifier's reference) is finite.
// A fully masked chunk makes the clone's softmax 0/0 (NaN), which the verifier
// can't compare with the kernel's zero output, so P < 256 needs another check.
// The mask in chunk 2 is partial for P in [256, 382]. The buggy path compares
// the global P with chunk-local key indices, so chunk 2 keeps keys it should
// drop. P=383 (no mask) is a control.
// Each RUN line pins P with -rand_min_int/-rand_max_int and checks the GPU
// output and LSE against the CPU clone of this graph.
// RUN: rocmlir-gen -fut mlir_attention --arch %arch --clone-harness %s | rocmlir-driver -kernel-pipeline=migraphx,highlevel -host-pipeline=migraphx,highlevel | rocmlir-gen -ph -rand_min_int 256 -rand_max_int 256 -rand_type_int_for_inputs=3 -rand 1 -rand_type float -fut mlir_attention --verifier clone - | rocmlir-driver -c | rocm-run | FileCheck %s --check-prefix=CHECK-P256
// RUN: rocmlir-gen -fut mlir_attention --arch %arch --clone-harness %s | rocmlir-driver -kernel-pipeline=migraphx,highlevel -host-pipeline=migraphx,highlevel | rocmlir-gen -ph -rand_min_int 300 -rand_max_int 300 -rand_type_int_for_inputs=3 -rand 1 -rand_type float -fut mlir_attention --verifier clone - | rocmlir-driver -c | rocm-run | FileCheck %s --check-prefix=CHECK-P300
// RUN: rocmlir-gen -fut mlir_attention --arch %arch --clone-harness %s | rocmlir-driver -kernel-pipeline=migraphx,highlevel -host-pipeline=migraphx,highlevel | rocmlir-gen -ph -rand_min_int 382 -rand_max_int 382 -rand_type_int_for_inputs=3 -rand 1 -rand_type float -fut mlir_attention --verifier clone - | rocmlir-driver -c | rocm-run | FileCheck %s --check-prefix=CHECK-P382
// RUN: rocmlir-gen -fut mlir_attention --arch %arch --clone-harness %s | rocmlir-driver -kernel-pipeline=migraphx,highlevel -host-pipeline=migraphx,highlevel | rocmlir-gen -ph -rand_min_int 383 -rand_max_int 383 -rand_type_int_for_inputs=3 -rand 1 -rand_type float -fut mlir_attention --verifier clone - | rocmlir-driver -c | rocm-run | FileCheck %s --check-prefix=CHECK-P383
// CHECK-P256: [1 1 1]
// CHECK-P256-NEXT: [1 1 1]
// CHECK-P300: [1 1 1]
// CHECK-P300-NEXT: [1 1 1]
// CHECK-P382: [1 1 1]
// CHECK-P382-NEXT: [1 1 1]
// CHECK-P383: [1 1 1]
// CHECK-P383-NEXT: [1 1 1]
module {
  func.func @mlir_attention(%arg0: !migraphx.shaped<1x6x1x64xf16, 384x64x64x1>, %arg1: !migraphx.shaped<1x2x384x64xf16, 49152x24576x64x1>, %arg2: !migraphx.shaped<1x2x384x64xf16, 49152x24576x64x1>, %arg3: !migraphx.shaped<1xsi32, 1>) -> (!migraphx.shaped<1x4x3x1x64xf16, 768x192x64x64x1>, !migraphx.shaped<1x4x3x1x1xf32, 12x3x1x1x1>) attributes {rock.kernel} {
    %0 = migraphx.literal(dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383]> : tensor<384xsi32>) : <384xsi32, 1>
    %1 = migraphx.literal(dense<0xFF800000> : tensor<1xf32>) : <1xf32, 1>
    %2 = migraphx.literal(dense<1.250000e-01> : tensor<1xf32>) : <1xf32, 1>
    %3 = migraphx.reshape %arg2 {dims = [1, 2, 1, 3, 128, 64]} : <1x2x384x64xf16, 49152x24576x64x1> -> <1x2x1x3x128x64xf16, 49152x24576x24576x8192x64x1>
    %4 = migraphx.transpose %3 {permutation = [0, 1, 2, 3, 5, 4]} : <1x2x1x3x128x64xf16, 49152x24576x24576x8192x64x1> -> <1x2x1x3x64x128xf16, 49152x24576x24576x8192x1x64>
    %5 = migraphx.multibroadcast %4 {out_dyn_dims = [], out_lens = [1, 2, 2, 3, 64, 128]} : <1x2x1x3x64x128xf16, 49152x24576x24576x8192x1x64> -> <1x2x2x3x64x128xf16, 49152x24576x0x8192x1x64>
    %6 = migraphx.reshape %5 {dims = [1, 4, 3, 64, 128]} : <1x2x2x3x64x128xf16, 49152x24576x0x8192x1x64> -> <1x4x3x64x128xf16, 98304x24576x8192x1x64>
    %7 = migraphx.reshape %arg1 {dims = [1, 2, 1, 3, 128, 64]} : <1x2x384x64xf16, 49152x24576x64x1> -> <1x2x1x3x128x64xf16, 49152x24576x24576x8192x64x1>
    %8 = migraphx.multibroadcast %7 {out_dyn_dims = [], out_lens = [1, 2, 2, 3, 128, 64]} : <1x2x1x3x128x64xf16, 49152x24576x24576x8192x64x1> -> <1x2x2x3x128x64xf16, 49152x24576x0x8192x64x1>
    %9 = migraphx.reshape %8 {dims = [1, 4, 3, 128, 64]} : <1x2x2x3x128x64xf16, 49152x24576x0x8192x64x1> -> <1x4x3x128x64xf16, 98304x24576x8192x64x1>
    %10 = migraphx.slice %arg0 {axes = [1], ends = [4], starts = [0]} : <1x6x1x64xf16, 384x64x64x1> -> <1x4x1x64xf16, 384x64x64x1>
    %11 = migraphx.reshape %10 {dims = [1, 4, 1, 1, 64]} : <1x4x1x64xf16, 384x64x64x1> -> <1x4x1x1x64xf16, 256x64x64x64x1>
    %12 = migraphx.multibroadcast %11 {out_dyn_dims = [], out_lens = [1, 4, 3, 1, 64]} : <1x4x1x1x64xf16, 256x64x64x64x1> -> <1x4x3x1x64xf16, 256x64x0x64x1>
    %13 = migraphx.dot %12, %6 : <1x4x3x1x64xf16, 256x64x0x64x1>, <1x4x3x64x128xf16, 98304x24576x8192x1x64> -> <1x4x3x1x128xf16, 1536x384x128x128x1>
    %14 = migraphx.convert %13 {target_type = 2 : i64} : <1x4x3x1x128xf16, 1536x384x128x128x1> to <1x4x3x1x128xf32, 1536x384x128x128x1>
    %15 = migraphx.multibroadcast %2 {out_dyn_dims = [], out_lens = [1, 4, 3, 1, 128]} : <1xf32, 1> -> <1x4x3x1x128xf32, 0x0x0x0x0>
    %16 = migraphx.mul %14, %15 : <1x4x3x1x128xf32, 1536x384x128x128x1>, <1x4x3x1x128xf32, 0x0x0x0x0> -> <1x4x3x1x128xf32, 1536x384x128x128x1>
    %17 = migraphx.multibroadcast %arg3 {out_dyn_dims = [], out_lens = [384]} : <1xsi32, 1> -> <384xsi32, 0>
    %18 = migraphx.greater %0, %17 : <384xsi32, 1>, <384xsi32, 0> -> <384xsi32, 1>
    %19 = migraphx.convert %18 {target_type = 0 : i64} : <384xsi32, 1> to <384xsi8, 1>
    %20 = migraphx.reshape %19 {dims = [3, 128]} : <384xsi8, 1> -> <3x128xsi8, 128x1>
    %21 = migraphx.reshape %20 {dims = [3, 1, 128]} : <3x128xsi8, 128x1> -> <3x1x128xsi8, 128x128x1>
    %22 = migraphx.multibroadcast %21 {out_dyn_dims = [], out_lens = [1, 4, 3, 1, 128]} : <3x1x128xsi8, 128x128x1> -> <1x4x3x1x128xsi8, 0x0x128x128x1>
    %23 = migraphx.multibroadcast %1 {out_dyn_dims = [], out_lens = [1, 4, 3, 1, 128]} : <1xf32, 1> -> <1x4x3x1x128xf32, 0x0x0x0x0>
    %24 = migraphx.where %22, %23, %16 : <1x4x3x1x128xsi8, 0x0x128x128x1>, <1x4x3x1x128xf32, 0x0x0x0x0>, <1x4x3x1x128xf32, 1536x384x128x128x1> -> <1x4x3x1x128xf32, 1536x384x128x128x1>
    %26 = migraphx.reduce_max %24 {axes = [4]} : <1x4x3x1x128xf32, 1536x384x128x128x1> -> <1x4x3x1x1xf32, 12x3x1x1x1>
    %28 = migraphx.multibroadcast %26 {out_dyn_dims = [], out_lens = [1, 4, 3, 1, 128]} : <1x4x3x1x1xf32, 12x3x1x1x1> -> <1x4x3x1x128xf32, 12x3x1x1x0>
    %29 = migraphx.sub %24, %28 : <1x4x3x1x128xf32, 1536x384x128x128x1>, <1x4x3x1x128xf32, 12x3x1x1x0> -> <1x4x3x1x128xf32, 1536x384x128x128x1>
    %30 = migraphx.exp %29 : <1x4x3x1x128xf32, 1536x384x128x128x1> -> <1x4x3x1x128xf32, 1536x384x128x128x1>
    %32 = migraphx.reduce_sum %30 {axes = [4]} : <1x4x3x1x128xf32, 1536x384x128x128x1> -> <1x4x3x1x1xf32, 12x3x1x1x1>
    %34 = migraphx.multibroadcast %32 {out_dyn_dims = [], out_lens = [1, 4, 3, 1, 128]} : <1x4x3x1x1xf32, 12x3x1x1x1> -> <1x4x3x1x128xf32, 12x3x1x1x0>
    %35 = migraphx.div %30, %34 : <1x4x3x1x128xf32, 1536x384x128x128x1>, <1x4x3x1x128xf32, 12x3x1x1x0> -> <1x4x3x1x128xf32, 1536x384x128x128x1>
    %36 = migraphx.convert %35 {target_type = 1 : i64} : <1x4x3x1x128xf32, 1536x384x128x128x1> to <1x4x3x1x128xf16, 1536x384x128x128x1>
    %37 = migraphx.dot %36, %9 : <1x4x3x1x128xf16, 1536x384x128x128x1>, <1x4x3x128x64xf16, 98304x24576x8192x64x1> -> <1x4x3x1x64xf16, 768x192x64x64x1>
    %38 = migraphx.log %32 : <1x4x3x1x1xf32, 12x3x1x1x1> -> <1x4x3x1x1xf32, 12x3x1x1x1>
    %39 = migraphx.add %26, %38 : <1x4x3x1x1xf32, 12x3x1x1x1>, <1x4x3x1x1xf32, 12x3x1x1x1> -> <1x4x3x1x1xf32, 12x3x1x1x1>
    return %37, %39 : !migraphx.shaped<1x4x3x1x64xf16, 768x192x64x64x1>, !migraphx.shaped<1x4x3x1x1xf32, 12x3x1x1x1>
  }
}
