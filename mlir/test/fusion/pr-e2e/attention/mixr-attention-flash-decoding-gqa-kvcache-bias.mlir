// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Same as mixr-attention-flash-decoding-gqa-kvcache.mlir, plus a bias tensor
// added to the scores before softmax. The bias is a non-splat pre-softmax
// input, so it is read through the GQA + splitKV view of the first gemm output.
// Past length (input 3) is 481-510, so the mask cuts into the last tile of the
// second chunk. The kernel splits the kv tiles that have any valid key evenly
// across splitKV, so with a shorter past length its split point moves off the
// chunk boundary (key 256). The combined result is the same, but this test
// checks the per-chunk outputs, so keep every tile valid for tile sizes <= 256.
// RUN: rocmlir-gen -fut mlir_attention --arch %arch --clone-harness %s | rocmlir-driver -kernel-pipeline=migraphx,highlevel -host-pipeline=migraphx,highlevel | rocmlir-gen -ph -rand_min_int 481 -rand_max_int 510 -rand_type_int_for_inputs=3 -rand 1 -rand_type float -fut mlir_attention --verifier clone - | rocmlir-driver -c | rocm-run | FileCheck %s
// CHECK: [1 1 1]
// CHECK-NEXT: [1 1 1]
module {
  func.func @mlir_attention(%arg0: !migraphx.shaped<1x6x1x64xf16, 384x64x64x1>, %arg1: !migraphx.shaped<1x2x512x64xf16, 65536x32768x64x1>, %arg2: !migraphx.shaped<1x2x512x64xf16, 65536x32768x64x1>, %arg3: !migraphx.shaped<1xsi32, 1>, %arg4: !migraphx.shaped<1x4x2x1x256xf32, 2048x512x256x256x1>) -> (!migraphx.shaped<1x4x2x1x64xf16, 512x128x64x64x1>, !migraphx.shaped<1x4x2x1x1xf32, 8x2x1x1x1>) attributes {rock.kernel} {
    %0 = migraphx.literal(dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511]> : tensor<512xsi32>) : <512xsi32, 1>
    %1 = migraphx.literal(dense<0xFF800000> : tensor<1xf32>) : <1xf32, 1>
    %2 = migraphx.literal(dense<1.250000e-01> : tensor<1xf32>) : <1xf32, 1>
    %3 = migraphx.reshape %arg2 {dims = [1, 2, 1, 2, 256, 64]} : <1x2x512x64xf16, 65536x32768x64x1> -> <1x2x1x2x256x64xf16, 65536x32768x32768x16384x64x1>
    %4 = migraphx.transpose %3 {permutation = [0, 1, 2, 3, 5, 4]} : <1x2x1x2x256x64xf16, 65536x32768x32768x16384x64x1> -> <1x2x1x2x64x256xf16, 65536x32768x32768x16384x1x64>
    %5 = migraphx.multibroadcast %4 {out_dyn_dims = [], out_lens = [1, 2, 2, 2, 64, 256]} : <1x2x1x2x64x256xf16, 65536x32768x32768x16384x1x64> -> <1x2x2x2x64x256xf16, 65536x32768x0x16384x1x64>
    %6 = migraphx.reshape %5 {dims = [1, 4, 2, 64, 256]} : <1x2x2x2x64x256xf16, 65536x32768x0x16384x1x64> -> <1x4x2x64x256xf16, 131072x32768x16384x1x64>
    %7 = migraphx.reshape %arg1 {dims = [1, 2, 1, 2, 256, 64]} : <1x2x512x64xf16, 65536x32768x64x1> -> <1x2x1x2x256x64xf16, 65536x32768x32768x16384x64x1>
    %8 = migraphx.multibroadcast %7 {out_dyn_dims = [], out_lens = [1, 2, 2, 2, 256, 64]} : <1x2x1x2x256x64xf16, 65536x32768x32768x16384x64x1> -> <1x2x2x2x256x64xf16, 65536x32768x0x16384x64x1>
    %9 = migraphx.reshape %8 {dims = [1, 4, 2, 256, 64]} : <1x2x2x2x256x64xf16, 65536x32768x0x16384x64x1> -> <1x4x2x256x64xf16, 131072x32768x16384x64x1>
    %10 = migraphx.slice %arg0 {axes = [1], ends = [4], starts = [0]} : <1x6x1x64xf16, 384x64x64x1> -> <1x4x1x64xf16, 384x64x64x1>
    %11 = migraphx.reshape %10 {dims = [1, 4, 1, 1, 64]} : <1x4x1x64xf16, 384x64x64x1> -> <1x4x1x1x64xf16, 384x64x64x64x1>
    %12 = migraphx.multibroadcast %11 {out_dyn_dims = [], out_lens = [1, 4, 2, 1, 64]} : <1x4x1x1x64xf16, 384x64x64x64x1> -> <1x4x2x1x64xf16, 384x64x0x64x1>
    %13 = migraphx.dot %12, %6 : <1x4x2x1x64xf16, 384x64x0x64x1>, <1x4x2x64x256xf16, 131072x32768x16384x1x64> -> <1x4x2x1x256xf16, 2048x512x256x256x1>
    %14 = migraphx.convert %13 {target_type = 2 : i64} : <1x4x2x1x256xf16, 2048x512x256x256x1> to <1x4x2x1x256xf32, 2048x512x256x256x1>
    %15 = migraphx.multibroadcast %2 {out_dyn_dims = [], out_lens = [1, 4, 2, 1, 256]} : <1xf32, 1> -> <1x4x2x1x256xf32, 0x0x0x0x0>
    %16 = migraphx.mul %14, %15 : <1x4x2x1x256xf32, 2048x512x256x256x1>, <1x4x2x1x256xf32, 0x0x0x0x0> -> <1x4x2x1x256xf32, 2048x512x256x256x1>
    %bias = migraphx.add %16, %arg4 : <1x4x2x1x256xf32, 2048x512x256x256x1>, <1x4x2x1x256xf32, 2048x512x256x256x1> -> <1x4x2x1x256xf32, 2048x512x256x256x1>
    %17 = migraphx.multibroadcast %arg3 {out_dyn_dims = [], out_lens = [512]} : <1xsi32, 1> -> <512xsi32, 0>
    %18 = migraphx.greater %0, %17 : <512xsi32, 1>, <512xsi32, 0> -> <512xsi32, 1>
    %19 = migraphx.convert %18 {target_type = 0 : i64} : <512xsi32, 1> to <512xsi8, 1>
    %20 = migraphx.reshape %19 {dims = [2, 256]} : <512xsi8, 1> -> <2x256xsi8, 256x1>
    %21 = migraphx.reshape %20 {dims = [2, 1, 256]} : <2x256xsi8, 256x1> -> <2x1x256xsi8, 256x256x1>
    %22 = migraphx.multibroadcast %21 {out_dyn_dims = [], out_lens = [1, 4, 2, 1, 256]} : <2x1x256xsi8, 256x256x1> -> <1x4x2x1x256xsi8, 0x0x256x256x1>
    %23 = migraphx.multibroadcast %1 {out_dyn_dims = [], out_lens = [1, 4, 2, 1, 256]} : <1xf32, 1> -> <1x4x2x1x256xf32, 0x0x0x0x0>
    %24 = migraphx.where %22, %23, %bias : <1x4x2x1x256xsi8, 0x0x256x256x1>, <1x4x2x1x256xf32, 0x0x0x0x0>, <1x4x2x1x256xf32, 2048x512x256x256x1> -> <1x4x2x1x256xf32, 2048x512x256x256x1>
    %26 = migraphx.reduce_max %24 {axes = [4]} : <1x4x2x1x256xf32, 2048x512x256x256x1> -> <1x4x2x1x1xf32, 8x2x1x1x1>
    %28 = migraphx.multibroadcast %26 {out_dyn_dims = [], out_lens = [1, 4, 2, 1, 256]} : <1x4x2x1x1xf32, 8x2x1x1x1> -> <1x4x2x1x256xf32, 8x2x1x1x0>
    %29 = migraphx.sub %24, %28 : <1x4x2x1x256xf32, 2048x512x256x256x1>, <1x4x2x1x256xf32, 8x2x1x1x0> -> <1x4x2x1x256xf32, 2048x512x256x256x1>
    %30 = migraphx.exp %29 : <1x4x2x1x256xf32, 2048x512x256x256x1> -> <1x4x2x1x256xf32, 2048x512x256x256x1>
    %32 = migraphx.reduce_sum %30 {axes = [4]} : <1x4x2x1x256xf32, 2048x512x256x256x1> -> <1x4x2x1x1xf32, 8x2x1x1x1>
    %34 = migraphx.multibroadcast %32 {out_dyn_dims = [], out_lens = [1, 4, 2, 1, 256]} : <1x4x2x1x1xf32, 8x2x1x1x1> -> <1x4x2x1x256xf32, 8x2x1x1x0>
    %35 = migraphx.div %30, %34 : <1x4x2x1x256xf32, 2048x512x256x256x1>, <1x4x2x1x256xf32, 8x2x1x1x0> -> <1x4x2x1x256xf32, 2048x512x256x256x1>
    %36 = migraphx.convert %35 {target_type = 1 : i64} : <1x4x2x1x256xf32, 2048x512x256x256x1> to <1x4x2x1x256xf16, 2048x512x256x256x1>
    %37 = migraphx.dot %36, %9 : <1x4x2x1x256xf16, 2048x512x256x256x1>, <1x4x2x256x64xf16, 131072x32768x16384x64x1> -> <1x4x2x1x64xf16, 512x128x64x64x1>
    %38 = migraphx.log %32 : <1x4x2x1x1xf32, 8x2x1x1x1> -> <1x4x2x1x1xf32, 8x2x1x1x1>
    %39 = migraphx.add %26, %38 : <1x4x2x1x1xf32, 8x2x1x1x1>, <1x4x2x1x1xf32, 8x2x1x1x1> -> <1x4x2x1x1xf32, 8x2x1x1x1>
    return %37, %39 : !migraphx.shaped<1x4x2x1x64xf16, 512x128x64x64x1>, !migraphx.shaped<1x4x2x1x1xf32, 8x2x1x1x1>
  }
}
