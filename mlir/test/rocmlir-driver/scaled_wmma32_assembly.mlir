// gfx1250 block-32 scaled WMMA: every legal operand / scale pair must lower to
// v_wmma_scale_f32_16x16x128_f8f6f4 with the matching format modifiers.
//
// Each RUN line compiles one pair to a code object, and AMDGCN_ENABLE_DUMP
// prints its ISA. The 64x64x128 tile on 4 waves needs four 16x16x128
// instructions. B is transposed because gfx1250 packs scaled fp4 only along K.
//
// Instruction operands are D, A, B, C, scaleA, scaleB. One instruction covers
// K = 128, so at block 32 each scale operand holds 128 / 32 = 4 one-byte
// scales: a single 32-bit register. (Block 16 would give a 64-bit register
// pair and v_wmma_scale16, see scaled_wmma16_assembly.mlir.)
//
// Cases B1 to B9 use E8M0 scales. Cases B10 to B14 are the five legal
// f8E4M3FN scale pairs, the same as T10 to T14 in scaled_wmma16_assembly.mlir:
// v_wmma_scale takes E4M3 scales just as v_wmma_scale16 does. The illegal
// pairs are in Dialect/Rock/ops_error.mlir.
//
// The disassembler omits format modifiers at their defaults (FP8 data, E8M0
// scales), so each pattern lists the full set of non-default formats and ends
// at the line end to reject any others. MATRIX_SCALE_ROW1 selects which half
// of a scale register an instruction reads; it varies with the tiling and is
// optional in every pattern.
//
// fp4 x fp4 (cases B5 and B14) must use the 16x16 instruction, not the
// fp4-only v_wmma_scale*_f32_32x16x128_f4: Triton's tt.dot_scaled lowering
// always picks a 16x16 tile, and only Gluon kernels reach 32x16. The CHECK-NOT
// lines around each COUNT-4 do not look between its four matches, so those
// cases save the ISA with tee and run a second FileCheck whose only
// directive is NO-32X16-NOT. That scans the whole output.
//
// Comments name each case "Case B<n>" rather than "B<n>:", because FileCheck
// reads any "<prefix>:" in this file as a check directive.
//
// Triton swaps the operands: the instruction's A is the GEMM's B and the other
// way round. So a format on the GEMM's B side shows up as matrix_a_* (see B3
// and B4).

// Case B1. f8E4M3FN x f8E4M3FN, E8M0 x E8M0 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f8E4M3FN -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK,B1

// Case B2. f8E5M2 x f8E5M2, E8M0 x E8M0 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f8E5M2 -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK,B2

// Case B3. f8E4M3FN x f8E5M2, E8M0 x E8M0 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f8E4M3FN_f8E5M2 -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK,B3

// Case B4. f8E5M2 x f8E4M3FN, E8M0 x E8M0 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f8E5M2_f8E4M3FN -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK,B4

// Case B5. f4E2M1FN x f4E2M1FN, E8M0 x E8M0 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f4E2M1FN -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | tee %t.B5 | FileCheck %s --check-prefixes=CHECK,B5
// RUN: FileCheck %s --check-prefix=NO-32X16 --input-file=%t.B5

// Case B6. f8E4M3FN x f4E2M1FN, E8M0 x E8M0 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f8E4M3FN_f4E2M1FN -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK,B6

// Case B7. f4E2M1FN x f8E4M3FN, E8M0 x E8M0 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f4E2M1FN_f8E4M3FN -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK,B7

// Case B8. f8E5M2 x f4E2M1FN, E8M0 x E8M0 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f8E5M2_f4E2M1FN -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK,B8

// Case B9. f4E2M1FN x f8E5M2, E8M0 x E8M0 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f4E2M1FN_f8E5M2 -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK,B9

// Case B10. f8E4M3FN x f4E2M1FN, E8M0 x E4M3 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f8E4M3FN_f4E2M1FN -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   -scale_a_dtype f8E8M0FNU -scale_b_dtype f8E4M3FN \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK,B10

// Case B11. f8E5M2 x f4E2M1FN, E8M0 x E4M3 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f8E5M2_f4E2M1FN -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   -scale_a_dtype f8E8M0FNU -scale_b_dtype f8E4M3FN \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK,B11

// Case B12. f4E2M1FN x f8E4M3FN, E4M3 x E8M0 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f4E2M1FN_f8E4M3FN -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   -scale_a_dtype f8E4M3FN -scale_b_dtype f8E8M0FNU \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK,B12

// Case B13. f4E2M1FN x f8E5M2, E4M3 x E8M0 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f4E2M1FN_f8E5M2 -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   -scale_a_dtype f8E4M3FN -scale_b_dtype f8E8M0FNU \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=CHECK,B13

// Case B14. f4E2M1FN x f4E2M1FN, E4M3 x E4M3 scales.
// RUN: rocmlir-gen --arch gfx1250 --operation gemm -t f4E2M1FN -m 64 -n 64 -k 128 \
// RUN:   -out_dtype f32 --scaledGemm -quantBlockSize 32 -transB=true \
// RUN:   -scale_a_dtype f8E4M3FN -scale_b_dtype f8E4M3FN \
// RUN:   --perf_config "gemm:v1:64,64,128,1,1,4,16,1,2,0,0" \
// RUN:   | env AMDGCN_ENABLE_DUMP=1 rocmlir-driver --kernel-pipeline=full -o /dev/null 2>&1 \
// RUN:   | tee %t.B14 | FileCheck %s --check-prefixes=CHECK,B14
// RUN: FileCheck %s --check-prefix=NO-32X16 --input-file=%t.B14

// CHECK: .amdgcn_target "amdgpu12.50-amd-amdhsa-unknown-gfx1250"
// CHECK-NOT: v_wmma

// Case B1. FP8 data and E8M0 scales are both defaults, so no format modifiers.
// B1-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}}{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*$}}

// Case B2. BF8 data on both sides; E8M0 scales stay default.
// B2-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_BF8{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*$}}

// Case B3. The GEMM's B is BF8. After the operand swap it is the
// instruction's A, so only matrix_a_fmt is set.
// B3-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_a_fmt:MATRIX_FMT_BF8{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*$}}

// Case B4. The mirror of case B3. The GEMM's A is BF8, which is the
// instruction's B.
// B4-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_b_fmt:MATRIX_FMT_BF8{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*$}}

// Case B5. FP4 data on both sides; E8M0 scales stay default.
// B5-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP4{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*$}}

// Mixed FP8 / FP4 (cases B6 to B9). The FP4 side uses half the data registers
// of the FP8 side (16x128 FP4 is 8 VGPRs, FP8 is 16), and the operand swap
// decides which matrix_*_fmt carries FP4.

// Case B6. The GEMM's B is FP4, so the instruction's A is FP4.
// B6-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_a_fmt:MATRIX_FMT_FP4{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*$}}

// Case B7. The GEMM's A is FP4, so the instruction's B is FP4.
// B7-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_b_fmt:MATRIX_FMT_FP4{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*$}}

// Case B8. GEMM B (FP4) is the instruction's A, and GEMM A (BF8) its B.
// B8-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_BF8{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*$}}

// Case B9. GEMM B (BF8) is the instruction's A, and GEMM A (FP4) its B.
// B9-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_FP4{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*$}}

// E4M3 scales (cases B10 to B14). An E4M3 scale is legal only on an FP4
// operand, and it moves with that operand through the swap. The disassembler
// prints the data formats, then any MATRIX_SCALE_ROW1, then the scale formats.

// Case B10. GEMM B (FP4, E4M3 scale) is the instruction's A.
// B10-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_a_fmt:MATRIX_FMT_FP4{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*}} matrix_a_scale_fmt:MATRIX_SCALE_FMT_E4M3{{$}}

// Case B11. As case B10, with GEMM A (BF8, E8M0) as the instruction's B.
// B11-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_BF8{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*}} matrix_a_scale_fmt:MATRIX_SCALE_FMT_E4M3{{$}}

// Case B12. GEMM A (FP4, E4M3 scale) is the instruction's B.
// B12-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_b_fmt:MATRIX_FMT_FP4{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*}} matrix_b_scale_fmt:MATRIX_SCALE_FMT_E4M3{{$}}

// Case B13. As case B12, with GEMM B (BF8, E8M0) as the instruction's A.
// B13-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_a_fmt:MATRIX_FMT_BF8 matrix_b_fmt:MATRIX_FMT_FP4{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*}} matrix_b_scale_fmt:MATRIX_SCALE_FMT_E4M3{{$}}

// Case B14. FP4 data and E4M3 scales on both sides.
// B14-COUNT-4: v_wmma_scale_f32_16x16x128_f8f6f4 {{.*}}, 0, v{{[0-9]+}}, v{{[0-9]+}} matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP4{{( matrix_[ab]_scale:MATRIX_SCALE_ROW1)*}} matrix_a_scale_fmt:MATRIX_SCALE_FMT_E4M3 matrix_b_scale_fmt:MATRIX_SCALE_FMT_E4M3{{$}}

// CHECK-NOT: v_wmma
// CHECK: s_endpgm

// NO-32X16-NOT: 32x16x128_f4
