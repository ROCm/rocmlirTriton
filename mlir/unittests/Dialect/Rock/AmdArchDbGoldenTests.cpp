//===- AmdArchDbGoldenTests.cpp - Per-chip snapshot of AmdArchDb ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// One row per supported chip, one column per arch-only AmdArchDb query.
//
// AmdArchDb draws on three sources (Triton's TargetFeatures and intrinsic
// tables, LLVM's AMDGPU target parser, and Rock's own tables), and moving a
// query from one source to another must not change its answer by accident. A
// changed number here does not fail the build; it silently reshapes the tuning
// space, the LDS blacklist, or occupancy estimates. So every value is pinned in
// one table, and a refactor either leaves the table alone or edits the cells it
// means to change, where review can see them.
//
// The per-function tests in AmdArchDbTests.cpp explain *why* a value is what it
// is; this file only records *what* it is, across every chip at once.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Rock/IR/AmdArchDb.h"

#include "Dialect/TritonAMDGPU/IR/TargetFeatures.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"

#include "gtest/gtest.h"

#include <string>

using namespace mlir;
using namespace mlir::rock;
using triton::amdgpu::ISAFamily;

namespace {

constexpr int64_t kKiB = 1024;
constexpr int64_t kMiB = 1024 * kKiB;

/// Every arch-only AmdArchDb query, evaluated for one arch string.
struct ArchRow {
  const char *chip;
  ISAFamily family;
  int mfmaVersion;
  int wmmaVersion;
  bool isCDNA;
  bool isRDNA;
  int64_t waveSize;
  int64_t ldsSize;
  int64_t maxWavesPerEU;
  int64_t vgprsPerEU;
  int64_t minNumCU;
  int64_t maxNumChiplets;
  int64_t lastLevelCacheSize;
  int64_t bufferNumRecordsWidth;
  bool supportsMultiCTALaunch;
  int64_t maxNumCTAs;
  bool supportsTDM;
  int64_t maxKpack;
  bool supportsNonPow2KPerBlock;
  bool preferBf16x3ForF32Dot;
  bool tritonLowersTanhToNativeInst;
  bool archSupportsAccelFp8;
  bool archSupportsScaledGemm;
  bool archSupportsNonKPackedScaledInput;
};

ArchRow snapshot(const char *chip, StringRef arch) {
  return ArchRow{
      chip,
      std::get<0>(getArch(arch)),
      getMfmaVersion(arch),
      getWmmaVersion(arch),
      isCDNA(arch),
      isRDNA(arch),
      getWaveSize(arch),
      getLDSSize(arch),
      getMaxWavesPerEU(arch),
      getVGPRsPerEU(arch),
      getMinNumCU(arch),
      getMaxNumChiplets(arch),
      getLastLevelCacheSize(arch),
      getBufferNumRecordsWidth(arch),
      supportsMultiCTALaunch(arch),
      getMaxNumCTAs(arch),
      supportsTDM(arch),
      getMaxKpack(arch),
      supportsNonPow2KPerBlock(arch),
      preferBf16x3ForF32Dot(arch),
      tritonLowersTanhToNativeInst(arch),
      archSupportsAccelFp8(arch),
      archSupportsScaledGemm(arch),
      archSupportsNonKPackedScaledInput(arch),
  };
}

/// Compares field by field so a failure names the column that moved.
void expectRowEq(const ArchRow &expected, const ArchRow &actual) {
#define ROW_EQ(field) EXPECT_EQ(expected.field, actual.field) << #field
  ROW_EQ(family);
  ROW_EQ(mfmaVersion);
  ROW_EQ(wmmaVersion);
  ROW_EQ(isCDNA);
  ROW_EQ(isRDNA);
  ROW_EQ(waveSize);
  ROW_EQ(ldsSize);
  ROW_EQ(maxWavesPerEU);
  ROW_EQ(vgprsPerEU);
  ROW_EQ(minNumCU);
  ROW_EQ(maxNumChiplets);
  ROW_EQ(lastLevelCacheSize);
  ROW_EQ(bufferNumRecordsWidth);
  ROW_EQ(supportsMultiCTALaunch);
  ROW_EQ(maxNumCTAs);
  ROW_EQ(supportsTDM);
  ROW_EQ(maxKpack);
  ROW_EQ(supportsNonPow2KPerBlock);
  ROW_EQ(preferBf16x3ForF32Dot);
  ROW_EQ(tritonLowersTanhToNativeInst);
  ROW_EQ(archSupportsAccelFp8);
  ROW_EQ(archSupportsScaledGemm);
  ROW_EQ(archSupportsNonKPackedScaledInput);
#undef ROW_EQ
}

// clang-format off
//
// Columns, in order:
//   chip, family, mfma, wmma, isCDNA, isRDNA, wave, LDS, wavesPerEU, VGPRs,
//   minCU, maxChiplets, LLC, numRecordsBits, multiCTA, maxCTAs, TDM, maxKpack,
//   nonPow2KPerBlock, bf16x3, tanh, accelFp8, scaledGemm, nonKPackedScaled
constexpr bool T = true, F = false;
const ArchRow kGolden[] = {
  // CDNA2
  {"gfx90a",  ISAFamily::CDNA2,   2, 0, T, F, 64,  64 * kKiB,  8,  512, 104, 1,   8 * kMiB, 32, F,  1, F, 2, T, F, F, F, F, F},
  // CDNA3
  {"gfx942",  ISAFamily::CDNA3,   3, 0, T, F, 64,  64 * kKiB,  8,  512,  20, 8, 256 * kMiB, 32, F,  1, F, 2, T, F, F, T, F, F},
  // CDNA4
  {"gfx950",  ISAFamily::CDNA4,   4, 0, T, F, 64, 160 * kKiB,  8,  512, 256, 8, 256 * kMiB, 32, F,  1, F, 1, F, T, F, T, T, T},
  // RDNA3 / RDNA3.5
  {"gfx1100", ISAFamily::RDNA3,   0, 1, F, T, 32,  64 * kKiB, 16, 1536,   2, 1,  96 * kMiB, 32, F,  1, F, 2, T, F, F, F, F, F},
  {"gfx1101", ISAFamily::RDNA3,   0, 1, F, T, 32,  64 * kKiB, 16, 1536,   2, 1,  64 * kMiB, 32, F,  1, F, 2, T, F, F, F, F, F},
  {"gfx1102", ISAFamily::RDNA3,   0, 1, F, T, 32,  64 * kKiB, 16, 1024,   2, 1,  32 * kMiB, 32, F,  1, F, 2, T, F, F, F, F, F},
  {"gfx1151", ISAFamily::RDNA3,   0, 1, F, T, 32,  64 * kKiB, 16, 1536,   2, 1,  32 * kMiB, 32, F,  1, F, 2, T, F, F, F, F, F},
  // RDNA4m
  {"gfx1170", ISAFamily::RDNA4m,  0, 2, F, T, 32,  64 * kKiB, 16, 1024,   2, 1,   1 * kMiB, 32, F,  1, F, 2, T, F, F, T, F, F},
  // RDNA4
  {"gfx1200", ISAFamily::RDNA4,   0, 2, F, T, 32,  64 * kKiB, 16, 1536,  12, 1,  32 * kMiB, 32, F,  1, F, 2, T, F, F, T, F, F},
  {"gfx1201", ISAFamily::RDNA4,   0, 2, F, T, 32,  64 * kKiB, 16, 1536,  12, 1,  64 * kMiB, 32, F,  1, F, 2, T, F, F, T, F, F},
  // CDNA5. gfx1250-strict is a code-object variant of gfx1250 and must answer
  // every arch-only query the same way.
  {"gfx1250",        ISAFamily::CDNA5, 0, 3, T, F, 32, 320 * kKiB, 16, 1024, 256, 8, 192 * kMiB, 45, T, 16, T, 1, T, F, T, T, T, F},
  {"gfx1250-strict", ISAFamily::CDNA5, 0, 3, T, F, 32, 320 * kKiB, 16, 1024, 256, 8, 192 * kMiB, 45, T, 16, T, 1, T, F, T, T, T, F},
  {"gfx1251",        ISAFamily::CDNA5, 0, 3, T, F, 32, 320 * kKiB, 16, 1024, 256, 8, 192 * kMiB, 45, T, 16, T, 1, T, F, T, T, T, F},
};
// clang-format on

/// Every operand-type-dependent AmdArchDb query, evaluated for one arch
/// string. The operand types are fixed: f16, f8E4M3FN, scaled f8E4M3FN (E8M0
/// scales) and scaled f4E2M1FN (E4M3 scales, the gfx1250-only format).
struct TypedRow {
  const char *chip;
  MatrixAccelKind f16;
  MatrixAccelKind fp8;
  MatrixAccelKind fp8Scaled;
  MatrixAccelKind fp4E4M3Scaled;
  /// getAccelInstrMinKDim for f16 x f16 at a 16x16 tile; -1 when none.
  int64_t f16MinK;
  /// getAccelInstrMinKDim for f8E4M3FN x f8E4M3FN at a 16x16 tile; -1 when
  /// none.
  int64_t fp8MinK;
  /// Whether Triton emits a WMMA with a 16-bit accumulator for these inputs.
  bool f16AccF16;
  bool bf16AccBf16;
  bool fp8AccF16;
};

struct TypedEnv {
  MLIRContext ctx;
  Type f16 = Float16Type::get(&ctx);
  Type bf16 = BFloat16Type::get(&ctx);
  Type fp8 = Float8E4M3FNType::get(&ctx);
  Type fp8e5 = Float8E5M2Type::get(&ctx);
  Type fp4 = Float4E2M1FNType::get(&ctx);
  Type e8m0 = Float8E8M0FNUType::get(&ctx);
  Type e4m3 = fp8;
};

int64_t minKOrNone(FailureOr<int64_t> k) { return failed(k) ? -1 : *k; }

TypedRow typedSnapshot(const char *chip, StringRef arch) {
  TypedEnv e;
  return TypedRow{
      chip,
      getMatrixAccelKind(arch, e.f16, e.f16),
      getMatrixAccelKind(arch, e.fp8, e.fp8),
      getMatrixAccelKind(arch, e.fp8, e.fp8, e.e8m0, e.e8m0),
      getMatrixAccelKind(arch, e.fp4, e.fp4, e.e4m3, e.e4m3),
      minKOrNone(getAccelInstrMinKDim(arch, e.f16, e.f16, 16)),
      minKOrNone(getAccelInstrMinKDim(arch, e.fp8, e.fp8, 16)),
      supports16BitAccumulation(arch, e.f16, e.f16, e.f16),
      supports16BitAccumulation(arch, e.bf16, e.bf16, e.bf16),
      supports16BitAccumulation(arch, e.fp8, e.fp8e5, e.f16),
  };
}

void expectTypedRowEq(const TypedRow &expected, const TypedRow &actual) {
#define ROW_EQ(field) EXPECT_EQ(expected.field, actual.field) << #field
  ROW_EQ(f16);
  ROW_EQ(fp8);
  ROW_EQ(fp8Scaled);
  ROW_EQ(fp4E4M3Scaled);
  ROW_EQ(f16MinK);
  ROW_EQ(fp8MinK);
  ROW_EQ(f16AccF16);
  ROW_EQ(bf16AccBf16);
  ROW_EQ(fp8AccF16);
#undef ROW_EQ
}

// clang-format off
//
// Columns, in order:
//   chip, f16, fp8, fp8 + E8M0 scales, fp4 + E4M3 scales, f16 min K, fp8 min K,
//   f16 acc in f16, bf16 acc in bf16, fp8 acc in f16
//
// gfx90a / gfx942 report MFMA for OCP fp8 because Triton rewrites those inputs
// to f16 on MFMA v<=3; archSupportsAccelFp8 is the native-fp8 question.
constexpr MatrixAccelKind N = MatrixAccelKind::None, M = MatrixAccelKind::MFMA,
                          W = MatrixAccelKind::WMMA,
                          SM = MatrixAccelKind::ScaledMFMA,
                          SW = MatrixAccelKind::ScaledWMMA;
const TypedRow kTypedGolden[] = {
  {"gfx90a",          M, M, M,  N,  16, 16, F, F, F},
  {"gfx942",          M, M, M,  N,  16, 16, F, F, F},
  {"gfx950",          M, M, SM, N,  16, 32, F, F, F},
  {"gfx1100",         W, N, N,  N,  16, -1, F, F, F},
  {"gfx1101",         W, N, N,  N,  16, -1, F, F, F},
  {"gfx1102",         W, N, N,  N,  16, -1, F, F, F},
  {"gfx1151",         W, N, N,  N,  16, -1, F, F, F},
  {"gfx1170",         W, W, W,  N,  16, 16, F, F, F},
  {"gfx1200",         W, W, W,  N,  16, 16, F, F, F},
  {"gfx1201",         W, W, W,  N,  16, 16, F, F, F},
  {"gfx1250",         W, W, SW, SW, 32, 64, T, F, T},
  // gfx1250-strict has no WMMA with an f16 / bf16 / fp8 accumulator, which is
  // the only thing it changes here. Its restricted-instruction set also drops
  // the f16 and fp8 WMMAs with an f32 accumulator, so Triton upcasts those dots
  // and uses a different instruction; the matrix-acceleration probes ignore
  // the restriction, so the K cells below are those of the unrestricted chip.
  {"gfx1250-strict",  W, W, SW, SW, 32, 64, F, F, F},
  {"gfx1251",         W, W, SW, SW, 32, 64, T, F, T},
};
// clang-format on

} // namespace

TEST(AmdArchDbGoldenTest, PerChipTable) {
  for (const ArchRow &expected : kGolden) {
    SCOPED_TRACE(expected.chip);
    expectRowEq(expected, snapshot(expected.chip, expected.chip));
  }
}

// rock.arch attributes and device queries spell the target in several ways.
// Each spelling has to resolve to exactly the same row as the bare chip name.
TEST(AmdArchDbGoldenTest, ArchSpellingsAgree) {
  for (const ArchRow &expected : kGolden) {
    std::string chip = expected.chip;
    for (const std::string &spelling : {
             "amdgcn-amd-amdhsa:" + chip,
             "amdgcn-amd-amdhsa:" + chip + ":sramecc+:xnack-",
             "amdgcn-amd-amdhsa--" + chip,
             chip + ":xnack+",
         }) {
      SCOPED_TRACE(spelling);
      expectRowEq(expected, snapshot(expected.chip, spelling));
    }
  }
}

TEST(AmdArchDbGoldenTest, TypedPerChipTable) {
  for (const TypedRow &expected : kTypedGolden) {
    SCOPED_TRACE(expected.chip);
    expectTypedRowEq(expected, typedSnapshot(expected.chip, expected.chip));
  }
}

TEST(AmdArchDbGoldenTest, TypedArchSpellingsAgree) {
  for (const TypedRow &expected : kTypedGolden) {
    std::string chip = expected.chip;
    for (const std::string &spelling : {
             "amdgcn-amd-amdhsa:" + chip,
             "amdgcn-amd-amdhsa:" + chip + ":sramecc+:xnack-",
             chip + ":xnack+",
         }) {
      SCOPED_TRACE(spelling);
      expectTypedRowEq(expected, typedSnapshot(expected.chip, spelling));
    }
  }
}

// gfx1250-strict is a code-object variant of gfx1250: every query agrees with
// the base chip except the ones that ask Triton's WMMA table, which hides the
// instructions the variant disables.
TEST(AmdArchDbGoldenTest, Gfx1250StrictOnlyDiffersInDisabledWmma) {
  TypedRow base = typedSnapshot("gfx1250", "gfx1250");
  TypedRow strict = typedSnapshot("gfx1250-strict", "gfx1250-strict");
  EXPECT_TRUE(base.f16AccF16);
  EXPECT_TRUE(base.fp8AccF16);
  EXPECT_FALSE(strict.f16AccF16);
  EXPECT_FALSE(strict.bf16AccBf16);
  EXPECT_FALSE(strict.fp8AccF16);
  // Everything else agrees, including the scaled formats, which the variant
  // keeps.
  EXPECT_EQ(base.f16, strict.f16);
  EXPECT_EQ(base.fp8, strict.fp8);
  EXPECT_EQ(base.fp8Scaled, strict.fp8Scaled);
  EXPECT_EQ(base.fp4E4M3Scaled, strict.fp4E4M3Scaled);
  EXPECT_TRUE(isKnownArch("gfx1250-strict"));
  EXPECT_TRUE(isKnownArch("amdgcn-amd-amdhsa:gfx1250-strict:sramecc+"));
}

TEST(AmdArchDbGoldenTest, EveryTableChipIsKnown) {
  for (const ArchRow &row : kGolden)
    EXPECT_TRUE(isKnownArch(row.chip)) << row.chip;
  for (const TypedRow &row : kTypedGolden)
    EXPECT_TRUE(isKnownArch(row.chip)) << row.chip;
}

// Chips Triton dropped (gfx906, gfx908, gfx1010, gfx1030) and strings that
// name no chip at all have no ISA family. isKnownArch says so without
// aborting, and every other query reports the arch in a fatal error rather
// than guessing an answer.
TEST(AmdArchDbGoldenTest, DroppedArchesAreUnknown) {
  for (const char *arch :
       {"gfx906", "gfx908", "gfx1010", "gfx1030", "gfx999", "badarch", ""})
    EXPECT_FALSE(isKnownArch(arch)) << arch;
}

TEST(AmdArchDbGoldenDeathTest, DroppedArchesAreAnError) {
  constexpr const char *kMsg = "unsupported AMD GPU architecture 'gfx908'";
  EXPECT_DEATH((void)getArch("gfx908"), kMsg);
  EXPECT_DEATH((void)isCDNA("gfx908"), kMsg);
  EXPECT_DEATH((void)getMfmaVersion("gfx908"), kMsg);
  EXPECT_DEATH((void)getWmmaVersion("gfx908"), kMsg);
  EXPECT_DEATH((void)getWaveSize("gfx908"), kMsg);
  EXPECT_DEATH((void)getLDSSize("gfx908"), kMsg);
  EXPECT_DEATH((void)getMinNumCU("gfx908"), kMsg);
  EXPECT_DEATH((void)getMaxNumChiplets("gfx908"), kMsg);
  EXPECT_DEATH((void)getMaxWavesPerEU("gfx908"), kMsg);
  EXPECT_DEATH((void)getVGPRsPerEU("gfx908"), kMsg);
  EXPECT_DEATH((void)getBufferNumRecordsWidth("gfx908"), kMsg);
  EXPECT_DEATH((void)getMaxKpack("gfx908"), kMsg);
  EXPECT_DEATH((void)supportsTDM("gfx908"), kMsg);
  EXPECT_DEATH((void)archSupportsAccelFp8("gfx908"), kMsg);
}
