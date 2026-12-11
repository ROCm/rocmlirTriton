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

// TODO(gfx1310): set to true once ROCm/triton reports gfx1310's 192 KiB of
// LDS (TargetFeatures::getSharedMemorySize); until then it falls through to the
// 64 KiB default and gfx1310's ldsSize cell is not checked. Also re-enable the
// gfx1310 case in AmdArchDbTest.LDSSize.
constexpr bool kGfx1310LdsPinned = false;

/// Compares field by field so a failure names the column that moved.
void expectRowEq(const ArchRow &expected, const ArchRow &actual) {
#define ROW_EQ(field) EXPECT_EQ(expected.field, actual.field) << #field
  ROW_EQ(family);
  ROW_EQ(mfmaVersion);
  ROW_EQ(wmmaVersion);
  ROW_EQ(isCDNA);
  ROW_EQ(isRDNA);
  ROW_EQ(waveSize);
  if (kGfx1310LdsPinned || StringRef(expected.chip) != "gfx1310")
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
  // GFX1310
  {"gfx1310", ISAFamily::GFX1310, 0, 0, F, T, 32, 192 * kKiB, 16, 1024,  32, 1, 256 * kMiB, 45, F,  1, F, 1, T, F, F, F, F, F},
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
