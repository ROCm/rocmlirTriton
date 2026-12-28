//===- AmdArchDb.cpp - Database of AMD GPU features ------------------===//
//
// Part of the MLIR Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Rock/IR/AmdArchDb.h"

#include "mlir/Dialect/Rock/utility/loweringUtils.h"
#include "mlir/Dialect/Rock/utility/tritonUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/TypeUtilities.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/TargetParser/AMDGPUTargetParser.h"

// Include Triton AMD APIs for intrinsic selection
#include "Dialect/TritonAMDGPU/IR/TargetFeatures.h"
#include "TritonAMDGPUTransforms/MfmaGroup.h"
#include "TritonAMDGPUTransforms/WmmaGroup.h"

// triton::AMD::TargetInfo
#include "lib/TritonAMDGPUToLLVM/TargetInfo.h"

#include <cassert>

#define DEBUG_TYPE "rock-amd-arch-db"

using namespace mlir;
using namespace mlir::rock;
using namespace mlir::triton::amdgpu;

std::tuple<StringRef, unsigned> mlir::rock::parseArchString(StringRef arch) {
  std::tuple<StringRef, unsigned> ret("", 0);

  StringRef firstPart, remainingParts;
  std::tie(firstPart, remainingParts) = arch.split(':');
  auto chipPos = firstPart.find("gfx");
  if (chipPos != StringRef::npos) {
    firstPart = firstPart.substr(chipPos);
  } else {
    std::tie(firstPart, remainingParts) = remainingParts.split(':');
  }
  std::get<0>(ret) = firstPart;

  return ret;
}

std::tuple<ISAFamily, StringRef> mlir::rock::getArch(StringRef arch) {
  auto [chip, _] = parseArchString(arch);
  ISAFamily isaFamily = TargetFeatures(chip).getISAFamily();
  if (isaFamily == ISAFamily::Unknown) {
    llvm_unreachable("Unknown chip");
  }
  return std::make_tuple(isaFamily, chip);
}

bool mlir::rock::isCDNA(StringRef arch) {
  auto [isaFamily, _] = getArch(arch);
  return triton::amdgpu::isCDNA(isaFamily);
}

bool mlir::rock::isRDNA(StringRef arch) {
  auto [isaFamily, _] = getArch(arch);
  return triton::amdgpu::isRDNA(isaFamily);
}

//===----------------------------------------------------------------------===//
// Matrix Acceleration Support Detection (using Triton APIs)
//===----------------------------------------------------------------------===//

/// The M and N extent of every WMMA intrinsic, across RDNA3/RDNA4 and both the
/// plain and scaled flavours: only kDim varies (16, 32, 64, 128).
/// Mirror of the `wmmaMap` entries in
/// `external/triton/third_party/amd/lib/TritonAMDGPUTransforms/WmmaGroup.cpp`
static constexpr unsigned kWmmaNonKDim = 16;

/// Check if MFMA is supported for the given types on the specified version.
/// Triton's MfmaIntrinsic::selectFor() requires tile dimensions, but we only
/// want to know if ANY MFMA intrinsic exists for these types. We try all known
/// tile sizes that MFMA intrinsics use across AMD CDNA architectures.
///
/// Note: If AMD adds new MFMA tile sizes in future architectures, this list
/// would need to be updated. Consider proposing an "hasTypeSupport" API to
/// upstream Triton to eliminate this maintenance burden.
///
/// \param withScale If true, check for scaled MFMA support (CDNA4 with
///                  F8/F6/F4 types). Scaled MFMA only supports 16x16 and 32x32.
static bool hasMfmaSupport(Location loc, int mfmaVersion, Type elemA,
                           Type elemB, bool withScale) {
  // Scaled MFMA (with withScale=true in selectFor) is only available on CDNA4
  // (mfmaVersion 4). For gfx1250, scaled operations use WMMA, not MFMA.
  if (withScale && mfmaVersion < 4)
    return false;

  // All known MFMA tile sizes across CDNA2/CDNA3/CDNA4:
  // - 16x16: mfma_f32_16x16x*, mfma_i32_16x16x*,
  // mfma_scale_f32_16x16x128_f8f6f4
  // - 32x32: mfma_f32_32x32x*, mfma_i32_32x32x*, mfma_scale_f32_32x32x64_f8f6f4
  // - 4x64/64x4: specialized shapes for certain types (not for scaled)
  // For scaled MFMA, only 16x16 and 32x32 are available.
  static constexpr std::pair<unsigned, unsigned> regularMfmaTileSizes[] = {
      {16, 16}, {32, 32}, {4, 64}, {64, 4}};
  static constexpr std::pair<unsigned, unsigned> scaledMfmaTileSizes[] = {
      {16, 16}, {32, 32}};

  auto tileSizes = withScale ? llvm::ArrayRef(scaledMfmaTileSizes)
                             : llvm::ArrayRef(regularMfmaTileSizes);

  // Use a large K value (larger than any kDim in the database) so selectFor()
  // always matches if the type combination exists, regardless of actual K.
  constexpr unsigned largeK = 512;

  for (auto [mDim, nDim] : tileSizes) {
    auto result = MfmaIntrinsic::selectFor(loc, mfmaVersion, mDim, nDim, largeK,
                                           elemA, elemB, withScale,
                                           /*useTF32=*/false);
    if (succeeded(result))
      return true;
  }
  return false;
}

/// Types the gfx1250 scaled WMMA path can lower. The f8f6f4 instruction
/// also encodes f6E2M3FN and f6E3M2FN, but Triton's scaled-WMMA lowering
/// rejects FP6, so those types stay off this path.
static bool isScaledWmmaType(Type type) {
  return isa<Float8E4M3FNType, Float8E5M2Type, Float4E2M1FNType>(type);
}

/// Check if scaled WMMA is supported for the given types.
/// gfx1250 (WMMA version 3) scales f8/f4 inputs with the dedicated
/// `v_wmma_scale` (block 32) and `v_wmma_scale16` (block 16) instructions.
/// Those live in Triton's WmmaScaleIntrinsic table, not in the unscaled
/// WmmaIntrinsic table (which has no f4 entries). The 16x16x128 f8f6f4
/// intrinsic covers every pair this function accepts, including mixed f8/f4.
/// With a `quantBlockSize`, only the instruction for that block size counts;
/// without one, either block size is enough.
static bool hasScaledWmmaSupport(int wmmaVersion, Type elemA, Type elemB,
                                 Type elemOut,
                                 std::optional<int64_t> quantBlockSize) {
  // Scaled WMMA is only available on gfx1250 (wmmaVersion 3)
  if (wmmaVersion < 3)
    return false;
  if (!isScaledWmmaType(elemA) || !isScaledWmmaType(elemB))
    return false;

  // WmmaScaleIntrinsic::get keys on the instruction family, not the element
  // types, so the isScaledWmmaType filter above is what excludes f16/f6.
  auto supports = [&](bool isScale16) {
    return succeeded(WmmaScaleIntrinsic::get(
        wmmaVersion, kWmmaNonKDim, kWmmaNonKDim, elemA, elemB, elemOut,
        isScale16, /*isTransposed=*/false));
  };
  if (quantBlockSize)
    return supports(/*isScale16=*/*quantBlockSize == 16);
  return supports(/*isScale16=*/false) || supports(/*isScale16=*/true);
}

static bool isE8M0ScaleType(Type scaleType) {
  Type elem = getElementTypeOrSelf(scaleType);
  return isa<Float8E8M0FNUType>(elem) || elem.isInteger(8);
}

static bool isE4M3ScaleType(Type scaleType) {
  return isa<Float8E4M3FNType>(getElementTypeOrSelf(scaleType));
}

static bool isConcreteScaleType(Type scaleType) {
  return static_cast<bool>(scaleType) &&
         (isE8M0ScaleType(scaleType) || isE4M3ScaleType(scaleType));
}

bool mlir::rock::isLegalScaledWmmaTypeCombo(StringRef arch, Type elemA,
                                            Type scaleA, Type elemB,
                                            Type scaleB) {
  auto [isaFamily, _] = getArch(arch);
  if (rock::getWmmaVersion(isaFamily) != 3)
    return false;
  if (!scaleA || !scaleB)
    return false;
  elemA = getElementTypeOrSelf(elemA);
  elemB = getElementTypeOrSelf(elemB);

  auto isF8 = [](Type type) {
    return isa<Float8E4M3FNType, Float8E5M2Type>(type);
  };
  auto isF4 = [](Type type) { return isa<Float4E2M1FNType>(type); };
  const bool aF8 = isF8(elemA);
  const bool bF8 = isF8(elemB);
  const bool aF4 = isF4(elemA);
  const bool bF4 = isF4(elemB);
  if (!(aF8 || aF4) || !(bF8 || bF4))
    return false;

  const bool aE8 = isE8M0ScaleType(scaleA);
  const bool bE8 = isE8M0ScaleType(scaleB);
  const bool aE4 = isE4M3ScaleType(scaleA);
  const bool bE4 = isE4M3ScaleType(scaleB);
  // Block 32 (`v_wmma_scale`) and block 16 (`v_wmma_scale16`) share this set.
  if (aE8 && bE8)
    return true;
  if (aF8 && bF4 && aE8 && bE4)
    return true;
  if (aF4 && bF8 && aE4 && bE8)
    return true;
  if (aF4 && bF4 && aE4 && bE4)
    return true;
  return false;
}

/// Check if WMMA is supported for the given types on the specified version.
static bool hasWmmaSupport(int wmmaVersion, Type elemA, Type elemB,
                           Type elemOut) {
  // Use a large K so selectFor() matches whichever kDim the table offers.
  constexpr unsigned largeK = 512;

  auto result = WmmaIntrinsic::selectFor(
      wmmaVersion, kWmmaNonKDim, kWmmaNonKDim, largeK, elemA, elemB, elemOut);
  return succeeded(result);
}

MatrixAccelKind
mlir::rock::getMatrixAccelKind(StringRef arch, Type inputTypeA, Type inputTypeB,
                               Type scaleAType, Type scaleBType,
                               std::optional<int64_t> quantBlockSize) {
  auto [isaFamily, _] = getArch(arch);

  // Get element types if these are shaped types
  Type elemA = getElementTypeOrSelf(inputTypeA);
  Type elemB = getElementTypeOrSelf(inputTypeB);

  // We always use f32 or i32 for output element
  Type elemOut = rock::getAccType(elemA, elemB);

  // We need an MLIRContext for creating a dummy location
  MLIRContext *ctx = elemA.getContext();
  Location loc = UnknownLoc::get(ctx);

  // Determine if scales are provided
  bool hasScales =
      static_cast<bool>(scaleAType) || static_cast<bool>(scaleBType);

  // E4M3 scales are the gfx1250 WMMA format. The MFMA path bitcasts every
  // scale to i8, which the hardware reads as E8M0, so an E4M3 scale must not
  // be classified as ScaledMFMA. It is ScaledWMMA only on WMMA version 3.
  auto isE4M3Scale = [](Type scaleType) {
    return static_cast<bool>(scaleType) &&
           isa<Float8E4M3FNType>(getElementTypeOrSelf(scaleType));
  };
  bool e4m3Scale = isE4M3Scale(scaleAType) || isE4M3Scale(scaleBType);
  int wmmaVersion = rock::getWmmaVersion(isaFamily);
  if (e4m3Scale && !archSupportsE4M3BlockScales(arch))
    return MatrixAccelKind::None;

  // Check MFMA support (CDNA architectures)
  int mfmaVersion = rock::getMfmaVersion(isaFamily);
  if (mfmaVersion > 0 && !e4m3Scale) {
    // Scaled MFMA requires: CDNA4 (version 4) + F8/F6/F4 input types
    // This mirrors AccelerateAMDMatmul.cpp:
    bool canUseScaledMfma =
        hasScales && mfmaVersion == 4 && isF8F6F4(elemA) && isF8F6F4(elemB);

    if (canUseScaledMfma &&
        hasMfmaSupport(loc, mfmaVersion, elemA, elemB, /*withScale=*/true)) {
      return MatrixAccelKind::ScaledMFMA;
    }
    // Fallback to regular MFMA (either no scales, or scaled failed)
    if (hasMfmaSupport(loc, mfmaVersion, elemA, elemB, /*withScale=*/false)) {
      return MatrixAccelKind::MFMA;
    }
  }

  // Check WMMA support (RDNA architectures)
  if (wmmaVersion > 0) {
    // Scaled WMMA requires gfx1250 (version 3) and f8E4M3FN / f8E5M2 /
    // f4E2M1FN, including mixed f8/f4. FP6 is a hardware format on the same
    // instruction, but Triton does not lower it.
    bool canUseScaledWmma = hasScales && wmmaVersion >= 3 &&
                            isScaledWmmaType(elemA) && isScaledWmmaType(elemB);

    if (canUseScaledWmma && hasScaledWmmaSupport(wmmaVersion, elemA, elemB,
                                                 elemOut, quantBlockSize)) {
      // Dummy scale types (the arch probe passes f32 or f8E5M2) only mean
      // "scales are present". A real E8M0/E4M3 pair has to be one of the
      // combinations the scale and scale16 instructions accept.
      bool concreteScales =
          isConcreteScaleType(scaleAType) && isConcreteScaleType(scaleBType);
      if (!concreteScales || isLegalScaledWmmaTypeCombo(arch, elemA, scaleAType,
                                                        elemB, scaleBType))
        return MatrixAccelKind::ScaledWMMA;
    }
    // Fallback to regular WMMA. An E4M3 scale has no unscaled lowering.
    if (!e4m3Scale && hasWmmaSupport(wmmaVersion, elemA, elemB, elemOut)) {
      return MatrixAccelKind::WMMA;
    }
  }

  return MatrixAccelKind::None;
}

MatrixAccelKind
mlir::rock::getMatrixAccelKind(StringRef arch,
                               RockGemmWrapperInterface gemmOp) {
  Type aType = gemmOp.getAType();
  Type bType = gemmOp.getBType();
  Type scaleAType = gemmOp.getScaleAType();
  Type scaleBType = gemmOp.getScaleBType();
  std::optional<int64_t> quantBlockSize;
  if (auto gemm = dyn_cast<GemmOp>(gemmOp.getOperation()))
    quantBlockSize = gemm.getQuantBlockSize();
  return getMatrixAccelKind(arch, aType, bType, scaleAType, scaleBType,
                            quantBlockSize);
}

bool mlir::rock::hasAccel(StringRef arch,
                          RockGemmGemmWrapperInterface gemmGemmOp) {
  auto [firstGemm, secondGemm] = getMatrixAccelKind(arch, gemmGemmOp);
  return firstGemm != MatrixAccelKind::None &&
         secondGemm != MatrixAccelKind::None;
}

std::pair<MatrixAccelKind, MatrixAccelKind>
mlir::rock::getMatrixAccelKind(StringRef arch,
                               RockGemmGemmWrapperInterface gemmGemmOp) {
  Type aType = gemmGemmOp.getAType();
  Type bType = gemmGemmOp.getBType();
  Type cType = gemmGemmOp.getCType();

  // TODO: no scaled gemms for attention yet
  Type scaleAType = nullptr;
  Type scaleBType = nullptr;
  auto kindFirstGemm =
      getMatrixAccelKind(arch, aType, bType, scaleAType, scaleBType);
  // we convert the output of A*B to cType
  auto kindSecondGemm =
      getMatrixAccelKind(arch, cType, cType, scaleAType, scaleBType);

  return std::make_pair(kindFirstGemm, kindSecondGemm);
}

bool mlir::rock::hasAccel(StringRef arch, RockGemmWrapperInterface gemmOp) {
  return getMatrixAccelKind(arch, gemmOp) != MatrixAccelKind::None;
}

FailureOr<int64_t>
mlir::rock::getAccelInstrMinKDim(StringRef arch, Type inputTypeA,
                                 Type inputTypeB, uint32_t instrNonKDim,
                                 Type scaleAType, Type scaleBType) {
  MatrixAccelKind accelKind =
      getMatrixAccelKind(arch, inputTypeA, inputTypeB, scaleAType, scaleBType);
  if (accelKind == MatrixAccelKind::None)
    return failure();

  Type elemA = getElementTypeOrSelf(inputTypeA);
  Type elemB = getElementTypeOrSelf(inputTypeB);
  Type elemOut = rock::getAccType(elemA, elemB);
  auto [isaFamily, _] = getArch(arch);

  // Both selectFor()s walk their candidates widest-K first and then fall
  // through to "the only / smallest-K intrinsic", so an input K of zero skips
  // every candidate and lands on exactly the one we are asking for.
  constexpr unsigned narrowest = 0;

  if (accelKind == MatrixAccelKind::WMMA ||
      accelKind == MatrixAccelKind::ScaledWMMA) {
    // Scaled WMMA always consumes K=128. The unscaled f8 table also has a
    // K=64 instruction, which cannot carry the scale operands.
    if (accelKind == MatrixAccelKind::ScaledWMMA) {
      int wmmaVersion = rock::getWmmaVersion(isaFamily);
      auto scaleInstr = WmmaScaleIntrinsic::get(
          wmmaVersion, kWmmaNonKDim, kWmmaNonKDim, elemA, elemB, elemOut,
          /*isScale16=*/false, /*isTransposed=*/false);
      if (succeeded(scaleInstr))
        return static_cast<int64_t>(scaleInstr->kDim);
    }
    auto instr = WmmaIntrinsic::selectFor(rock::getWmmaVersion(isaFamily),
                                          kWmmaNonKDim, kWmmaNonKDim, narrowest,
                                          elemA, elemB, elemOut);

    assert(succeeded(instr) && "WMMA arch has no intrinsic for its own types");
    if (failed(instr))
      return failure();
    return instr->kDim;
  }

  MLIRContext *ctx = elemA.getContext();
  auto instr = MfmaIntrinsic::selectFor(
      UnknownLoc::get(ctx), rock::getMfmaVersion(isaFamily), instrNonKDim,
      instrNonKDim, narrowest, elemA, elemB,
      /*withScale=*/accelKind == MatrixAccelKind::ScaledMFMA,
      /*useTF32=*/false);
  if (failed(instr))
    return failure();
  return instr->kDim;
}

FailureOr<int64_t> mlir::rock::getAccelInstrMinKDim(
    StringRef arch, RockGemmWrapperInterface gemmOp, uint32_t instrNonKDim) {
  return getAccelInstrMinKDim(arch, gemmOp.getAType(), gemmOp.getBType(),
                              instrNonKDim, gemmOp.getScaleAType(),
                              gemmOp.getScaleBType());
}

bool mlir::rock::archSupportsAccelFp8(StringRef arch) {
  // Hardware-capability check via the underlying MFMA / WMMA version tables.
  // We deliberately do NOT probe through getMatrixAccelKind here, because
  // Triton's composeMfmaKeyFor silently rewrites OCP FP8 (E4M3FN / E5M2)
  // inputs to f16 on any MFMA v<=3 (see MfmaGroup.cpp), which would make
  // such a probe report MFMA success on  CDNA2 / CDNA3 even though
  // those archs have no native FP8 intrinsics. The version cut-offs below
  // mirror the Triton MFMA / WMMA databases:
  //   - MFMA v3 (CDNA3 / gfx942) : FNUZ FP8 native.
  //   - MFMA v4 (CDNA4 / gfx950) : FNUZ + OCP FP8 native.
  //   - WMMA v2 (RDNA4 / gfx12*) : OCP FP8 native.
  //   - WMMA v3 (gfx1250)        : OCP FP8 native.
  auto [isaFamily, _] = getArch(arch);
  return rock::getMfmaVersion(isaFamily) >= 3 ||
         rock::getWmmaVersion(isaFamily) >= 2;
}

bool mlir::rock::archSupportsScaledGemm(StringRef arch) {
  // Probe both FP8 variants via getMatrixAccelKind with a non-null scale type
  // so this stays in sync with the actual ScaledMFMA / ScaledWMMA dispatch:
  // CDNA4 (gfx950) handles scaled MFMA over F8/F6/F4; GFX1250 handles scaled
  // WMMA over F8E4M3 / F8E5M2 / F4E2M1.
  MLIRContext ctx;
  Builder b(&ctx);
  Type scale = b.getF8E5M2Type();
  for (Type fp8 : {Type(Float8E4M3FNUZType::get(&ctx)),
                   Type(Float8E4M3FNType::get(&ctx))}) {
    MatrixAccelKind k = getMatrixAccelKind(arch, fp8, fp8, scale, scale);
    if (k == MatrixAccelKind::ScaledMFMA || k == MatrixAccelKind::ScaledWMMA)
      return true;
  }
  return false;
}

bool mlir::rock::archSupportsE4M3BlockScales(StringRef arch) {
  auto [isaFamily, _] = getArch(arch);
  return rock::getWmmaVersion(isaFamily) == 3;
}

bool mlir::rock::archSupportsNonKPackedScaledInput(StringRef arch) {
  // Only CDNA4 (gfx950) scaled MFMA implements that path (via
  // ds_load_tr_b4). GFX1250 scaled WMMA supports this in hardware,
  // but Triton does not currently support it.
  //
  // NOTE 1: the "K-pack" here is different from the `kpack` in the perf-config
  // This kpack is the per-operand bool `matrixA/BKPack` (-> `lhs/rhs_k_pack` on
  // tt.dot_scaled): for a sub-byte (fp4) operand it says whether the two 4-bit
  // values packed into an i8 are adjacent along K (true) or along M/N (false).
  //
  // NOTE 2: Triton supports emulating non-K-packed scaled input in software via
  // DecomposeScaledBlocked, but this is currently broken on gfx1250. It crashes
  // with: error: 'ttg.convert_layout' op requires the same shape for all
  // operands and results
  //
  // TODO: In the future, whenever DecomposeScaledBlocked is fixed on gfx1250,
  // or the native path for gfx1250 is implemented, we should add gfx1250 here.
  auto [isaFamily, _] = getArch(arch);
  return isaFamily == ISAFamily::CDNA4;
}

int64_t mlir::rock::getMaxNumChiplets(StringRef arch) {
  auto [isaFamily, _] = getArch(arch);

  switch (isaFamily) {
  case ISAFamily::CDNA3:
  case ISAFamily::CDNA4:
  case ISAFamily::CDNA5:
    return 8;
  default:
    return 1;
  }
  return 1;
}

int64_t mlir::rock::inferNumChiplets(StringRef arch, int64_t numCUs) {
  auto [isaFamily, _] = getArch(arch);
  switch (isaFamily) {
  case ISAFamily::CDNA3:
    if (numCUs == 304)
      return 8;
    if (numCUs == 228) // MI300A: 6 XCDs of 38 CUs
      return 6;
    if (numCUs == 80)
      return 4;
    return 1;
  case ISAFamily::CDNA4:
    if (numCUs == 256)
      return 8;
    if (numCUs == 128)
      return 4;
    if (numCUs == 64)
      return 2;
    return 1;
  case ISAFamily::CDNA5:
    if (numCUs == 256)
      return 8;
    return 1;
  case ISAFamily::Unknown:
  case ISAFamily::CDNA2:
  case ISAFamily::RDNA3:
  case ISAFamily::RDNA4m:
  case ISAFamily::RDNA4:
    return 1;
  }
  llvm_unreachable("unhandled ISAFamily in inferNumChiplets");
}

std::optional<ComputePartitionMode>
mlir::rock::parseComputePartition(StringRef name) {
  std::string upper = name.trim().upper();
  int parsed = StringSwitch<int>(upper)
                   .Case("SPX", static_cast<int>(ComputePartitionMode::SPX))
                   .Case("DPX", static_cast<int>(ComputePartitionMode::DPX))
                   .Case("TPX", static_cast<int>(ComputePartitionMode::TPX))
                   .Case("QPX", static_cast<int>(ComputePartitionMode::QPX))
                   .Case("CPX", static_cast<int>(ComputePartitionMode::CPX))
                   .Default(-1);
  if (parsed < 0)
    return std::nullopt;
  return static_cast<ComputePartitionMode>(parsed);
}

std::optional<ComputePartitionMode>
mlir::rock::parseComputePartitionText(StringRef text) {
  std::optional<ComputePartitionMode> found;
  for (size_t i = 0, e = text.size(); i < e;) {
    while (i < e && !llvm::isAlnum(text[i]))
      ++i;
    size_t start = i;
    while (i < e && llvm::isAlnum(text[i]))
      ++i;
    if (start == i)
      break;
    std::optional<ComputePartitionMode> mode =
        parseComputePartition(text.substr(start, i - start));
    if (!mode)
      continue;
    if (found && *found != *mode)
      return std::nullopt;
    found = mode;
  }
  return found;
}

std::optional<int64_t>
mlir::rock::numChipletsForPartition(StringRef arch,
                                    ComputePartitionMode partition) {
  auto [isaFamily, _] = getArch(arch);
  // Per-device XCD count for a published mode. SPX is deliberately absent:
  // it means "every XCD of this die", and the die size (MI300X 8 vs MI300A
  // 6, or a harvested part) is not in the mode. Callers fall back to
  // inferNumChiplets for that. gfx1250 has no published partition map.
  if (isaFamily == ISAFamily::CDNA3) {
    switch (partition) {
    case ComputePartitionMode::DPX:
      return 4; // MI300X/MI325X: two devices, 4 XCDs each
    case ComputePartitionMode::TPX:
      return 2; // MI300A: three devices, 2 XCDs each
    case ComputePartitionMode::CPX:
      return 1;
    case ComputePartitionMode::SPX:
    case ComputePartitionMode::QPX:
      return std::nullopt;
    }
  }
  if (isaFamily == ISAFamily::CDNA4) {
    switch (partition) {
    case ComputePartitionMode::DPX:
      return 4;
    case ComputePartitionMode::QPX:
      return 2;
    case ComputePartitionMode::CPX:
      return 1;
    case ComputePartitionMode::SPX:
    case ComputePartitionMode::TPX:
      return std::nullopt;
    }
  }
  return std::nullopt;
}

int64_t
mlir::rock::resolveNumChiplets(StringRef arch, int64_t numCUs,
                               std::optional<ComputePartitionMode> partition) {
  if (partition) {
    if (std::optional<int64_t> fromPartition =
            numChipletsForPartition(arch, *partition))
      return *fromPartition;
  }
  return inferNumChiplets(arch, numCUs);
}

int64_t mlir::rock::getMinNumCU(StringRef arch) {
  auto [isaFamily, _] = getArch(arch);

  switch (isaFamily) {
  case ISAFamily::CDNA2:
    return 104;
  case ISAFamily::CDNA3:
    return 20;
  case ISAFamily::CDNA4:
    return 256;
  case ISAFamily::RDNA3:
  case ISAFamily::RDNA4m:
    return 2;
  case ISAFamily::RDNA4:
    return 12;
  case ISAFamily::CDNA5:
    return 256;
  case ISAFamily::Unknown:
    return 1;
  }
  llvm_unreachable("unhandled ISAFamily in getMinNumCU");
}

int64_t mlir::rock::getWaveSize(StringRef arch) {
  auto [_, chip] = getArch(arch);
  triton::AMD::TargetInfo targetInfo(chip.str());
  return targetInfo.getWarpSize();
}

int64_t mlir::rock::getLDSSize(StringRef arch) {
  auto [_, chip] = getArch(arch);
  triton::AMD::TargetInfo targetInfo(chip.str());
  return targetInfo.getSharedMemorySize();
}

int64_t mlir::rock::getLastLevelCacheSize(StringRef arch) {
  auto [isaFamily, chip] = getArch(arch);

  constexpr int64_t kKiB = 1024;
  constexpr int64_t kMiB = 1024 * kKiB;

  // The gfx11xx / gfx12xx ISA families each span both discrete parts
  // with a memory-attached last level cache (Infinity Cache / MALL) and APUs,
  // most of which stop at an L2 of 2 MiB or less - though gfx1151 shows an APU
  // can carry a MALL too. Either way the answer is not a property of the
  // family, whose maximum overshoots a MALL-less APU by up to 512x. Chips whose
  // configuration is published are therefore listed individually. Where a chip
  // ships in several cache configurations (gfx1100 at 96/80/64 MiB, gfx1201 at
  // 64/48 MiB, ...) the largest is used, so that a cache-flush buffer sized
  // from this always covers the live device.
  //
  // gfx11xx / gfx12xx sizes from
  // https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html
  // those come from the per-chip tables amdgpu reports to userspace in
  // drivers/gpu/drm/amd/amdkfd/kfd_crat.c (cache_level 3 where a chip has a
  // MALL, otherwise cache_level 2). Both sources index by product or codename
  // rather than by gfx number, so looking a figure up again means mapping the
  // target back to its chip first.
  int64_t perChipSize =
      llvm::StringSwitch<int64_t>(chip)
          // RDNA3 discrete: Infinity Cache.
          .Case("gfx1100", 96 * kMiB)
          .Case("gfx1101", 64 * kMiB)
          .Case("gfx1102", 32 * kMiB)
          // RDNA3 / RDNA3.5 APUs. An APU is not automatically MALL-less: of
          // these, only gfx1151 has one and the rest stop at their L2.
          .Case("gfx1103", 2 * kMiB)
          .Case("gfx1150", 2 * kMiB)
          .Case("gfx1151", 32 * kMiB) // MALL over a 2 MiB L2
          .Case("gfx1152", 1 * kMiB)
          // TODO(gfx1153): guess, AMD has not published this chip's cache. It
          // is the smallest RDNA3.5 APU, which bounds its L2 above by gfx1152's
          // 1 MiB, and gfx1151 is the only RDNA3.5 APU *known* to carry a MALL
          // - a MALL here would make this value far too small. Replace it once
          // real numbers exist.
          .Case("gfx1153", 1 * kMiB)
          // RDNA4 discrete: Infinity Cache.
          .Case("gfx1200", 32 * kMiB)
          .Case("gfx1201", 64 * kMiB)
          .Default(0);
  if (perChipSize != 0)
    return perChipSize;

  // Chips absent from the table above fall back to their ISA family. This is
  // exact for the single-chip CDNA / GCN5 families and an upper bound
  // elsewhere.
  //
  // TODO(gfx1170, gfx1171, gfx1172): AMD has not published the caches of the
  // gfx117x parts, and being APUs settles nothing - gfx1151 is an APU with a
  // 32 MiB MALL. The family value below is a guess at a bare APU L2, so it
  // under-reports any of these that turns out to carry a MALL, which would
  // under-size a cache-flush buffer rather than merely blunt a load hint. Give
  // each one a per-chip entry as soon as real numbers exist.
  switch (isaFamily) {
  case ISAFamily::CDNA2: // per-GCD
    return 8 * kMiB;
  // Infinity Cache.
  case ISAFamily::CDNA3:
  case ISAFamily::CDNA4:
    return 256 * kMiB;
  case ISAFamily::CDNA5:
    return 192 * kMiB;
  case ISAFamily::RDNA3:
    return 96 * kMiB;
  case ISAFamily::RDNA4m: // guess, see the TODO above
    return 1 * kMiB;
  case ISAFamily::RDNA4:
    return 64 * kMiB;
  case ISAFamily::Unknown: // Unknown arch: assume Infinity-Cache-class LLC.
    return 256 * kMiB;
  }
  llvm_unreachable("unhandled ISAFamily in getLastLevelCacheSize");
}

int64_t mlir::rock::getMaxWavesPerEU(StringRef arch) {
  auto [isaFamily, _] = getArch(arch);

  switch (isaFamily) {
  case ISAFamily::CDNA2:
  case ISAFamily::CDNA3:
  case ISAFamily::CDNA4:
    return 8;
    break;
  case ISAFamily::RDNA3:
  case ISAFamily::RDNA4m:
  case ISAFamily::RDNA4:
  case ISAFamily::CDNA5:
    return 16;
    break;
  default:
    return 1;
  }
  return 1;
}

int64_t mlir::rock::getVGPRsPerEU(StringRef arch) {
  auto [isaFamily, chip] = getArch(arch);

  switch (isaFamily) {
  case ISAFamily::CDNA2:
  case ISAFamily::CDNA3:
  case ISAFamily::CDNA4:
    return 512;
  case ISAFamily::RDNA3:
    // Match LLVM's coverage: getTotalNumVGPRs() in
    // llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp and the
    // Feature1536VGPRs definition / FeatureISAVersion11_* lists in
    // llvm/lib/Target/AMDGPU/AMDGPU.td.
    if (chip == "gfx1100" || chip == "gfx1101" || chip == "gfx1151")
      return 1536;
    return 1024;
  case ISAFamily::RDNA4m:
    return 1024;
  case ISAFamily::RDNA4:
    return 1536;
  case ISAFamily::CDNA5:
    return 1024;
  case ISAFamily::Unknown:
    return 512;
  }
  llvm_unreachable("unhandled ISAFamily in getVGPRsPerEU");
}

bool mlir::rock::supportsMultiCTALaunch(StringRef arch) {
  auto [_, chip] = getArch(arch);
  triton::AMD::TargetInfo targetInfo(chip.str());
  return targetInfo.supportsMultiCTALaunch();
}

int64_t mlir::rock::getMaxNumCTAs(StringRef arch) {
  if (!supportsMultiCTALaunch(arch))
    return 1;
  return 16;
}

// Triton's HIPOptions currently normalizes kpack to 1 only for gfx950 in
// compiler.py. Instead of updating Pipelines.cpp, we make this function
// available here since rock uses this helper earlier for tuning and perf-config
// validation, and applies the same unsupported policy forward to gfx950 and
// future archs instead of generating configs that the backend should not use.
int64_t mlir::rock::getMaxKpack(StringRef arch) {
  // kpack != 1 is unsupported on gfx950 and gfx1250 (and any newer arch);
  // older archs (gfx9 < gfx950, all of gfx11, gfx12 < gfx1250) still
  // accept kpack in {1, 2}.
  auto [chip, _] = parseArchString(arch);
  // A target modifier like gfx1250-strict's "-strict" suffix selects a
  // code-object variant, not a different ISA, so kpack support follows the
  // base arch. Without this the hex parse below just fails on the suffix.
  chip = chip.split('-').first;
  // consume_front does double duty: it checks for the "gfx" prefix and
  // strips it from `chip` in-place when present
  if (!chip.consume_front("gfx"))
    return 1; // not a gfx target -> safest

  // Parse the stripped digits as hex (e.g. "950" -> n = 0x950).
  unsigned n = 0;
  if (chip.getAsInteger(/*radix=*/16, n))
    return 1; // malformed id (e.g. "gfx" alone) -> safest

  if (n < 0x950) // gfx9 pre-CDNA4 (e.g., gfx908/90a)
    return 2;

  if (0x1000 <= n && n < 0x1250) // all of gfx11 + gfx12 < gfx1250
    return 2;

  return 1; // gfx950+, gfx1250+, anything else
}

// A non-power-of-two kPerBlock makes rock-gridwise-gemm-to-blockwise peel the
// K loop into several power-of-two segments. On CDNA4, which copies to LDS
// asynchronously by default, the last segment can copy a tile with fewer rows
// than a warp has lanes, which Triton's CoalesceAsyncCopy turns into a
// direct-to-LDS copy that cannot be lowered, so we neither tune nor accept such
// a kPerBlock there. Enable it on CDNA4 again once the XFAIL test
// mlir/test/rocmlir-driver/gfx942-async-copy-nonpow2-kperblock-narrow-segment.mlir
// passes.
bool mlir::rock::supportsNonPow2KPerBlock(StringRef arch) {
  auto [isaFamily, _] = getArch(arch);
  return isaFamily != ISAFamily::CDNA4;
}

// Decomposing an f32 dot into three bf16 products trades the f32 MFMA
// for the higher throughput bf16 ops. CDNA4 was measured to perform better
// overall with this decomposition.
bool mlir::rock::preferBf16x3ForF32Dot(StringRef arch) {
  auto [isaFamily, _] = getArch(arch);
  return isaFamily == ISAFamily::CDNA4;
}

bool mlir::rock::supportsWgpMode(StringRef arch) {
  auto [chip, _] = parseArchString(arch);
  // A target modifier such as gfx1250-strict's "-strict" suffix selects a
  // code-object variant, not a different GPU.
  chip = chip.split('-').first;
  llvm::AMDGPU::GPUKind kind = llvm::AMDGPU::parseArchAMDGCN(chip);
  if (kind == llvm::AMDGPU::GK_NONE)
    return false;
  return llvm::AMDGPU::getFeatureBitset(kind).test(
      llvm::AMDGPU::FEAT_SUPPORTS_WGP);
}

bool mlir::rock::resolveCuMode(StringRef arch, int64_t useCuMode) {
  return useCuMode == 1 && supportsWgpMode(arch);
}

bool mlir::rock::supportsTDM(StringRef arch) {
  auto [_, chip] = getArch(arch);
  triton::AMD::TargetInfo targetInfo(chip.str());
  return targetInfo.supportsTDM();
}

bool mlir::rock::tritonLowersTanhToNativeInst(StringRef arch) {
  auto [isaFamily, _] = getArch(arch);
  switch (isaFamily) {
  case ISAFamily::CDNA5:
    return true;
  case ISAFamily::Unknown:
  case ISAFamily::CDNA2:
  case ISAFamily::CDNA3:
  case ISAFamily::CDNA4:
  case ISAFamily::RDNA3:
  case ISAFamily::RDNA4m:
  case ISAFamily::RDNA4:
    return false;
  }
  llvm_unreachable("unhandled ISAFamily in tritonLowersTanhToNativeInst");
}
