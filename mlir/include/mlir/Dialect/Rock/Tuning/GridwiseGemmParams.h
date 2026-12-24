//===- GridwiseGemmParams.h - MLIR tuning parameter generation ------------===//
//
// Part of the MLIR Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines MLIR tuning parameter generation for single-gemm ops
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_ROCK_GRIDWISE_GEMM_PARAMS_H
#define MLIR_DIALECT_ROCK_GRIDWISE_GEMM_PARAMS_H

#include "mlir/Dialect/Rock/IR/AmdArchDb.h"
#include "mlir/Dialect/Rock/IR/GemmSize.h"
#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/Dialect/Rock/IR/RockGemmWrapperInterface.h"
#include "mlir/Dialect/Rock/Tuning/ParamLookupTable.h"
#include "mlir/Dialect/Rock/utility/KnobUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cstdint>
#include <optional>

namespace llvm {
class raw_ostream;
} // end namespace llvm

namespace mlir {
class Type;
namespace rock {
enum class GemmDimension : uint32_t { G = 0, K = 1, MorN = 2 };
llvm::raw_ostream &operator<<(llvm::raw_ostream &os, GemmDimension dim);

// This core function to calculate the required padding amount
// given a gemm size.
std::optional<GemmSize> calculatePadding(int64_t kPerBlock, int64_t mPerBlock,
                                         int64_t nPerBlock,
                                         const GemmSize &gemmSize);

GemmSize calculatePaddedGemmSize(int64_t kPerBlock, int64_t mPerBlock,
                                 int64_t nPerBlock, GemmSize gemmSize);

/// Given a tuning parameter struct, determine how much padding the gemm with
/// a given gemm size requires. Returns None if no padding is needed. The
/// values in the returned gemm context represent the number of 0s that need to
/// be added to the given dimension. The mulBy* arguments multiply the
/// corresponding dimension of the attributes.
std::optional<GemmSize> requiredPadding(Attribute paramsAttr, GemmSize gemmSize,
                                        int64_t mulByKPerBlock = 1,
                                        int64_t mulByMPerBlock = 1,
                                        int64_t mulByNPerBlock = 1);

/// True when `gemmK` may be left unpadded so that rock-gemm-to-gridwise's
/// leftover K tail is peeled instead (see emitKReductionLoop). False means the
/// shape must take the padded path; it says nothing about which is faster.
/// `elemTypeA` and `elemTypeB` are the GEMM operand element types.
///
/// Callers holding a `GemmOp` must also check the op-level conditions that
/// require an exactly dividing K -- block scaling and split-K -- which this
/// cannot see; rock-gemm-to-gridwise does.
bool canPeelKTail(int64_t gemmK, int64_t kPerBlock, Type elemTypeA,
                  Type elemTypeB);

/// True when peeling the K tail could plausibly beat padding for this problem,
/// i.e. when it is legal and the operand row stride is what holds the K loop's
/// loads down to 16 bits. Which of the two actually wins depends on the tile
/// config, so this only decides whether to spend a tuning dimension on
/// `useKTailPeeling`; see `createGemmTuningRangeBF`. Implies
/// `canPeelKTail`.
bool kTailPeelingMightPay(int64_t gemmK, int64_t kPerBlock, Type elemTypeA,
                          Type elemTypeB);

int64_t obtainBlockSize(int64_t waveSize, GemmParamsAttr params);

/// Build a `ParamsAttr` from `perfConfig`, falling back to `defaults.front()`
/// if `perfConfig` is empty. Fails if both are empty or the perfConfig fails
/// to parse.
template <typename ParamsAttr>
FailureOr<ParamsAttr> materializeTuningParams(OpBuilder &b,
                                              StringRef perfConfig,
                                              ArrayRef<ParamsAttr> defaults);

/// One of several GEMMs that an op lowers to inside a single kernel, such as
/// one kernel ID of a backward-data convolution. Siblings share M and N but
/// each has its own A. Siblings with equal `bViewId` read the same view of B.
struct SiblingGemm {
  int64_t k;
  int64_t bViewId;
};

/// Store information useful for populating perf configurations
struct PopulateParamsInfo {
  GemmSize gemmSize;
  SmallString<32> arch;
  Type gemmAType;
  Type gemmBType;
  KernelType kernelType;
  bool hasFusedReduction;
  // Block-scaled (MXFP-style) GEMM metadata. `quantBlockSize` is unset for
  // non-scaled ops; the scale element types come from
  // `RockGemmWrapperInterface::getScale{A,B}Type()` and are null for ops that
  // don't carry that operand.
  std::optional<int64_t> quantBlockSize;
  Type aScaleType;
  Type bScaleType;
  // The GEMMs a backward-data convolution lowers to, one per kernel ID. Empty
  // for ops that lower to a single GEMM.
  SmallVector<SiblingGemm> siblingGemms;
  std::optional<QuickTuningProblemKey> problemKey;
  // LDS bits one element of the A (B) tile costs per stage, summed over every
  // tensor the operand's input fusion loads (kernel arguments and dense
  // non-splat constants): Triton's pipeliner gives each `tt.load` feeding the
  // dot its own multi-buffered LDS allocation, so `add(x, y) * z` keeps two A
  // tiles per stage live. Zero (the default, and the value for ops whose
  // operands are not walked) means "one load of the operand's element type".
  int64_t aLoadElemBits = 0;
  int64_t bLoadElemBits = 0;
  PopulateParamsInfo(GemmSize gemmSize, StringRef arch, Type gemmAType,
                     Type gemmBType, KernelType kernelType)
      : gemmSize(gemmSize), arch(arch), gemmAType(gemmAType),
        gemmBType(gemmBType), kernelType(kernelType), hasFusedReduction(false) {
  }

  /// Extract the relevant information from a RockGemmWrapperInterface operation
  static PopulateParamsInfo fromOp(RockGemmWrapperInterface op);
};

/// FP4 (4-bit float) operands are upcast in the AMD Triton backend's
/// `Fp4ToFpOp` lowering, which consumes packed values 8 at a time. A
/// `kPerBlock` that is not a multiple of `kFp4KPerBlockMultiple` leaves a
/// partial group and crashes that lowering. The curated FP4 quick-tuning
/// entries always used `kPerBlock >= 64`; this makes the constraint explicit
/// now that FP4 borrows the i8 tuning space (see `ParamLookupTable` fallback).
static constexpr int64_t kFp4KPerBlockMultiple = 64;

/// True when `type` (or its element type) is a 4-bit float, i.e. FP4/MXFP4.
inline bool isFp4ElementType(Type type) {
  Type elem = getElementTypeOrSelf(type);
  return isa<FloatType>(elem) && elem.getIntOrFloatBitWidth() == 4;
}

/// Size of the largest set of tiles that `siblingGemms` keep in LDS at once,
/// given the size of one A tile and one B tile for this `kPerBlock`.
/// `rock-fuse-sibling-loops` merges the K-loops of siblings with the same trip
/// count, which puts all their tiles in one loop. Each GEMM keeps its own A
/// tile there, and CSE leaves one B tile per distinct B view.
inline int64_t fusedSiblingTileBits(ArrayRef<SiblingGemm> siblingGemms,
                                    int64_t kPerBlock, int64_t aTileBits,
                                    int64_t bTileBits) {
  auto tripCount = [&](const SiblingGemm &gemm) -> int64_t {
    return llvm::divideCeil(gemm.k, kPerBlock);
  };
  int64_t maxBits = 0;
  for (const SiblingGemm &gemm : siblingGemms) {
    int64_t numATiles = 0;
    SmallVector<int64_t> bViewIds;
    for (const SiblingGemm &other : siblingGemms) {
      if (tripCount(other) != tripCount(gemm))
        continue;
      ++numATiles;
      if (!llvm::is_contained(bViewIds, other.bViewId))
        bViewIds.push_back(other.bViewId);
    }
    int64_t numBTiles = bViewIds.size();
    maxBits = std::max(maxBits, numATiles * aTileBits + numBTiles * bTileBits);
  }
  return maxBits;
}

/// Conservative GEMM applicability: covers the perfconfig-driven
/// `markAsNotApplicable` sites (kpack/splitK/numCTAs constraints + LDS
/// budget over A+B tiles, `numStages`-buffered).
///
/// For block-scaled (MXFP-style) GEMMs, pass `quantBlockSize` and the scale
/// element types. Element types are extracted from whatever is passed (so
/// shaped tensor types coming from
/// `RockGemmWrapperInterface::getScale{A,B}Type()` are handled too). The
/// check then also:
///   - requires `kPerBlock % quantBlockSize == 0` (matches
///     `GridwiseGemmToBlockwise`'s `markAsNotApplicable` site), and
///   - charges per-tile scale storage to the LDS budget.
/// Non-scaled callers leave these arguments at their defaults and behave
/// exactly as before.
///
/// For ops that lower to several GEMMs in one kernel, pass them as
/// `siblingGemms` so the budget covers every tile they keep live at once (see
/// `fusedSiblingTileBits`).
///
/// For operands built by an input fusion that loads several kernel arguments,
/// pass `aLoadElemBits` / `bLoadElemBits` (see `PopulateParamsInfo`) so each
/// loaded tile is charged. Values below the operand's element width, including
/// the default 0, charge one tile of the element type.
inline bool isGemmParamsConservativelyApplicable(
    GemmParamsAttr p, Type aElemType, Type bElemType, StringRef arch,
    std::optional<int64_t> quantBlockSize = std::nullopt,
    Type aScaleType = nullptr, Type bScaleType = nullptr,
    ArrayRef<SiblingGemm> siblingGemms = {}, int64_t aLoadElemBits = 0,
    int64_t bLoadElemBits = 0) {
  if (p.getKpack() != 1 || p.getSplitKFactor() != 1 || p.getNumCTAs() != 1)
    return false;
  if (quantBlockSize.has_value() && p.getKPerBlock() % *quantBlockSize != 0)
    return false;
  // Scaled GEMMs require power-of-two tiles
  if (aScaleType || bScaleType) {
    if (!llvm::isPowerOf2_64(p.getMPerBlock()) ||
        !llvm::isPowerOf2_64(p.getNPerBlock()) ||
        !llvm::isPowerOf2_64(p.getKPerBlock()))
      return false;
  }
  // The element-type args may have been threaded from interface methods that
  // hand back shaped types; normalize so `getIntOrFloatBitWidth()` is safe.
  Type aElem = getElementTypeOrSelf(aElemType);
  Type bElem = getElementTypeOrSelf(bElemType);
  // FP4 operands are upcast 8-at-a-time by the AMD Triton `Fp4ToFpOp`
  // lowering; a `kPerBlock` that is not a multiple of `kFp4KPerBlockMultiple`
  // leaves a partial group and crashes that pass.
  if ((isFp4ElementType(aElem) || isFp4ElementType(bElem)) &&
      p.getKPerBlock() % kFp4KPerBlockMultiple != 0)
    return false;
  int64_t aTileBits =
      p.getMPerBlock() * p.getKPerBlock() *
      std::max<int64_t>(aLoadElemBits, aElem.getIntOrFloatBitWidth());
  int64_t bTileBits =
      p.getNPerBlock() * p.getKPerBlock() *
      std::max<int64_t>(bLoadElemBits, bElem.getIntOrFloatBitWidth());
  if (quantBlockSize.has_value() && (aScaleType || bScaleType)) {
    int64_t scaleK = llvm::divideCeil(p.getKPerBlock(), *quantBlockSize);
    if (aScaleType) {
      Type aScaleElem = getElementTypeOrSelf(aScaleType);
      aTileBits +=
          p.getMPerBlock() * scaleK * aScaleElem.getIntOrFloatBitWidth();
    }
    if (bScaleType) {
      Type bScaleElem = getElementTypeOrSelf(bScaleType);
      bTileBits +=
          p.getNPerBlock() * scaleK * bScaleElem.getIntOrFloatBitWidth();
    }
  }
  int64_t totalBits =
      std::max(aTileBits + bTileBits,
               fusedSiblingTileBits(siblingGemms, p.getKPerBlock(), aTileBits,
                                    bTileBits));
  // Triton multi-buffers merged sibling loops like any pipelined loop, so the
  // sibling tiles are charged per stage too.
  int64_t bytes =
      llvm::divideCeil(totalBits, static_cast<int64_t>(8)) * p.getNumStages();
  return bytes <= getLDSSize(arch);
}

/// Default config used as a guaranteed-applicable fallback when no entry in
/// the quick-tuning table satisfies isGemmParamsConservativelyApplicable.
///
/// `numStages` must stay 1: Triton does not pipeline one-stage loops, so a
/// fused backward-data loop holds one tile in LDS at a time. The default then
/// fits even when `siblingGemms` make isGemmParamsConservativelyApplicable
/// reject it.
///
/// When `quantBlockSize` is provided, `kPerBlock` is rounded up to a multiple
/// of it so the default also satisfies the divisibility constraint enforced
/// in `GridwiseGemmToBlockwise`.
inline GemmParamsAttr getConservativeDefaultGemmParams(
    MLIRContext *ctx, std::optional<int64_t> quantBlockSize = std::nullopt,
    Type aElemType = nullptr, Type bElemType = nullptr) {
  int64_t kPerBlock = 32;
  if (quantBlockSize.has_value() && *quantBlockSize > 0)
    kPerBlock = llvm::alignTo(kPerBlock, *quantBlockSize);
  // Keep the guaranteed-applicable fallback valid for FP4 (see
  // `isGemmParamsConservativelyApplicable` and `kFp4KPerBlockMultiple`).
  if ((aElemType && isFp4ElementType(aElemType)) ||
      (bElemType && isFp4ElementType(bElemType)))
    kPerBlock = llvm::alignTo(kPerBlock, kFp4KPerBlockMultiple);
  return GemmParamsAttr::get(ctx,
                             /*mPerBlock=*/32, /*nPerBlock=*/32,
                             /*kPerBlock=*/kPerBlock, /*kpack=*/1,
                             /*numCTAs=*/1, /*numWaves=*/4,
                             /*matrixInstrNonkdim=*/0,
                             /*splitKFactor=*/1, /*numStages=*/1,
                             /*wavesPerEU=*/0, /*gridGroupSize=*/0,
                             /*useAsyncCopy=*/kKnobDefault,
                             /*useBlockPingpong=*/kKnobDefault,
                             /*useInThreadTranspose=*/kKnobDefault,
                             /*useBufferOps=*/kKnobDefault,
                             /*useBufferAtomics=*/kKnobDefault,
                             /*useReductionLayout=*/kKnobDefault,
                             /*useOptimizeEpilogue=*/kKnobDefault,
                             /*useBf16x3ForF32=*/kKnobDefault,
                             /*useKTailPeeling=*/kKnobDefault);
}

/// Bump the first param matching `isApplicable` to the front, preserving the
/// relative order of the rest. Used by skip-benchmarking consumers that pick
/// `front()` (e.g. MIGraphX with `MIGRAPHX_SKIP_BENCHMARKING`).
template <typename ParamAttrType>
std::vector<ParamAttrType>
orderParams(ArrayRef<ParamAttrType> params,
            llvm::function_ref<bool(ParamAttrType)> isApplicable) {
  std::vector<ParamAttrType> ordered(params.begin(), params.end());
  auto it = std::find_if(ordered.begin(), ordered.end(), isApplicable);
  if (it != ordered.end() && it != ordered.begin())
    std::rotate(ordered.begin(), it, std::next(it));
  return ordered;
}

template <typename ParamAttrType>
class BasePopulateParams {
public:
  // Succeed if `params` should be included in a "full" tuning space that
  // excludes those known to not yield good performance on the problem described
  // in `info`. This function uses hardcoded heuristics.
  virtual LogicalResult couldBePerformant(const PopulateParamsInfo &info,
                                          ParamAttrType params) = 0;

  virtual ~BasePopulateParams() {}
};

//
// Data holder for static tuning parameter arrays from generated .inc file.
// Used by ParamLookupTable.
//
struct PopulateParamsGemm {
#define Gemm_DECLARATIONS_GEN
#include "mlir/Dialect/Rock/Tuning/QuickTuningPerfconfigs.inc"
#undef Gemm_DECLARATIONS_GEN

  friend class ParamLookupTable<GemmParamsAttr>;
};

//
// Tuning-parameter interface for single-gemm ops.
//
class PopulateParams : public BasePopulateParams<GemmParamsAttr> {
public:
  FailureOr<GemmParamsAttr> obtainTuningParameters(OpBuilder &b,
                                                   RockGemmWrapperInterface op);

  FailureOr<GemmParamsAttr>
  obtainTuningParameters(OpBuilder &b, const PopulateParamsInfo &info,
                         const StringRef perfConfig);

  // Return the set of heuristic tuning parameters for the given opType, data
  // types, and architecture. `supportsSplitK` selects the preferred quick
  // tuning list. Pass `quantBlockSize` / `aScaleType` / `bScaleType` for
  // block-scaled (MXFP-style) GEMMs so the applicability check accounts for
  // scale-tile LDS use and the `kPerBlock % quantBlockSize == 0` constraint.
  // Pass `siblingGemms` for ops that lower to several GEMMs in one kernel, and
  // `aLoadElemBits` / `bLoadElemBits` for input fusions that load several
  // kernel arguments per operand (see `PopulateParamsInfo`).
  std::vector<GemmParamsAttr> getTuningParameters(
      OpBuilder &b, KernelType opType, Type dataTypeA, Type dataTypeB,
      StringRef arch, bool supportsSplitK,
      std::optional<int64_t> quantBlockSize = std::nullopt,
      Type aScaleType = nullptr, Type bScaleType = nullptr,
      ArrayRef<SiblingGemm> siblingGemms = {},
      std::optional<QuickTuningProblemKey> problemKey = std::nullopt,
      int64_t aLoadElemBits = 0, int64_t bLoadElemBits = 0) const;

  LogicalResult couldBePerformant(const PopulateParamsInfo &info,
                                  GemmParamsAttr params) override;

private:
  LogicalResult specificCouldBePerformant(GemmParamsAttr params, Type dataTypeA,
                                          Type dataTypeB, StringRef arch);
};

} // namespace rock
} // namespace mlir
#endif // MLIR_DIALECT_ROCK_GRIDWISE_GEMM_PARAMS_H
