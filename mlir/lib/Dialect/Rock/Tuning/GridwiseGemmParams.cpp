// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
#include "mlir/Dialect/Rock/Tuning/GridwiseGemmParams.h"
#include "mlir-c/Dialect/Rock.h"
#include "mlir/Dialect/Rock/IR/AmdArchDb.h"
#include "mlir/Dialect/Rock/IR/GemmSize.h"
#include "mlir/Dialect/Rock/IR/GetRockInfo.h"
#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/Dialect/Rock/IR/RockGemmWrapperInterface.h"
#include "mlir/Dialect/Rock/IR/RockTuningParamAttrInterface.h"
#include "mlir/Dialect/Rock/Tuning/ConvContext.h"
#include "mlir/Dialect/Rock/utility/loweringUtils.h"
#include "mlir/Dialect/Rock/utility/transformMapUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include <memory>
#include <numeric>

#define DEBUG_TYPE "rock-tuning-parameter"

using namespace mlir;
using namespace mlir::rock;

llvm::raw_ostream &mlir::rock::operator<<(llvm::raw_ostream &os,
                                          GemmDimension dim) {
  switch (dim) {
  case GemmDimension::G:
    return os << "GemmDimmension::G";
  case GemmDimension::K:
    return os << "GemmDimension::K";
  case GemmDimension::MorN:
    return os << "GemmDimension::MorN";
  }
  return os;
}

/// Static data for tuning parameters (used by ParamLookupTable).
// clang-format off
#define Gemm_DEFINITIONS_GEN
#include "mlir/Dialect/Rock/Tuning/QuickTuningPerfconfigs.inc"
#undef Gemm_DEFINITIONS_GEN
// clang-format on

/// LDS bits per tile element that loading `operand` costs per stage: the
/// element widths of the tensors its input fusion reads, one per load. This
/// mirrors rock-regularize-input, which gives every kernel argument and dense
/// non-splat constant leaf its own load and rematerializes splat constants in
/// registers. Triton's pipeliner then gives each such load its own LDS tile.
///
/// Broadcast leaves are charged a full tile, although rock-narrow-redundant-
/// loads usually shrinks them later: over-charging only rejects configs that
/// would have fit.
///
/// If the fusion DAG cannot be walked, or a leaf has no bit width, charge two
/// loads of the operand's element type. rock-regularize-input fails on the
/// same IR, so this only matters if the IR changes before that pass runs.
static int64_t getFusedLoadElemBits(Value operand) {
  Type operandElem = getElementTypeOrSelf(operand.getType());
  int64_t unknownBits =
      operandElem.isIntOrFloat() ? 2 * operandElem.getIntOrFloatBitWidth() : 0;
  FailureOr<SmallVector<InputFusionPath>> paths =
      collectInputFusionPaths(operand);
  if (failed(paths))
    return unknownBits;
  int64_t bits = 0;
  for (const InputFusionPath &path : *paths) {
    if (!isa<BlockArgument>(path.leaf) &&
        !rock::isDenseNonSplatConstant(path.leaf))
      continue;
    Type elem = getElementTypeOrSelf(path.leaf.getType());
    if (!elem.isIntOrFloat())
      return std::max(bits, unknownBits);
    bits += elem.getIntOrFloatBitWidth();
  }
  return bits;
}

PopulateParamsInfo PopulateParamsInfo::fromOp(RockGemmWrapperInterface op) {
  PopulateParamsInfo info{op.getGemmSize(), rock::getArchValue(op),
                          op.getAType(), op.getBType(), op.getKernelType()};
  func::FuncOp func = op->getParentOfType<func::FuncOp>();
  WalkResult wRes = func.walk(
      [&](ReduceOp rOp) -> WalkResult { return WalkResult::interrupt(); });
  info.hasFusedReduction = wRes.wasInterrupted();
  info.problemKey = getQuickTuningProblemKey(op);

  // Block-scaled GEMM metadata: `quantBlockSize` lives on `GemmOp`, scale
  // element types come from the interface. `getScale{A,B}Type` returns the
  // shaped tensor type (or null if no scale operand), so peel off the
  // element type before storing.
  if (auto gemmOp = dyn_cast<GemmOp>(*op)) {
    info.quantBlockSize = gemmOp.getQuantBlockSize();
    // Conv ops are left alone: their A/B are views of filter/input/output
    // chosen by direction, and MIGraphX input fusions reach here as rock.gemm.
    info.aLoadElemBits = getFusedLoadElemBits(gemmOp.getA());
    info.bLoadElemBits = getFusedLoadElemBits(gemmOp.getB());
  }
  if (Type aScaleTy = op.getScaleAType())
    info.aScaleType = getElementTypeOrSelf(aScaleTy);
  if (Type bScaleTy = op.getScaleBType())
    info.bScaleType = getElementTypeOrSelf(bScaleTy);
  if (auto bwdDataOp = dyn_cast<ConvBwdDataOp>(op.getOperation())) {
    ConvolutionContext ctx = populateConvContext(bwdDataOp);
    ArrayRef<int64_t> strides = ctx.getStrideVal();
    ArrayRef<int64_t> dilations = ctx.getDilationVal();
    ConvolutionDims convDims = ctx.getConvDims();
    // Kernel IDs with equal dot slices read the same view of the gradient.
    SmallVector<SmallVector<int64_t>> bViews;
    for (int64_t kernelId :
         backwardDataKernelIds(strides, dilations, convDims.fil)) {
      SmallVector<int64_t> dotSlices =
          backwardDataDotSlices(strides, dilations, convDims.fil, kernelId);
      int64_t k = convDims.k;
      for (int64_t dotSlice : dotSlices)
        k *= dotSlice;
      int64_t bViewId =
          std::distance(bViews.begin(), llvm::find(bViews, dotSlices));
      if (bViewId == static_cast<int64_t>(bViews.size()))
        bViews.push_back(dotSlices);
      info.siblingGemms.push_back({k, bViewId});
    }
  }
  return info;
}

std::optional<GemmSize> mlir::rock::calculatePadding(int64_t kPerBlock,
                                                     int64_t mPerBlock,
                                                     int64_t nPerBlock,
                                                     const GemmSize &gemmSize) {
  int64_t kExtra = llvm::alignTo(gemmSize.k, kPerBlock) - gemmSize.k;
  int64_t mExtra = llvm::alignTo(gemmSize.m, mPerBlock) - gemmSize.m;
  int64_t nExtra = llvm::alignTo(gemmSize.n, nPerBlock) - gemmSize.n;
  if (mExtra == 0 && kExtra == 0 && nExtra == 0)
    return std::nullopt;
  return GemmSize(0, mExtra, kExtra, nExtra);
}

GemmSize mlir::rock::calculatePaddedGemmSize(int64_t kPerBlock,
                                             int64_t mPerBlock,
                                             int64_t nPerBlock,
                                             GemmSize gemmSize) {
  auto gemmExtraPad =
      calculatePadding(kPerBlock, mPerBlock, nPerBlock, gemmSize);

  if (gemmExtraPad.has_value()) {
    gemmSize.m += gemmExtraPad->m;
    gemmSize.k += gemmExtraPad->k;
    gemmSize.n += gemmExtraPad->n;
  }
  return gemmSize;
}

std::optional<GemmSize> mlir::rock::requiredPadding(Attribute paramsAttr,
                                                    GemmSize gemmSize,
                                                    int64_t mulByKPerBlock,
                                                    int64_t mulByMPerBlock,
                                                    int64_t mulByNPerBlock) {
  int64_t kPerBlock, mPerBlock, nPerBlock;
  if (auto params = dyn_cast<GemmParamsAttr>(paramsAttr)) {
    kPerBlock = params.getKPerBlock();
    mPerBlock = params.getMPerBlock();
    nPerBlock = params.getNPerBlock();
  } else {
    llvm_unreachable("The tuning parameters are general or xdlops");
  }
  return calculatePadding(kPerBlock * mulByKPerBlock,
                          mPerBlock * mulByMPerBlock,
                          nPerBlock * mulByNPerBlock, gemmSize);
}

/// Narrowest element width the peeling path reasons about. Sub-byte operands
/// reach the loads packed several to a byte, so neither the row-stride
/// argument in `kTailPeelingMightPay` nor `DecomposeNonPow2K`'s segment
/// handling covers them.
static constexpr int64_t kMinPeelElemBits = 8;

bool mlir::rock::canPeelKTail(int64_t gemmK, int64_t kPerBlock, Type elemTypeA,
                              Type elemTypeB) {
  int64_t kRem = gemmK % kPerBlock;
  if (kRem == 0)
    return false;

  if (!elemTypeA.isIntOrFloat() || !elemTypeB.isIntOrFloat())
    return false;
  if (std::min(elemTypeA.getIntOrFloatBitWidth(),
               elemTypeB.getIntOrFloatBitWidth()) < kMinPeelElemBits)
    return false;

  // The peeled tail is contracted as one blockwise GEMM per set bit of `kRem`
  // (see emitKReductionLoop), so the narrowest segment is `kRem`'s lowest set
  // bit. An integer GEMM whose segments are not all at least
  // `kMinIntegerKSegment` wide is lowered through f32 and loses accumulator
  // bits, which DecomposeNonPow2K handles by refusing the kernel outright --
  // so never ask it to. Note this rules out every 8-bit shape peeling could
  // speed up: those need gemmK = 2 (mod 4), which forces a 2-wide segment.
  if ((elemTypeA.isInteger() || elemTypeB.isInteger()) &&
      kRem % kMinIntegerKSegment != 0)
    return false;

  return true;
}

bool mlir::rock::kTailPeelingMightPay(int64_t gemmK, int64_t kPerBlock,
                                      Type elemTypeA, Type elemTypeB) {
  if (!canPeelKTail(gemmK, kPerBlock, elemTypeA, elemTypeB))
    return false;

  // Padding K makes the last reduction tile read past the data, so every load
  // in the K loop becomes masked. Peeling the tail instead removes that mask,
  // and with it a block of per-iteration address arithmetic, and drops one
  // trip. What it does *not* do is widen the loads: their width is set by how
  // the operand rows sit in memory, and padding never moved them. Row m of an
  // operand starts at byte m * gemmK * sizeof(elem), so an odd gemmK on a
  // 16-bit operand leaves only 2-byte alignment provable across the tile and
  // the loads stay 16-bit either way. Peeling is therefore a trade: fewer
  // instructions on every trip, against an unrolled power-of-two tail paid
  // once.
  //
  // Measured on gfx1151 (M=N=8192, 128x128x64, numWaves=8, 11 independent
  // repetitions of the A/B, comparing the two lowerings of the same shape),
  // as a function of that row alignment:
  //
  //   16 B   loads b128, no mask to remove            -- nothing to gain
  //    8 B   loads b64,  mask already free            -- nothing to gain
  //    4 B   loads b32,  mask already free            -- tail only, slower
  //    2 B   loads 16-bit, mask on the critical path  -- f16 k=2815 -3.4%
  //    1 B   loads 8-bit, so load-bound the saved
  //          instructions are invisible               -- no gain
  //
  // So there is something to trade only at exactly 2-byte alignment: wider and
  // the mask was costing nothing, narrower and removing it changes nothing.
  // Which way the trade lands from there is down to the tile config, in ways
  // no static rule we could find predicts -- the same shape swings from -10%
  // at 256x128x64/8 waves to +47% at 256x128x64/4 waves. Hence this is only a
  // gate on *offering* `useKTailPeeling` to the tuner, which then measures.
  //
  // gcd(kPerBlock, kExtra) * elemBits is that alignment in bits: for a
  // power-of-two kPerBlock it reduces to 2^v2(gemmK) * elemBits.
  int64_t kExtra = kPerBlock - (gemmK % kPerBlock);
  int64_t elemBits = std::min(elemTypeA.getIntOrFloatBitWidth(),
                              elemTypeB.getIntOrFloatBitWidth());
  constexpr int64_t kTwoByteBits = 16;
  if (std::gcd(kPerBlock, kExtra) * elemBits != kTwoByteBits)
    return false;

  // Everything peeling saves is per main-loop trip, and everything it costs is
  // the one-off tail, so the trade needs trips to multiply across. The tail is
  // not cheap: measured against the single padded trip it replaces, it runs
  // ~1.5x the MMA, ~2.5x the LDS traffic and tens of barriers instead of one,
  // because the Triton layouts cannot express a non-power-of-two K tile and
  // the leftover has to become one barrier-separated phase per set bit.
  //
  // That is why the conv shapes this started from gain nothing. `gemmK` there
  // is C*Y*X, so the odd values come from RGB input layers -- gemmK = 27, 75,
  // 147 -- which leave 0 to 4 main-loop trips. Measured over 7 repetitions
  // they all came out inside the +-2.5% noise floor (ResNet-50 conv1 -0.8%,
  // VGG -0.8%, C=3 5x5 -1.0%), while the 43-trip GEMM at k=2815 was a
  // repeatable -3.4%. Below this floor there is no point spending tuning time
  // on the knob; see the compile-time numbers in the PR description.
  constexpr int64_t kMinPeelMainLoopTrips = 16;
  return gemmK / kPerBlock >= kMinPeelMainLoopTrips;
}

int64_t mlir::rock::obtainBlockSize(int64_t waveSize, GemmParamsAttr params) {
  return waveSize * params.getNumWaves();
}

template <typename ParamsAttr>
FailureOr<ParamsAttr>
mlir::rock::materializeTuningParams(OpBuilder &b, StringRef perfConfig,
                                    ArrayRef<ParamsAttr> defaults) {
  StringAttr perfConfigAttr;
  if (!perfConfig.empty()) {
    perfConfigAttr = b.getStringAttr(perfConfig);
  } else {
    if (defaults.empty()) {
      LLVM_DEBUG(llvm::dbgs() << "Quick tuning list is empty\n");
      return failure();
    }
    ParamsAttr validParams = defaults.front();
    LLVM_DEBUG(llvm::dbgs() << validParams << "\n");
    SmallVector<char, ROCMLIR_TUNING_PARAM_STRING_BUFSZ> buf;
    validParams.getPerfConfigStr(buf);
    perfConfigAttr = b.getStringAttr(buf);
  }
  ParamsAttr params = ParamsAttr::get(perfConfigAttr);
  if (!params) {
    LLVM_DEBUG(llvm::dbgs()
               << "Invalid perfConfig: " << perfConfigAttr << "\n");
    return failure();
  }
  return params;
}

// Explicit instantiations. Add new instantiations here if you need a new
// ParamsAttr type to use this helper.
template FailureOr<GemmParamsAttr>
mlir::rock::materializeTuningParams<GemmParamsAttr>(OpBuilder &, StringRef,
                                                    ArrayRef<GemmParamsAttr>);
template FailureOr<GemmGemmParamsAttr>
mlir::rock::materializeTuningParams<GemmGemmParamsAttr>(
    OpBuilder &, StringRef, ArrayRef<GemmGemmParamsAttr>);

static LogicalResult couldFusedReductionBePerformant(const GemmSize &gemmSize,
                                                     int64_t mPerBlock,
                                                     int64_t nPerBlock) {
  // 16 is practically lowest m in MFMAs/WMMAs
  // that could be performant. If the gemm sizes
  // are not divisible by that, then we definitely
  // need padding. Therefore, it can't use blockwise
  // reductions.

  // Thus, it becomes a competition among
  // atomic_store based reduction kernels.
  // So basically, all configs could be performant relative to each other.
  if (gemmSize.m % 16 != 0) {
    return success();
  }
  if (gemmSize.n % 16 != 0) {
    return success();
  }
  // We can skip knowing that dPerBlock=16
  // is there on the tuning space that should
  // be faster than anyone that use m or n
  // padding.
  if (gemmSize.m % mPerBlock != 0) {
    return failure();
  }
  if (gemmSize.n % nPerBlock != 0) {
    return failure();
  }
  return success();
}

LogicalResult PopulateParams::couldBePerformant(const PopulateParamsInfo &info,
                                                GemmParamsAttr params) {
  if (info.hasFusedReduction) {
    return couldFusedReductionBePerformant(info.gemmSize, params.getMPerBlock(),
                                           params.getNPerBlock());
  }

  return specificCouldBePerformant(params, info.gemmAType, info.gemmBType,
                                   info.arch);
}

FailureOr<GemmParamsAttr> PopulateParams::obtainTuningParameters(
    OpBuilder &b, const PopulateParamsInfo &info, const StringRef perfConfig) {
  // Under two scenarios can we receive a non-empty perfConfig:
  // 1. This is tuning mode
  // 2. This is running mode and we have succeeded with a perfdb load.
  // Otherwise we fall back to the first entry of the quick-tuning list, which
  // `getTuningParameters` already reorders so that the first conservatively-
  // applicable config (LDS budget, kpack/splitK/numCTAs constraints, plus
  // block-scaling divisibility/LDS for scaled ops) is up front.
  //
  // The list is only consulted without a perfConfig. Building it anyway would
  // repeat the lookup, and its diagnostics, for every perfconfig compiled
  // while benchmarking.
  if (!perfConfig.empty())
    return materializeTuningParams<GemmParamsAttr>(b, perfConfig, {});
  return materializeTuningParams<GemmParamsAttr>(
      b, perfConfig,
      getTuningParameters(b, info.kernelType, info.gemmAType, info.gemmBType,
                          info.arch, /*supportsSplitK=*/true,
                          info.quantBlockSize, info.aScaleType, info.bScaleType,
                          info.siblingGemms, info.problemKey,
                          info.aLoadElemBits, info.bLoadElemBits));
}

FailureOr<GemmParamsAttr>
PopulateParams::obtainTuningParameters(OpBuilder &b,
                                       RockGemmWrapperInterface op) {
  PopulateParamsInfo info = PopulateParamsInfo::fromOp(op);

  StringRef perfConfig;
  if (auto perfConfigAttr =
          op->template getAttrOfType<StringAttr>("perf_config")) {
    perfConfig = perfConfigAttr.getValue();
  }
  return obtainTuningParameters(b, info, perfConfig);
}

std::vector<GemmParamsAttr> PopulateParams::getTuningParameters(
    OpBuilder &b, KernelType opType, Type dataTypeA, Type dataTypeB,
    StringRef arch, bool supportsSplitK, std::optional<int64_t> quantBlockSize,
    Type aScaleType, Type bScaleType, ArrayRef<SiblingGemm> siblingGemms,
    std::optional<QuickTuningProblemKey> problemKey, int64_t aLoadElemBits,
    int64_t bLoadElemBits) const {
  auto perfConfigs = ParamLookupTable<GemmParamsAttr>::lookup(
      arch, opType, dataTypeA, supportsSplitK, problemKey);

  LLVM_DEBUG(
      llvm::dbgs() << "PopulateParams::getTuningParameters: perfConfigs: "
                   << perfConfigs.size() << "\n");
  std::vector<GemmParamsAttr> res;
  for (StringRef perfConfig : perfConfigs) {
    auto perfConfigAttr = StringAttr::get(b.getContext(), perfConfig);
    auto params = GemmParamsAttr::get(perfConfigAttr);

    LLVM_DEBUG(llvm::dbgs()
               << "PopulateParams::getTuningParameters: perfConfigAttr: "
               << perfConfigAttr << "\n");
    LLVM_DEBUG(llvm::dbgs() << "PopulateParams::getTuningParameters: params: "
                            << params << "\n");
    if (!params)
      continue;

    res.push_back(params);
  }
  auto ordered = orderParams<GemmParamsAttr>(res, [&](GemmParamsAttr p) {
    return isGemmParamsConservativelyApplicable(
        p, dataTypeA, dataTypeB, arch, quantBlockSize, aScaleType, bScaleType,
        siblingGemms, aLoadElemBits, bLoadElemBits);
  });
  // Guarantee MIGRAPHX_SKIP_BENCHMARKING consumers see an applicable
  // `front()`: if no table entry passed the check, prepend the conservative
  // default (which is rounded up to a multiple of `quantBlockSize` for
  // scaled GEMMs so it also satisfies the divisibility constraint).
  if (ordered.empty() ||
      !isGemmParamsConservativelyApplicable(
          ordered.front(), dataTypeA, dataTypeB, arch, quantBlockSize,
          aScaleType, bScaleType, siblingGemms, aLoadElemBits, bLoadElemBits))
    ordered.insert(ordered.begin(),
                   getConservativeDefaultGemmParams(
                       b.getContext(), quantBlockSize, dataTypeA, dataTypeB));
  return ordered;
}

// TODO(rocmlirTriton): Check and re-design the heuristics after performance
// work.
LogicalResult PopulateParams::specificCouldBePerformant(GemmParamsAttr params,
                                                        Type dataTypeA,
                                                        Type dataTypeB,
                                                        StringRef arch) {
  (void)dataTypeA;
  (void)dataTypeB;

  /// MFMA/XDL-only heuristic (rocMLIR
  /// `PopulateParamsXDL::specificCouldBePerformant`): factor total wave count
  /// into an M×N wave grid; `nPerWave` is `nPerBlock / nWaves`; `mnPerXdl` is
  /// `matrixInstrNonkdim`.

  /// WMMA uses `matrixInstrNonkdim == 0`; do not apply XDL pruning here so the
  /// full tuning space stays aligned with `computeNumWaves` (e.g. 2/4/8 on
  /// RDNA).
  MatrixAccelKind accelKind = getMatrixAccelKind(arch, dataTypeA, dataTypeB);
  bool isMFMA = accelKind == MatrixAccelKind::MFMA ||
                accelKind == MatrixAccelKind::ScaledMFMA;
  if (!isMFMA)
    return success();

  int64_t numWaves = params.getNumWaves();
  // XDL: limit to wave counts this heuristic was derived for (see rocMLIR).
  if (numWaves != 1 && numWaves != 2 && numWaves != 4)
    return failure();

  // Filter the `mPerBlock = nPerBlock = 256, numWaves = 1` corner: it blows
  // the per-thread accumulator register budget, no winning config on gfx90a /
  // gfx942 / gfx950 uses it, and it has been observed to derail tuning.
  // Threshold 512 catches that case (256·256 / (1·64) = 1024) but not the
  // same tile with `numWaves >= 2` (e.g. 512 at two waves, not greater).
  static constexpr int64_t kGemmMaxAccPerThread = 512;
  int64_t waveSize = rock::getWaveSize(arch);
  int64_t accPerThread =
      (params.getMPerBlock() * params.getNPerBlock()) / (numWaves * waveSize);
  if (accPerThread > kGemmMaxAccPerThread)
    return failure();

  return success();
}
