//===- RockToTTIR.cpp - Convert Rock dialect to Triton IR -----------------===//
//
// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// This pass converts Rock dialect operations (blockwise loads, stores, gemm,
// etc.) to Triton IR counterparts (tt.load, tt.store, tt.dot, etc.).
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Rock/IR/AmdArchDb.h"
#include "mlir/Dialect/Rock/IR/GetRockInfo.h"
#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/Dialect/Rock/Passes.h"
#include "mlir/Dialect/Rock/utility/KnobUtils.h"
#include "mlir/Dialect/Rock/utility/tritonUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

#include "llvm/Support/Debug.h"

namespace mlir {
namespace rock {
#define GEN_PASS_DEF_ROCKTOTTIRPASS
#include "mlir/Dialect/Rock/Passes.h.inc"
} // namespace rock
} // namespace mlir

#define DEBUG_TYPE "rock-to-ttir"

using namespace mlir;
using namespace mlir::rock;
using namespace mlir::triton;
using namespace mlir::arith;

namespace {
struct RockToTTIRPass : public rock::impl::RockToTTIRPassBase<RockToTTIRPass> {
  using rock::impl::RockToTTIRPassBase<RockToTTIRPass>::RockToTTIRPassBase;
  void runOnOperation() override;
};

// Map a rock cache modifier onto its triton counterpart. The two enums mirror
// each other one-to-one (see RockAttrDefs.td / TritonAttrDefs.td).
static triton::CacheModifier toTritonCacheModifier(rock::CacheModifier cache) {
  switch (cache) {
  case rock::CacheModifier::NONE:
    return triton::CacheModifier::NONE;
  case rock::CacheModifier::CA:
    return triton::CacheModifier::CA;
  case rock::CacheModifier::CG:
    return triton::CacheModifier::CG;
  case rock::CacheModifier::WB:
    return triton::CacheModifier::WB;
  case rock::CacheModifier::CS:
    return triton::CacheModifier::CS;
  case rock::CacheModifier::WT:
    return triton::CacheModifier::WT;
  case rock::CacheModifier::CV:
    return triton::CacheModifier::CV;
  }
  llvm_unreachable("unknown rock::CacheModifier");
}

//===----------------------------------------------------------------------===//
// RockBlockwiseReduceOpRewritePattern - Convert rock.blockwise_reduce to tt.reduce
//===----------------------------------------------------------------------===//
struct RockBlockwiseReduceOpRewritePattern
    : public OpRewritePattern<rock::BlockwiseReduceOp> {
  using OpRewritePattern<rock::BlockwiseReduceOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(rock::BlockwiseReduceOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getInput();
    auto inputType = cast<RankedTensorType>(input.getType());
    Type elemType = inputType.getElementType();
    int axis = static_cast<int>(op.getAxisAttr().getInt());
    
    // Create tt.reduce operation
    auto reduceOp = triton::ReduceOp::create(
        rewriter, loc, ValueRange{input}, axis);
    
    // Build the combiner region
    Block *block = rewriter.createBlock(&reduceOp.getCombineOp());
    
    // Add block arguments - tt.reduce expects scalar arguments for the combiner
    block->addArgument(elemType, loc);
    block->addArgument(elemType, loc);
    
    // Create the combiner operation based on reduce method
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(block);
    
    Value lhs = block->getArgument(0);
    Value rhs = block->getArgument(1);
    Value result;
    
    ReduceMethod method = op.getReduceMethod();
    bool isFloat = isa<FloatType>(elemType);
    
    if (method == ReduceMethod::Max) {
      if (isFloat) {
        result = arith::MaximumFOp::create(rewriter, loc, lhs, rhs);
      } else {
        // Use signed max for integers (MaxSIOp)
        result = arith::MaxSIOp::create(rewriter, loc, lhs, rhs);
      }
    } else if (method == ReduceMethod::Sum) {
      if (isFloat) {
        result = arith::AddFOp::create(rewriter, loc, lhs, rhs);
      } else {
        result = arith::AddIOp::create(rewriter, loc, lhs, rhs);
      }
    } else {
      return failure();
    }
    
    // Create reduce.return
    triton::ReduceReturnOp::create(rewriter, loc, ValueRange{result});

    rewriter.setInsertionPointAfter(reduceOp);
    Value replacement = reduceOp->getResult(0);
    // Reducing a rank-1 tensor produces a scalar in Triton, while
    // rock.blockwise_reduce represents the same result as a rank-0 tensor.
    // Wrap the scalar in that tensor representation to preserve the Rock type.
    if (replacement.getType() != op.getResult().getType()) {
      assert(inputType.getRank() == 1 &&
             "only rank-1 reductions should produce a scalar");
      replacement = triton::SplatOp::create(
          rewriter, loc, op.getResult().getType(), replacement);
    }

    rewriter.replaceOp(op, replacement);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// RockLoadPtrOpRewritePattern - Convert rock.blockwise_load_ptr to
// tt.load
//===----------------------------------------------------------------------===//
struct RockLoadPtrOpRewritePattern
    : public OpRewritePattern<rock::BlockwiseLoadPtrOp> {
  using OpRewritePattern<rock::BlockwiseLoadPtrOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(rock::BlockwiseLoadPtrOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    // Get operands (all tensors now)
    Value pointerTensor = op.getPointerTensor();
    Value maskTensor = op.getMaskTensor();

    // Get the element type and shape from the result type
    auto resultTensorType = cast<RankedTensorType>(op.getResult().getType());
    Type elementType = resultTensorType.getElementType();

    // pointerTensor (tensor of i32/i64) and maskTensor (tensor of i1) element
    // types and shapes are guaranteed by the op verifier.
    auto ptrTensorType = cast<RankedTensorType>(pointerTensor.getType());

    // Create pointer type: !tt.ptr<elementType>
    // Use address space 1 (global) as default for Triton
    triton::PointerType ptrType = triton::PointerType::get(elementType, 1);

    // Create tensor of pointers: tensor<...x!tt.ptr<elementType>>
    RankedTensorType ptrTensorOfPtrsType =
        RankedTensorType::get(ptrTensorType.getShape(), ptrType,
                              ptrTensorType.getEncoding());

    // Convert tensor of i32/i64 to tensor of pointers
    Value ptrTensorOfPtrs =
        rock::CastToPtrOp::create(rewriter, loc, ptrTensorOfPtrsType, pointerTensor);

    // Create tt.load operation.
    // LoadOp takes: ptr, mask (optional), other (optional), cache, evict,
    // isVolatile.
    auto cacheAttr = triton::CacheModifierAttr::get(
        rewriter.getContext(), toTritonCacheModifier(op.getCacheModifier()));
    auto evictAttr = triton::EvictionPolicyAttr::get(
        rewriter.getContext(), triton::EvictionPolicy::NORMAL);
    auto isVolatileAttr = rewriter.getBoolAttr(false);

    // Pass a zero splat as `other` so masked-off lanes contribute zero to
    // consumers (e.g. tt.dot in GEMM).
    auto zeroAttr = rewriter.getZeroAttr(resultTensorType);
    Value otherTensor =
        arith::ConstantOp::create(rewriter, loc, resultTensorType, zeroAttr);

    Value result = triton::LoadOp::create(
        rewriter, loc, resultTensorType, ptrTensorOfPtrs, maskTensor,
        /*other=*/otherTensor, cacheAttr, evictAttr, isVolatileAttr);

    // Replace the op with the loaded tensor result
    rewriter.replaceOp(op, result);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// RockBlockwiseGemmOpRewritePattern - Convert rock.blockwise_gemm to
// tt.dot
//===----------------------------------------------------------------------===//
struct RockBlockwiseGemmOpRewritePattern
    : public OpRewritePattern<rock::BlockwiseGemmOp> {
  RockBlockwiseGemmOpRewritePattern(MLIRContext *ctx, bool useBf16x3ForF32)
      : OpRewritePattern<rock::BlockwiseGemmOp>(ctx),
        useBf16x3ForF32(useBf16x3ForF32) {}

  LogicalResult matchAndRewrite(rock::BlockwiseGemmOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    // Get operands (already tensors)
    Value a = op.getMatrixA();
    Value b = op.getMatrixB();
    Value c = op.getMatrixC();
    Value scaledA = op.getMatrixScaleA();
    Value scaledB = op.getMatrixScaleB();

    // Get the tensor types
    auto aTensorType = cast<RankedTensorType>(a.getType());
    auto bTensorType = cast<RankedTensorType>(b.getType());
    auto cTensorType = cast<RankedTensorType>(c.getType());

    // Use tt.dot_scaled when either:
    //   (1) original element types were recorded, or 
    //   (2) scale operands are present.
    // This ensures f8 (or packed f4) uses float MFMA (via dot_scaled) instead of
    // integer MFMA (via dot with i8 operands).
    bool hasOrigElemTypes = op.getMatrixAOrigElemType().has_value() ||
                            op.getMatrixBOrigElemType().has_value();
    bool hasScales = scaledA && scaledB;
    bool useDotScaled = hasOrigElemTypes || hasScales;

    Value result;
    if (useDotScaled) {
      // Use original element types saved by LegalizeFloatTypes (if any).
      Type aOrigType =
          op.getMatrixAOrigElemType().value_or(aTensorType.getElementType());
      Type bOrigType =
          op.getMatrixBOrigElemType().value_or(bTensorType.getElementType());
      auto aElemTy = rock::mlirTypeToScaleDotElemType(aOrigType);
      auto bElemTy = rock::mlirTypeToScaleDotElemType(bOrigType);
      if (failed(aElemTy) || failed(bElemTy))
        return op.emitError("unsupported element type for tt.dot_scaled");

      bool matrixAKPack = op.getMatrixAKPack().value_or(true);
      bool matrixBKPack = op.getMatrixBKPack().value_or(true);

      result = triton::DotScaledOp::create(rewriter, loc, cTensorType, a, b, c,
                                           scaledA, scaledB, aElemTy.value(),
                                           bElemTy.value(), /*fastMath=*/false,
                                           matrixAKPack, matrixBKPack);
    } else {
      // When the 3xBF16 decomposition is selected, route f32 dots through
      // bf16 MFMA rather than IEEE MFMA.
      auto inputPrecision = triton::InputPrecision::IEEE;
      if (useBf16x3ForF32 && aTensorType.getElementType().isF32() &&
          bTensorType.getElementType().isF32())
        inputPrecision = triton::InputPrecision::BF16x3;
      // Create tt.dot operation
      result = triton::DotOp::create(rewriter, loc, cTensorType, a, b, c,
                                     inputPrecision,
                                     /*maxNumImpreciseAcc=*/0);
    }

    // Carry rock metadata (e.g. rock.o_transposed) onto the lowered dot so it
    // survives into the Triton pipeline. Only forward rock.*-prefixed
    // discardable attrs: copying unrelated attrs that rock does not own could
    // trip another dialect's verifier downstream.
    if (Operation *dotOp = result.getDefiningOp()) {
      std::string rockPrefix =
          (Twine(rock::RockDialect::getDialectNamespace()) + ".").str();
      for (NamedAttribute attr : op->getDiscardableAttrs()) {
        if (attr.getName().getValue().starts_with(rockPrefix))
          dotOp->setDiscardableAttr(attr.getName(), attr.getValue());
      }
    }

    rewriter.replaceOp(op, result);
    return success();
  }

private:
  bool useBf16x3ForF32;
};

struct RockStorePtrOpRewritePattern
    : public OpRewritePattern<rock::BlockwiseStorePtrOp> {
  using OpRewritePattern<rock::BlockwiseStorePtrOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(rock::BlockwiseStorePtrOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    // Get operands (all tensors now)
    Value pointerTensor = op.getPointerTensor();
    Value maskTensor = op.getMaskTensor();

    // Get the value to store from the op's source operand.
    // This correctly handles output fusion where the source is the result
    // of fusion ops (e.g., arith.addf) rather than the raw GEMM result.
    Value valueToStore = op.getSource();

    // 2. pointerTensor (tensor of i32/i64) and maskTensor (tensor of i1)
    // element types and shapes are guaranteed by the op verifier.
    auto ptrTensorType = cast<RankedTensorType>(pointerTensor.getType());

    // 3. Convert the pointer tensor (tensor of i32/i64) to tensor of triton
    // pointers
    // Get element type from the value to store
    auto valueType = cast<RankedTensorType>(valueToStore.getType());
    Type elementType = valueType.getElementType();

    // Create triton pointer type: !tt.ptr<elementType>
    triton::PointerType ptrType = triton::PointerType::get(elementType, 1);

    // Create tensor of pointers type
    RankedTensorType ptrTensorOfPtrsType = RankedTensorType::get(
        ptrTensorType.getShape(), ptrType, ptrTensorType.getEncoding());

    // Cast the i32 tensor to tensor of pointers
    Value ptrTensorOfPtrs = rock::CastToPtrOp::create(
        rewriter, loc, ptrTensorOfPtrsType, pointerTensor);

    // 4. Create triton::StoreOp or triton::AtomicRMWOp depending on storeMethod
    auto storeMethod = op.getStoreMethod();
    if (storeMethod == rock::StoreMethod::AtomicAdd) {
      // Use FADD for floating point, ADD for integer
      triton::RMWOp rmwOp =
          elementType.isIntOrIndex() ? triton::RMWOp::ADD : triton::RMWOp::FADD;
      // AtomicRMWOp returns the old value, but we don't need it
      triton::AtomicRMWOp::create(
          rewriter, loc, valueType, rmwOp, ptrTensorOfPtrs, valueToStore, maskTensor,
          triton::MemSemantic::RELAXED, triton::MemSyncScope::GPU);
    } else if (storeMethod == rock::StoreMethod::AtomicMax) {
      // Use UMAX for unsigned int, MAX for signed int and float.
      // Triton's RMWOp enum lacks a dedicated FMAX, so we reuse MAX.
      // Downstream will map MAX to the correct LLVM intrinsic for
      // float operands.
      triton::RMWOp rmwOp;
      if (elementType.isUnsignedInteger()) {
        rmwOp = triton::RMWOp::UMAX;
      } else {
        // Signed integer or floating point - use MAX
        rmwOp = triton::RMWOp::MAX;
      }
      triton::AtomicRMWOp::create(
          rewriter, loc, valueType, rmwOp, ptrTensorOfPtrs, valueToStore, maskTensor,
          triton::MemSemantic::RELAXED, triton::MemSyncScope::GPU);
    } else {
      // Default: StoreMethod::Set - regular store
      // Signature: (ptr, value, mask, cache, evict)
      triton::StoreOp::create(
          rewriter, loc, ptrTensorOfPtrs, valueToStore, maskTensor,
          /*cache=*/triton::CacheModifier::NONE,
          /*evict=*/triton::EvictionPolicy::NORMAL);
    }

    rewriter.eraseOp(op);
    return success();
  }
};

/// Return true if the element type of `t` is an FP8 type that Triton handles
/// via tt.fp_to_fp rather than arith.truncf / arith.extf.
static bool hasFp8ElementType(Type t) {
  Type elem = getElementTypeOrSelf(t);
  return isa<Float8E4M3FNType, Float8E4M3FNUZType, Float8E5M2Type,
             Float8E5M2FNUZType>(elem);
}

/// Map an `arith` rounding mode onto its Triton counterpart. Triton models
/// only RTZ and RTNE, so directed modes have none.
static std::optional<triton::RoundingMode>
toTritonRoundingMode(arith::RoundingMode mode) {
  switch (mode) {
  case arith::RoundingMode::toward_zero:
    return triton::RoundingMode::RTZ;
  case arith::RoundingMode::to_nearest_even:
    return triton::RoundingMode::RTNE;
  default:
    return std::nullopt;
  }
}

/// Effective rounding mode for `op`. An absent attribute means RTNE.
static arith::RoundingMode truncFEffectiveRounding(arith::TruncFOp op) {
  if (std::optional<arith::RoundingMode> rm = op.getRoundingmode())
    return *rm;
  return arith::RoundingMode::to_nearest_even;
}

/// Return true when `tt.fp_to_fp` can honour the requested rounding on `op`.
/// RTNE downcasts can stay in `arith`: Triton's AMD `TruncFOpConversion` always
/// lowers f32 -> f16/bf16 via RTNE and never reads the rounding attribute
/// (see `TritonAMDGPUToLLVM/ElementwiseOpToLLVM.cpp`).
static bool truncFCanHonourViaFpToFp(arith::TruncFOp op) {
  arith::RoundingMode rm = truncFEffectiveRounding(op);
  if (rm == arith::RoundingMode::to_nearest_even)
    return false;

  std::optional<triton::RoundingMode> mapped = toTritonRoundingMode(rm);
  if (!mapped)
    return false;

  Type srcElem = getElementTypeOrSelf(op.getIn().getType());
  Type dstElem = getElementTypeOrSelf(op.getOut().getType());

  if (hasFp8ElementType(op.getOut().getType())) {
    // Triton AMD fp_to_fp only lowers RTZ for f16/f32 -> f8E5M2. Other FP8
    // downcasts (including f32 -> f8E4M3FN) support RTNE only; see
    // `TritonAMDGPUToLLVM/ConvertFpCastOpToLLVM.cpp` getConversionFunc().
    if (*mapped != triton::RoundingMode::RTZ)
      return false;
    if (!isa<Float8E5M2Type>(dstElem))
      return false;
    return srcElem.isF32() || srcElem.isF16();
  }

  if (*mapped != triton::RoundingMode::RTZ)
    return false;

  return srcElem.isF32() && (dstElem.isF16() || dstElem.isBF16());
}

/// Return true when `op` carries a rounding mode that neither `arith` (on the
/// Triton AMD path) nor `tt.fp_to_fp` can honour.
static bool truncFHasUnhonouredRounding(arith::TruncFOp op) {
  arith::RoundingMode rm = truncFEffectiveRounding(op);
  if (rm == arith::RoundingMode::to_nearest_even)
    return false;
  return !truncFCanHonourViaFpToFp(op);
}

/// Decide whether `op` must become `tt.fp_to_fp`. FP8 destinations always do,
/// since Triton maps FP8 to i8. Non-default rounding that `tt.fp_to_fp` can
/// express also does; RTNE stays in `arith` per Triton's `semantic.cast`.
static bool truncFNeedsFpToFp(arith::TruncFOp op) {
  if (hasFp8ElementType(op.getOut().getType()))
    return true;
  return truncFCanHonourViaFpToFp(op);
}

//===----------------------------------------------------------------------===//
// ArithTruncFToFpToFpPattern - Convert arith.truncf to tt.fp_to_fp for FP8
// destinations and for RTZ downcasts; reject rounding modes that cannot be
// honoured.
//===----------------------------------------------------------------------===//
struct ArithTruncFToFpToFpPattern
    : public OpRewritePattern<arith::TruncFOp> {
  using OpRewritePattern<arith::TruncFOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::TruncFOp op,
                                PatternRewriter &rewriter) const override {
    if (truncFHasUnhonouredRounding(op)) {
      arith::RoundingMode arithRM = truncFEffectiveRounding(op);
      return op.emitError() << "arith.truncf rounding mode "
                            << arith::stringifyRoundingMode(arithRM)
                            << " cannot be honoured by Triton lowering";
    }
    if (!truncFNeedsFpToFp(op))
      return failure();

    arith::RoundingMode arithRM = truncFEffectiveRounding(op);
    std::optional<triton::RoundingMode> mapped = toTritonRoundingMode(arithRM);
    assert(mapped && "truncf marked for tt.fp_to_fp must have a mappable mode");

    auto roundingAttr =
        triton::RoundingModeAttr::get(rewriter.getContext(), *mapped);
    rewriter.replaceOpWithNewOp<triton::FpToFpOp>(op, op.getOut().getType(),
                                                   op.getIn(), roundingAttr);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// ArithExtFToFpToFpPattern - Convert arith.extf (FP8 → wider) to
// tt.fp_to_fp so that Triton's FP8 lowering handles it correctly.
//===----------------------------------------------------------------------===//
struct ArithExtFToFpToFpPattern
    : public OpRewritePattern<arith::ExtFOp> {
  using OpRewritePattern<arith::ExtFOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::ExtFOp op,
                                PatternRewriter &rewriter) const override {
    if (!hasFp8ElementType(op.getIn().getType()))
      return failure();

    // FP8 → wider extension is exact (no precision loss), so no rounding needed.
    rewriter.replaceOpWithNewOp<triton::FpToFpOp>(
        op, op.getOut().getType(), op.getIn(), /*rounding=*/nullptr);
    return success();
  }
};

// Resolve the `rock.use_bf16x3_for_f32` perfConfig tri-state against the
// per-arch default. If disableFastMath is true, disable bf16x3 for f32,
// otherwise, use the per-arch default. Expect the resulting slowdown to exceed
// the lost bf16x3 MFMA throughput on arches that default to it: the quick
// tuning list was tuned with the decomposition on, so its perfConfigs are no
// longer the best fit for the IEEE dot on gfx950.
static bool resolveUseBf16x3ForF32(func::FuncOp funcOp, bool disableFastMath) {
  if (disableFastMath)
    return false;
  auto policyAttr = funcOp->getAttrOfType<IntegerAttr>(
      rock::UseBf16x3ForF32Attr::getMnemonic());
  int64_t policy = policyAttr ? policyAttr.getInt() : rock::kKnobDefault;
  if (policy == rock::kKnobDefault)
    return rock::preferBf16x3ForF32Dot(rock::getArchValue(funcOp));
  return policy != 0;
}

/// Return the value behind a clamp bound, which is either a scalar float
/// constant or a splat of one.
static std::optional<APFloat> getConstantFloatBound(Value v) {
  Attribute attr;
  if (!matchPattern(v, m_Constant(&attr)))
    return std::nullopt;
  if (auto floatAttr = dyn_cast<FloatAttr>(attr))
    return floatAttr.getValue();
  if (auto denseAttr = dyn_cast<DenseFPElementsAttr>(attr))
    if (denseAttr.isSplat())
      return denseAttr.getSplatValue<APFloat>();
  return std::nullopt;
}

/// A nested minnumf/maxnumf pair that a single `tt.clampf` can replace.
struct ClampIdiom {
  Operation *inner;
  Value x;
  Value lo;
  Value hi;
};

/// Recognise a clamp written as a nested minnumf/maxnumf pair and check that
/// replacing it with a `tt.clampf` carrying `propagateNan = none` preserves
/// semantics. Both nestings reach here:
///
///   maxnumf(minnumf(x, hi), lo)   from tosa.clamp
///   minnumf(maxnumf(x, lo), hi)   from migraphx.clip
///
/// which the `nnan` required below makes equivalent. The NaN-propagating
/// `maximumf`/`minimumf` spelling is deliberately not matched, since a
/// non-propagating clamp is not a faithful replacement for it.
template <typename OuterOp, typename InnerOp>
static std::optional<ClampIdiom> matchClampIdiom(OuterOp outerOp) {
  // tt.clampf accepts FP8 operands, but Triton's type converter maps FP8 to i8,
  // so the lowering would compare integers. This is the same hazard that forces
  // FP8 casts through tt.fp_to_fp above.
  if (hasFp8ElementType(outerOp.getType()))
    return std::nullopt;

  // Every producer of this idiom puts the bound on the right, which is also
  // where MLIR canonicalises the constant operand of a commutative op.
  auto innerOp = outerOp.getLhs().template getDefiningOp<InnerOp>();
  // An inner op read by anything else still has to be computed, so absorbing it
  // into the clamp would duplicate the work rather than remove it.
  if (!innerOp || !innerOp->hasOneUse())
    return std::nullopt;

  // Dropping NaN handling needs `nnan`, even though minnumf/maxnumf already
  // return the non-NaN operand. The max-outer pair still disagrees with v_med3
  // on which bound a NaN input collapses to: it yields `hi`, while v_med3
  // returns the smallest operand and so yields `lo`. Only `nnan` makes that
  // difference unobservable, and it is demanded of both nestings alike.
  constexpr arith::FastMathFlags nnan = arith::FastMathFlags::nnan;
  if (!bitEnumContainsAll(outerOp.getFastmath(), nnan) ||
      !bitEnumContainsAll(innerOp.getFastmath(), nnan))
    return std::nullopt;

  constexpr bool maxOuter = std::is_same_v<OuterOp, arith::MaxNumFOp>;
  Value loVal = maxOuter ? outerOp.getRhs() : innerOp.getRhs();
  Value hiVal = maxOuter ? innerOp.getRhs() : outerOp.getRhs();

  std::optional<APFloat> lo = getConstantFloatBound(loVal);
  std::optional<APFloat> hi = getConstantFloatBound(hiVal);
  if (!lo || !hi)
    return std::nullopt;
  // A median only equals the clamp when the bounds are ordered: for lo > hi the
  // two nestings saturate to opposite bounds and neither agrees with v_med3.
  // Unordered bounds (a NaN bound) compare as neither less-than nor equal and
  // are rejected too.
  APFloat::cmpResult order = lo->compare(*hi);
  if (order != APFloat::cmpLessThan && order != APFloat::cmpEqual)
    return std::nullopt;

  return ClampIdiom{innerOp, innerOp.getLhs(), loVal, hiVal};
}

//===----------------------------------------------------------------------===//
// ArithClampToClampFPattern - Fold a nested minnumf/maxnumf pair into
// tt.clampf. For f16 and f32 the AMD backend emits a single v_med3; the other
// float types fall back to Triton's generic lowering, which is no worse than
// the pair we started from.
//===----------------------------------------------------------------------===//
template <typename OuterOp, typename InnerOp>
struct ArithClampToClampFPattern : public OpRewritePattern<OuterOp> {
  using OpRewritePattern<OuterOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(OuterOp op,
                                PatternRewriter &rewriter) const override {
    std::optional<ClampIdiom> clamp = matchClampIdiom<OuterOp, InnerOp>(op);
    if (!clamp)
      return failure();

    auto propagateNan = triton::PropagateNanAttr::get(
        rewriter.getContext(), triton::PropagateNan::NONE);
    rewriter.replaceOpWithNewOp<triton::ClampFOp>(
        op, op.getType(), clamp->x, clamp->lo, clamp->hi, propagateNan);
    rewriter.eraseOp(clamp->inner);
    return success();
  }
};

using MaxOuterClampToClampFPattern =
    ArithClampToClampFPattern<arith::MaxNumFOp, arith::MinNumFOp>;
using MinOuterClampToClampFPattern =
    ArithClampToClampFPattern<arith::MinNumFOp, arith::MaxNumFOp>;

} // end anonymous namespace

void RockToTTIRPass::runOnOperation() {
  MLIRContext *ctx = &getContext();

  auto funcOp = getOperation();
  if (!funcOp->hasAttr(rock::KernelAttr::getMnemonic())) {
    return;
  }

  // Consume the tuning tri-state here: once the precision is baked into the
  // emitted dots, the raw policy must not leak into Triton IR.
  bool useBf16x3ForF32 = resolveUseBf16x3ForF32(funcOp, disableFastMath);
  funcOp->removeAttr(rock::UseBf16x3ForF32Attr::getMnemonic());

  ConversionTarget target(*ctx);

  // Mark Rock ops as illegal - they should be converted
  target.addIllegalOp<rock::BlockwiseReduceOp>();
  target.addIllegalOp<rock::BlockwiseLoadPtrOp>();
  target.addIllegalOp<rock::BlockwiseGemmOp>();
  target.addIllegalOp<rock::BlockwiseStorePtrOp>();

  // Triton and Rock dialects are legal (Rock for now, will be converted later)
  target.addLegalDialect<triton::TritonDialect>();
  target.addLegalDialect<rock::RockDialect>();
  target.addLegalDialect<func::FuncDialect>();
  target.addLegalDialect<arith::ArithDialect>();
  target.addLegalDialect<math::MathDialect>();

  // arith.truncf / arith.extf with FP8 types must be converted to
  // tt.fp_to_fp; Triton's LLVM lowering cannot handle them directly.
  // Non-default rounding that tt.fp_to_fp can express must also leave arith,
  // because the Triton AMD truncf lowering ignores the attribute.
  target.addDynamicallyLegalOp<arith::TruncFOp>([](arith::TruncFOp op) {
    return !truncFNeedsFpToFp(op) && !truncFHasUnhonouredRounding(op);
  });
  target.addDynamicallyLegalOp<arith::ExtFOp>(
      [](arith::ExtFOp op) { return !hasFp8ElementType(op.getIn().getType()); });

  RewritePatternSet patterns(ctx);
  patterns.add<RockBlockwiseReduceOpRewritePattern>(ctx);
  patterns.add<RockLoadPtrOpRewritePattern>(ctx);
  patterns.add<RockBlockwiseGemmOpRewritePattern>(ctx, useBf16x3ForF32);
  patterns.add<RockStorePtrOpRewritePattern>(ctx);
  patterns.add<ArithTruncFToFpToFpPattern>(ctx);
  patterns.add<ArithExtFToFpToFpPattern>(ctx);

  // Apply partial conversion - convert tensor.splat and Rock ops to Triton ops
  if (failed(applyPartialConversion(getOperation(), target,
                                    std::move(patterns)))) {
    return signalPassFailure();
  }

  // A nested minnumf/maxnumf pair that is allowed to ignore NaNs collapses into
  // a tt.clampf, which AMD lowers to a single v_med3. This runs as a greedy
  // rewrite after the conversion, not inside it: the pattern erases the inner
  // op, and in a dialect conversion that erase is deferred, so in a chain such
  // as max-min-max-min (two clamps in a row) the middle op is still matched as
  // the inner op of the next pair and erased twice ("dialect conversion
  // attempted to replace a root operation that has no parent block"). The
  // greedy driver applies each rewrite immediately. Only the clamp patterns
  // fire: folding, constant CSE and region simplification stay off.
  RewritePatternSet clampPatterns(ctx);
  clampPatterns.add<MaxOuterClampToClampFPattern, MinOuterClampToClampFPattern>(
      ctx);
  GreedyRewriteConfig config;
  config.enableFolding(false);
  config.enableConstantCSE(false);
  config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
  if (failed(applyPatternsGreedily(funcOp, std::move(clampPatterns), config)))
    return signalPassFailure();
}
