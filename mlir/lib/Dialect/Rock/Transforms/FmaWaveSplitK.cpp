//===- FmaWaveSplitK.cpp - Split an FMA dot's K across waves -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// rock-fma-wave-split-k (TTIR) turns
//
//   %r = scf.for ... iter_args(%acc = zeros<MxN>) {
//     %d = tt.dot %a, %b, %acc : <MxK> * <KxN> -> <MxN>
//     scf.yield %d
//   }
//
// into
//
//   %r3 = scf.for ... iter_args(%acc = zeros<SxMxN>) {
//     %a3 = tt.trans(tt.reshape %a : <MxK> -> <MxSx(K/S)>) {1, 0, 2}
//     %b3 = tt.reshape %b : <KxN> -> <Sx(K/S)xN>
//     %d = tt.dot %a3, %b3, %acc : <SxMx(K/S)> * <Sx(K/S)xN> -> <SxMxN>
//     scf.yield %d
//   }
//   %r = tt.reduce(%r3) axis = 0 (addf)
//
// Slice s of K is K[s*K/S, (s+1)*K/S): the reshape cuts K into S contiguous
// chunks, so batch s of the 3-D dot multiplies A[:, chunk s] by B[chunk s, :].
// The sum of the S batches equals the original dot, up to FP32 reassociation.
//
// and rock-fma-wave-split-k-layout (TTGIR, right after
// convert-triton-to-tritongpu) puts the warps on dim 0 of that dot, so S warp
// groups each reduce 1/S of K. Each group uses the per-thread tile of an
// unsplit dot with numWarps / S warps. The pass
// wraps the dot in ttg.convert_layout ops:
//
//   %a = ttg.convert_layout %a0 : #orig -> #dot_op<{opIdx = 0, parent = #S}>
//   %b = ttg.convert_layout %b0 : #orig -> #dot_op<{opIdx = 1, parent = #S}>
//   %c = ttg.convert_layout %c0 : #orig -> #S
//   %d = tt.dot %a, %b, %c {rock.wave_split_k = S} : ... -> <SxMxN, #S>
//   %r = ttg.convert_layout %d : #S -> #orig
//
// where #S = blocked<{warpsPerCTA = [S, wM, wN], order = [2, 1, 0]}>.
//
// The sum after the loop gets a layout where each thread holds all S partials
// of its own outputs, so they cross LDS once and are added in registers:
//
//   %p = ttg.convert_layout %r3 : #orig -> #T
//   %q = tt.reshape %p efficient_layout : <SxMxN, #T> -> <Sx1xMxN>
//   %s = tt.reduce(%q) axis = 0 : <1xMxN>
//
// where #T = blocked<{sizePerThread = [S, 1, c], warpsPerCTA = [1, wM, wN]}>.
// The efficient_layout reshape is what stops remove-layout-conversions from
// folding #T back into #S.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Rock/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace rock {
#define GEN_PASS_DEF_ROCKFMAWAVESPLITKPASS
#define GEN_PASS_DEF_ROCKFMAWAVESPLITKLAYOUTPASS
#include "mlir/Dialect/Rock/Passes.h.inc"
} // namespace rock
} // namespace mlir

#define DEBUG_TYPE "rock-fma-wave-split-k"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

static constexpr StringLiteral kSplitAttr = "rock.wave_split_k";

namespace {
struct RockFmaWaveSplitKPass
    : public rock::impl::RockFmaWaveSplitKPassBase<RockFmaWaveSplitKPass> {
  using Base::Base;
  void runOnOperation() override;
};

struct RockFmaWaveSplitKLayoutPass
    : public rock::impl::RockFmaWaveSplitKLayoutPassBase<
          RockFmaWaveSplitKLayoutPass> {
  void runOnOperation() override;
};
} // end anonymous namespace

static bool isZeroSplat(Value v) {
  DenseElementsAttr attr;
  if (!matchPattern(v, m_Constant(&attr)) || !attr.isSplat())
    return false;
  auto f = dyn_cast<FloatAttr>(attr.getSplatValue<Attribute>());
  return f && f.getValue().isZero();
}

static bool isSplittable(tt::DotOp dot, int64_t s) {
  auto aTy = cast<RankedTensorType>(dot.getA().getType());
  auto cTy = cast<RankedTensorType>(dot.getC().getType());
  return aTy.getRank() == 2 && !aTy.getEncoding() && !cTy.getEncoding() &&
         aTy.getElementType().isF32() &&
         cast<RankedTensorType>(dot.getB().getType())
             .getElementType()
             .isF32() &&
         cTy.getElementType().isF32() &&
         dot.getInputPrecision() == tt::InputPrecision::IEEE &&
         aTy.getShape()[1] % s == 0;
}

// The dots that consume iter_arg `idx` one after another and whose last
// result is yielded back to `idx`, with nothing else using the accumulator.
static SmallVector<tt::DotOp> accumulatorChain(scf::ForOp forOp, unsigned idx,
                                               int64_t s) {
  Value cur = forOp.getRegionIterArg(idx);
  auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  SmallVector<tt::DotOp> chain;
  while (cur.hasOneUse()) {
    OpOperand &use = *cur.use_begin();
    if (use.getOwner() == yield.getOperation())
      return use.getOperandNumber() == idx ? chain : SmallVector<tt::DotOp>{};
    auto dot = dyn_cast<tt::DotOp>(use.getOwner());
    if (!dot || dot.getC() != cur || !isSplittable(dot, s))
      return {};
    chain.push_back(dot);
    cur = dot.getD();
  }
  return {};
}

static void splitLoop(scf::ForOp forOp, unsigned idx, ArrayRef<tt::DotOp> chain,
                      int64_t s) {
  IRRewriter b(forOp.getContext());
  Location loc = forOp.getLoc();
  auto accTy = cast<RankedTensorType>(forOp.getInitArgs()[idx].getType());
  int64_t m = accTy.getShape()[0];
  int64_t n = accTy.getShape()[1];
  auto acc3Ty = RankedTensorType::get({s, m, n}, accTy.getElementType());

  b.setInsertionPoint(forOp);
  Value zero = arith::ConstantOp::create(
      b, loc, acc3Ty, DenseElementsAttr::get(acc3Ty, b.getF32FloatAttr(0)));
  forOp.getInitArgsMutable()[idx].set(zero);
  Value cur = forOp.getRegionIterArg(idx);
  cur.setType(acc3Ty);
  Value partials = forOp.getResult(idx);
  partials.setType(acc3Ty);

  // TTIR: replace each 2-D tt.dot with a batched 3-D tt.dot over S K slices.
  for (tt::DotOp dot : chain) {
    b.setInsertionPoint(dot);
    int64_t k = cast<RankedTensorType>(dot.getA().getType()).getShape()[1];
    Value a = tt::ReshapeOp::create(b, loc, {m, s, k / s}, dot.getA());
    a = tt::TransOp::create(b, loc, a, b.getDenseI32ArrayAttr({1, 0, 2}));
    Value bm = tt::ReshapeOp::create(b, loc, {s, k / s, n}, dot.getB());
    auto dot3 =
        tt::DotOp::create(b, loc, acc3Ty, a, bm, cur, dot.getInputPrecision(),
                          dot.getMaxNumImpreciseAcc());
    for (NamedAttribute attr : dot->getDiscardableAttrs())
      dot3->setDiscardableAttr(attr.getName(), attr.getValue());
    dot3->setDiscardableAttr(kSplitAttr, b.getI64IntegerAttr(s));
    cur = dot3.getD();
  }
  forOp.getBody()->getTerminator()->setOperand(idx, cur);
  for (tt::DotOp dot : llvm::reverse(chain))
    b.eraseOp(dot);

  // TTIR: sum the S partial tiles once, after the loop.
  b.setInsertionPointAfter(forOp);
  auto reduce = tt::ReduceOp::create(b, loc, ValueRange{partials}, 0);
  reduce->setDiscardableAttr(kSplitAttr, b.getI64IntegerAttr(s));
  Block *combine = b.createBlock(&reduce.getCombineOp());
  Type f32 = accTy.getElementType();
  combine->addArguments({f32, f32}, {loc, loc});
  b.setInsertionPointToStart(combine);
  Value sum = arith::AddFOp::create(b, loc, combine->getArgument(0),
                                    combine->getArgument(1));
  tt::ReduceReturnOp::create(b, loc, sum);

  partials.replaceAllUsesExcept(reduce.getResult()[0], reduce);
}

void RockFmaWaveSplitKPass::runOnOperation() {
  if (splitK <= 1 || !llvm::isPowerOf2_64(splitK) || numWarps < splitK ||
      numWarps % splitK != 0)
    return;
  getOperation().walk<WalkOrder::PostOrder>([&](scf::ForOp forOp) {
    for (unsigned i = 0, e = forOp.getNumRegionIterArgs(); i < e; ++i) {
      if (!isZeroSplat(forOp.getInitArgs()[i]))
        continue;
      SmallVector<tt::DotOp> chain = accumulatorChain(forOp, i, splitK);
      if (chain.empty())
        continue;
      LLVM_DEBUG(llvm::dbgs() << "splitting " << chain.size() << " dot(s) by "
                              << splitK << "\n");
      splitLoop(forOp, i, chain, splitK);
      return;
    }
  });
}

// Sum the partial tiles inside each thread, in the layout tritongpu-coalesce
// gives an [M, N] store.
static void layoutPartialSum(tt::ReduceOp reduce, int threadsPerWarp) {
  Value src = reduce.getSrcs()[0];
  auto srcTy = cast<RankedTensorType>(src.getType());
  auto resTy = cast<RankedTensorType>(reduce.getResult()[0].getType());
  int64_t s = srcTy.getShape()[0];
  int64_t m = srcTy.getShape()[1];
  int64_t n = srcTy.getShape()[2];
  int numWarps = ttg::lookupNumWarps(reduce);
  int64_t perThread = m * n / (numWarps * threadsPerWarp);
  // Fewer outputs than threads would make several threads repeat the sum.
  if (perThread < 1)
    return;

  MLIRContext *ctx = reduce.getContext();
  unsigned contig = std::min<int64_t>({4, perThread, n});
  auto enc2 = ttg::BlockedEncodingAttr::get(
      ctx, {m, n}, {1, contig}, {1, 0}, numWarps, threadsPerWarp,
      ttg::CGAEncodingAttr::get1CTALayout(ctx, 2));
  auto enc3 = ttg::BlockedEncodingAttr::get(
      ctx, {static_cast<unsigned>(s), 1, contig},
      {1, enc2.getThreadsPerWarp()[0], enc2.getThreadsPerWarp()[1]},
      {1, enc2.getWarpsPerCTA()[0], enc2.getWarpsPerCTA()[1]}, {2, 1, 0},
      ttg::CGAEncodingAttr::get1CTALayout(ctx, 3));

  OpBuilder b(reduce);
  Location loc = reduce.getLoc();
  Value local =
      ttg::ConvertLayoutOp::create(b, loc, srcTy.cloneWithEncoding(enc3), src);
  // The unit dim keeps the reshape from folding away as a no-op.
  auto pinned = tt::ReshapeOp::create(b, loc, {s, 1, m, n}, local);
  pinned.setEfficientLayout(true);
  auto sum = tt::ReduceOp::create(b, loc, ValueRange{pinned}, 0);
  sum.getCombineOp().takeBody(reduce.getCombineOp());
  Value tile = tt::ReshapeOp::create(b, loc, {m, n}, sum.getResult()[0]);
  Value back = ttg::ConvertLayoutOp::create(b, loc, resTy, tile);
  reduce.getResult()[0].replaceAllUsesWith(back);
  reduce.erase();
}

void RockFmaWaveSplitKLayoutPass::runOnOperation() {
  ModuleOp mod = getOperation();
  MLIRContext *ctx = &getContext();
  int threadsPerWarp = ttg::TritonGPUDialect::getThreadsPerWarp(mod);
  SmallVector<tt::DotOp> dots;
  mod.walk([&](tt::DotOp dot) {
    if (dot->hasAttr(kSplitAttr))
      dots.push_back(dot);
  });
  for (tt::DotOp dot : dots) {
    auto marker = dot->getAttrOfType<IntegerAttr>(kSplitAttr);
    if (!marker || !marker.getType().isSignlessInteger(64)) {
      dot.emitError("expected an i64 rock.wave_split_k");
      return signalPassFailure();
    }
    int64_t s = marker.getInt();
    int numWarps = ttg::lookupNumWarps(dot);
    auto resTy = cast<RankedTensorType>(dot.getType());
    if (s <= 1 || !llvm::isPowerOf2_64(s) || numWarps < s || numWarps % s ||
        resTy.getRank() != 3 || resTy.getShape()[0] != s ||
        ttg::lookupNumCTAs(dot) != 1) {
      dot.emitError("invalid rock.wave_split_k for dot shape or CTA layout");
      return signalPassFailure();
    }
    int64_t m = resTy.getShape()[1];
    int64_t n = resTy.getShape()[2];
    unsigned groupWarps = numWarps / s;
    // Same per-thread tile as convert-triton-to-tritongpu gives the unsplit
    // [M, N] dot with numWarps / S warps.
    SmallVector<unsigned> spt(2, 1);
    int64_t perThread = m * n / (groupWarps * threadsPerWarp);
    unsigned tile = perThread >= 16 ? 4 : perThread >= 4 ? 2 : 1;
    spt[0] = std::min<int64_t>(tile, m);
    spt[1] = std::min<int64_t>(tile, n);
    auto enc2 = ttg::BlockedEncodingAttr::get(
        ctx, {m, n}, spt, {1, 0}, groupWarps, threadsPerWarp,
        ttg::CGAEncodingAttr::get1CTALayout(ctx, 2));
    auto enc3 = ttg::BlockedEncodingAttr::get(
        ctx, {1, spt[0], spt[1]},
        {1, enc2.getThreadsPerWarp()[0], enc2.getThreadsPerWarp()[1]},
        {static_cast<unsigned>(s), enc2.getWarpsPerCTA()[0],
         enc2.getWarpsPerCTA()[1]},
        {2, 1, 0}, ttg::CGAEncodingAttr::get1CTALayout(ctx, 3));
    if (resTy.getEncoding() == enc3)
      continue;

    // TTGIR: re-emit the dot in enc3 (warps on dim 0), converting operands in
    // and the result back to the layout the rest of the kernel expects.
    OpBuilder b(dot);
    Location loc = dot.getLoc();
    auto convert = [&](Value v, Attribute enc) -> Value {
      auto ty = cast<RankedTensorType>(v.getType());
      return ttg::ConvertLayoutOp::create(b, loc, ty.cloneWithEncoding(enc), v);
    };
    auto operandEnc = [&](Value v, unsigned opIdx) -> Attribute {
      auto ty = cast<RankedTensorType>(v.getType());
      return ttg::DotOperandEncodingAttr::get(ctx, opIdx, enc3,
                                              ty.getElementType());
    };
    // ttg.convert_layout: A and B to dot-operand layouts of enc3, C to enc3.
    Value a = convert(dot.getA(), operandEnc(dot.getA(), 0));
    Value bm = convert(dot.getB(), operandEnc(dot.getB(), 1));
    Value c = convert(dot.getC(), enc3);
    auto newDot =
        tt::DotOp::create(b, loc, resTy.cloneWithEncoding(enc3), a, bm, c,
                          dot.getInputPrecision(), dot.getMaxNumImpreciseAcc());
    newDot->setDiscardableAttrs(dot->getDiscardableAttrDictionary());
    // ttg.convert_layout: result back to the original encoding for its users.
    Value back = convert(newDot.getD(), resTy.getEncoding());
    dot.getD().replaceAllUsesWith(back);
    dot.erase();
  }

  SmallVector<tt::ReduceOp> sums;
  mod.walk([&](tt::ReduceOp reduce) {
    if (reduce->hasAttr(kSplitAttr))
      sums.push_back(reduce);
  });
  for (tt::ReduceOp reduce : sums)
    layoutPartialSum(reduce, threadsPerWarp);
}
