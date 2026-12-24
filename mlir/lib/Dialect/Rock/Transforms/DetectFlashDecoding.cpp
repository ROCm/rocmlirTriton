//===- DetectFlashDecoding.cpp - Detect and fix flash decoding splitKV --===//
//
// Part of the rocMLIR Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// This pass detects flash decoding patterns (splitKV > 1) from rock.transform
// operations and updates the AttentionOp with the correct splitKV value.
// It also removes the splitKV broadcast from Q, K, V tensors since the
// attention implementation handles splitting internally.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/Dialect/Rock/IR/TransformMapBuilder.h"
#include "mlir/Dialect/Rock/Passes.h"
#include "mlir/Dialect/Rock/utility/loweringUtils.h"
#include "mlir/Dialect/Rock/utility/transformMapUtils.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace rock {
#define GEN_PASS_DEF_ROCKDETECTFLASHDECODINGPASS
#include "mlir/Dialect/Rock/Passes.h.inc"
} // namespace rock
} // namespace mlir

#define DEBUG_TYPE "rock-detect-flash-decoding"

using namespace mlir;
using namespace mlir::rock;

namespace {

// isSupportedSplitKV (power of 2: 1, 2, 4, 8, ...) lives in loweringUtils.h so
// TosaToRock applies the same rule.

// Detect splitKV from Q tensor by finding the Broadcast operation
// Q pattern: [B, H, 1, M, K] --Broadcast--> [B, H, SplitKV, M, K]
// Returns (splitKV, dimensionality), where dimensionality is 4 or 5
// Returns (1, 0) if not found
// Note, this detection logic only works if we find the broadcast operation and
// it is has not been optimized away by one of the earlier passes.
static std::pair<int64_t, int64_t> detectSplitKVFromQ(Value qTensor) {
  SmallVector<TransformMapAttr> transforms;
  rock::untransform(qTensor, transforms);

  if (transforms.empty())
    return {1, 0};

  LLVM_DEBUG(llvm::dbgs() << "Analyzing Q tensor for splitKV:\n");

  // Look for a Broadcast operation at dimension 1 (4D) or 2 (5D)
  for (TransformMapAttr transformMap : transforms) {
    ArrayRef<int64_t> upperBounds = transformMap.getUpperBounds();

    for (rock::TransformAttr op : transformMap.getOps()) {
      // Look for Broadcast operation
      if (op.getType() != rock::TransformType::Broadcast)
        continue;

      ArrayRef<uint32_t> upperDims = op.getUpperDims();
      ArrayRef<int64_t> params = op.getParams();

      if (upperDims.empty() || params.empty() || params[0] != 1)
        continue;

      uint32_t broadcastDim = upperDims[0];

      // Helper lambda to check broadcast pattern and return splitKV if found
      auto checkBroadcastPattern = [&](uint32_t expectedDim,
                                       unsigned expectedDimensionality)
          -> std::optional<std::pair<int64_t, int64_t>> {
        if (broadcastDim == expectedDim &&
            upperBounds.size() == expectedDimensionality) {
          auto potentialSplitKV = upperBounds[expectedDim];
          if (isSupportedSplitKV(potentialSplitKV)) {
            LLVM_DEBUG(llvm::dbgs()
                       << "\tQ: Found " << expectedDimensionality
                       << "D Broadcast at dim " << expectedDim << ", "
                       << "splitKV = " << potentialSplitKV << "\n");
            return std::make_pair(potentialSplitKV, expectedDimensionality);
          } else {
            LLVM_DEBUG(llvm::dbgs()
                       << "\tQ: Found " << expectedDimensionality
                       << "D Broadcast at dim " << expectedDim << ", but "
                       << "splitKV = " << potentialSplitKV
                       << " not supported (must be power of 2)\n");
          }
        }
        return std::nullopt;
      };

      // Check for 5D pattern: broadcast at dimension 2, shape
      // [B, H, splitKV, M, K]
      if (auto result = checkBroadcastPattern(2, 5))
        return *result;

      // Check for 4D pattern: broadcast at dimension 1, shape
      // [BH, splitKV, M, K]
      if (auto result = checkBroadcastPattern(1, 4))
        return *result;
    }
  }

  LLVM_DEBUG(llvm::dbgs() << "\tQ: No Broadcast pattern found\n");
  return {1, 0};
}

// Detect splitKV from K or V tensor by finding the Merge operation that
// creates the batch dimension. The Merge combines either:
// - [batch, heads, splitKV] (3 params) for multi-head attention
// - [batch, splitKV] (2 params) for single-head or no-head cases
// In both cases, splitKV is the last parameter.
// Returns splitKV, or 1 if not found.
static int64_t detectSplitKVFromKV(Value tensor, StringRef tensorName) {
  SmallVector<TransformMapAttr> transforms;
  rock::untransform(tensor, transforms);

  if (transforms.empty())
    return 1;

  LLVM_DEBUG(llvm::dbgs() << "Analyzing " << tensorName
                          << " tensor for splitKV:\n");

  // Look for a Merge operation at position 0 (creating the batch dimension)
  // that merges 2 or 3 dimensions with splitKV as the last parameter
  for (TransformMapAttr transformMap : transforms) {
    for (rock::TransformAttr op : transformMap.getOps()) {
      if (op.getType() != rock::TransformType::Merge)
        continue;

      ArrayRef<uint32_t> upperDims = op.getUpperDims();
      ArrayRef<int64_t> params = op.getParams();

      // Check for Merge at position 0 with 2 or 3 params
      if (upperDims.size() == 1 && upperDims[0] == 0 &&
          (params.size() == 2 || params.size() == 3)) {
        // The last parameter is always splitKV
        int64_t possibleSplitKV = params.back();

        if (isSupportedSplitKV(possibleSplitKV)) {
          LLVM_DEBUG(llvm::dbgs() << "\t" << tensorName << ": Found Merge{";
                     llvm::interleaveComma(params, llvm::dbgs());
                     llvm::dbgs()
                     << "}, splitKV = " << possibleSplitKV << "\n");
          return possibleSplitKV;
        }
      }
    }
  }

  LLVM_DEBUG(llvm::dbgs() << "\t" << tensorName
                          << ": No Merge pattern found\n");
  return 1;
}

// Helper function that validates tensor shape and unmerges batch dimension
// Returns: (newBatch, intermediate 4D tensor with splitKV exposed)
static FailureOr<std::pair<int64_t, Value>>
unmergeBackForSplitKV(PatternRewriter &rewriter, Location loc, Value tensor,
                      int64_t splitKV, StringRef tensorName,
                      ArrayRef<StringRef> dimNames) {
  auto tensorType = cast<ShapedType>(tensor.getType());
  ArrayRef<int64_t> shape = tensorType.getShape();

  if (shape.size() != 3) {
    LLVM_DEBUG(llvm::dbgs() << tensorName << ": Expected 3D tensor, got "
                            << shape.size() << "D\n");
    return failure();
  }

  int64_t currentBatch = shape[0];
  if (currentBatch % splitKV != 0) {
    LLVM_DEBUG(llvm::dbgs()
               << tensorName << ": Batch dimension " << currentBatch
               << " not divisible by splitKV " << splitKV << "\n");
    return failure();
  }

  int64_t newBatch = currentBatch / splitKV;

  // Start from [batch_merged, dim0, dim1] and unmerge to
  // [batch, splitKV, dim0, dim1]
  SmallVector<StringRef> lowerNames = {"batch_merged"};
  lowerNames.append(dimNames.begin(), dimNames.end());

  rock::BottomUpTMBuilder builder(rewriter, lowerNames, shape, loc);
  builder.unmerge({"batch", "splitKV"}, {0, 1}, "batch_merged",
                  {newBatch, splitKV});
  builder.passThrough(dimNames, {2, 3}, dimNames);

  TransformMapAttr transformMap = builder.get();
  Value intermediate =
      rock::TransformOp::create(rewriter, loc, tensor, transformMap);

  return std::make_pair(newBatch, intermediate);
}

// Common helper to slice away splitKV dimension by fixing it to index 0.
// Takes a tensor with splitKV in batch dimension and slices it out.
// Input: [batch*splitKV, dim0, dim1, ...] -> Output: [batch, dim0, dim1, ...]
// For 1D tensors: [batch*splitKV] -> [batch]
static FailureOr<Value>
sliceSplitKVFromBatch(PatternRewriter &rewriter, Location loc, Value tensor,
                      int64_t splitKV, ArrayRef<StringRef> trailingDimNames) {
  auto tensorType = cast<ShapedType>(tensor.getType());
  ArrayRef<int64_t> shape = tensorType.getShape();

  if (shape.empty()) {
    LLVM_DEBUG(llvm::dbgs() << "Cannot process 0D tensor\n");
    return failure();
  }

  int64_t currentBatch = shape[0];
  if (currentBatch % splitKV != 0) {
    LLVM_DEBUG(llvm::dbgs() << "Batch dimension " << currentBatch
                            << " not divisible by splitKV " << splitKV << "\n");
    return failure();
  }

  int64_t newBatch = currentBatch / splitKV;

  // Step 1: Unmerge batch to [newBatch, splitKV, ...]
  SmallVector<StringRef> lowerNames = {"batch_merged"};
  lowerNames.append(trailingDimNames.begin(), trailingDimNames.end());

  rock::BottomUpTMBuilder builder(rewriter, lowerNames, shape, loc);
  builder.unmerge({"batch", "splitKV"}, {0, 1}, "batch_merged",
                  {newBatch, splitKV});

  // PassThrough for trailing dimensions (starting at index 2 in output)
  if (!trailingDimNames.empty()) {
    SmallVector<uint32_t> trailingUpperDims;
    for (size_t i = 0; i < trailingDimNames.size(); ++i)
      trailingUpperDims.push_back(2 + i);
    builder.passThrough(trailingDimNames, trailingUpperDims, trailingDimNames);
  }

  TransformMapAttr unmergeMap = builder.get();
  Value intermediate =
      rock::TransformOp::create(rewriter, loc, tensor, unmergeMap);

  ArrayRef<int64_t> intermediateShape =
      cast<ShapedType>(intermediate.getType()).getShape();

  // Step 2: Drop splitKV dimension by fixing it to index 0
  SmallVector<StringRef> intermediateNames = {"batch", "splitKV"};
  intermediateNames.append(trailingDimNames.begin(), trailingDimNames.end());

  rock::BottomUpTMBuilder sliceBuilder(rewriter, intermediateNames,
                                       intermediateShape, loc);
  sliceBuilder.passThrough({"batch"}, {0}, {"batch"});
  sliceBuilder.dropDimAtIndex("splitKV", /*index=*/0);

  if (!trailingDimNames.empty()) {
    SmallVector<uint32_t> upperDims;
    for (size_t i = 0; i < trailingDimNames.size(); ++i)
      upperDims.push_back(1 + i);
    sliceBuilder.passThrough(trailingDimNames, upperDims, trailingDimNames);
  }

  TransformMapAttr sliceMap = sliceBuilder.get();

  return rock::TransformOp::create(rewriter, loc, intermediate, sliceMap)
      .getResult();
}

// Helper function to remove splitKV from K or V tensors
// K: [B*H*splitKV, K, seq_k/splitKV] -> [B*H, K, seq_k]
// V: [B*H*splitKV, seq_k/splitKV, D] -> [B*H, seq_k, D]
static FailureOr<Value>
removeSplitKVWithMerge(PatternRewriter &rewriter, Location loc, Value tensor,
                       int64_t splitKV, StringRef tensorName,
                       StringRef featureDimName, bool featureFirst) {
  // Step 1: Validate and unmerge batch
  SmallVector<StringRef> dimNames =
      featureFirst ? SmallVector<StringRef>{featureDimName, "seq_k_chunk"}
                   : SmallVector<StringRef>{"seq_k_chunk", featureDimName};

  auto maybeUnmerged = unmergeBackForSplitKV(rewriter, loc, tensor, splitKV,
                                             tensorName, dimNames);
  if (failed(maybeUnmerged))
    return failure();

  auto [newBatch, intermediate] = maybeUnmerged.value();
  auto shape = cast<ShapedType>(tensor.getType()).getShape();
  int64_t featureDimSize = featureFirst ? shape[1] : shape[2];
  int64_t seqKChunk = featureFirst ? shape[2] : shape[1];
  int64_t seqK = seqKChunk * splitKV; // Restored seq_k

  // Get the intermediate shape from the unmerged tensor
  ArrayRef<int64_t> intermediateShape =
      cast<ShapedType>(intermediate.getType()).getShape();

  // Step 2: Use Merge to reconstruct the full sequence dimension
  SmallVector<int64_t> outputShape;
  SmallVector<StringRef> lowerDimNames;
  unsigned mergeDim;
  unsigned passThroughDim;

  if (featureFirst) {
    // K case: [batch, K, seq_k]
    outputShape = {newBatch, featureDimSize, seqK};
    lowerDimNames = {"batch", "splitKV", featureDimName, "seq_k_chunk"};
    mergeDim = 2;
    passThroughDim = 1;
  } else {
    outputShape = {newBatch, seqK, featureDimSize};
    lowerDimNames = {"batch", "splitKV", "seq_k_chunk", featureDimName};
    mergeDim = 1;
    passThroughDim = 2;
  }

  rock::BottomUpTMBuilder builder(rewriter, lowerDimNames, intermediateShape,
                                  loc);
  builder.passThrough({"batch"}, {0}, {"batch"});
  builder.merge("seq_k", mergeDim, {"splitKV", "seq_k_chunk"});
  builder.passThrough({featureDimName}, {passThroughDim}, {featureDimName});

  TransformMapAttr transformMap = builder.get();
  Value result =
      rock::TransformOp::create(rewriter, loc, intermediate, transformMap);

  return result;
}

// Removes the preSoftmax inputs that the body no longer uses, together with
// their block arguments. Block argument 0 is the first-GEMM result and argument
// i (i >= 1) is preSoftmaxElemWiseInputs[i - 1] (see verifyPreSecondGemmBody).
static SmallVector<Value> pruneUnusedPreSoftmaxInputs(Region &body,
                                                      ArrayRef<Value> inputs) {
  SmallVector<Value> kept(inputs);
  if (body.empty())
    return kept;
  Block &block = body.front();
  for (int i = static_cast<int>(block.getNumArguments()) - 1; i >= 1; --i) {
    if (!block.getArgument(i).use_empty())
      continue;
    block.eraseArgument(i);
    kept.erase(kept.begin() + (i - 1));
  }
  return kept;
}

// Removes the KV-mask selects that TosaToRock marked (kKVMaskSelectAttr) from a
// preSoftmax body, then the ops the removal left dead. Used when the split is
// removed: the peeled lastValidKVIndex (and causal attribute) now carry the
// mask. All IR changes go through the rewriter: the greedy driver's worklist
// can hold the body ops, so erasing them directly leaves dangling pointers.
static void removeTentativeKVMaskSelects(PatternRewriter &rewriter,
                                         Region &body) {
  if (body.empty())
    return;
  SmallVector<tosa::SelectOp> selects;
  body.walk([&](tosa::SelectOp select) {
    if (select->hasAttr(rock::kKVMaskSelectAttr))
      selects.push_back(select);
  });
  for (tosa::SelectOp select : selects) {
    rewriter.replaceAllUsesWith(select.getResult(), select.getInput3());
    rewriter.eraseOp(select);
  }
  // Reverse order visits users before their producers, so one pass removes
  // whole chains (the greater/constant operands of the removed select).
  Block &block = body.front();
  for (Operation &op : llvm::make_early_inc_range(llvm::reverse(block))) {
    if (op.hasTrait<OpTrait::IsTerminator>() || !op.use_empty())
      continue;
    rewriter.eraseOp(&op);
  }
}

// Drops the KV-mask marker from a preSoftmax body when the split is kept. The
// select stays and does the masking on global positions.
static void clearKVMaskMarks(PatternRewriter &rewriter, Region &body) {
  body.walk([&](Operation *op) {
    if (op->hasAttr(rock::kKVMaskSelectAttr))
      rewriter.modifyOpInPlace(
          op, [&] { op->removeAttr(rock::kKVMaskSelectAttr); });
  });
}

struct DetectFlashDecodingPattern : public OpRewritePattern<AttentionOp> {
  using OpRewritePattern<AttentionOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AttentionOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getSplitKV() != 1)
      return failure();

    if (succeeded(detectAndRewrite(op, rewriter)))
      return success();

    // The split stays, so each chunk is its own sequence and the peeled
    // lastValidKVIndex (a global position) would be compared with chunk-local
    // indices. Drop it; the masked select in the body does the masking.
    if (!op->hasAttr(rock::kTentativeKVPeelAttr))
      return failure();
    // Rebuild the op without the peeled bound (same operands otherwise), since
    // clearing an optional operand in place is not supported here.
    // A tentative causal mask was peeled with the KV bound, so it goes too; its
    // select stays in the body.
    bool tentativeCausal = op->hasAttr(rock::kTentativeCausalAttr);
    UnitAttr causalAttr = tentativeCausal ? UnitAttr() : op.getCausalAttr();
    IntegerAttr causalLookBackAttr =
        tentativeCausal ? IntegerAttr() : op.getCausalLookBackAttr();
    // The LSE result is optional: without it (no LSE, so no way to merge
    // chunks) the new op must not have one either.
    Type lseType = op.getLse() ? op.getLse().getType() : Type{};
    auto newOp = rock::AttentionOp::create(
        rewriter, op->getLoc(), op.getResult().getType(), lseType,
        op.getQueries(), op.getKeys(), op.getValues(),
        op.getPreSoftmaxElemWiseInputs(), /*lastValidKVIndex=*/Value(),
        op.getPrefixOffset(), op.getNumHeadsQAttr(), op.getNumHeadsKVAttr(),
        op.getQTransposedAttr(), op.getKTransposedAttr(),
        op.getVTransposedAttr(), op.getOTransposedAttr(), causalAttr,
        rewriter.getI32IntegerAttr(op.getSplitKV()),
        op.getSlidingWindowLookBackAttr(), causalLookBackAttr,
        op.getSoftmaxTypeAttr(), op.getParams0Attr(), op.getParams1Attr(),
        /*preSoftmaxHasSplitKVTransforms=*/rewriter.getBoolAttr(false));
    if (!op.getPreSoftmaxBody().empty()) {
      rewriter.inlineRegionBefore(op.getPreSoftmaxBody(),
                                  newOp.getPreSoftmaxBody(),
                                  newOp.getPreSoftmaxBody().begin());
    }
    clearKVMaskMarks(rewriter, newOp.getPreSoftmaxBody());
    if (auto attr = op->getAttrOfType<StringAttr>("perf_config"))
      newOp->setAttr("perf_config", attr);
    rewriter.replaceOp(op, newOp);
    return success();
  }

  // Detects the KV split and rewrites the op if it is removed. Returns failure
  // if it is not (possibly leaving unused transform ops behind, which are
  // dead).
  LogicalResult detectAndRewrite(AttentionOp op,
                                 PatternRewriter &rewriter) const {
    // Only process if splitKV is currently 1 (not yet detected/set)
    if (op.getSplitKV() != 1)
      return failure();

    // Flash decoding requires LSE for correctness. getLse() returns a null
    // value when the op has no LSE result (it is not an std::optional), so test
    // the value itself.
    if (!op.getLse())
      return failure();

    // Flash decoding detection only supports non-transposed inputs
    if (op.getQTransposed() || op.getKTransposed() || op.getVTransposed()) {
      return failure();
    }

    Value queries = op.getQueries();
    Value values = op.getValues();
    Value keys = op.getKeys();

    // Try to detect splitKV from Q, K, and V input tensors
    auto [splitKVFromQ, qDim] = detectSplitKVFromQ(queries);
    int64_t splitKVFromK = detectSplitKVFromKV(keys, "K");
    int64_t splitKVFromV = detectSplitKVFromKV(values, "V");

    LLVM_DEBUG(llvm::dbgs()
               << "splitKV detection results:\n"
               << "  Q: splitKV=" << splitKVFromQ << ", dim=" << qDim << "\n"
               << "  K: splitKV=" << splitKVFromK << "\n"
               << "  V: splitKV=" << splitKVFromV << "\n");

    // No flash decoding detected
    if (splitKVFromQ == 1 || qDim == 0) {
      LLVM_DEBUG(llvm::dbgs() << "No flash decoding detected\n");
      return failure();
    }

    // Require one other tensor to agree on the splitKV value from Q for
    // reliable detection. K and V are occasionally optimized away by upstream
    // canonicalization passes which is why we don't require all three.
    if (splitKVFromK != splitKVFromQ && splitKVFromV != splitKVFromQ) {
      LLVM_DEBUG(
          llvm::dbgs()
          << "Insufficient agreement on splitKV, no flash decoding detected\n");
      return failure();
    }

    LLVM_DEBUG(llvm::dbgs()
               << "Flash decoding detected: splitKV = " << splitKVFromQ
               << ", dimensionality = " << qDim << "D\n");

    // Add transforms to remove splitKV from batch dimension of inputs

    auto maybeNewQueries = sliceSplitKVFromBatch(rewriter, op.getLoc(), queries,
                                                 splitKVFromQ, {"M", "K"});

    auto maybeNewKeys =
        removeSplitKVWithMerge(rewriter, op.getLoc(), keys, splitKVFromQ, "K",
                               "K", /*featureFirst=*/true);

    auto maybeNewValues =
        removeSplitKVWithMerge(rewriter, op.getLoc(), values, splitKVFromQ, "V",
                               "D", /*featureFirst=*/false);

    if (failed(maybeNewQueries) || failed(maybeNewKeys) ||
        failed(maybeNewValues)) {
      op.emitError("Failed to create new transforms");
      return failure();
    }

    Value newQueries = maybeNewQueries.value();
    Value newKeys = maybeNewKeys.value();
    Value newValues = maybeNewValues.value();

    Type resultType = op.getResult().getType();
    Type lseType = op.getLse().getType();

    // The optional per-batch tensors carry the same merged batch dimension as
    // Q, K and V, so they have to lose the splitKV factor along with them.
    int64_t splitKVVal = splitKVFromQ;
    auto transformOptionalTensor = [&](Value tensor) -> FailureOr<Value> {
      if (!tensor)
        return Value();
      auto maybeNew =
          sliceSplitKVFromBatch(rewriter, op.getLoc(), tensor, splitKVVal, {});
      if (failed(maybeNew)) {
        op.emitOpError("Failed to transform ") << tensor;
        return failure();
      }
      return maybeNew.value();
    };

    auto maybeNewLastValidKVIndex =
        transformOptionalTensor(op.getLastValidKVIndex());
    if (failed(maybeNewLastValidKVIndex))
      return failure();

    auto maybeNewPrefixOffset = transformOptionalTensor(op.getPrefixOffset());
    if (failed(maybeNewPrefixOffset))
      return failure();

    // The split is removed, so the peeled lastValidKVIndex carries the mask:
    // drop the select that TosaToRock kept for the split case, and the
    // preSoftmax inputs that only that select used.
    SmallVector<Value> preSoftmaxInputs(op.getPreSoftmaxElemWiseInputs());
    if (op->hasAttr(rock::kTentativeKVPeelAttr)) {
      removeTentativeKVMaskSelects(rewriter, op.getPreSoftmaxBody());
      preSoftmaxInputs =
          pruneUnusedPreSoftmaxInputs(op.getPreSoftmaxBody(), preSoftmaxInputs);
    }

    auto newOp = rock::AttentionOp::create(
        rewriter, op->getLoc(), resultType, lseType, newQueries, newKeys,
        newValues, preSoftmaxInputs, maybeNewLastValidKVIndex.value(),
        maybeNewPrefixOffset.value(), op.getNumHeadsQAttr(),
        op.getNumHeadsKVAttr(), op.getQTransposedAttr(),
        op.getKTransposedAttr(), op.getVTransposedAttr(),
        op.getOTransposedAttr(), op.getCausalAttr(),
        rewriter.getI32IntegerAttr(splitKVFromQ),
        op.getSlidingWindowLookBackAttr(), op.getCausalLookBackAttr(),
        op.getSoftmaxTypeAttr(), op.getParams0Attr(), op.getParams1Attr(),
        /*preSoftmaxHasSplitKVTransforms=*/rewriter.getBoolAttr(true));

    // Copy the preSoftmax elementwise region if it exists
    if (!op.getPreSoftmaxBody().empty()) {
      rewriter.inlineRegionBefore(op.getPreSoftmaxBody(),
                                  newOp.getPreSoftmaxBody(),
                                  newOp.getPreSoftmaxBody().begin());
    }
    // Copy perf_config attribute if present
    if (auto attr = op->getAttrOfType<StringAttr>("perf_config"))
      newOp->setAttr("perf_config", attr);

    // Replace the old op with the new one
    rewriter.replaceOp(op, newOp);

    return success();
  }
};

struct RockDetectFlashDecodingPass
    : public rock::impl::RockDetectFlashDecodingPassBase<
          RockDetectFlashDecodingPass> {
  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (!func->hasAttr(rock::KernelAttr::getMnemonic()))
      return;

    MLIRContext *ctx = &getContext();

    RewritePatternSet patterns(ctx);
    patterns.add<DetectFlashDecodingPattern>(ctx);

    if (failed(applyPatternsGreedily(func, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // end anonymous namespace
