//===- TosaToRock.cpp - Lowering Tosa to Rock Dialect -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// These rewriters lower from the Tosa to the Rock dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/TosaToRock/TosaToRock.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Rock/IR/AmdArchDb.h"
#include "mlir/Dialect/Rock/IR/GetRockInfo.h"
#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/Dialect/Rock/IR/RockConvInterface.h"
#include "mlir/Dialect/Rock/IR/RockGemmGemmWrapperInterface.h"
#include "mlir/Dialect/Rock/IR/RockTosaCustomOps.h"
#include "mlir/Dialect/Rock/IR/TransformMapBuilder.h"
#include "mlir/Dialect/Rock/Tuning/ConvContext.h"
#include "mlir/Dialect/Rock/Tuning/RockTuning.h"
#include "mlir/Dialect/Rock/utility/builderUtils.h"
#include "mlir/Dialect/Rock/utility/loweringUtils.h"
#include "mlir/Dialect/Rock/utility/tosaUtils.h"
#include "mlir/Dialect/Rock/utility/transformMapUtils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/Dialect/Tosa/Utils/ConversionUtils.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"
#include <limits>
#include <tuple>
#include <utility>

#define DEBUG_TYPE "convert-tosa-to-rock"

using namespace mlir;

namespace {
// Note:  we want something a bit more general than SmallString<8> for
// the layout string, but it has to allow for inserting a character into
// the string for the caller to see.
static Value expandTensor(PatternRewriter &rw, Operation *op, Value operand,
                          SmallString<8> &layout, StringRef lowerName,
                          int64_t g, uint32_t idx = 4) {
  auto loc = op->getLoc();
  auto oprType = cast<ShapedType>(operand.getType());
  if (!oprType.hasStaticShape()) {
    (void)rw.notifyMatchFailure(
        op, "tosa to rock conversion expects statically shaped tensors");
    return Value();
  }
  ArrayRef<int64_t> shape = oprType.getShape();

  SmallVector<uint32_t, 8> endDims;
  SmallVector<uint32_t, 8> startDims;
  SmallVector<StringRef, 8> startNames;

  // find the lower dimension that encodes the g dimension
  std::optional<uint32_t> groupFoldedDim = std::nullopt;

  for (uint32_t i = 0, e = shape.size(); i < e; ++i) {
    startNames.push_back(layout.substr(i, 1));
    if (layout[i] == lowerName[0]) {
      groupFoldedDim = i;
    } else {
      startDims.push_back(i);
      endDims.push_back(groupFoldedDim.has_value() ? i + 1 : i);
    }
  }

  if (!groupFoldedDim.has_value()) {
    (void)rw.notifyMatchFailure(op, "tosa conv has an invalid layout");
    return Value();
  }

  uint32_t lowerDim = groupFoldedDim.value();
  // insert 'g' dimension into layout
  rock::BottomUpTMBuilder transform(rw, ArrayRef<StringRef>(startNames), shape,
                                    loc);
  transform.passThrough(endDims, startDims);
  transform.unmerge({"g", lowerName}, {lowerDim, lowerDim + 1}, lowerName,
                    {{g, shape[lowerDim] / g}});
  layout = Twine(layout.substr(0, lowerDim) + "g" +
                 layout.substr(lowerDim, layout.size() - lowerDim))
               .str();

  return rock::TransformOp::create(rw, loc, operand, transform.get());
}

struct ConvFields {
  SmallString<8> filterLayout;
  SmallString<8> inputLayout;
  SmallString<8> outputLayout;
  Value inputExp;
  Value filterExp;
  RankedTensorType expandedOutputType;
  ArrayAttr pad;
  ArrayAttr stride;
  ArrayAttr dilation;
  StringAttr perfConfig;
};

// Collapse the group dimension from a conv result back to the original
// output type. The expandTensor function inserts a 'g' dimension by splitting
// one of the existing dimensions (e.g., K -> [g, K/g]). This function undoes
// that by creating a tensor.collapse_shape that merges those dimensions back.
static Value collapseGroupDim(PatternRewriter &rw, Location loc,
                              Value convResult, RankedTensorType outputType,
                              Operation *convOp) {
  // If the shapes already match, no collapse needed.
  if (cast<RankedTensorType>(convResult.getType()).getShape() ==
      outputType.getShape())
    return convResult;

  auto expandedType = cast<RankedTensorType>(convResult.getType());
  auto outputLayoutAttr = convOp->getAttrOfType<ArrayAttr>("output_layout");
  assert(outputLayoutAttr && "expected output_layout attribute on conv op");

  // Find the 'g' and 'k' dimension positions in the output layout.
  // Layout entries have an "o" suffix (e.g., "no", "ho", "go", "ko").
  int64_t gDimPos = -1;
  int64_t kDimPos = -1;
  for (auto [i, attr] : llvm::enumerate(outputLayoutAttr)) {
    StringRef dimName = cast<StringAttr>(attr).getValue();
    if (dimName == "go")
      gDimPos = static_cast<int64_t>(i);
    else if (dimName == "ko")
      kDimPos = static_cast<int64_t>(i);
  }
  assert(gDimPos >= 0 && "expected 'go' dimension in output layout");
  assert(kDimPos >= 0 && "expected 'ko' dimension in output layout");

  // Build reassociation to merge 'g' back with 'k'.
  int64_t expandedRank = expandedType.getRank();
  SmallVector<ReassociationIndices> reassociation;
  int64_t firstGK = std::min(gDimPos, kDimPos);
  int64_t secondGK = std::max(gDimPos, kDimPos);
  for (int64_t i = 0; i < expandedRank; i++) {
    if (i == firstGK) {
      reassociation.push_back({firstGK, secondGK});
      assert(secondGK == firstGK + 1 &&
             "expected 'g' and 'k' to be adjacent dimensions");
      i++; // skip the second of the g/k pair
    } else {
      reassociation.push_back({i});
    }
  }

  return tensor::CollapseShapeOp::create(rw, loc, outputType, convResult,
                                         reassociation);
}

// TOSA conv2d is NHWK; conv3d is N012K. Folded transposes set output_layout.
static StringRef convOutputLayoutOrDefault(Operation *op, int64_t rank) {
  if (auto attr = op->getAttrOfType<StringAttr>("output_layout"))
    return attr.getValue();
  return rank > 4 ? StringRef("n012k") : StringRef("nhwk");
}

static ConvFields commonConv(PatternRewriter &rw, Operation *op, Value input,
                             Value filter, RankedTensorType outputType,
                             DenseI64ArrayAttr pad, DenseI64ArrayAttr stride,
                             DenseI64ArrayAttr dilation, int64_t group) {
  ConvFields res;

  res.filterLayout = "kyxc";
  if (auto attr = op->getAttrOfType<StringAttr>("filter_layout"))
    res.filterLayout = attr.getValue();
  else if (cast<ShapedType>(filter.getType()).getRank() > 4)
    res.filterLayout = "k012c";

  res.inputLayout = "nhwc";
  if (auto attr = op->getAttrOfType<StringAttr>("input_layout"))
    res.inputLayout = attr.getValue();
  else if (cast<ShapedType>(input.getType()).getRank() > 4)
    res.inputLayout = "n012c";

  if (outputType) {
    res.outputLayout = convOutputLayoutOrDefault(op, outputType.getRank());
    // Insert 'g' dimension into the layout and compute the expanded shape,
    // mirroring what expandTensor does but without creating IR ops.
    auto shape = outputType.getShape();
    size_t kDim = res.outputLayout.find('k');
    SmallVector<int64_t> expandedShape;
    for (size_t i = 0; i < shape.size(); i++) {
      if (i == kDim) {
        expandedShape.push_back(group);
        expandedShape.push_back(shape[i] / group);
      } else {
        expandedShape.push_back(shape[i]);
      }
    }
    res.outputLayout = (Twine(res.outputLayout.substr(0, kDim)) + "g" +
                        res.outputLayout.substr(kDim))
                           .str();
    res.expandedOutputType =
        RankedTensorType::get(expandedShape, outputType.getElementType());
  }

  // Expand filter and input tensors from rank 4 (NHWC) to rank 5 (NHWCG)
  // and add 'g' into the layout. Output expansion is handled above as a
  // pure type computation
  res.inputExp = expandTensor(rw, op, input, res.inputLayout, "c", group);
  res.filterExp = expandTensor(rw, op, filter, res.filterLayout, "k", group);

  res.pad = rw.getIndexArrayAttr(pad);
  res.stride = rw.getIndexArrayAttr(stride);
  res.dilation = rw.getIndexArrayAttr(dilation);
  res.perfConfig = op->getAttrOfType<StringAttr>("perf_config");

  return res;
}

static void addConvAttributes(PatternRewriter &rw, Operation *cop,
                              const ConvFields &convFields) {
  // specify layout attributes
  SmallVector<StringAttr, 5> filterLayoutSpec;
  SmallVector<StringAttr, 5> inputLayoutSpec;
  SmallVector<StringAttr, 5> outputLayoutSpec;
  for (size_t i = 0; i < convFields.filterLayout.size(); ++i) {
    filterLayoutSpec.push_back(
        rw.getStringAttr(convFields.filterLayout.substr(i, 1)));
    inputLayoutSpec.push_back(
        rw.getStringAttr(convFields.inputLayout.substr(i, 1) + "i"));
    if (!convFields.outputLayout.empty())
      outputLayoutSpec.push_back(
          rw.getStringAttr(convFields.outputLayout.substr(i, 1) + "o"));
  }

  // arch-specific attributes
  // TODO: remove these
  if (auto attr = convFields.perfConfig)
    cop->setAttr("perf_config", attr);

  // convolution config attributes
  cop->setAttr("filter_layout",
               rw.getArrayAttr(ArrayRef<Attribute>(filterLayoutSpec.begin(),
                                                   filterLayoutSpec.end())));
  cop->setAttr("input_layout",
               rw.getArrayAttr(ArrayRef<Attribute>(inputLayoutSpec.begin(),
                                                   inputLayoutSpec.end())));
  if (!convFields.outputLayout.empty())
    cop->setAttr("output_layout",
                 rw.getArrayAttr(ArrayRef<Attribute>(outputLayoutSpec.begin(),
                                                     outputLayoutSpec.end())));
}

static FailureOr<rock::RockConvInterface>
makeRockConv(ConversionPatternRewriter &rw, Operation *op, Value input,
             Value filter, RankedTensorType outputType, DenseI64ArrayAttr pad,
             DenseI64ArrayAttr stride, DenseI64ArrayAttr dilation,
             int64_t group, std::optional<std::string> convBackwardKind) {
  Location loc = op->getLoc();
  ConvFields convFields = commonConv(rw, op, input, filter, outputType, pad,
                                     stride, dilation, group);

  Operation *cop = nullptr;
  if (convBackwardKind.has_value() &&
      convBackwardKind.value() == ROCK_CUSTOMOP_CONV_BWD_DATA) {
    // ConvBwdDataOp takes (filter, gradient) and produces gradient w.r.t.
    // input. convFields.inputExp is the expanded gradient from TOSA operands.
    cop = rock::ConvBwdDataOp::create(
        rw, loc, convFields.expandedOutputType, convFields.filterExp,
        convFields.inputExp, rw.getIndexArrayAttr(pad),
        rw.getIndexArrayAttr(stride), rw.getIndexArrayAttr(dilation),
        /*params=*/nullptr);
  } else {
    // Handle forwards convolution.
    // ConvOp takes (filter, input) and produces the output as the result.
    cop = rock::ConvOp::create(rw, loc, convFields.expandedOutputType,
                               convFields.filterExp, convFields.inputExp,
                               convFields.pad, convFields.stride,
                               convFields.dilation, /*params=*/nullptr);
  }

  addConvAttributes(rw, cop, convFields);

  return cast<rock::RockConvInterface>(cop);
}

static Value traceToRes(Value tensor, DenseMap<Value, Value> &cache,
                        Value expectedTensor) {
  if (cache.contains(tensor))
    return cache.at(tensor);

  Value res = nullptr;
  if (tensor.getDefiningOp()) {
    if (expectedTensor == tensor) {
      res = tensor;
    } else if (auto view = tensor.getDefiningOp<ViewLikeOpInterface>()) {
      res = traceToRes(view.getViewSource(), cache, expectedTensor);
    } else if (auto expand = tensor.getDefiningOp<tensor::ExpandShapeOp>()) {
      res = traceToRes(expand.getSrc(), cache, expectedTensor);
    } else if (auto collapse =
                   tensor.getDefiningOp<tensor::CollapseShapeOp>()) {
      res = traceToRes(collapse.getSrc(), cache, expectedTensor);
    } else if (auto tosaOp = tensor.getDefiningOp<tosa::TosaOp>()) {
      for (auto operand : tosaOp->getOperands()) {
        if (llvm::isa<TensorType>(operand.getType())) {
          res = traceToRes(operand, cache, expectedTensor);
          if (res)
            break;
        }
      }
    }
  }

  cache.insert({tensor, res});
  return res;
}

static SetVector<int64_t> traceToRes(Value expectedTensor, func::FuncOp func) {
  llvm::DenseMap<Value, Value> cache;

  SmallVector<func::ReturnOp> returns;
  func.walk([&](func::ReturnOp returnOp) { returns.push_back(returnOp); });
  assert(returns.size() == 1 && "Number of returns is not one");
  func::ReturnOp returnOp = returns[0];

  SetVector<int64_t> resIndices;
  for (auto [i, res] : llvm::enumerate(returnOp->getOperands())) {
    Value out = traceToRes(res, cache, expectedTensor);
    if (out == expectedTensor)
      resIndices.insert(i);
  }
  return resIndices;
}

template <typename OpT>
static LogicalResult setSplitKAttrs(OpT op, PatternRewriter &rw) {
  auto perfConfig = op->template getAttrOfType<StringAttr>("perf_config");
  if (perfConfig && rock::isSplitKRequested(perfConfig)) {
    func::FuncOp func = op->template getParentOfType<func::FuncOp>();
    SetVector<int64_t> resIndices = traceToRes(op->getResult(0), func);
    if (resIndices.empty())
      return op.emitOpError(
          "can't trace the operation output to a kernel result");

    func::ReturnOp returnOp;
    func.walk([&](func::ReturnOp op) { returnOp = op; });
    for (int64_t resNumber : resIndices) {
      Type elementType =
          cast<ShapedType>(returnOp->getOperand(resNumber).getType())
              .getElementType();
      Attribute outputInitVal = rw.getZeroAttr(elementType);
      func.setResultAttr(resNumber, rock::PrefillAttr::getMnemonic(),
                         outputInitVal);
    }
  }
  return success();
}

// Tosa ops can broadcast values along axes, which allows for
// element-wise operations without fully-matching dimensions.  The
// Elementwise trait is strict about matching dimensions, but
// broadcastable ops are also element-wise, and we know that an
// additional set of ops are also element-wise.
static bool isElementwiseOp(Operation *op) {
  return op->hasTrait<OpTrait::Elementwise>() ||
         op->hasTrait<OpTrait::ResultsBroadcastableShape>() ||
         // clang-format off
    isa<tosa::CastOp,
        tosa::ClampOp,
        tosa::ErfOp,
        tosa::SigmoidOp,
        tosa::TanhOp,
        tosa::AbsOp,
        tosa::CeilOp,
        tosa::ClzOp,
        tosa::ExpOp,
        tosa::FloorOp,
        tosa::LogOp,
        tosa::LogicalNotOp,
        tosa::NegateOp,
        tosa::ReciprocalOp,
        tosa::RsqrtOp,
        tosa::SelectOp,
        tosa::EqualOp,
        tosa::GreaterOp,
        tosa::GreaterEqualOp,
        tosa::MulOp
       >(op);
  // clang-format on
}

static Value addBlockArgument(Value val, Block *block, Location loc) {
  RankedTensorType valType = cast<RankedTensorType>(val.getType());
  val = block->addArgument(valType, loc);
  return val;
}

static Operation *getConvOp(Operation *op) {
  if (isa<tensor::ExpandShapeOp>(op)) {
    op = op->getOperand(0).getDefiningOp();
  }
  if (!op)
    return nullptr;

  if (isa<tensor::CollapseShapeOp>(op)) {
    op = op->getOperand(0).getDefiningOp();
  }
  if (!op)
    return nullptr;

  while (isa<tosa::TransposeOp>(op)) {
    op = op->getOperand(0).getDefiningOp();
    if (!op)
      return nullptr;
  }
  return ((isa_and_nonnull<tosa::Conv2DOp>(op)) ||
          (isa_and_nonnull<tosa::TransposeConv2DOp>(op)))
             ? op
             : nullptr;
}

/*
GEMM+GEMM based ops can have elementwise region between first gemm and second
gemm. This helps with matching such GEMM+GEMM ops and also constructing the
elementwise region afterwards.
*/
template <typename OpT>
struct ElementwiseRegionFinder {
  /*
  This is simple DFS traversal to find out if it can hit gemm/conv op from the
  input. It keeps track of visited nodes to avoid cycles. It caches visited ops
  in topological order for rewrite. It also caches constant values and block
  argument candidates which will be used during rewrite.
  */
  void visit(Value input) {
    if (visitedSet.contains(input))
      return;
    visitedSet.insert(input);
    OpT fusionOp = input.getDefiningOp<OpT>();
    Operation *op = input.getDefiningOp();

    // We cannot handle bwd_data/weight conv ops + gemm yet, so bail early
    if (std::is_same_v<OpT, tosa::TransposeConv2DOp> && op)
      return;

    // we need to traverse tranposes if it's conv2d
    if (std::is_same_v<OpT, tosa::Conv2DOp> && op) {
      Operation *convOp = getConvOp(op);
      if (convOp)
        fusionOp = cast<OpT>(convOp);
    }
    if (fusionOp) {
      firstGemmBasedOp = fusionOp;
      firstGemmBasedVal = input;
      // Always place the first-gemm value at position 0 so that
      // getPreSoftmaxQKArgument() (which returns block arg 0) is correct
      // regardless of DFS visit order.
      blockArgCandidates.insert(blockArgCandidates.begin(), input);
      return;
    }
    if (auto constOp = dyn_cast_or_null<tosa::ConstOp>(op)) {
      // Splat constants can be freely reshaped to any tile shape; dense
      // non-splat constants require the same transform and tiled-load path as
      // tensor inputs.
      if (isa<SplatElementsAttr>(constOp.getValuesAttr()))
        constantVals.push_back(input);
      else
        blockArgCandidates.push_back(input);
      return;
    }
    // Right now, this is a bit restricted that we only allow reshape-like
    // ops between in the elementwise tree that get fused to the fusion point.
    // TODO: however, the latest code gridwise-gemm-to-blockwise should tackle
    // more cases. The absolute restriction is gemm0Output to block
    // should contain invertible transforms, but that's future work.
    if (!op || (!isElementwiseOp(op) &&
                !isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op))) {
      // cache blockArgCandidates for rewrite
      blockArgCandidates.push_back(input);
      return;
    }
    for (Value operand : op->getOperands()) {
      // do a DFS on each operand
      visit(operand);
    }
    // keep topological order for rewrite
    visitedOps.push_back(op);
  }

  FailureOr<OpT> getFirstGemmBasedOp() const {
    if (!firstGemmBasedOp)
      return failure();
    return firstGemmBasedOp;
  }

  SmallVector<Value> getElementwiseArgs() const {
    SmallVector<Value> elementwiseArgs = blockArgCandidates;
    auto it = std::find(elementwiseArgs.begin(), elementwiseArgs.end(),
                        firstGemmBasedVal);
    assert(it != elementwiseArgs.end());
    elementwiseArgs.erase(it);
    return elementwiseArgs;
  }

  void rewrite(Value input, OpBuilder &regionBuilder, Block *block,
               Location loc) const {
    PatternRewriter::InsertionGuard guard(regionBuilder);
    regionBuilder.setInsertionPointToEnd(block);
    IRMapping mapper;
    for (Value v : constantVals) {
      auto *newConstOp = regionBuilder.clone(*v.getDefiningOp());
      mapper.map(v, newConstOp->getResult(0));
    }
    for (Value v : blockArgCandidates) {
      auto newBlockArg = addBlockArgument(v, block, loc);
      mapper.map(v, newBlockArg);
    }
    for (Operation *op : visitedOps) {
      regionBuilder.clone(*op, mapper);
    }
    // Yield the final value of the elementwise chain, consistent with
    // rocmlir-gen which yields the result from preSecondGemmBody regions.
    rock::YieldOp::create(regionBuilder, loc, mapper.lookupOrDefault(input));
  }

private:
  OpT firstGemmBasedOp = nullptr;
  Value firstGemmBasedVal = nullptr;
  DenseSet<Value> visitedSet;
  SmallVector<Value> blockArgCandidates;
  SmallVector<Value> constantVals;
  SmallVector<Operation *> visitedOps;
};

static void addZeroInitPrefillAttribute(tosa::CustomOp op,
                                        Operation *rockConv) {
  // First check if the TransposeConv2D op is going to require having it's
  // output zeroinitialized, i.e., not every element of the output buffer is
  // going to be written to
  rock::ConvolutionContext ctx = rock::populateConvContext(rockConv);
  auto strideDims = ctx.getStrideVal();
  auto dilationDims = ctx.getDilationVal();
  auto filterDims = ctx.getConvDims().fil;
  auto numKernels =
      rock::backwardDataKernelIds(strideDims, dilationDims, filterDims);

  // If there is no zeroinit kernel needed, then there is nothing more we need
  // to do here.
  if (rock::isEveryElementWrittenBwdData(strideDims, dilationDims, filterDims))
    return;

  // Now we need to determine where to add the prefill attributes. Trace through
  // the output of the TransposeConv2D op to find where the result is used.
  Value output = op.getResult(0);
  func::FuncOp func = op->getParentOfType<func::FuncOp>();
  if (!func)
    return;

  SetVector<int64_t> resIndices = traceToRes(output, func);
  // If the output cannot be traced to a result index, then we have a case that
  // we cannot yet handle
  if (resIndices.empty())
    assert(false &&
           "Output of TransposeConv2D op cannot be traced to result index");

  OpBuilder builder(op.getContext());
  for (int64_t resNumber : resIndices) {
    Type funcResType = func.getFunctionType().getResult(resNumber);
    auto shapedResType = cast<ShapedType>(funcResType);
    Type elementType = shapedResType.getElementType();

    Attribute outputInitVal;
    if (isa<FloatType>(elementType)) {
      outputInitVal = builder.getFloatAttr(elementType, 0.0);
    } else if (isa<IntegerType>(elementType)) {
      outputInitVal = builder.getIntegerAttr(elementType, 0);
    } else {
      // We only expect integer and float types for now
      assert(false && "Unsupported element type for prefill attribute");
    }

    func.setResultAttr(resNumber, rock::PrefillAttr::getMnemonic(),
                       outputInitVal);
  }
}

// TOSA conv2d is NHWK, so a 1-D bias of length K broadcasts as [1,1,1,K].
// Transpose folding may set StringAttr output_layout (NHWC to NCHW becomes
// NKHW) and update the conv result type, but the bias is still rank-1. Report
// that 'k' axis so the add matches the folded result. A layout written by
// folding is a permutation of nhwk, so a missing or out-of-range 'k' is a
// malformed attribute rather than a case to fall back on. Without the
// attribute the op is still plain TOSA, where K is last (nhwk / n012k).
static FailureOr<int64_t> channelDimFromOutputLayout(Operation *op,
                                                     int64_t rank) {
  auto attr = op->getAttrOfType<StringAttr>("output_layout");
  if (!attr)
    return rank - 1;
  size_t k = attr.getValue().find('k');
  if (k == StringRef::npos || static_cast<int64_t>(k) >= rank)
    return failure();
  return static_cast<int64_t>(k);
}

static FailureOr<tosa::AddOp>
replaceCstZeroWithAddNBcast(MLIRContext *context, ConversionPatternRewriter &rw,
                            Location loc, Operation *op, Type resTy, Value bias,
                            Value result) {
  auto biasType = cast<ShapedType>(bias.getType());
  auto resultType = dyn_cast<RankedTensorType>(resTy);
  if (!biasType.hasStaticShape() || biasType.getRank() != 1 || !resultType ||
      resultType.getRank() < 1)
    return failure();

  int64_t nDims = resultType.getRank();
  FailureOr<int64_t> kDim = channelDimFromOutputLayout(op, nDims);
  if (failed(kDim))
    return failure();

  SmallVector<int64_t> biasShape(nDims, 1);
  biasShape[*kDim] = biasType.getShape()[0];
  auto newType = RankedTensorType::get(biasShape, biasType.getElementType());

  ReassociationExprs exprs;
  for (int64_t i = 0; i < nDims; ++i)
    exprs.push_back(getAffineDimExpr(i, context));
  SmallVector<ReassociationExprs, 1> reassociations;
  reassociations.push_back(exprs);

  auto biasExpand =
      tensor::ExpandShapeOp::create(rw, loc, newType, bias, reassociations);

  return tosa::AddOp::create(rw, loc, resTy, ValueRange{result, biasExpand});
}

template <typename OpT>
class ForwardConvConverter final : public OpConversionPattern<OpT> {
public:
  using OpConversionPattern<OpT>::OpConversionPattern;

  LogicalResult matchAndRewrite(OpT op, typename OpT::Adaptor adaptor,
                                ConversionPatternRewriter &rw) const final {
    auto operands = adaptor.getOperands();
    auto loc = op->getLoc();
    auto *context = op->getContext();
    auto input = operands[0];
    auto filter = operands[1];
    auto bias = operands[2];
    auto outputType = cast<RankedTensorType>(op.getType());

    if (failed(setSplitKAttrs(op, rw)))
      return failure();

    auto padAttr = op->template getAttrOfType<DenseI64ArrayAttr>("pad");
    auto dilationAttr =
        op->template getAttrOfType<DenseI64ArrayAttr>("dilation");

    // Verify all required attributes are present
    int64_t group = rock::tosa::getConvGroupCount(op);

    if (!padAttr)
      return op->emitError(
          "Expected 'pad' attribute to be present on the operation");

    if (!dilationAttr)
      return op->emitError(
          "Expected 'dilation' attribute to be present on the operation");

    FailureOr<rock::RockConvInterface> rockConv =
        makeRockConv(rw, op, input, filter, outputType, padAttr,
                     op.getStrideAttr(), dilationAttr, group, "");

    if (failed(rockConv))
      return failure();

    Operation *rockConvOp = rockConv->getOperation();
    Value result = collapseGroupDim(rw, loc, rockConvOp->getResult(0),
                                    outputType, rockConvOp);

    // test for zero bias, and ignore
    if (!mlir::rock::isConstantZero(op.getOperand(2))) {
      // non-zero bias, replace with tosa.add w/ broadcast
      FailureOr<tosa::AddOp> maybeResult = replaceCstZeroWithAddNBcast(
          context, rw, loc, op.getOperation(), op.getType(), bias, result);

      if (succeeded(maybeResult))
        result = maybeResult.value();
      else
        return failure();
    }
    rw.replaceOp(op, result);
    return success();
  }
};

class BackwardConvConverter final : public OpConversionPattern<tosa::CustomOp> {
public:
  using OpConversionPattern<tosa::CustomOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(tosa::CustomOp op,
                                tosa::CustomOp::Adaptor adaptor,
                                ConversionPatternRewriter &rw) const final {
    // Make sure its a valid CustomOp representing a convolution.
    if (op.getDomainName() != ROCK_CUSTOMOP_DOMAIN_NAME)
      return op->emitError("domain isn't rock");
    if (op.getOperatorName() != ROCK_CUSTOMOP_CONV_BWD_DATA)
      return rw.notifyMatchFailure(op, "not a backward convolution");
    if (op.getNumOperands() < 5)
      return op->emitError("must have 5 or more operands");
    if (op.getNumResults() != 1)
      return op->emitError("must have 1 result");

    // Verify all required attributes are present. "group" is optional.
    for (std::string attrName : {"pad", "stride", "dilation"}) {
      if (!op->hasAttr(attrName))
        return op->emitError("expected '" + attrName +
                             "' attribute to be present on the op");
    }

    auto operands = adaptor.getOperands();
    auto loc = op->getLoc();
    auto *context = op->getContext();
    auto input = operands[0];
    auto filter = operands[1];
    auto bias = operands[2];
    RankedTensorType outputType = cast<RankedTensorType>(op.getType(0));

    if (failed(setSplitKAttrs(op, rw)))
      return failure();

    auto padAttr = op->getAttrOfType<DenseI64ArrayAttr>("pad");
    auto strideAttr = op->getAttrOfType<DenseI64ArrayAttr>("stride");
    auto dilationAttr = op->getAttrOfType<DenseI64ArrayAttr>("dilation");

    int64_t group = rock::tosa::getConvGroupCount(op);

    FailureOr<rock::RockConvInterface> rockConv =
        makeRockConv(rw, op, input, filter, outputType, padAttr, strideAttr,
                     dilationAttr, group, ROCK_CUSTOMOP_CONV_BWD_DATA);

    if (failed(rockConv))
      return failure();

    Operation *rockConvOp = rockConv->getOperation();
    addZeroInitPrefillAttribute(op, rockConvOp);

    Value result = collapseGroupDim(rw, loc, rockConvOp->getResult(0),
                                    outputType, rockConvOp);

    // test for zero bias, and ignore
    if (!mlir::rock::isConstantZero(op.getOperand(2))) {
      // non-zero bias, replace with tosa.add w/ broadcast
      FailureOr<tosa::AddOp> maybeResult = replaceCstZeroWithAddNBcast(
          context, rw, loc, op.getOperation(), op.getType(0), bias, result);

      if (succeeded(maybeResult))
        result = maybeResult.value();
      else
        return failure();
    }
    rw.replaceOp(op, result);
    return success();
  }
};

static FailureOr<Value> mulBroadcast(Value val, bool skipCollapseExpand = true);

static FailureOr<Value> getValueSkipping(Value val,
                                         const DenseSet<StringRef> &opsToSkip) {
  while (val.getDefiningOp() &&
         opsToSkip.contains(val.getDefiningOp()->getName().getStringRef())) {
    if (val.getDefiningOp<tosa::MulOp>()) {
      auto maybeBroadcast = mulBroadcast(val);
      if (failed(maybeBroadcast))
        return failure();
      val = maybeBroadcast.value();
    } else
      val = val.getDefiningOp()->getOperand(0);
  }
  return val;
}

template <typename TosaOp>
static FailureOr<TosaOp>
getDefiningOpSkipping(Value val, const DenseSet<StringRef> &opsToSkip) {
  auto maybeResult = getValueSkipping(val, opsToSkip);
  if (failed(maybeResult))
    return failure();

  TosaOp result = maybeResult.value().getDefiningOp<TosaOp>();
  if (!result)
    return failure();
  return result;
}

static FailureOr<Value> mulBroadcast(Value val, bool skipCollapseExpand) {
  DenseSet<StringRef> opsToSkip{tensor::CollapseShapeOp::getOperationName(),
                                tensor::ExpandShapeOp::getOperationName(),
                                tosa::CastOp::getOperationName()};
  if (!skipCollapseExpand) {
    opsToSkip.erase(tensor::CollapseShapeOp::getOperationName());
    opsToSkip.erase(tensor::ExpandShapeOp::getOperationName());
  }

  auto maybeMul = getDefiningOpSkipping<tosa::MulOp>(val, opsToSkip);
  if (succeeded(maybeMul)) {
    auto mul = maybeMul.value();
    // this is a broadcast multiplication, one of the arguments is the actual
    // value, the other is a constant one
    Value nonOne;
    auto maybeTosaConstIn1 =
        getDefiningOpSkipping<tosa::ConstOp>(mul.getInput1(), opsToSkip);
    auto maybeArithConstIn1 =
        getDefiningOpSkipping<arith::ConstantOp>(mul.getInput1(), opsToSkip);
    if (succeeded(maybeTosaConstIn1)) {
      if (mlir::rock::isConstantOne(maybeTosaConstIn1.value().getResult()))
        nonOne = mul.getInput2();
    } else if (succeeded(maybeArithConstIn1)) {
      if (mlir::rock::isConstantOne(maybeArithConstIn1.value().getResult()))
        nonOne = mul.getInput2();
    }

    auto maybeTosaConstIn2 =
        getDefiningOpSkipping<tosa::ConstOp>(mul.getInput2(), opsToSkip);
    auto maybeArithConstIn2 =
        getDefiningOpSkipping<arith::ConstantOp>(mul.getInput2(), opsToSkip);
    if (succeeded(maybeTosaConstIn2)) {
      if (mlir::rock::isConstantOne(maybeTosaConstIn2.value().getResult()))
        nonOne = mul.getInput1();
    } else if (succeeded(maybeArithConstIn2)) {
      if (mlir::rock::isConstantOne(maybeArithConstIn2.value().getResult()))
        nonOne = mul.getInput1();
    }
    if (nonOne)
      return nonOne;
  }
  return failure();
}

class MatMulConverter final : public OpConversionPattern<tosa::MatMulOp> {
public:
  using OpConversionPattern<tosa::MatMulOp>::OpConversionPattern;

  UnitAttr getTranspose(tosa::MatMulOp op, StringRef name) const {
    if (auto attr = op->getAttrOfType<BoolAttr>(name)) {
      if (attr.getValue())
        return UnitAttr::get(op->getContext());
    }
    return nullptr;
  }

  std::tuple<int64_t, int64_t> getLastDims(UnitAttr transposed,
                                           RankedTensorType type) const {
    ArrayRef<int64_t> shape = type.getShape();
    int64_t rank = type.getRank();
    if (transposed) {
      return {shape[rank - 1], shape[rank - 2]};
    }
    return {shape[rank - 2], shape[rank - 1]};
  }

  void setLastDims(UnitAttr transposed, SmallVectorImpl<int64_t> &shape,
                   std::pair<int64_t, int64_t> lastDims) const {
    size_t rank = shape.size();
    if (transposed) {
      shape[rank - 1] = lastDims.first;
      shape[rank - 2] = lastDims.second;
    } else {
      shape[rank - 2] = lastDims.first;
      shape[rank - 1] = lastDims.second;
    }
  }

  LogicalResult matchAndRewrite(tosa::MatMulOp op,
                                tosa::MatMulOp::Adaptor adaptor,
                                ConversionPatternRewriter &rw) const final {
    Location loc = op->getLoc();
    auto outputType = cast<RankedTensorType>(op.getType());
    auto matA = op.getA();
    auto matB = op.getB();

    if (failed(setSplitKAttrs(op, rw)))
      return failure();

    UnitAttr transposeA = getTranspose(op, "transpose_a"),
             transposeB = getTranspose(op, "transpose_b"),
             transposeC = getTranspose(op, "transpose_c");

    auto [mDim, nDim] = getLastDims(transposeC, outputType);

    int64_t kDimOfA;
    std::tie(std::ignore, kDimOfA) =
        getLastDims(transposeA, cast<RankedTensorType>(matA.getType()));
    int64_t kDimOfB;
    std::tie(kDimOfB, std::ignore) =
        getLastDims(transposeB, cast<RankedTensorType>(matB.getType()));
    int kDim = (kDimOfA > kDimOfB) ? kDimOfA : kDimOfB;

    SmallVector<int64_t, 3> aShape =
        llvm::to_vector<3>(cast<RankedTensorType>(matA.getType()).getShape());
    setLastDims(transposeA, aShape, {mDim, kDim});
    Value brA = rock::insertBroadcast(rw, loc, matA, aShape);

    SmallVector<int64_t, 3> bShape = llvm::to_vector<3>(
        cast<RankedTensorType>(op.getB().getType()).getShape());
    setLastDims(transposeB, bShape, {kDim, nDim});
    Value brB = rock::insertBroadcast(rw, loc, matB, bShape);

    auto rockGemm = rock::GemmOp::create(
        rw, loc, outputType, brA, brB, /*scaleA=*/nullptr, /*scaleB=*/nullptr,
        transposeA, transposeB, transposeC, /*aScaleTransposed=*/nullptr,
        /*bScaleTransposed=*/nullptr,
        /*quantBlockSize=*/nullptr,
        /*params=*/nullptr);

    if (auto attr = op->getAttrOfType<StringAttr>("perf_config"))
      rockGemm->setAttr("perf_config", attr);

    Value result = rockGemm.getResult();

    rw.replaceOp(op, result);

    return success();
  }
};

class MatmulTBlockScaledConverter final
    : public OpConversionPattern<tosa::MatmulTBlockScaledOp> {
public:
  using OpConversionPattern<tosa::MatmulTBlockScaledOp>::OpConversionPattern;

  UnitAttr getTranspose(tosa::MatmulTBlockScaledOp op, StringRef name) const {
    if (auto attr = op->getAttrOfType<BoolAttr>(name)) {
      if (attr.getValue())
        return UnitAttr::get(op->getContext());
    }
    return nullptr;
  }

  LogicalResult matchAndRewrite(tosa::MatmulTBlockScaledOp op,
                                tosa::MatmulTBlockScaledOp::Adaptor adaptor,
                                ConversionPatternRewriter &rw) const final {
    Location loc = op->getLoc();
    auto outputType = cast<RankedTensorType>(op.getType());

    // Get operands
    // For matmul_t_block_scaled:
    //   a_data: [batch, M, K] - f4E2M1FN
    //   a_scale: [batch, M, K/blockSize] - f8E8M0FNU
    //   b_data: [batch, N, K] - f4E2M1FN (B is transposed by default for
    //   tosa.matmul_t_block_scaled)
    //   b_scale: [batch, N, K/blockSize] - f8E8M0FNU (B scale is already
    //   transposed by default for tosa.matmul_t_block_scaled) output: [batch,
    //   M, N] - f32
    Value aData = adaptor.getAData();
    Value aScale = adaptor.getAScale();
    Value bData = adaptor.getBData();
    Value bScale = adaptor.getBScale();

    auto aScaleType = cast<RankedTensorType>(aScale.getType());
    auto bScaleType = cast<RankedTensorType>(bScale.getType());

    ArrayRef<int64_t> aScaleShape = aScaleType.getShape();
    ArrayRef<int64_t> bScaleShape = bScaleType.getShape();

    // Get transpose attributes that may have been set by
    // TransposeRewritePattern. These are discardable BoolAttrs (not part of
    // MatmulTBlockScaledOp's ODS definition), so they don't affect the op's
    // verifier and are safe with -verify-passes.
    UnitAttr transposeA = getTranspose(op, "transpose_a");
    UnitAttr transposeBFromAttr = getTranspose(op, "transpose_b");
    UnitAttr transposeC = getTranspose(op, "transpose_c");
    UnitAttr transposeAScaleFromAttr = getTranspose(op, "transpose_a_scale");
    UnitAttr transposeBScaleFromAttr = getTranspose(op, "transpose_b_scale");

    // Get blockSize from the op's block_size attribute (source of truth)
    int64_t blockSize = static_cast<int64_t>(
        tosa::BlockSizeAttr::getBlockSizeValue(op.getBlockSize()));

    // Get K from B data shape
    auto bDataType = cast<RankedTensorType>(bData.getType());
    ArrayRef<int64_t> bShape = bDataType.getShape();
    assert(bShape.size() == 3 && aScaleShape.size() == 3 &&
           bScaleShape.size() == 3 &&
           "ODS guarantees 3D B data and scale operands");
    // B shape depends on transpose:
    // By default B is transposed in tosa.matmul_t_block_scaled with shape
    // [batch, N, K]. If transpose_b is toggled, shape is [batch, K, N].
    int64_t kDim = transposeBFromAttr ? bShape[1] : bShape[2];

    // The MatmulTBlockScaledOp verifier already checks C % blockSize == 0,
    // but re-check here defensively since transpose attributes may have
    // changed which dimension is K.
    if (kDim % blockSize != 0)
      return op->emitOpError("K dimension (")
             << kDim << ") must be a multiple of block_size (" << blockSize
             << ")";

    // Validate scale K dimensions are consistent with K and blockSize
    int64_t kScaleDimA =
        transposeAScaleFromAttr ? aScaleShape[1] : aScaleShape[2];
    int64_t kScaleDimB =
        transposeBScaleFromAttr ? bScaleShape[1] : bScaleShape[2];
    int64_t expectedKScale = kDim / blockSize;

    if (kScaleDimA != expectedKScale)
      return op->emitOpError("A scale K dimension (")
             << kScaleDimA << ") does not match K / block_size ("
             << expectedKScale << ")";
    if (kScaleDimB != expectedKScale)
      return op->emitOpError("B scale K dimension (")
             << kScaleDimB << ") does not match K / block_size ("
             << expectedKScale << ")";

    if (failed(setSplitKAttrs(op, rw)))
      return failure();

    // Scale transpose attributes:
    // TransposeRewritePattern can set transpose_a_scale and transpose_b_scale
    // when transposes are fused into the matmul_t_block_scaled op.
    // Scale transposes are independent of data transposes - rock::GemmOp can
    // take scaleA/scaleB transposed independently from A/B arguments.
    //
    // - A scale: starts non-transposed [batch, M, K/blockSize], toggled if
    //   transpose_a_scale is set
    // - B scale: starts non-transposed [batch, N, K/blockSize] (matching
    //   rock.gemm's non-transposed scale layout), toggled if
    //   transpose_b_scale is set
    UnitAttr aScaleTransposed = transposeAScaleFromAttr;
    UnitAttr bScaleTransposed = transposeBScaleFromAttr;
    // For matmul_t_block_scaled, B is already expected to be transposed.
    // If transpose_b attribute is set, it toggles the transpose.
    UnitAttr transposeB = transposeBFromAttr ? nullptr : rw.getUnitAttr();

    auto rockGemm = rock::GemmOp::create(
        rw, loc, outputType, aData, bData, aScale, bScale, transposeA,
        transposeB, transposeC, aScaleTransposed, bScaleTransposed,
        /*quantBlockSize=*/rw.getI64IntegerAttr(blockSize),
        /*params=*/nullptr);

    if (auto attr = op->getAttrOfType<StringAttr>("perf_config"))
      rockGemm->setAttr("perf_config", attr);

    rw.replaceOp(op, rockGemm.getResult());

    return success();
  }
};

// The rocmlir scaled_matmul custom op: a block-scaled matmul with mixed fp8 /
// fp4 data, f8E4M3FN scales or blocks of 16, which tosa.matmul_t_block_scaled
// can't express. Operands are A [b, m, k], A scale [b, m, k / block], B
// [b, n, k] and B scale [b, n, k / block], as for tosa.matmul_t_block_scaled.
class ScaledMatmulConverter final : public OpConversionPattern<tosa::CustomOp> {
public:
  using OpConversionPattern<tosa::CustomOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(tosa::CustomOp op,
                                tosa::CustomOp::Adaptor adaptor,
                                ConversionPatternRewriter &rw) const final {
    if (op.getDomainName() != ROCK_CUSTOMOP_DOMAIN_NAME ||
        op.getOperatorName() != ROCK_CUSTOMOP_SCALED_MATMUL)
      return rw.notifyMatchFailure(op, "not a scaled matmul");
    auto operands = adaptor.getOperands();
    if (operands.size() != 4 || op.getNumResults() != 1)
      return op->emitError("scaled_matmul takes 4 operands and gives 1 result");
    auto resultType = dyn_cast<RankedTensorType>(op.getType(0));
    if (!resultType)
      return op->emitError("scaled_matmul result must be a ranked tensor");
    auto blockSizeAttr = op->getAttrOfType<IntegerAttr>("block_size");
    if (!blockSizeAttr)
      return op->emitError("scaled_matmul needs a block_size attribute");
    int64_t blockSize = blockSizeAttr.getInt();

    Value aData = operands[0], aScale = operands[1];
    Value bData = operands[2], bScale = operands[3];
    if (!llvm::all_of(operands, [](Value v) {
          auto type = dyn_cast<RankedTensorType>(v.getType());
          return type && type.getRank() == 3 && type.hasStaticShape();
        }))
      return op->emitError("scaled_matmul operands must be static 3-D tensors");
    int64_t kDim = cast<RankedTensorType>(bData.getType()).getShape()[2];
    int64_t kScale = cast<RankedTensorType>(bScale.getType()).getShape()[2];
    if (blockSize <= 0 || kDim % blockSize != 0 || kScale != kDim / blockSize ||
        cast<RankedTensorType>(aScale.getType()).getShape()[2] != kScale)
      return op->emitError("scaled_matmul scales don't match K / block_size");

    if (failed(setSplitKAttrs(op, rw)))
      return failure();

    // B and its scale are [b, n, k], so B is transposed for rock.gemm
    auto rockGemm = rock::GemmOp::create(
        rw, op.getLoc(), resultType, aData, bData, aScale, bScale,
        /*aTransposed=*/nullptr,
        /*bTransposed=*/rw.getUnitAttr(), /*cTransposed=*/nullptr,
        /*aScaleTransposed=*/nullptr, /*bScaleTransposed=*/nullptr,
        /*quantBlockSize=*/rw.getI64IntegerAttr(blockSize), /*params=*/nullptr);
    if (auto attr = op->getAttrOfType<StringAttr>("perf_config"))
      rockGemm->setAttr("perf_config", attr);
    rw.replaceOp(op, rockGemm.getResult());
    return success();
  }
};

static void permuteLayout(Operation *op, const char *attrKey,
                          const char *layoutDefault,
                          const ArrayRef<int32_t> permDims,
                          bool isInput = false) {
  StringRef currentLayout(layoutDefault);
  if (auto attr = op->getAttrOfType<StringAttr>(attrKey))
    currentLayout = attr.getValue();
  SmallString<4> layout(currentLayout);
  if (isInput) {
    for (int i = 0, e = permDims.size(); i < e; ++i)
      layout[permDims[i]] = currentLayout[i];
  } else {
    for (int i = 0, e = permDims.size(); i < e; ++i)
      layout[i] = currentLayout[permDims[i]];
  }
  op->setAttr(attrKey, StringAttr::get(op->getContext(), layout));
}

struct TransposeRewritePattern : public OpRewritePattern<tosa::TransposeOp> {
  using OpRewritePattern<tosa::TransposeOp>::OpRewritePattern;

  void setTranspose(Operation *op, StringRef name, bool isNonTrivial) const {
    bool currentValue = false;
    if (auto attr = op->getAttrOfType<BoolAttr>(name))
      currentValue = attr.getValue();
    bool newValue = currentValue ^ isNonTrivial;
    op->setAttr(name, BoolAttr::get(op->getContext(), newValue));
  }

  LogicalResult checkInputHasUses(PatternRewriter &rewriter,
                                  tosa::TransposeOp top, Value tInput) const {
    // if the input has uses (apart from this one), we can't do this
    if (!tInput.hasOneUse()) {
      return rewriter.notifyMatchFailure(
          top, "abandoning attempt to fuse transpose "
               "because the operation has other uses");
    }
    return success();
  }

  template <typename OpT>
  LogicalResult checkMatMulTransposeValid(OpT matmulOp,
                                          const ArrayRef<int32_t> dims) const {
    // batch dimension is expected to be 3rd from the last.
    if (dims.size() >= 3 && dims[dims.size() - 3] != (int32_t)dims.size() - 3) {
      return matmulOp.emitWarning(
          "Transposing the batch dimension out of place lowers performance");
    }
    return success();
  }

  bool isMatMulNonTrivial(const ArrayRef<int32_t> dims) const {
    int32_t lastDim = dims.size() - 1;
    int32_t prevLastDim = dims.size() - 2;
    return (dims[prevLastDim] == lastDim && dims[lastDim] == prevLastDim);
  }

  // This function traverses the uses of tOutput and then modifies
  // the uses to indicate the input are transposed and replaces them
  // with tInput. If there are collapse shapes encountered, the collapse
  // is applied on the tInput.
  LogicalResult mergeTransposeWithGemmLikeOp(PatternRewriter &rewriter,
                                             Value tOutput,
                                             const ArrayRef<int32_t> dims,
                                             Value tInput) const {
    auto handleConv = [&](auto convOp) -> LogicalResult {
      if (convOp.getInput() == tOutput) {
        permuteLayout(convOp.getOperation(), "input_layout", "nhwc", dims,
                      true);
        convOp.getInputMutable().assign(tInput);
      } else if (convOp.getWeight() == tOutput) {
        permuteLayout(convOp.getOperation(), "filter_layout", "kyxc", dims,
                      true);
        convOp.getWeightMutable().assign(tInput);
      } else {
        return convOp.emitWarning("transpose found leading to a "
                                  "conv2D/transposeConv2D input other than "
                                  "data or weight");
      }
      return success();
    };

    for (auto &use : llvm::make_early_inc_range(tOutput.getUses())) {
      if (auto op = dyn_cast<tensor::CollapseShapeOp>(use.getOwner())) {
        SmallVector<ReassociationIndices, 4> reassocIndices =
            op.getReassociationIndices();
        // This is to capture new reassociations above the transpose
        llvm::SmallDenseMap<int32_t, ReassociationIndices> newReassocIdxMap;
        ArrayRef<int64_t> inShape = op.getSrcType().getShape();

        // This loops maps reassociated dims back to pre transposed dims.
        SmallVector<int32_t, 4> newDims;

        llvm::SmallDenseSet<int64_t> preTpUnitDims;
        for (ReassociationIndices indices : reassocIndices) {
          ReassociationIndices newReassocIdx;
          size_t numNonUnitDimsMerged = 0;
          for (size_t i = 0, e = indices.size(); i < e; ++i) {
            if (inShape[indices[i]] == 1) {
              preTpUnitDims.insert(dims[indices[i]]);
            } else {
              numNonUnitDimsMerged += 1;
            }
            newReassocIdx.push_back(dims[indices[i]]);
          }
          if (numNonUnitDimsMerged > 1) {
            // Per MIGraphX bug #2692, this transpsoe/collaspe swap logic
            // will be incorrect in cases like the following
            //   %0 = expand_shape [[0], [1, 2], [3]] %arg0 : tensor<7x6x5xT>
            //   to tensor<7x3x2x5xT> %1 = transpose %0, [0, 2, 1, 3] :
            //   tensor<7x2x3x5xT> %2 = collapse_shape [[0], [1, 2], [2]] %1 :
            //   tensor<7x2x3x5xT> to tensor<7x6x5xT>
            // by way of creating a trivial expand/collapse pair that isn't
            // correct.
            //
            // Therefore, as a sledgehammer fix, don't handle any cases where
            // non-trivial collapses are performed.
            return rewriter.notifyMatchFailure(
                op, "abandoning attempt to interchange transpose and "
                    "non-trivial collapse");
          }
          if (newReassocIdx.size() > 1) {
            llvm::sort(newReassocIdx);
            // Remove unit dims from larger end of reassociation indices
            // but we need at least one for the reassociation
            while (newReassocIdx.size() > 1 &&
                   preTpUnitDims.contains(newReassocIdx.back())) {
              newReassocIdx.pop_back();
            }
            for (size_t i = 1; i < newReassocIdx.size(); i++) {
              if (newReassocIdx[i] - newReassocIdx[i - 1] != 1) {
                return rewriter.notifyMatchFailure(
                    op, "CollapseShape op following transpose collapses "
                        "non-contiguous pre-transpose dims.");
              }
            }
          }
          newDims.push_back(newReassocIdx[0]);
          // minIdx is the representative of a group that is
          // being collapsed. For e.g. for a collapse of [3,4,5] is assigned
          // with 3 as the representative. I also note that we only allow
          // collapsing of contiguous pre-transpose dims.
          newReassocIdxMap[newReassocIdx[0]] = newReassocIdx;
        }

        // Assign the ordering index of reassociated dims as the dim index
        SmallVector<int32_t, 4> newDimsSorted = newDims;
        llvm::sort(newDimsSorted);
        SmallVector<ReassociationIndices, 4> newReassocIndicesSorted;
        DenseMap<int32_t, int32_t> dimMap;
        // The vector of newDims (may) contain a discontinous
        // a range of representative minIdxs. Here we make
        // it contiguous by assigning order idx.
        for (size_t i = 0; i < newDimsSorted.size(); i++) {
          dimMap[newDimsSorted[i]] = i;
          newReassocIndicesSorted.push_back(newReassocIdxMap[newDimsSorted[i]]);
        }
        // HOTFIX: glue trailing unit dimensions onto collapses that need
        // them. This is because a case like
        // %t = transpose %aRaw [0, 1, 3, 2] : tensor<1x1xKxM> ->
        // tensor<1x1xMxK> %a = collapse_shape [[0, 1], [2], [3]]
        //    : tensor<1x1xMxK> -> tensor<1xMxK>
        // will, with the above unit-dimension-removal logic, lead to the
        // invalid reassociation [[0], [2], [3]], causing a crash.
        // See MIGraphX bug #2365.
        // The entire logic here should be reviewed, or at least made less
        // complex if possible, but ... release-critical bug, what can we do?
        for (size_t i = 0, e = newReassocIndicesSorted.size() - 1; i < e; ++i) {
          ReassociationIndices &theseIndices = newReassocIndicesSorted[i];
          const ReassociationIndices &nextIndices =
              newReassocIndicesSorted[i + 1];
          while (theseIndices.back() + 1 < nextIndices[0]) {
            theseIndices.push_back(theseIndices.back() + 1);
          }
        }
        // do the same for the last set of indices too
        // where it does not match upto the rank of the input.
        ReassociationIndices &lastIndices = newReassocIndicesSorted.back();
        while (lastIndices.back() + 1 < (int64_t)inShape.size()) {
          lastIndices.push_back(lastIndices.back() + 1);
        }

        for (size_t i = 0; i < newDims.size(); i++) {
          newDims[i] = dimMap[newDims[i]];
        }

        tensor::CollapseShapeOp newCollapseShapeOp =
            tensor::CollapseShapeOp::create(rewriter, op.getLoc(), tInput,
                                            newReassocIndicesSorted);

        if (mergeTransposeWithGemmLikeOp(rewriter, op.getResult(), newDims,
                                         newCollapseShapeOp.getResult())
                .failed()) {
          rewriter.eraseOp(newCollapseShapeOp);
          return failure();
        }
        if (op->use_empty())
          rewriter.eraseOp(op);
      } else if (auto expandOp =
                     dyn_cast<tensor::ExpandShapeOp>(use.getOwner())) {
        return rewriter.notifyMatchFailure(
            expandOp, "We dont support expand shapes yet.");
      } else if (auto transposeConv2D =
                     dyn_cast<tosa::TransposeConv2DOp>(use.getOwner())) {
        return handleConv(transposeConv2D);
      } else if (auto conv2D = dyn_cast<tosa::Conv2DOp>(use.getOwner())) {
        return handleConv(conv2D);
      } else if (auto matMulOp = dyn_cast<tosa::MatMulOp>(use.getOwner())) {
        if (checkMatMulTransposeValid(matMulOp, dims).failed()) {
          return failure();
        }
        bool mmNonTrivial = isMatMulNonTrivial(dims);
        if (matMulOp.getA() == tOutput) {
          setTranspose(matMulOp, "transpose_a", mmNonTrivial);
          matMulOp.getAMutable().assign(tInput);
        } else if (matMulOp.getB() == tOutput) {
          setTranspose(matMulOp, "transpose_b", mmNonTrivial);
          matMulOp.getBMutable().assign(tInput);
        } else {
          return matMulOp.emitWarning(
              "transpose found leading to a matmul input other than A or B");
        }
        // TODO: Consider removing this matmul_t_block_scaled handling if the
        // SortDimensions pass can fully subsume transpose fusion for scaled
        // gemms.
      } else if (auto bsOp =
                     dyn_cast<tosa::MatmulTBlockScaledOp>(use.getOwner())) {
        if (checkMatMulTransposeValid(bsOp, dims).failed()) {
          return failure();
        }
        bool mmNonTrivial = isMatMulNonTrivial(dims);
        if (bsOp.getAData() == tOutput) {
          setTranspose(bsOp, "transpose_a", mmNonTrivial);
          bsOp.getADataMutable().assign(tInput);
        } else if (bsOp.getBData() == tOutput) {
          // Note: matmul_t_block_scaled already expects B to be transposed,
          // so an additional transpose would un-transpose it
          setTranspose(bsOp, "transpose_b", mmNonTrivial);
          bsOp.getBDataMutable().assign(tInput);
        } else if (bsOp.getAScale() == tOutput) {
          // Handle transpose on A scale input
          setTranspose(bsOp, "transpose_a_scale", mmNonTrivial);
          bsOp.getAScaleMutable().assign(tInput);
        } else if (bsOp.getBScale() == tOutput) {
          // Handle transpose on B scale input
          // Note: B scale follows B's default transpose in
          // matmul_t_block_scaled
          setTranspose(bsOp, "transpose_b_scale", mmNonTrivial);
          bsOp.getBScaleMutable().assign(tInput);
        } else {
          return bsOp.emitWarning(
              "transpose found leading to a matmul_t_block_scaled input other "
              "than A/B data or scale");
        }
      } else {
        return failure();
      }
    }
    return success();
  }

  // Fold transpose ops and convert convolution into changed layout.
  // case #0 : fold TP(NCHW2NHWC)+tosa.conv.NHWC+TP(NHWC2NCHW) back to
  //           rock.conv.NCHW
  // Pattern match start from the output transpose
  LogicalResult matchAndRewrite(tosa::TransposeOp top,
                                PatternRewriter &b) const final {
    const auto dims = top.getPerms();

    Value tInput = top.getInput1();
    Value tOutput = top.getResult();
    auto definingOp = tInput.getDefiningOp();
    if (definingOp && (isa<tosa::Conv2DOp>(definingOp) ||
                       isa<tosa::TransposeConv2DOp>(definingOp))) {
      auto transposeConv2D = dyn_cast<tosa::TransposeConv2DOp>(definingOp);
      auto conv2D = dyn_cast<tosa::Conv2DOp>(definingOp);
      auto convOp = (transposeConv2D ? transposeConv2D : conv2D);
      if (checkInputHasUses(b, top, tInput).failed()) {
        return failure();
      }
      // conv output is transpose
      permuteLayout(convOp, "output_layout", "nhwk", dims);
      convOp->getResult(0).setType(tOutput.getType());
      top->replaceAllUsesWith(convOp);
    } else if (tosa::MatMulOp matMulOp =
                   tInput.getDefiningOp<tosa::MatMulOp>()) {

      if (checkInputHasUses(b, top, tInput).failed()) {
        return failure();
      }
      if (checkMatMulTransposeValid(matMulOp, dims).failed()) {
        return failure();
      }
      setTranspose(matMulOp, "transpose_c", isMatMulNonTrivial(dims));
      matMulOp->getResult(0).setType(tOutput.getType());
      top->replaceAllUsesWith(matMulOp);
    } else if (tosa::MatmulTBlockScaledOp bsOp =
                   tInput.getDefiningOp<tosa::MatmulTBlockScaledOp>()) {
      if (checkInputHasUses(b, top, tInput).failed()) {
        return failure();
      }
      if (checkMatMulTransposeValid(bsOp, dims).failed()) {
        return failure();
      }
      setTranspose(bsOp, "transpose_c", isMatMulNonTrivial(dims));
      bsOp->getResult(0).setType(tOutput.getType());
      top->replaceAllUsesWith(bsOp);
    } else {
      if (mergeTransposeWithGemmLikeOp(b, tOutput, dims, tInput).failed()) {
        return failure();
      }
    }

    if (top.use_empty())
      b.eraseOp(top);
    return success();
  }
};

// In Tosa canonicalize, a transpose of NCHW to NHWC where H==W==1 will
// convert to a reshape because it does not change memory layout. Then in
// TosaToTensor conversion, the reshape is replaced by this pattern:
//     %0 = collapse(filters[KCHW]) -> [KC]
//     %1 = expand(%0[KC]) -> [KHWC]
// If this feeds into a conv as filter, we will drop the collapse/expand and
// update the filter_layout attribute.
struct CollapseExpandRewritePattern
    : public OpRewritePattern<tensor::ExpandShapeOp> {
  using OpRewritePattern<tensor::ExpandShapeOp>::OpRewritePattern;

  bool checkExpand(tensor::ExpandShapeOp expOp) const {
    auto srcSh = cast<ShapedType>(expOp.getOperand(0).getType()).getShape();
    auto resSh = cast<ShapedType>(expOp.getResultType()).getShape();
    // [[0, 1, 2], [3]]
    // NC -> NHWC
    if (srcSh.size() == 2 && resSh.size() == 4 && srcSh[0] == resSh[0] &&
        srcSh[1] == resSh[3] && resSh[1] == 1 && resSh[2] == 1) {
      return true;
    }
    return false;
  }

  bool checkCollapse(tensor::CollapseShapeOp colOp) const {
    auto srcSh = cast<ShapedType>(colOp.getOperand().getType()).getShape();
    auto resSh = cast<ShapedType>(colOp.getResultType()).getShape();
    // [[0], [1, 2, 3]]
    // NCHW -> NC
    if (srcSh.size() == 4 && resSh.size() == 2 && srcSh[0] == resSh[0] &&
        srcSh[1] == resSh[1] && srcSh[2] == 1 && srcSh[3] == 1) {
      return true;
    }
    return false;
  }

  LogicalResult matchAndRewrite(tensor::ExpandShapeOp expOp,
                                PatternRewriter &b) const final {
    LogicalResult lres = failure();
    Value expInp = expOp.getOperand(0);
    Value expOut = expOp.getResult();

    if (!checkExpand(expOp))
      return failure();

    auto colOp = expInp.getDefiningOp<tensor::CollapseShapeOp>();
    if (colOp && checkCollapse(colOp)) {
      auto colInp = colOp.getOperand();

      for (Operation *usr : expOut.getUsers()) {
        if (isa<tosa::TransposeConv2DOp>(usr) || isa<tosa::Conv2DOp>(usr)) {
          if (usr->getOperand(1) == expOut) {
            // update filter_layout
            SmallVector<int32_t> dims{0, 2, 3, 1};
            permuteLayout(usr, "filter_layout", "kyxc", dims, true);
            // replace filter input with collapse source
            usr->replaceUsesOfWith(expOut, colInp);

            lres = success();
          }
        }
      }
    }

    return lres;
  }
};

struct ConvElementwiseGemmRewritePattern
    : public OpRewritePattern<tosa::MatMulOp> {
  using OpRewritePattern::OpRewritePattern;

  FailureOr<ElementwiseRegionFinder<tosa::Conv2DOp>>
  match(tosa::MatMulOp op) const {
    ElementwiseRegionFinder<tosa::Conv2DOp> elementwiseRegionFinder;
    elementwiseRegionFinder.visit(op.getA());
    FailureOr<tosa::Conv2DOp> maybeConv =
        elementwiseRegionFinder.getFirstGemmBasedOp();

    if (succeeded(maybeConv))
      LLVM_DEBUG(llvm::dbgs() << "conv = " << maybeConv.value() << "\n");
    else {
      LLVM_DEBUG(llvm::dbgs() << "conv not found\n");
      return failure();
    }

    tosa::Conv2DOp firstConv = maybeConv.value();
    // bias not supported
    if (!mlir::rock::isConstantZero(firstConv.getBias())) {
      op.emitOpError("bias not supported yet");
      return failure();
    }
    // A grouped convolution cannot be fused with the GEMM that follows it. The
    // `rock.conv_elementwise_gemm` emitted below is lowered by
    // `ConvGemmRewritePattern` in Rock/Transforms/ConvToGemm.cpp, which passes
    // the group dimension through to `gemmG`, the batch dimension of both
    // GEMMs. Each group's output channels would therefore reach the second GEMM
    // as their own tile, contracted against their own slice of `c`. A dot
    // applied to a grouped convolution instead contracts over every output
    // channel at once, which means summing those per-group products: a
    // reduction over a dimension the GEMM+GEMM form treats as parallel.
    if (rock::tosa::isGroupedConv(firstConv)) {
      op.emitOpError("fusing a grouped convolution into conv+gemm is not "
                     "supported");
      return failure();
    }
    return elementwiseRegionFinder;
  }

  void rewrite(
      tosa::MatMulOp op,
      const ElementwiseRegionFinder<tosa::Conv2DOp> &elementwiseRegionFinder,
      PatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    auto outputType = cast<RankedTensorType>(op.getType());

    // This is guaranteed by the matcher
    tosa::Conv2DOp firstConv =
        elementwiseRegionFinder.getFirstGemmBasedOp().value();

    SmallVector<Value> elementwiseOtherArgs =
        elementwiseRegionFinder.getElementwiseArgs();

    assert(!rock::tosa::isGroupedConv(firstConv) &&
           "the matcher rejects grouped convolutions");
    ConvFields convFields = commonConv(
        rewriter, op, firstConv.getInput(), firstConv.getWeight(),
        /*outputType=*/RankedTensorType(), firstConv.getPadAttr(),
        firstConv.getStrideAttr(), firstConv.getDilationAttr(), /*group=*/1);
    if (failed(setSplitKAttrs(op, rewriter)))
      return;

    auto convElentwiseGemmOp = rock::ConvElementwiseGemmOp::create(
        rewriter, loc, outputType, convFields.filterExp, convFields.inputExp,
        op.getB(), elementwiseOtherArgs,
        /*cTransposed=*/nullptr,
        /*oTransposed=*/nullptr, convFields.pad, convFields.stride,
        convFields.dilation,
        /*params0=*/nullptr, /*params1=*/nullptr);

    addConvAttributes(rewriter, convElentwiseGemmOp, convFields);

    Block *preSecondGemmElemwiseBlock =
        &convElentwiseGemmOp.getPreSecondGemmBody().emplaceBlock();
    {
      PatternRewriter::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(preSecondGemmElemwiseBlock);
      elementwiseRegionFinder.rewrite(op.getA(), rewriter,
                                      preSecondGemmElemwiseBlock, loc);
    }
    if (auto attr = op->getAttrOfType<StringAttr>("perf_config"))
      convElentwiseGemmOp->setAttr("perf_config", attr);

    rewriter.replaceOp(op, convElentwiseGemmOp.getResult());
  }

  LogicalResult matchAndRewrite(tosa::MatMulOp op,
                                PatternRewriter &rewriter) const override {
    FailureOr<ElementwiseRegionFinder<tosa::Conv2DOp>> elemwiseFinder =
        match(op);
    if (succeeded(elemwiseFinder)) {
      rewrite(op, elemwiseFinder.value(), rewriter);
    }
    return elemwiseFinder;
  }
};

// This function checks if a given input is a constant range. There are two
// possible cases that we can handle:
// - The input is broadcasted -> we can then check the resulting broadcasted
//   value to see if it's a constant range
// - The input is already a constant range
static LogicalResult isConstantRange(TypedValue<TensorType> input,
                                     size_t nonOneDimFromEnd) {
  // Lambda to get constant result from either tosa.const or arith.constant
  auto getConstantResult = [&](Value input) -> FailureOr<Value> {
    DenseSet<StringRef> opsToSkip{tensor::CollapseShapeOp::getOperationName(),
                                  tensor::ExpandShapeOp::getOperationName()};
    auto maybeTosaConst =
        getDefiningOpSkipping<tosa::ConstOp>(input, opsToSkip);
    auto maybeArithConst =
        getDefiningOpSkipping<arith::ConstantOp>(input, opsToSkip);
    if (succeeded(maybeTosaConst)) {
      return maybeTosaConst.value().getResult();
    } else if (succeeded(maybeArithConst)) {
      return maybeArithConst.value().getResult();
    }
    return failure();
  };

  // input is a constant with a range from 0 to maxSeqLen
  Value rangeInput = mulBroadcast(input).value_or(input);

  // check that rangeInput is a const with range 0..maxSeqLen
  Value rangeResult;
  auto rangeConstantResult = getConstantResult(rangeInput);
  bool isRange = succeeded(rangeConstantResult) &&
                 rock::isConstRange(rangeConstantResult.value());

  if (!isRange)
    return failure();

  rangeResult = rangeConstantResult.value();

  // isConstRange only accepts elements-backed constants, whose type is
  // always shaped.
  auto shapedType = cast<ShapedType>(rangeResult.getType());

  auto shape = shapedType.getShape();
  if (nonOneDimFromEnd >= shape.size())
    return failure();
  size_t rangeDim = shape.size() - nonOneDimFromEnd - 1;

  // The data was validated in flattened order, so the shape alone decides
  // which logical axis the range varies along. The requested axis must be
  // non-unit, or a row range would pass as a column range (and vice versa),
  // letting a reversed comparison flip the triangle being masked.
  if (shape[rangeDim] == 1)
    return failure();

  // For flash decoding with splitKV, the constant range tensor may have
  // an additional non-1 dimension at index 1 or 2 (where heads or splitKV
  // typically appear in attention layouts). We allow at most one such
  // additional dimension, and only before the range dimension: past it, the
  // flattened iota would vary along that axis rather than the requested one.
  bool foundExtraNonOneDim = false;
  for (auto [i, dim] : llvm::enumerate(shape)) {
    if (dim != 1) {
      // The range dimension is always allowed to be non-1
      if (i == rangeDim)
        continue;
      // Allow one additional non-1 dimension at index 1 or 2
      if (!foundExtraNonOneDim && (i == 1 || i == 2) && i < rangeDim) {
        foundExtraNonOneDim = true;
        continue;
      }
      // Any other non-1 dimension is not allowed
      return failure();
    }
  }
  return success();
}

// True when the value resolves (through reshape-like ops, casts, and
// broadcasts realized as tosa.mul) to a splat constant equal to zero.
static bool isConstZeroSplat(Value v) {
  DenseSet<StringRef> opsToSkip{tensor::CollapseShapeOp::getOperationName(),
                                tensor::ExpandShapeOp::getOperationName(),
                                tosa::CastOp::getOperationName()};
  Value base = mulBroadcast(v).value_or(v);
  Attribute attr;
  auto maybeTosaConst = getDefiningOpSkipping<tosa::ConstOp>(base, opsToSkip);
  auto maybeArithConst =
      getDefiningOpSkipping<arith::ConstantOp>(base, opsToSkip);
  if (succeeded(maybeTosaConst))
    attr = maybeTosaConst.value().getValuesAttr();
  else if (succeeded(maybeArithConst))
    attr = maybeArithConst.value().getValue();
  auto splat = dyn_cast_or_null<SplatElementsAttr>(attr);
  if (!splat)
    return false;
  if (isa<FloatType>(splat.getElementType()))
    return splat.getSplatValue<APFloat>().isZero();
  if (splat.getElementType().isIntOrIndex())
    return splat.getSplatValue<APInt>().isZero();
  return false;
}

// Detect a causal mask whose masked-out value is zero on the elementwise
// chain between two gemms:
//   select(greater(col_range, row_range), 0, scores)
// optionally through casts and reshape-like ops. Returns the select and the
// unmasked scores value to continue matching from. This differs from the
// attention causal mask (getCausalFromSelect) in that the masked-out value
// is the additive identity zero rather than -inf, since there is no softmax
// between the mask and the second gemm.
static FailureOr<std::pair<tosa::SelectOp, Value>>
getCausalZeroSelect(Value input) {
  DenseSet<StringRef> opsToSkip{tensor::CollapseShapeOp::getOperationName(),
                                tensor::ExpandShapeOp::getOperationName(),
                                tosa::CastOp::getOperationName()};
  auto maybeSelect = getDefiningOpSkipping<tosa::SelectOp>(input, opsToSkip);
  if (failed(maybeSelect))
    return failure();
  tosa::SelectOp select = maybeSelect.value();
  if (!isConstZeroSplat(select.getInput2()))
    return failure();
  Value scores = select.getInput3();

  opsToSkip.insert(tosa::MulOp::getOperationName());
  auto maybeGreater =
      getDefiningOpSkipping<tosa::GreaterOp>(select.getInput1(), opsToSkip);
  if (failed(maybeGreater))
    return failure();
  tosa::GreaterOp greater = maybeGreater.value();
  // The column (key) range varies along the last dim and the row (query)
  // range along the second-to-last, so col > row masks the upper triangle.
  if (failed(isConstantRange(greater.getInput1(), 0)))
    return failure();
  if (failed(isConstantRange(greater.getInput2(), 1)))
    return failure();
  return std::make_pair(select, scores);
}

// True when every value from `input` down to (but not including) the select's
// result has exactly one use. getCausalZeroSelect found the select by walking
// operand 0 through cast/reshape ops, so retracing those links always
// terminates at the select. Stripping the mask replaces the select globally,
// so any other user along this path would silently lose the mask while only
// the rewritten matmul gains the causal attribute.
static bool singleUseChainToSelect(Value input, tosa::SelectOp select) {
  Value v = input;
  while (v != select.getResult()) {
    if (!v.hasOneUse())
      return false;
    v = v.getDefiningOp()->getOperand(0);
  }
  return true;
}

struct GemmElementwiseGemmRewritePattern
    : public OpRewritePattern<tosa::MatMulOp> {
  using OpRewritePattern::OpRewritePattern;

  FailureOr<ElementwiseRegionFinder<tosa::MatMulOp>>
  match(tosa::MatMulOp op) const {
    ElementwiseRegionFinder<tosa::MatMulOp> elemwiseRegionFinder;
    elemwiseRegionFinder.visit(op.getA());
    FailureOr<tosa::MatMulOp> maybeFirstMatMul =
        elemwiseRegionFinder.getFirstGemmBasedOp();
    if (succeeded(maybeFirstMatMul))
      LLVM_DEBUG(llvm::dbgs()
                 << "first matmul = " << maybeFirstMatMul.value() << "\n");
    else {
      LLVM_DEBUG(llvm::dbgs() << "first matmul not found\n");
      return failure();
    }
    return elemwiseRegionFinder;
  }

  void rewrite(tosa::MatMulOp op,
               const ElementwiseRegionFinder<tosa::MatMulOp> &elemwiseFinder,
               PatternRewriter &rewriter, bool causal) const {
    Location loc = op.getLoc();

    auto outputType = cast<RankedTensorType>(op.getType());
    SmallVector<Value> elementwiseOtherArgs =
        elemwiseFinder.getElementwiseArgs();
    // This is guranteed by the matcher
    tosa::MatMulOp firstMatMulOp = elemwiseFinder.getFirstGemmBasedOp().value();

    if (failed(setSplitKAttrs(op, rewriter)))
      return;

    rock::GemmElementwiseGemmOp gemmElentwiseGemmOp =
        rock::GemmElementwiseGemmOp::create(
            rewriter, loc, outputType, firstMatMulOp.getA(),
            firstMatMulOp.getB(), op.getB(), elementwiseOtherArgs,
            /*qTransposed=*/nullptr,
            /*kTransposed=*/nullptr,
            /*vTransposed=*/nullptr,
            /*oTransposed=*/nullptr,
            /*causal=*/causal ? rewriter.getUnitAttr() : UnitAttr{},
            /*params0=*/nullptr, /*params1=*/nullptr);
    Block *preSecondGemmElemwiseBlock =
        &gemmElentwiseGemmOp.getPreSecondGemmBody().emplaceBlock();
    {
      PatternRewriter::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(preSecondGemmElemwiseBlock);
      elemwiseFinder.rewrite(op.getA(), rewriter, preSecondGemmElemwiseBlock,
                             loc);
    }
    if (auto attr = op->getAttrOfType<StringAttr>("perf_config"))
      gemmElentwiseGemmOp->setAttr("perf_config", attr);

    rewriter.replaceOp(op, gemmElentwiseGemmOp.getResult());
  }

  LogicalResult matchAndRewrite(tosa::MatMulOp op,
                                PatternRewriter &rewriter) const override {
    FailureOr<ElementwiseRegionFinder<tosa::MatMulOp>> elemwiseFinder =
        match(op);
    if (failed(elemwiseFinder))
      return failure();

    // A causal mask zeroing the upper triangle of the first gemm's result
    // can be dropped from the elementwise chain and lowered as the fused
    // kernel's causal mode, which also skips the fully masked-out tiles.
    bool causal = false;
    auto maybeMask = getCausalZeroSelect(op.getA());
    if (succeeded(maybeMask)) {
      auto [select, scores] = maybeMask.value();
      // Only strip a mask reachable solely through this matmul (the select
      // and every skipped op on the way must be single-use) and whose
      // unmasked scores still reach the first gemm, so the remaining chain
      // stays a valid fusion.
      ElementwiseRegionFinder<tosa::MatMulOp> probe;
      probe.visit(scores);
      if (select->hasOneUse() && singleUseChainToSelect(op.getA(), select) &&
          succeeded(probe.getFirstGemmBasedOp())) {
        rewriter.replaceOp(select, scores);
        causal = true;
        elemwiseFinder = match(op);
        if (failed(elemwiseFinder))
          return failure();
      }
    }

    rewrite(op, elemwiseFinder.value(), rewriter, causal);
    return success();
  }
};

struct SoftmaxMatcherValues {
  Value softmaxInput;
  Operation *subOp;
  Value exp;
  Operation *reduceMaxOp;
  Operation *reduceSumOp;
  bool hasReduceOp;
};

struct AttentionMatcherValues {
  SoftmaxMatcherValues softmaxValues;
  Value lse;
  Value causalMaskInput;
  Value lastKVIndex;
  // Select that implements the KV-cache mask when lastKVIndex is peeled while
  // the KV split is visible (null otherwise).
  tosa::SelectOp kvMaskSelect;
  // Causal select marked the same way, when the causal mask is peeled
  // tentatively with the KV bound (null otherwise).
  tosa::SelectOp causalMaskSelect;
  // The KV bound (and causal, if any) is peeled tentatively.
  bool tentativePeel = false;
  // Number of attention groups (batch x heads, x splitKV for flash decoding)
  // that lastKVIndex and prefixOffset were validated against in match().
  int64_t gemmG = 1;
  bool isCausal;
  // Width of a banded causal mask, i.e. the largest key distance any query
  // attends over. 0 means the full causal triangle.
  int64_t causalLookBack = 0;
  Value prefixOffset;
  std::optional<int64_t> lookBack;
  std::optional<int32_t> lastKVClipMin;
  std::optional<int32_t> lastKVClipMax;
  Type softmaxType;
  ElementwiseRegionFinder<tosa::MatMulOp> preSoftmaxElementwiseFinder;
};

// What a successful causal-mask match yields: the value carrying the scores
// the mask was applied to, plus the shape of the mask itself.
struct CausalMaskMatch {
  Value scores;
  // Largest key distance any query attends over, i.e. the band width L of
  // max(0, row - L) <= col <= row. 0 means the full causal triangle, which
  // needs no causalLookBack attribute.
  int64_t lookBack = 0;
};

struct AttentionRewritePattern : public OpRewritePattern<tosa::MatMulOp> {
  using OpRewritePattern::OpRewritePattern;

  // The three causal mask patterns we recognize:
  //   ZerosLowerOnesUpper:   int mask, 0s in lower triangle, 1s in upper
  //                          (select-based, normal polarity)
  //   ZerosLowerNegInfUpper: float mask, 0s in lower triangle, -inf in upper
  //                          (add-based)
  //   OnesLowerZerosUpper:   int mask, 1s in lower triangle, 0s in upper
  //                          (select-based, inverted polarity)
  enum class CausalMaskKind {
    ZerosLowerOnesUpper,
    ZerosLowerNegInfUpper,
    OnesLowerZerosUpper,
  };

  // Matches the full causal triangle or a band, returning the band width L of
  // the kept region max(0, row - L) <= col <= row. A mask whose last row still
  // reaches key 0 yields 0, meaning plain causal.
  //
  // A diagonal-only mask is reported as plain causal rather than as a band of
  // width 0, because 0 is the "full triangle" spelling. That only matters for a
  // 1x1 mask; for anything larger the diagonal is not a valid triangle and the
  // match fails below.
  FailureOr<int64_t> matchCausalMaskWidth(Operation *op,
                                          CausalMaskKind kind) const {
    DenseElementsAttr constAttr;
    if (auto tosaConst = dyn_cast<tosa::ConstOp>(op))
      constAttr = dyn_cast<DenseElementsAttr>(tosaConst.getValuesAttr());

    else if (auto arithConst = dyn_cast<arith::ConstantOp>(op))
      constAttr = dyn_cast<DenseElementsAttr>(arithConst.getValue());

    if (!constAttr)
      return failure();

    auto shapedType = cast<ShapedType>(constAttr.getType());
    auto shape = shapedType.getShape();

    // First two dims must be 1 (broadcast dimensions)
    if (shape.size() != 4 || shape[0] != 1 || shape[1] != 1)
      return failure();

    // Sanity check that this is an integer or float
    bool isInt = constAttr.getElementType().isIntOrIndex();
    bool isFloat = isa<FloatType>(constAttr.getElementType());
    if (!isInt && !isFloat)
      return failure();

    // Integer-only kinds require an integer element type, and vice versa
    if (kind == CausalMaskKind::ZerosLowerNegInfUpper && !isFloat)
      return failure();

    if (kind != CausalMaskKind::ZerosLowerNegInfUpper && !isInt)
      return failure();

    int64_t seqLen = shape[2];
    int64_t maxSeqLen = shape[3];

    auto validateMask = [&](auto values, auto isZero, auto isOne,
                            auto isNegInf) -> FailureOr<int64_t> {
      auto isKept = [&](int64_t row, int64_t col) {
        auto val = values[row * maxSeqLen + col];
        switch (kind) {
        case CausalMaskKind::OnesLowerZerosUpper:
          return isOne(val);
        case CausalMaskKind::ZerosLowerOnesUpper:
        case CausalMaskKind::ZerosLowerNegInfUpper:
          return isZero(val);
        }
        llvm_unreachable("unhandled CausalMaskKind");
      };
      auto isBlocked = [&](int64_t row, int64_t col) {
        auto val = values[row * maxSeqLen + col];
        switch (kind) {
        case CausalMaskKind::OnesLowerZerosUpper:
          return isZero(val);
        case CausalMaskKind::ZerosLowerOnesUpper:
          return isOne(val);
        case CausalMaskKind::ZerosLowerNegInfUpper:
          return isNegInf(val);
        }
        llvm_unreachable("unhandled CausalMaskKind");
      };

      // Derive the band width from the last query row, whose lower edge is the
      // one least likely to be clamped at key 0. A last row that still reaches
      // key 0 means the band spans the whole sequence, i.e. plain causal.
      int64_t lookBack = 0;
      int64_t lastRow = seqLen - 1;
      int64_t firstKept = 0;
      while (firstKept < maxSeqLen && !isKept(lastRow, firstKept))
        ++firstKept;
      if (firstKept >= maxSeqLen)
        return failure();
      if (firstKept > 0)
        lookBack = lastRow - firstKept;

      // verifyCausalLookBack bounds the band by the key sequence length, so a
      // wider band cannot be expressed as an attribute. That is reachable
      // whenever there are more queries than keys, because the lower edge is
      // measured from the query row while the key length only clips the upper
      // one: at seqLen 8, maxSeqLen 4 and a band of 4, the last row keeps only
      // key 3, so firstKept is 3 and the width comes out as 4. Fail the match
      // rather than widen or clamp, which leaves the mask in the pre-softmax
      // elementwise region for the kernel to apply verbatim.
      if (lookBack >= maxSeqLen)
        return failure();

      // The attribute is i32. Checking here keeps rewrite() unable to fail.
      if (lookBack > std::numeric_limits<int32_t>::max())
        return failure();

      for (int64_t row = 0; row < seqLen; ++row) {
        for (int64_t col = 0; col < maxSeqLen; ++col) {
          bool inBand =
              col <= row &&
              (lookBack == 0 || col >= std::max<int64_t>(0, row - lookBack));
          if (inBand ? !isKept(row, col) : !isBlocked(row, col))
            return failure();
        }
      }

      return lookBack;
    };

    if (isInt) {
      return validateMask(
          constAttr.getValues<APInt>(),
          [](const APInt &v) { return v.isZero(); },
          [](const APInt &v) { return v.isOne(); },
          [](const APInt &v) { return v.isMinSignedValue(); });
    } else {
      return validateMask(
          constAttr.getValues<APFloat>(),
          [](const APFloat &v) { return v.isZero(); },
          [](const APFloat &v) { return v.convertToDouble() == 1.0; },
          [](const APFloat &v) { return rock::isMaskingNegInfValue(v); });
    }
  }

  // Helper function to detect if a given value is used by a tosa.exp op.
  bool isUsedByExp(Value value) const {
    // Use iterative DFS with a worklist to search through the use chain
    SmallVector<Value, 8> worklist{value};
    DenseSet<Operation *> visited;

    while (!worklist.empty()) {
      Value current = worklist.pop_back_val();

      for (Operation *user : current.getUsers()) {
        // Insert the op into the visited set. Insert will return a pair where
        // .second is true if the insertion was successful.
        if (!visited.insert(user).second)
          continue;

        // Check if this user is a tosa.exp op
        if (isa<tosa::ExpOp>(user))
          return true;

        // Add all results of this operation to the worklist
        for (Value result : user->getResults())
          worklist.push_back(result);
      }
    }

    return false;
  }

  // Helper to check if a value is a -inf constant (skipping shape ops)
  bool isNegInfConstant(Value val) const {
    DenseSet<StringRef> expandAndCollapse{
        tensor::CollapseShapeOp::getOperationName(),
        tensor::ExpandShapeOp::getOperationName()};
    auto maybeTosaConst =
        getDefiningOpSkipping<tosa::ConstOp>(val, expandAndCollapse);
    auto maybeArithConst =
        getDefiningOpSkipping<arith::ConstantOp>(val, expandAndCollapse);
    if (succeeded(maybeTosaConst))
      return rock::isConstNegInf(maybeTosaConst.value().getResult());
    if (succeeded(maybeArithConst))
      return rock::isConstNegInf(maybeArithConst.value().getResult());
    return false;
  }

  // Helper to get a select op that applies a masking constant.
  // Handles two polarities:
  //   (a) select(upper_mask, neg_val, scores), input2 is masking constant
  //   (b) select(lower_mask, scores, neg_val), input3 is masking constant
  // Returns the select op and whether the polarity is inverted (case b).
  FailureOr<std::pair<tosa::SelectOp, bool>>
  getSelectWithNegInf(Value input) const {
    DenseSet<StringRef> opsToSkip{tensor::CollapseShapeOp::getOperationName(),
                                  tensor::ExpandShapeOp::getOperationName(),
                                  tosa::CastOp::getOperationName()};
    auto maybeSelect = getDefiningOpSkipping<tosa::SelectOp>(input, opsToSkip);
    if (failed(maybeSelect))
      return failure();
    auto select = maybeSelect.value();
    if (isNegInfConstant(select.getInput2()))
      return std::make_pair(select, false);
    if (isNegInfConstant(select.getInput3()))
      return std::make_pair(select, true);
    return failure();
  }

  // Helper to verify a value is i32 and traces back to a block argument
  bool isI32BlockArgument(Value val,
                          const DenseSet<StringRef> &blockArgSkip) const {
    auto shape = dyn_cast<ShapedType>(val.getType());
    if (!shape || !shape.getElementType().isInteger(32))
      return false;

    FailureOr<Value> maybeBlockArg = getValueSkipping(val, blockArgSkip);
    return succeeded(maybeBlockArg) &&
           isa<BlockArgument>(maybeBlockArg.value());
  }

  // Returns true when both values resolve to the same last-valid KV block
  // argument after skipping reshape/broadcast ops. Used to confirm that a
  // sliding-window mask references the same index as the KV-cache mask.
  bool sameLastKVIndexBlockArg(Value a, Value b,
                               const DenseSet<StringRef> &blockArgSkip) const {
    FailureOr<Value> resolvedA = getValueSkipping(a, blockArgSkip);
    FailureOr<Value> resolvedB = getValueSkipping(b, blockArgSkip);
    return succeeded(resolvedA) && succeeded(resolvedB) &&
           isa<BlockArgument>(resolvedA.value()) &&
           resolvedA.value() == resolvedB.value();
  }

  // Helper function to detect select-based causal mask pattern.
  // Handles two polarities:
  //   Normal:   select(upper_mask, neg_val, scores)
  //   Inverted: select(lower_mask, scores, neg_val)
  // In both cases the pred is either:
  //   (1) tosa.greater(const1, const2) comparing two constant 0..N range
  //       tensors (normal polarity only)
  //   (2) A pre-folded broadcasted constant mask tensor
  FailureOr<CausalMaskMatch> getCausalFromSelect(Value input) const {
    auto maybeSelect = getSelectWithNegInf(input);
    if (failed(maybeSelect))
      return failure();

    auto [select, invertedPolarity] = maybeSelect.value();
    auto pred = select.getInput1();

    // The scores are on the opposite side of the masking constant.
    Value scores = invertedPolarity ? select.getInput2() : select.getInput3();

    // There are two cases that we need to be able to handle for the pred:
    // 1. We have a greater op that is doing a comparison between two
    //    constants (only valid for normal polarity)
    // 2. The greater op has already been constant folded by MIGraphX, so we
    //    find the broadcast input and then do the necessary constant checks
    DenseSet<StringRef> opsToSkip{tensor::CollapseShapeOp::getOperationName(),
                                  tensor::ExpandShapeOp::getOperationName(),
                                  tosa::CastOp::getOperationName()};
    auto maybeBroadcast = getDefiningOpSkipping<tosa::MulOp>(pred, opsToSkip);
    opsToSkip.insert(tosa::MulOp::getOperationName());
    auto maybeGreater = getDefiningOpSkipping<tosa::GreaterOp>(pred, opsToSkip);
    if (!invertedPolarity && succeeded(maybeGreater)) {
      auto greater = maybeGreater.value();
      // input1 is a constant with a range from 0 to maxSeqLen (KV)
      if (failed(isConstantRange(greater.getInput1(), 0)))
        return failure();

      // input2 is a constant with a range from 0 to seqLenQ
      if (failed(isConstantRange(greater.getInput2(), 1)))
        return failure();

      // A constant-range comparison spells out the full triangle, never a band.
      return CausalMaskMatch{scores, /*lookBack=*/0};
    } else if (succeeded(maybeBroadcast)) {
      // The input from MIGraphX will not be a constant range, so we cannot
      // use the isConstantRange function. Instead we need to check that
      // the constant is a valid causal mask pattern.
      auto maybeNonOne = mulBroadcast(maybeBroadcast.value());
      if (failed(maybeNonOne))
        return failure();

      Operation *defOp = maybeNonOne.value().getDefiningOp();
      CausalMaskKind kind = invertedPolarity
                                ? CausalMaskKind::OnesLowerZerosUpper
                                : CausalMaskKind::ZerosLowerOnesUpper;
      FailureOr<int64_t> lookBack = matchCausalMaskWidth(defOp, kind);
      if (failed(lookBack))
        return failure();

      return CausalMaskMatch{scores, *lookBack};
    }
    return failure();
  }

  // Helper function to detect add-based causal mask pattern:
  //   - Looks for tosa.add(scores, mask) where mask is a constant with:
  //     * 0s in lower triangle (allow attention)
  //     * -inf values in upper triangle (block attention)
  FailureOr<CausalMaskMatch> getCausalFromAdd(Value input) const {
    DenseSet<StringRef> opsToSkip{tensor::CollapseShapeOp::getOperationName(),
                                  tensor::ExpandShapeOp::getOperationName(),
                                  tosa::CastOp::getOperationName()};
    auto maybeAdd = getDefiningOpSkipping<tosa::AddOp>(input, opsToSkip);
    if (failed(maybeAdd))
      return failure();

    auto add = maybeAdd.value();
    Value input1 = add.getInput1();
    Value input2 = add.getInput2();

    // Try to find the causal mask constant in either input, returning the
    // other one as the scores the mask was applied to.
    for (auto [maskSide, scoresSide] :
         {std::make_pair(input2, input1), std::make_pair(input1, input2)}) {
      auto maybeNonOne = mulBroadcast(maskSide);
      if (failed(maybeNonOne))
        continue;
      Operation *defOp = maybeNonOne.value().getDefiningOp();
      if (!defOp)
        continue;
      FailureOr<int64_t> lookBack =
          matchCausalMaskWidth(defOp, CausalMaskKind::ZerosLowerNegInfUpper);
      if (succeeded(lookBack))
        return CausalMaskMatch{scoresSide, *lookBack};
    }

    return failure();
  }

  // Detects a standard causal mask for attention ops.
  // Tries both select-based and add-based patterns.
  FailureOr<CausalMaskMatch> getCausal(Value input) const {
    // Check that the input that comes from the causal mask (verified to be
    // -inf values in getCausalFromSelect or getCausalFromAdd) is used by an
    // exp op.
    if (!isUsedByExp(input))
      return failure();

    // Try select-based pattern first (most common)
    auto selectResult = getCausalFromSelect(input);
    if (succeeded(selectResult))
      return selectResult;

    // Try add-based pattern
    auto addResult = getCausalFromAdd(input);
    if (succeeded(addResult))
      return addResult;

    return failure();
  }

  // Result struct for attention mask detection.
  struct AttentionMaskResult {
    Value inputToContinue; // The value to continue pattern matching with.
    Value lastKVIndex;     // The inclusive last valid K/V index.
    Value prefixOffset;    // The prefix offset value.
    std::optional<int64_t> lookBack;
    // Clip bounds detected on the last-valid index during KV-cache matching.
    std::optional<int32_t> lastKVClipMin;
    std::optional<int32_t> lastKVClipMax;
    // The select that implements the KV-cache mask (set with lastKVIndex).
    tosa::SelectOp lastKVSelect;
    // The last-valid index referenced by the sliding-window mask.
    Value windowLastKVIndex;
    // Clip bounds detected on the sliding-window last-valid-index operand.
    //
    // In valid IR the index is clamped once and that single clip (the same
    // min/max ops) feeds every mask. The two pairs exist only because each mask
    // is matched independently; getAttentionMask reconciles them so that only
    // one effective clip is ever emitted.
    std::optional<int32_t> windowClipMin;
    std::optional<int32_t> windowClipMax;
  };

  // Helper to try detecting prefix causal pattern: add(row_indices, offset)
  // Returns the offset value if successful
  FailureOr<Value>
  tryPrefixCausalPattern(Value input,
                         const DenseSet<StringRef> &blockArgSkip) const {
    DenseSet<StringRef> expandAndCollapse{
        tensor::CollapseShapeOp::getOperationName(),
        tensor::ExpandShapeOp::getOperationName()};
    FailureOr<Value> maybeNonOne = mulBroadcast(input);
    if (failed(maybeNonOne))
      return failure();

    // Look for add(row_indices, offset)
    auto maybeAdd = getDefiningOpSkipping<tosa::AddOp>(maybeNonOne.value(),
                                                       expandAndCollapse);
    if (failed(maybeAdd))
      return failure();

    auto add = maybeAdd.value();
    Value addInput1 = add.getInput1();
    Value addInput2 = add.getInput2();

    // One input should be row indices (constant range on dimension 1)
    // Other input should trace to block arg (the prefix offset)
    Value offset;
    if (succeeded(
            isConstantRange(cast<TypedValue<TensorType>>(addInput1), 1))) {
      offset = addInput2;
    } else if (succeeded(isConstantRange(
                   cast<TypedValue<TensorType>>(addInput2), 1))) {
      offset = addInput1;
    } else {
      return failure();
    }

    // Trace offset back through broadcasts to find the original value
    FailureOr<Value> maybeOffset = mulBroadcast(offset);
    if (failed(maybeOffset))
      maybeOffset = offset;

    FailureOr<Value> maybeOffsetUnwrapped =
        getValueSkipping(maybeOffset.value(), expandAndCollapse);
    if (failed(maybeOffsetUnwrapped))
      return failure();

    Value unwrappedOffset = maybeOffsetUnwrapped.value();

    // Verify offset is i32 and traces back to a block argument
    if (!isI32BlockArgument(unwrappedOffset, blockArgSkip))
      return failure();

    return unwrappedOffset;
  }

  // Result of KV-cache pattern detection
  struct KVCacheResult {
    Value lastKVIndex;
    std::optional<int32_t> clipMin;
    std::optional<int32_t> clipMax;
  };

  struct ClipResult {
    Value input;
    int32_t clipMin;
    int32_t clipMax;
  };

  // Detect min(max(input, clipMin), clipMax), allowing the constant to appear
  // on either side of each commutative operation.
  FailureOr<ClipResult> tryClipPattern(Value input) const {
    DenseSet<StringRef> expandAndCollapse{
        tensor::CollapseShapeOp::getOperationName(),
        tensor::ExpandShapeOp::getOperationName()};

    auto extractI32Constant = [&](Value value) -> std::optional<int32_t> {
      auto maybeSkipped = getValueSkipping(value, expandAndCollapse);
      Value unwrapped = succeeded(maybeSkipped) ? *maybeSkipped : value;
      DenseElementsAttr attr;
      if (!matchPattern(unwrapped, m_Constant(&attr)) ||
          !attr.getElementType().isInteger(32) || !attr.isSplat())
        return std::nullopt;
      return attr.getSplatValue<int32_t>();
    };

    auto maybeMin =
        getDefiningOpSkipping<tosa::MinimumOp>(input, expandAndCollapse);
    if (failed(maybeMin))
      return failure();

    Value maxCandidate;
    std::optional<int32_t> clipMax = extractI32Constant(maybeMin->getInput2());
    if (clipMax) {
      maxCandidate = maybeMin->getInput1();
    } else {
      clipMax = extractI32Constant(maybeMin->getInput1());
      if (!clipMax)
        return failure();
      maxCandidate = maybeMin->getInput2();
    }

    auto maybeMax =
        getDefiningOpSkipping<tosa::MaximumOp>(maxCandidate, expandAndCollapse);
    if (failed(maybeMax))
      return failure();

    Value unclippedInput;
    std::optional<int32_t> clipMin = extractI32Constant(maybeMax->getInput2());
    if (clipMin) {
      unclippedInput = maybeMax->getInput1();
    } else {
      clipMin = extractI32Constant(maybeMax->getInput1());
      if (!clipMin)
        return failure();
      unclippedInput = maybeMax->getInput2();
    }

    // Rock lowers lastValidKVIndex masking with unsigned comparisons. A
    // negative clip bound can therefore change the signed TOSA mask semantics.
    if (*clipMin < 0 || *clipMax < 0)
      return failure();

    return ClipResult{unclippedInput, *clipMin, *clipMax};
  }

  // Detect a KV-cache mask and an optional clip on its inclusive last-valid
  // index.
  FailureOr<KVCacheResult>
  tryKVCachePattern(Value input,
                    const DenseSet<StringRef> &blockArgSkip) const {
    FailureOr<Value> maybeNonOne = mulBroadcast(input);
    if (failed(maybeNonOne))
      return failure();

    // Check that the right dimensions are broadcasted (scalar-like)
    auto beforeBroadcastShape = dyn_cast<ShapedType>(maybeNonOne->getType());
    if (!beforeBroadcastShape)
      return failure();

    auto shape = beforeBroadcastShape.getShape();
    if (beforeBroadcastShape.getRank() > 2 &&
        !llvm::all_of(shape.slice(2), [](int32_t v) { return v == 1; }))
      return failure();

    KVCacheResult result;
    Value indexCandidate = *maybeNonOne;
    // MIGraphX may broadcast lastValidKVIndex more than once, for example
    // first across heads and then across the key sequence dimension. Peel all
    // broadcast-only multiplications before looking for a clip.
    while (true) {
      FailureOr<Value> maybeInnerBroadcast = mulBroadcast(indexCandidate);
      if (failed(maybeInnerBroadcast))
        break;
      indexCandidate = *maybeInnerBroadcast;
    }

    auto maybeClip = tryClipPattern(indexCandidate);
    if (succeeded(maybeClip)) {
      indexCandidate = maybeClip->input;
      result.clipMin = maybeClip->clipMin;
      result.clipMax = maybeClip->clipMax;
    }

    // Resolve through the remaining reshape, transpose, and broadcast chain.
    // Returning the block argument lets addBroadcastForBlockArg reconstruct
    // the head broadcast after nested broadcasts have been peeled.
    FailureOr<Value> maybeLastKVIndex =
        getValueSkipping(indexCandidate, blockArgSkip);
    if (failed(maybeLastKVIndex) ||
        !isI32BlockArgument(*maybeLastKVIndex, blockArgSkip))
      return failure();

    result.lastKVIndex = *maybeLastKVIndex;
    return result;
  }

  // Result of sliding-window look-back pattern detection.
  struct SlidingWindowResult {
    int64_t lookBack;
    // The lastValidKVIndex operand feeding
    // (lastValidKVIndex - slidingWindowLookBack), resolved through reshape/clip
    // ops so it can be matched against the KV-cache index.
    Value lastKVIndex;
    // Clip bounds (min(max(x, lo), hi)) detected on the index operand.
    // Carried so they can be compared with the KV-cache clip bounds.
    std::optional<int32_t> clipMin;
    std::optional<int32_t> clipMax;
  };

  // Detect a sliding-window look-back pattern:
  // greater(add(lastValidKVIndex, -D) * broadcast, col_indices).
  // The source offset -D maps to the strictly positive look-back D.
  FailureOr<SlidingWindowResult>
  trySlidingWindowPattern(Value input,
                          const DenseSet<StringRef> &blockArgSkip) const {
    DenseSet<StringRef> expandAndCollapse{
        tensor::CollapseShapeOp::getOperationName(),
        tensor::ExpandShapeOp::getOperationName()};

    // Trace through broadcast multiplication (mul by 1)
    FailureOr<Value> maybeNonOne = mulBroadcast(input);
    if (failed(maybeNonOne))
      maybeNonOne = input;

    // Look for add(lastValidKVIndex, constant_offset).
    auto maybeAdd = getDefiningOpSkipping<tosa::AddOp>(maybeNonOne.value(),
                                                       expandAndCollapse);
    if (failed(maybeAdd))
      return failure();

    auto add = maybeAdd.value();

    // One operand is lastValidKVIndex (also tracked by the KV-cache mask); the
    // other must be the negative constant -D. Try both operands.
    Value lastKVIndex;
    auto tryExtractNegativeConst = [&](Value candidate,
                                       Value other) -> FailureOr<int64_t> {
      auto maybeSkipped = getValueSkipping(candidate, expandAndCollapse);
      Value constVal =
          succeeded(maybeSkipped) ? maybeSkipped.value() : candidate;

      DenseElementsAttr constAttr;
      if (!matchPattern(constVal, m_Constant(&constAttr)))
        return failure();
      if (!constAttr.getElementType().isInteger(32) || !constAttr.isSplat())
        return failure();

      int32_t offset = constAttr.getSplatValue<int32_t>();
      int64_t lookBack = -static_cast<int64_t>(offset);
      if (lookBack <= 0 || lookBack > std::numeric_limits<int32_t>::max())
        return failure();
      lastKVIndex = other;
      return lookBack;
    };

    auto maybeLookBack =
        tryExtractNegativeConst(add.getInput2(), add.getInput1());
    if (failed(maybeLookBack))
      maybeLookBack = tryExtractNegativeConst(add.getInput1(), add.getInput2());
    if (failed(maybeLookBack))
      return failure();

    // The last-valid-index operand may be wrapped in a clip
    // (min(max(x, lo), hi)) just like the KV-cache path. Detect it before
    // skipping through the min/max so its bounds can be checked against the
    // KV-cache mask.
    std::optional<int32_t> clipMin;
    std::optional<int32_t> clipMax;
    Value indexCandidate = lastKVIndex;
    while (true) {
      FailureOr<Value> maybeInnerBroadcast = mulBroadcast(indexCandidate);
      if (failed(maybeInnerBroadcast))
        break;
      indexCandidate = *maybeInnerBroadcast;
    }

    auto maybeClip = tryClipPattern(indexCandidate);
    if (succeeded(maybeClip)) {
      indexCandidate = maybeClip->input;
      clipMin = maybeClip->clipMin;
      clipMax = maybeClip->clipMax;
    }

    // Validate that the non-constant add operand is the lastValidKVIndex block
    // argument. Without this, an unrelated greater(x - const, col) mask would
    // be misclassified as sliding-window attention.
    FailureOr<Value> maybeLastKVIndex =
        getValueSkipping(indexCandidate, blockArgSkip);
    if (failed(maybeLastKVIndex) ||
        !isI32BlockArgument(*maybeLastKVIndex, blockArgSkip))
      return failure();

    return SlidingWindowResult{maybeLookBack.value(), *maybeLastKVIndex,
                               clipMin, clipMax};
  }

  /*
  LSE pattern for seqLen1 would be simplified from
  log(sum(exp(sub(x, x)))) + max(x)
  = log(exp(sub(x, x))) + x
  = sub(x, x) + x

  Upstream disabled folding of log(exp(..)) by default, so we need to match the
  following two patterns:
  1. The folded pattern: sub(x, x) + x
  2. The unfolded pattern: log(exp(sub(x, x))) + x
  */
  Value getLSESeqLen1(tosa::SubOp subOp) const {
    if (subOp.getInput1() != subOp.getInput2()) {
      // this is a sub of two different values, we cannot match LSE
      return nullptr;
    }
    Value subInput = subOp.getInput1();
    for (Operation *user : subOp->getUsers()) {
      // Pattern 1: Check for direct add: sub(x, x) + x
      if (tosa::AddOp addOp = dyn_cast<tosa::AddOp>(user)) {
        Value addOpInput1 = addOp.getInput1();
        Value addOpInput2 = addOp.getInput2();
        if (tosa::SubOp addOperandSubOp =
                addOpInput1.getDefiningOp<tosa::SubOp>()) {
          if (addOperandSubOp == subOp && addOpInput2 == subInput)
            return addOp.getOutput();
        } else if (tosa::SubOp addOperandSubOp2 =
                       addOpInput2.getDefiningOp<tosa::SubOp>()) {
          if (addOperandSubOp2 == subOp && addOpInput1 == subInput) {
            return addOp.getOutput();
          }
        }
      }

      // Pattern 2: Check for log(exp(sub(x, x))) + x
      tosa::ExpOp expOp = dyn_cast<tosa::ExpOp>(user);
      if (!expOp)
        continue;

      for (Operation *expUser : expOp->getUsers()) {
        tosa::LogOp logOp = dyn_cast<tosa::LogOp>(expUser);
        if (!logOp)
          continue;

        for (Operation *logUser : logOp->getUsers()) {
          tosa::AddOp addOp = dyn_cast<tosa::AddOp>(logUser);
          if (!addOp)
            continue;

          Value addOpInput1 = addOp.getInput1();
          Value addOpInput2 = addOp.getInput2();
          // Check if one input is the log result and the other is the
          // original subInput (x)
          if ((addOpInput1 == logOp.getOutput() && addOpInput2 == subInput) ||
              (addOpInput2 == logOp.getOutput() && addOpInput1 == subInput)) {
            return addOp.getOutput();
          }
        }
      }
    }
    return nullptr;
  }

  /**
   * Attempts to match and extract a Log-Sum-Exp (LSE) pattern from TOSA
   * operations.
   *
   * This function traverses the users of a reduce sum operation to identify a
   * complete LSE computation pattern, which typically consists of:
   * 1. A reduce_max operation to find the maximum values (in some cases this
   * might not exist)
   * 2. Subtraction of the max from original values (implicit in the pattern)
   * 3. Exponential and sum operations (represented by reduceSum)
   * 4. A logarithm operation on the result
   * 5. Addition of the original max values back
   *
   * Note that reduceSum and reduceMax are given.
   *
   * The LSE pattern: log(sum(exp(x - max(x)))) + max(x)
   */
  Value getLSE(Operation *reduceSum, Operation *reduceMax,
               tosa::LogOp logOp = nullptr) const {
    for (auto *user : reduceSum->getUsers()) {
      if (auto castOp = dyn_cast<tosa::CastOp>(user)) {
        // we already found a log
        if (logOp != nullptr)
          return nullptr;
        Value val = getLSE(castOp, reduceMax);
        if (val)
          return val;
      } else if (auto userLogOp = dyn_cast<tosa::LogOp>(user)) {
        // we already found a log
        if (logOp != nullptr)
          return nullptr;
        Value val = getLSE(userLogOp, reduceMax, userLogOp);
        if (val)
          return val;
      } else if (auto addOp = dyn_cast<tosa::AddOp>(user)) {
        if (!logOp)
          continue;

        DenseSet<StringRef> expandAndCollapse{
            tensor::CollapseShapeOp::getOperationName(),
            tensor::ExpandShapeOp::getOperationName()};
        auto maybeLogOp = getDefiningOpSkipping<tosa::LogOp>(addOp.getInput1(),
                                                             expandAndCollapse);
        if (failed(maybeLogOp))
          maybeLogOp = getDefiningOpSkipping<tosa::LogOp>(addOp.getInput2(),
                                                          expandAndCollapse);

        assert(succeeded(maybeLogOp) && "Expected to find log op");
        auto logOpFromAdd = maybeLogOp.value();

        // must match the logOp
        if (logOp != logOpFromAdd)
          return nullptr;

        // ReduceMax could be gone if there's only one dim, then, we don't
        // know the previous op, because it could be anything we want to fuse
        auto maybeReduceMaxOpFromAdd = getDefiningOpSkipping<Operation *>(
            addOp.getInput1(), expandAndCollapse);
        if (failed(maybeReduceMaxOpFromAdd) ||
            isa<tosa::LogOp>(maybeReduceMaxOpFromAdd.value()))
          maybeReduceMaxOpFromAdd = getDefiningOpSkipping<Operation *>(
              addOp.getInput2(), expandAndCollapse);

        assert(succeeded(maybeReduceMaxOpFromAdd) &&
               "Expected to find reduce max op");
        auto *reduceMaxOpFromAdd = maybeReduceMaxOpFromAdd.value();

        if (auto reduceMaxCastOp = dyn_cast<tosa::CastOp>(reduceMaxOpFromAdd)) {
          // if the reduceMax is a cast, we need to get the input of the cast
          auto maybeCast = getDefiningOpSkipping<Operation *>(
              reduceMaxCastOp.getInput(), expandAndCollapse);
          assert(succeeded(maybeCast) && "Expected a castOp");
          reduceMaxOpFromAdd = maybeCast.value();
        }

        // must match the reduceMax
        if (!reduceMax || reduceMax != reduceMaxOpFromAdd)
          return nullptr;

        return addOp.getOutput();
      } else if (isa<tensor::CollapseShapeOp>(user) ||
                 isa<tensor::ExpandShapeOp>(user)) {
        Value val = getLSE(user, reduceMax, logOp);
        if (val)
          return val;
      }
    }
    return nullptr;
  }

  // Detects attention masking patterns:
  //   - KV-cache: select(greater(col_indices, lastValidKVIndex), -inf, value)
  //   - Prefix causal: select(greater(col_indices, row_indices + offset), -inf,
  //   value)
  // Updates AttentionMaskResult with the detected pattern type.
  void
  analyzeSelectForAttentionMask(tosa::SelectOp select,
                                AttentionMaskResult &result,
                                const DenseSet<StringRef> &opsToSkip,
                                const DenseSet<StringRef> &blockArgSkip) const {
    auto pred = select.getInput1();
    auto maybeGreater = getDefiningOpSkipping<tosa::GreaterOp>(pred, opsToSkip);
    if (failed(maybeGreater))
      return;

    auto greater = maybeGreater.value();

    // Standard direction: greater(col_indices, value)
    // Used for KV-cache and prefix-causal masks
    if (succeeded(isConstantRange(greater.getInput1(), 0))) {
      Value input2 = greater.getInput2();

      // Try the scalar last-valid-index pattern if it is not already found.
      if (!result.lastKVIndex) {
        auto maybeKVCache = tryKVCachePattern(input2, blockArgSkip);
        if (succeeded(maybeKVCache)) {
          auto kv = maybeKVCache.value();
          result.lastKVIndex = kv.lastKVIndex;
          result.lastKVSelect = select;
          result.lastKVClipMin = kv.clipMin;
          result.lastKVClipMax = kv.clipMax;
        }
      }

      // Try prefix causal pattern (row_indices + offset) if not already found
      if (!result.prefixOffset) {
        auto maybePrefixCausal = tryPrefixCausalPattern(input2, blockArgSkip);
        if (succeeded(maybePrefixCausal)) {
          result.prefixOffset = maybePrefixCausal.value();
        }
      }
      return;
    }

    // Reversed direction: greater(value, col_indices)
    // Used for a sliding-window mask where value = lastValidKVIndex - D.
    if (succeeded(isConstantRange(greater.getInput2(), 0))) {
      Value input1 = greater.getInput1();

      // Try the sliding-window look-back pattern if it is not already found.
      // Record the operand and clip bounds; the consistency check against the
      // KV-cache index is done once, centrally, after all masks are peeled.
      if (!result.lookBack) {
        auto maybeWindow = trySlidingWindowPattern(input1, blockArgSkip);
        if (succeeded(maybeWindow)) {
          auto window = maybeWindow.value();
          result.lookBack = window.lookBack;
          result.windowLastKVIndex = window.lastKVIndex;
          result.windowClipMin = window.clipMin;
          result.windowClipMax = window.clipMax;
        }
      }
      return;
    }
  }

  FailureOr<AttentionMaskResult> getAttentionMask(Value softmaxInput) const {
    // Attention masking only applies to normal-polarity selects
    // (select(mask, neg_val, scores)).
    auto maybeSelect = getSelectWithNegInf(softmaxInput);
    if (failed(maybeSelect) || maybeSelect.value().second)
      return failure();

    auto select = maybeSelect.value().first;

    DenseSet<StringRef> opsToSkip{tensor::CollapseShapeOp::getOperationName(),
                                  tensor::ExpandShapeOp::getOperationName(),
                                  tosa::CastOp::getOperationName(),
                                  tosa::MulOp::getOperationName()};

    // Common set used to resolve scalar-like block arguments.
    DenseSet<StringRef> blockArgSkip{
        tensor::CollapseShapeOp::getOperationName(),
        tensor::ExpandShapeOp::getOperationName(),
        tosa::TransposeOp::getOperationName(), tosa::MulOp::getOperationName()};

    Value inputToContinue = select.getInput3();
    AttentionMaskResult result{
        inputToContinue, nullptr,          nullptr, std::nullopt, std::nullopt,
        std::nullopt,    tosa::SelectOp(), nullptr, std::nullopt, std::nullopt};

    // Analyze the first (outer) select
    analyzeSelectForAttentionMask(select, result, opsToSkip, blockArgSkip);

    // Iteratively peel chained select(mask, -inf, scores) off inputToContinue
    // to detect multiple separately-nested masks (KV-cache, prefix causal,
    // sliding window). This is an iterative generalization of the single
    // chained-select handling and supports all three masks being present.
    auto foundCount = [](const AttentionMaskResult &r) {
      return (r.lastKVIndex ? 1 : 0) + (r.prefixOffset ? 1 : 0) +
             (r.lookBack.has_value() ? 1 : 0);
    };
    while (foundCount(result) > 0 && foundCount(result) < 3) {
      auto maybeChainedSelect = getSelectWithNegInf(result.inputToContinue);
      if (failed(maybeChainedSelect) || maybeChainedSelect.value().second)
        break;
      auto chainedSelect = maybeChainedSelect.value().first;
      int before = foundCount(result);
      analyzeSelectForAttentionMask(chainedSelect, result, opsToSkip,
                                    blockArgSkip);
      // Stop if this chained select did not contribute a complementary mask.
      if (foundCount(result) == before)
        break;
      result.inputToContinue = chainedSelect.getInput3();
    }

    // Sliding-window look-back is defined relative to lastValidKVIndex, and
    // rock.attention requires that operand whenever a look-back is set.
    // Reconcile the two masks independent of their nesting order.
    if (result.lookBack) {
      // Sliding-window folding requires both the lower window bound and the
      // KV-cache upper bound represented by the attention op.
      if (!result.lastKVIndex)
        return failure();

      // Rock attention requires the look-back distance to be strictly less
      // than the key sequence length. Leave truly out-of-range masks explicit
      // rather than creating an attention op that fails verification.
      int64_t maxSeqLen =
          cast<ShapedType>(softmaxInput.getType()).getShape().back();
      if (ShapedType::isDynamic(maxSeqLen) || *result.lookBack > maxSeqLen)
        return failure();

      // Both masks must reference the same last-valid-index block argument.
      if (!sameLastKVIndexBlockArg(result.lastKVIndex, result.windowLastKVIndex,
                                   blockArgSkip))
        return failure();
      // Both masks must clamp the index identically. The block-argument check
      // skips through min/max, so a divergent clip would otherwise be dropped.
      if (result.lastKVClipMin != result.windowClipMin ||
          result.lastKVClipMax != result.windowClipMax)
        return failure();

      // For an in-contract index P < maxSeqLen, a look-back equal to
      // maxSeqLen has a lower bound of max(0, P - maxSeqLen) = 0 and is
      // therefore redundant. Drop only the look-back while preserving the
      // KV-cache fold and its runtime N-loop bound.
      if (*result.lookBack == maxSeqLen)
        result.lookBack.reset();
    }

    // We need at least one pattern to be detected
    if (!result.lastKVIndex && !result.prefixOffset && !result.lookBack)
      return failure();

    return result;
  }

  /*
  return true if there is path from `fromVal` to `toVal`
  */
  bool areConnected(Value fromVal, Value toVal,
                    llvm::SmallDenseMap<Value, bool> &pathMap) const {
    if (fromVal == toVal) {
      pathMap[fromVal] = true;
    }
    if (pathMap.contains(fromVal))
      return pathMap[fromVal];
    pathMap[fromVal] = false;
    for (Operation *user : fromVal.getUsers()) {
      for (Value userResultVal : user->getResults()) {
        if (areConnected(userResultVal, toVal, pathMap))
          pathMap[fromVal] = true;
      }
    }
    return pathMap[fromVal];
  }

  /*
  if softmax happens in a different datatype/precision compared to the first
  gemm output, then first gemm output type would have a cast operation that
  converts input to softmax data type. This function traces from first gemm
  output to cast operation and then traces path from cast to softmax input.
  Later during `match()` types of the casts on both softmax input and outputs
  are compared to ensure that cast op is indeed to change type of the softmax
  and it is not part of the fusion.
  */
  FailureOr<Type> getSoftmaxType(Value firstGemmOutput,
                                 Value softmaxInput) const {
    llvm::SmallDenseSet<Operation *> visited;
    llvm::SmallVector<Operation *> worklist = {
        firstGemmOutput.getUsers().begin(), firstGemmOutput.getUsers().end()};
    Type softmaxInputType =
        cast<ShapedType>(softmaxInput.getType()).getElementType();
    Type lastCastOutputType = nullptr;
    while (!worklist.empty()) {
      Operation *user = worklist.pop_back_val();
      if (visited.contains(user))
        continue;
      visited.insert(user);
      if (isa<tosa::CastOp>(user)) {
        // trace cast op to softmax input
        llvm::SmallDenseMap<Value, bool> pathMap;
        Value castOutput = user->getResult(0);
        Type castOutputType =
            cast<ShapedType>(castOutput.getType()).getElementType();
        if (areConnected(castOutput, softmaxInput, pathMap) &&
            castOutputType == softmaxInputType) {
          lastCastOutputType = castOutputType;
        }
      }
      worklist.insert(worklist.end(), user->getUsers().begin(),
                      user->getUsers().end());
    }
    if (lastCastOutputType == nullptr)
      return failure();
    return lastCastOutputType;
  }

  FailureOr<SoftmaxMatcherValues> maybeSoftmaxNumerator(Value val,
                                                        Operation *rsum) const {
    DenseSet<StringRef> expandAndCollapse{
        tensor::CollapseShapeOp::getOperationName(),
        tensor::ExpandShapeOp::getOperationName()};
    auto maybeExp = getDefiningOpSkipping<tosa::ExpOp>(val, expandAndCollapse);
    if (failed(maybeExp))
      return failure();
    tosa::ExpOp exp = maybeExp.value();

    auto maybeSub =
        getDefiningOpSkipping<tosa::SubOp>(exp.getInput1(), expandAndCollapse);
    if (failed(maybeSub))
      return failure();
    tosa::SubOp sub = maybeSub.value();

    bool hasTosaReduce = false;
    Value result;
    DenseSet<StringRef> opsToSkip{tensor::CollapseShapeOp::getOperationName(),
                                  tensor::ExpandShapeOp::getOperationName(),
                                  tosa::MulOp::getOperationName()};
    auto maybeRmax =
        getDefiningOpSkipping<tosa::ReduceMaxOp>(sub.getInput2(), opsToSkip);
    tosa::ReduceMaxOp rmax = nullptr;
    if (succeeded(maybeRmax)) {
      rmax = maybeRmax.value();
      if (rmax.getInput() != sub.getInput1())
        return failure();

      hasTosaReduce = true;
      result = rmax.getInput();
    } else {
      // this case happens when we have seq_len=1. in that case reduction size
      // would be one and both reduceMax and reduceSum would have been
      // const-folded
      if (sub.getInput1() != sub.getInput2())
        return failure();

      hasTosaReduce = false;
      result = sub.getInput1();
    }
    return SoftmaxMatcherValues{result, sub, exp, rmax, rsum, hasTosaReduce};
  }

  FailureOr<SoftmaxMatcherValues> maybeSoftmaxDenominator(Value val) const {
    FailureOr<SoftmaxMatcherValues> result;
    DenseSet<StringRef> opsToSkip{tensor::CollapseShapeOp::getOperationName(),
                                  tensor::ExpandShapeOp::getOperationName(),
                                  tosa::MulOp::getOperationName()};
    auto maybeRsum = getDefiningOpSkipping<tosa::ReduceSumOp>(val, opsToSkip);
    if (succeeded(maybeRsum)) {
      auto rsum = maybeRsum.value();
      result = maybeSoftmaxNumerator(rsum.getInput(), rsum);
      if (succeeded(result) && !result.value().hasReduceOp) {
        // if we see tosa::Reduce Op in the denominator then we expect to see
        // tosa::Reduce Op in the numerator as well
        return failure();
      }
    } else {
      result = maybeSoftmaxNumerator(val, val.getDefiningOp());
      if (succeeded(result) && result.value().hasReduceOp) {
        // if we don't see tosa::Reduce Op in the denominator then we expect
        // to not see any tosa::Reduce Op in the numerator as well
        return failure();
      }
    }
    return result;
  }

  FailureOr<SoftmaxMatcherValues> maybeSoftmax(Value val) const {
    DenseSet<StringRef> expandAndCollapse{
        tensor::CollapseShapeOp::getOperationName(),
        tensor::ExpandShapeOp::getOperationName()};
    auto maybeMul = getDefiningOpSkipping<tosa::MulOp>(val, expandAndCollapse);
    if (failed(maybeMul))
      return failure();
    auto mul = maybeMul.value();

    DenseSet<StringRef> opsToSkip{tensor::CollapseShapeOp::getOperationName(),
                                  tensor::ExpandShapeOp::getOperationName(),
                                  tosa::MulOp::getOperationName()};
    auto maybeRecIn1 =
        getDefiningOpSkipping<tosa::ReciprocalOp>(mul.getInput1(), opsToSkip);
    if (succeeded(maybeRecIn1)) {
      return maybeSoftmaxDenominator(maybeRecIn1.value().getInput1());
    }

    auto maybeRecIn2 =
        getDefiningOpSkipping<tosa::ReciprocalOp>(mul.getInput2(), opsToSkip);
    if (succeeded(maybeRecIn2)) {
      return maybeSoftmaxDenominator(maybeRecIn2.value().getInput1());
    }
    return failure();
  }

  Value normalizeInputTensor(PatternRewriter &rewriter, Location loc,
                             TypedValue<TensorType> inputTensor) const {
    if (!inputTensor) {
      return inputTensor;
    }
    ArrayRef<int64_t> shape = inputTensor.getType().getShape();
    SmallVector<int64_t, 4> reverseInputShape =
        llvm::to_vector<4>(llvm::reverse(shape));
    SmallVector<int64_t, 4> normalizedShape;
    int collapsedBatchLen = 1;
    for (int64_t dimLen : ArrayRef<int64_t>{reverseInputShape}.slice(2)) {
      collapsedBatchLen *= dimLen;
    }
    normalizedShape.push_back(collapsedBatchLen);
    normalizedShape.push_back(reverseInputShape[1]);
    normalizedShape.push_back(reverseInputShape[0]);
    auto normalizedType = RankedTensorType::get(
        normalizedShape, inputTensor.getType().getElementType());
    auto normalizedShapeValue =
        tosa::getTosaConstShape(rewriter, loc, normalizedShape);
    auto reshapeOp = tosa::ReshapeOp::create(rewriter, loc, normalizedType,
                                             inputTensor, normalizedShapeValue);
    return reshapeOp;
  }

  void moveUsersAfterExpandShape(PatternRewriter &rewriter, Location loc,
                                 Operation *expandedOutLse,
                                 tosa::AddOp addOp) const {
    llvm::SmallVector<Operation *> toMove;
    llvm::SmallDenseSet<Operation *> visited;
    llvm::SmallVector<Operation *> worklist;

    // Seed the worklist with direct users
    for (Operation *user : addOp->getUsers()) {
      if (!isa<func::ReturnOp>(user))
        worklist.push_back(user);
    }

    // Collect all transitive users (BFS)
    while (!worklist.empty()) {
      Operation *op = worklist.pop_back_val();
      if (!visited.insert(op).second)
        continue;
      toMove.push_back(op);
      for (Operation *user : op->getUsers()) {
        if (!isa<func::ReturnOp>(user))
          worklist.push_back(user);
      }
    }
    // Sort by IR order
    llvm::sort(toMove, [](Operation *a, Operation *b) {
      return a->isBeforeInBlock(b);
    });

    // Move in reverse order to preserve dependencies
    for (Operation *op : llvm::reverse(toMove))
      op->moveAfter(expandedOutLse);
  }

  // Broadcast a shared or per-batch block argument shaped [1], [1, 1], [B], or
  // [B, 1] across the gemmG attention groups (batch x heads, x splitKV for
  // flash decoding), producing a [B, gemmG / B] tensor. The groups are
  // batch-major, so collapsing the result indexes it by group.
  FailureOr<Value> addBroadcastForBlockArg(PatternRewriter &rewriter,
                                           Value blockArg,
                                           int64_t gemmG) const {
    if (!blockArg)
      return failure();

    if (!isa<BlockArgument>(blockArg))
      return failure();

    auto blockArgType = dyn_cast<RankedTensorType>(blockArg.getType());
    if (!blockArgType)
      return failure();
    ArrayRef<int64_t> blockArgShape = blockArgType.getShape();
    if (blockArgShape.size() != 1 &&
        (blockArgShape.size() != 2 || blockArgShape[1] != 1))
      return failure();

    int64_t batch = blockArgShape[0];
    if (batch <= 0 || gemmG % batch != 0)
      return failure();

    auto loc = blockArg.getLoc();
    Type elemTy = blockArgType.getElementType();

    // Pad the block argument to [batch, 1] so it broadcasts against the
    // groups of each batch.
    Value expanded = blockArg;
    if (blockArgShape.size() == 1) {
      auto expandedType = RankedTensorType::get({batch, 1}, elemTy);
      SmallVector<ReassociationIndices, 1> reassoc = {{0, 1}};
      expanded = tensor::ExpandShapeOp::create(rewriter, loc, expandedType,
                                               blockArg, reassoc);
    }

    // Create a tosa.const that is all ones in our desired broadcast shape of
    // batch x groupsPerBatch
    auto broadcastTy = RankedTensorType::get({batch, gemmG / batch}, elemTy);
    auto oneElems = cast<ElementsAttr>(rewriter.getOneAttr(broadcastTy));
    auto constOp = tosa::ConstOp::create(rewriter, loc, broadcastTy, oneElems);

    // Create a tosa.mul (broadcast) to our desired shape.
    auto mul =
        rock::tosa::getMulOp(rewriter, loc, expanded, constOp, broadcastTy);
    return mul.getOutput();
  }

  // Batch, heads and splitKV (1 if there is no split) of a GQA operand, read
  // from the shape before it was collapsed into the group dimension
  struct GQAShape {
    int64_t batch;
    int64_t numHeads;
    int64_t splitKV;
  };

  FailureOr<GQAShape> getGQAShape(Value value, bool isQ) const {
    // this size is = batch*numHeads
    auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>();
    if (!collapse)
      return failure();

    auto reassociationIdx = collapse.getReassociationIndices();

    // expected to reshape to three dimensions (input to tosa.matmul)
    if (reassociationIdx.size() != 3)
      return failure();

    // For Q:
    //   - 4D case (no splitKV): batch x num_heads x D x K -> 2-dim collapse
    //   - 5D case (with splitKV): batch x num_heads x splitKV x D x K -> 3-dim
    // For K/V:
    //   - 5D case (no splitKV): batch x num_heads x repeat x D x K -> 3-dim
    //   - 6D case (with splitKV): batch x num_heads x repeat x splitKV x D x K
    //     -> 4-dim
    size_t minGroupSize = isQ ? 2 : 3;
    size_t maxGroupSize = isQ ? 3 : 4; // Allow extra dim for splitKV
    size_t groupSize = reassociationIdx[0].size();
    if (groupSize < minGroupSize || groupSize > maxGroupSize ||
        reassociationIdx[1].size() != 1 || reassociationIdx[2].size() != 1)
      return failure();

    // group size must match groupSizeQ
    int64_t count = 0;
    for (const auto &reassociation : reassociationIdx) {
      for (auto idx : reassociation) {
        if (count != idx)
          return failure();
        count++;
      }
    }

    auto reshapeInputShape =
        cast<ShapedType>(collapse.getSrc().getType()).getShape();
    // we expect the input to be:
    //   Q:   batch x num_heads x D x K (4D), or
    //        batch x num_heads x splitKV x D x K (5D)
    //   K/V: batch x num_heads x repeat x D x K (5D), or
    //        batch x num_heads x repeat x splitKV x D x K (6D)
    size_t minSize = isQ ? 4 : 5;
    size_t maxSize = isQ ? 5 : 6; // Allow extra dim for splitKV
    if (reshapeInputShape.size() < minSize ||
        reshapeInputShape.size() > maxSize)
      return failure();

    int64_t batch = reshapeInputShape[0];
    int64_t numHeads = reshapeInputShape[1];
    // splitKV is dim 2 of the 5D Q and dim 3 of the 6D K/V (see above)
    int64_t splitKV = 1;
    if (reshapeInputShape.size() == maxSize)
      splitKV = reshapeInputShape[isQ ? 2 : 3];
    return GQAShape{batch, numHeads, splitKV};
  }

  LogicalResult checkBroadcastGQA(Value value, int64_t expectedRepeat) const {
    auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>();
    if (!collapse)
      return failure();
    Value collapseVal = collapse.getSrc();

    auto maybeNonOne = mulBroadcast(collapseVal, /*skipCollapseExpand=*/false);
    if (failed(maybeNonOne))
      return failure();

    // we should be doing batch x num_heads x 1 x D x K -> batch x num_heads x
    // REPEAT x D x K (5D case without splitKV)
    // OR batch x num_heads x 1 x splitKV x D x K -> batch x num_heads x
    // REPEAT x splitKV x D x K (6D case with splitKV)
    Value nonOne = maybeNonOne.value();
    auto shapeBeforeBroadcast = cast<ShapedType>(nonOne.getType()).getShape();
    auto shapeAfterBroadcast =
        cast<ShapedType>(
            collapseVal.getDefiningOp<tosa::MulOp>().getOutput().getType())
            .getShape();
    if (shapeBeforeBroadcast.size() != shapeAfterBroadcast.size())
      return failure();

    // we expect five or six dimensions (with splitKV)
    if (shapeBeforeBroadcast.size() != 5 && shapeBeforeBroadcast.size() != 6)
      return failure();

    // dimension we are broadcasting (always at index 2 for repeat)
    if (shapeBeforeBroadcast[2] != 1 ||
        shapeAfterBroadcast[2] != expectedRepeat)
      return failure();

    // rest of dimensions must be the same
    for (size_t idx = 0; idx < shapeBeforeBroadcast.size(); idx++) {
      if (idx != 2 && shapeBeforeBroadcast[idx] != shapeAfterBroadcast[idx])
        return failure();
    }

    return success();
  }

  // Check Q is broadcast 1 -> splitKV at dim 2 (batch x num_heads x splitKV x D
  // x K). Q can be sliced out of a packed QKV tensor after the broadcast, so
  // skip the slices. DetectFlashDecoding reads splitKV from this broadcast.
  LogicalResult checkSplitKVBroadcastQ(Value queries, int64_t splitKV) const {
    auto collapse = queries.getDefiningOp<tensor::CollapseShapeOp>();
    if (!collapse)
      return failure();
    Value val = collapse.getSrc();
    while (auto slice = val.getDefiningOp<tensor::ExtractSliceOp>())
      val = slice.getSource();
    auto mul = val.getDefiningOp<tosa::MulOp>();
    if (!mul)
      return failure();
    FailureOr<Value> maybeNonOne =
        mulBroadcast(val, /*skipCollapseExpand=*/false);
    if (failed(maybeNonOne))
      return failure();
    ArrayRef<int64_t> before =
        cast<ShapedType>(maybeNonOne->getType()).getShape();
    ArrayRef<int64_t> after = cast<ShapedType>(mul.getType()).getShape();
    if (before.size() != 5 || after.size() != 5)
      return failure();
    if (before[2] != 1 || after[2] != splitKV)
      return failure();
    return success();
  }

  // Will DetectFlashDecoding take a visible KV split of size splitKV back out
  // of the graph? It needs the attention to return the LSE (to merge the
  // chunks), a power-of-2 splitKV and Q broadcast over splitKV. This is
  // deliberately conservative: a false "yes" gives wrong results when the
  // position mask is peeled off, a false "no" only costs performance.
  bool splitKVWillBeRemoved(Value queries, int64_t splitKV, bool hasLse) const {
    return hasLse && rock::isSupportedSplitKV(splitKV) &&
           succeeded(checkSplitKVBroadcastQ(queries, splitKV));
  }

  // True if the softmax input still has a KV split: [batch, heads, splitKV,
  // seq_q, chunk] with splitKV > 1. Whether DetectFlashDecoding removes it is
  // decided there, not here (see match()).
  bool hasVisibleSplitKV(Value softmaxInput) const {
    auto type = dyn_cast<ShapedType>(softmaxInput.getType());
    return type && type.getRank() == 5 && type.getDimSize(2) > 1;
  }

  // Q-side prediction of whether DetectFlashDecoding will remove the visible KV
  // split. Only used for masks that are not marked for DetectFlashDecoding.
  bool splitWillBeRemoved(Value softmaxInput, Value lse) const {
    if (!hasVisibleSplitKV(softmaxInput))
      return false;
    ElementwiseRegionFinder<tosa::MatMulOp> finder;
    finder.visit(softmaxInput);
    FailureOr<tosa::MatMulOp> firstMatMul = finder.getFirstGemmBasedOp();
    if (failed(firstMatMul))
      return false;
    int64_t splitKV = cast<ShapedType>(softmaxInput.getType()).getDimSize(2);
    return splitKVWillBeRemoved(firstMatMul->getA(), splitKV,
                                static_cast<bool>(lse));
  }

  FailureOr<Value> sliceTensorGQA(PatternRewriter &rewriter, Value value,
                                  int64_t batch, int64_t numHeads,
                                  int64_t repeat, int64_t splitKV) const {
    Location loc = value.getLoc();
    ArrayRef<int64_t> shape = cast<ShapedType>(value.getType()).getShape();
    if (shape.size() != 3)
      return failure();

    if (shape[0] != (batch * numHeads * repeat * splitKV))
      return failure();

    if (splitKV > 1) {
      // group x D x K -> batch x num_heads x repeat x splitKV x D x K
      // group = batch * num_heads * repeat * splitKV
      rock::BottomUpTMBuilder unmergeDims(rewriter, {"group", "dim0", "dim1"},
                                          shape, loc);
      unmergeDims.unmerge({"batch", "num_heads", "repeat", "splitKV"},
                          {0, 1, 2, 3}, "group",
                          {batch, numHeads, repeat, splitKV});
      unmergeDims.passThrough({4, 5}, {1, 2});
      rock::TransformMapAttr unmergeDimsAttr = unmergeDims.get();

      // Drop repeat (read index 0 only) and merge back:
      // batch x num_heads x splitKV x D x K
      //   -> (batch * num_heads * splitKV) x D x K
      // splitKV has to stay the last factor of the merge. That is what
      // DetectFlashDecoding looks for, and it unmerges splitKV from the end of
      // the group to take the split back out.
      auto dropRepeat =
          rock::BottomUpTMBuilder::above(unmergeDims, unmergeDimsAttr);
      dropRepeat.dropDimAtIndex("repeat", 0);
      dropRepeat.merge("group", 0, {"batch", "num_heads", "splitKV"});
      dropRepeat.passThrough({"dim0", "dim1"}, {1, 2}, {"dim0", "dim1"});
      rock::TransformMapAttr dropRepeatAttr = dropRepeat.get();

      ArrayAttr transformsAttr =
          rewriter.getArrayAttr({dropRepeatAttr, unmergeDimsAttr});
      return rock::transform(rewriter, value, transformsAttr);
    }

    // reshape group x D x K -> batch x num_heads x repeat x D x K
    rock::BottomUpTMBuilder unmergeDims(rewriter, {"group", "dim0", "dim1"},
                                        shape, loc);
    unmergeDims.unmerge({"batch", "num_heads", "repeat"}, {0, 1, 2}, "group",
                        {batch, numHeads, repeat});
    unmergeDims.passThrough({3, 4}, {1, 2});
    rock::TransformMapAttr unmergeDimsAttr = unmergeDims.get();

    // slice repeat to 1
    auto sliceRepeat =
        rock::BottomUpTMBuilder::above(unmergeDims, unmergeDimsAttr);
    sliceRepeat.slice({"repeat"}, {"repeat"}, {0}, {1});
    sliceRepeat.passThrough({"batch", "num_heads", "dim0", "dim1"});
    rock::TransformMapAttr sliceRepeatAttr = sliceRepeat.get();

    // reshape back to group/repeat x D x K
    auto finalMerge =
        rock::BottomUpTMBuilder::above(sliceRepeat, sliceRepeatAttr);
    finalMerge.merge("group", 0, {"batch", "num_heads", "repeat"});
    finalMerge.passThrough({"dim0", "dim1"}, {1, 2}, {"dim0", "dim1"});
    rock::TransformMapAttr finalMergeAttr = finalMerge.get();

    ArrayAttr transformsAttr = rewriter.getArrayAttr(
        {finalMergeAttr, sliceRepeatAttr, unmergeDimsAttr});
    return rock::transform(rewriter, value, transformsAttr);
  }

  /*
  This tries to identify if GQA is used, and undoes the broadcast. The expected
  IR is:

  // clang-format off
  ```
  %q = tensor.collapse %q [[0, 1], [2], [3]] : tensor<1x32x1x128xf16> into
  tensor<32x1x128xf16>

  // broadcast from numHeadsK, 1 -> numHeadsK, repeat where
  numHeadsQ=numHeadsK*repeat %k = tosa.mul %k, constant=1, constant=0 :
  (tensor<1x8x1x128x64xf16>, tensor<1x8x4x128x64xf16>, tensor<1xi8>) ->
  tensor<1x8x4x128x64xf16>
  // collapse batch, numHeadsK and repeat into group dimension,
  group=batch*numHeadsK*repeat %k = tensor.collapse_shape %k [[0, 1, 2], [3],
  [4]] : tensor<1x8x4x128x64xf16> into tensor<32x128x64xf16>

  %v = same transforms as %k
  rock.attention(%q, %k, %v)
  ```
  // clang-format on

  Note that if we identify the GQA pattern, we slice the K and V tensors
  and pass numHeadsQ and numHeadsKV to rock.attention. Otherwise, K and V
  tensors are left untouched and numHeadsQ=1, numHeadsKV=1.

  With flash decoding, splitKV is also folded into the group dimension, after
  the heads (and the repeat):
    Q:   group = batch * num_heads_q * splitKV
    K/V: group = batch * num_heads_kv * repeat * splitKV
  GQA maps Q group g to K/V group g / repeat, which assumes the repeat is the
  last factor of the Q group. That is only true once DetectFlashDecoding has
  taken splitKV back out. If it didn't, Q heads would read the wrong chunk of
  K/V and the result would be wrong without any error. So only use GQA with
  splitKV > 1 when DetectFlashDecoding will fire: Q is broadcast over
  splitKV, splitKV is a power of 2, and the attention returns the LSE.
  */
  std::tuple<Value, Value, Value, IntegerAttr, IntegerAttr>
  getGQAValues(PatternRewriter &rewriter, Value queries, Value keys,
               Value values, bool hasLse) const {
    // default values in case GQA is not pattern matched
    IntegerAttr numHeadsQAttr = rewriter.getI32IntegerAttr(1);
    IntegerAttr numHeadsKVAttr = rewriter.getI32IntegerAttr(1);
    auto defaultValues =
        std::make_tuple(queries, keys, values, numHeadsQAttr, numHeadsKVAttr);

    FailureOr<GQAShape> shapeQ = getGQAShape(queries, true);
    if (failed(shapeQ))
      return defaultValues;
    int64_t batchQ = shapeQ->batch;
    int64_t numHeadsQ = shapeQ->numHeads;

    FailureOr<GQAShape> shapeK = getGQAShape(keys, false);
    if (failed(shapeK))
      return defaultValues;
    int64_t batchK = shapeK->batch;
    int64_t numHeadsK = shapeK->numHeads;

    FailureOr<GQAShape> shapeV = getGQAShape(values, false);
    if (failed(shapeV))
      return defaultValues;
    int64_t batchV = shapeV->batch;
    int64_t numHeadsV = shapeV->numHeads;

    // batch must be equal for all tensors
    if (batchQ != batchK || batchQ != batchV)
      return defaultValues;

    // num heads of K and V must be equal
    if (numHeadsK != numHeadsV)
      return defaultValues;

    // numHeadsQ must be divisible by numHeadsKV
    if (numHeadsQ % numHeadsK != 0)
      return defaultValues;

    int64_t expectedRepeat = numHeadsQ / numHeadsK;
    // check we are doing the expected broadcast for K and V
    LogicalResult kCorrect = checkBroadcastGQA(keys, expectedRepeat);
    LogicalResult vCorrect = checkBroadcastGQA(values, expectedRepeat);
    if (failed(kCorrect) || failed(vCorrect))
      return defaultValues;

    // Q, K and V have to be split the same way
    int64_t splitKV = shapeQ->splitKV;
    if (shapeK->splitKV != splitKV || shapeV->splitKV != splitKV)
      return defaultValues;
    // GQA + splitKV only if DetectFlashDecoding will fire (see above)
    if (splitKV > 1 && !splitKVWillBeRemoved(queries, splitKV, hasLse)) {
      LLVM_DEBUG(llvm::dbgs() << "splitKV=" << splitKV
                              << " but DetectFlashDecoding won't fire, "
                                 "skipping GQA\n");
      return defaultValues;
    }

    // update keys and values (slicing the repeats)
    auto maybeKeys = sliceTensorGQA(rewriter, keys, batchK, numHeadsK,
                                    expectedRepeat, splitKV);
    auto maybeValues = sliceTensorGQA(rewriter, values, batchV, numHeadsV,
                                      expectedRepeat, splitKV);
    if (failed(maybeKeys) || failed(maybeValues))
      return defaultValues;

    keys = maybeKeys.value();
    values = maybeValues.value();

    numHeadsQAttr = rewriter.getI32IntegerAttr(numHeadsQ);
    numHeadsKVAttr = rewriter.getI32IntegerAttr(numHeadsK);
    LLVM_DEBUG(llvm::dbgs() << "Found GQA pattern, numHeadsQ=" << numHeadsQ
                            << " numHeadsKV=" << numHeadsK
                            << " splitKV=" << splitKV << "\n");
    return std::make_tuple(queries, keys, values, numHeadsQAttr,
                           numHeadsKVAttr);
  }

  FailureOr<AttentionMatcherValues> match(tosa::MatMulOp op) const {
    Value softmaxOutput = op.getA();
    DenseSet<StringRef> expandAndCollapse{
        tensor::CollapseShapeOp::getOperationName(),
        tensor::ExpandShapeOp::getOperationName()};

    // check if the softmax is done in different precision compared to GEMMs
    Type softmaxType =
        cast<ShapedType>(softmaxOutput.getType()).getElementType();
    auto maybesoftmaxOutputCastOp =
        getDefiningOpSkipping<tosa::CastOp>(softmaxOutput, expandAndCollapse);
    if (succeeded(maybesoftmaxOutputCastOp)) {
      softmaxOutput = maybesoftmaxOutputCastOp.value().getInput();
      if (succeeded(getDefiningOpSkipping<tosa::CastOp>(softmaxOutput,
                                                        expandAndCollapse))) {
        LLVM_DEBUG(llvm::dbgs()
                   << "softmax output has multiple casts. rocMLIR only allows "
                      "one cast between softmax and gemm2\n");
        return failure();
      }
      softmaxType = cast<ShapedType>(softmaxOutput.getType()).getElementType();
    }

    // pattern match for softmax operation
    FailureOr<SoftmaxMatcherValues> softmaxMatcherResults =
        maybeSoftmax(softmaxOutput);

    if (failed(softmaxMatcherResults))
      return failure();
    SoftmaxMatcherValues softmaxMatcherValues = softmaxMatcherResults.value();

    Value softmaxInput = softmaxMatcherValues.softmaxInput;
    bool hasReduceOp = softmaxMatcherValues.hasReduceOp;
    Operation *sub = softmaxMatcherValues.subOp;
    Operation *rmax = softmaxMatcherValues.reduceMaxOp;
    Operation *rsum = softmaxMatcherValues.reduceSumOp;
    Value lse;
    if (hasReduceOp) {
      lse = getLSE(rsum, rmax);
    } else {
      // if there is no reduce op, then we have seq_len=1 and lse is either
      // sub(x, x) + x or log(exp(sub(x, x))) + x
      lse = getLSESeqLen1(cast<tosa::SubOp>(sub));
    }
    // lse has three, four, or five dimensions depending on the attention type:
    // - Rank 5: [batch, heads, splitKV, seq_q, 1]
    // - Rank 4: [batch, heads, seq_q, 1]
    // - Rank 3: [batch*heads, seq_q, 1]
    if (lse) {
      auto type = cast<ShapedType>(lse.getType());
      if (type.getRank() != 5 && type.getRank() != 4 && type.getRank() != 3)
        return failure();
      // last dimension must be 1
      if (type.getDimSize(type.getRank() - 1) != 1)
        return failure();
    }

    // Detect last-valid-index, sliding-window, or prefix-causal masks.
    // Note that non KV-Cache fusions might have tosa.select
    // so, if the checks fail, we just keep going
    Value kvCacheInput, lastKVIndex, prefixOffset;
    std::optional<int64_t> lookBack;
    std::optional<int32_t> lastKVClipMin, lastKVClipMax;
    //
    // A visible KV split (softmax input [batch, heads, splitKV, seq_q, chunk])
    // may or may not be removed by DetectFlashDecoding, and that is not known
    // here. Peeling a bound is only correct if the split is removed (the kernel
    // compares a peeled bound with chunk-local indices otherwise). So:
    //  - the plain KV-cache bound (and a select-based causal mask below it) is
    //    peeled tentatively: its selects are kept in the body and marked, and
    //    DetectFlashDecoding removes them if it removes the split, or clears
    //    the peel if it does not;
    //  - any other mask (prefix, look-back, clip) is peeled only if the Q-side
    //    prediction says the split is removed, and otherwise stays elementwise.
    bool splitVisible = hasVisibleSplitKV(softmaxInput);
    bool splitRemoved = splitVisible && splitWillBeRemoved(softmaxInput, lse);
    bool keepMaskElementwise = splitVisible && !splitRemoved;
    tosa::SelectOp kvMaskSelect, causalMaskSelect;
    FailureOr<CausalMaskMatch> tentativeCausal = failure();
    bool tentativePeel = false;
    FailureOr<AttentionMaskResult> maybeMask = getAttentionMask(softmaxInput);
    if (succeeded(maybeMask)) {
      auto mask = maybeMask.value();
      bool plainLastValid = mask.lastKVIndex && mask.lastKVSelect &&
                            !mask.lookBack && !mask.prefixOffset &&
                            !mask.lastKVClipMin && !mask.lastKVClipMax;
      // A causal mask below the KV select can be tentative only if it is
      // select-based (getCausalFromSelect); the add-based form is not marked.
      FailureOr<CausalMaskMatch> innerCausal = getCausal(mask.inputToContinue);
      bool innerCausalSelectBased =
          succeeded(innerCausal) &&
          succeeded(getCausalFromSelect(mask.inputToContinue));
      if (splitVisible && plainLastValid &&
          (failed(innerCausal) || innerCausalSelectBased)) {
        // Exact path: peel tentatively; DetectFlashDecoding decides.
        tentativePeel = true;
        kvCacheInput = softmaxInput;
        lastKVIndex = mask.lastKVIndex;
        kvMaskSelect = mask.lastKVSelect;
        if (innerCausalSelectBased) {
          tentativeCausal = innerCausal;
          causalMaskSelect =
              getSelectWithNegInf(mask.inputToContinue).value().first;
        }
      } else if (keepMaskElementwise) {
        kvCacheInput = softmaxInput;
      } else {
        kvCacheInput = mask.inputToContinue;
        lastKVIndex = mask.lastKVIndex;
        prefixOffset = mask.prefixOffset;
        lookBack = mask.lookBack;
        lastKVClipMin = mask.lastKVClipMin;
        lastKVClipMax = mask.lastKVClipMax;
      }
    } else {
      kvCacheInput = softmaxInput;
    }

    // lastValidKVIndex and prefixOffset need one or two dimensions.
    auto hasInvalidRank = [](Value v, StringRef name) {
      if (v && cast<ShapedType>(v.getType()).getRank() > 2) {
        LLVM_DEBUG(llvm::dbgs() << name << " has more than 2 dimensions\n");
        return true;
      }
      return false;
    };
    if (hasInvalidRank(lastKVIndex, "lastValidKVIndex") ||
        hasInvalidRank(prefixOffset, "prefixOffset"))
      return failure();

    // Try standard causal detection if not prefix causal. A banded mask comes
    // back with a non-zero lookBack; 0 means the full triangle.
    FailureOr<CausalMaskMatch> causal = FailureOr<CausalMaskMatch>(failure());
    if (tentativePeel)
      causal = tentativeCausal;
    else if (!keepMaskElementwise)
      causal = getCausal(kvCacheInput);
    bool isCausal = succeeded(causal) || prefixOffset;
    // Use causal input if standard causal, otherwise use kvCacheInput
    // (which is also set for prefix causal pattern). A tentative peel keeps the
    // whole chain in the body, so the causal select is marked, not skipped.
    Value causalMaskInput =
        (succeeded(causal) && !prefixOffset && !tentativePeel) ? causal->scores
                                                               : kvCacheInput;

    OpBuilder b{op};
    ElementwiseRegionFinder<tosa::MatMulOp> preSoftmaxElementwiseFinder;
    preSoftmaxElementwiseFinder.visit(causalMaskInput);
    FailureOr<tosa::MatMulOp> maybeFirstMatMul =
        preSoftmaxElementwiseFinder.getFirstGemmBasedOp();
    if (failed(maybeFirstMatMul)) {
      LLVM_DEBUG(llvm::dbgs() << "first matmul not found\n");
      return failure();
    }

    TypedValue<TensorType> matC = maybeFirstMatMul.value().getOutput();
    ArrayRef<int64_t> shapeC = matC.getType().getShape();

    // The kernel reads lastValidKVIndex and prefixOffset once per attention
    // group, so a shared or per-batch value must broadcast evenly across the
    // groups and a per-group value must already match them. Reject anything
    // else here, since the rewrite cannot fail once it starts.
    int64_t gemmG = shapeC.size() == 3 ? shapeC[0] : 1;
    auto hasInvalidBatch = [&](Value v, StringRef name) {
      if (!v)
        return false;
      ArrayRef<int64_t> shape = cast<ShapedType>(v.getType()).getShape();
      bool valid = false;
      if (shape.size() == 1 || (shape.size() == 2 && shape[1] == 1)) {
        valid = shape[0] > 0 && gemmG % shape[0] == 0;
        // Reconstructing the per-group broadcast is only implemented for
        // plain block arguments, but the mask matchers can hand back a
        // derived value here (e.g. the prefix offset resolved up to a
        // tosa.transpose of the block argument).
        if (shape[0] != gemmG)
          valid &= isa<BlockArgument>(v);
      } else if (shape.size() == 2) {
        valid = shape[0] * shape[1] == gemmG;
      }
      if (!valid) {
        LLVM_DEBUG(llvm::dbgs() << name << " does not broadcast across the "
                                << gemmG << " attention groups\n");
        return true;
      }
      return false;
    };
    if (hasInvalidBatch(lastKVIndex, "lastValidKVIndex") ||
        hasInvalidBatch(prefixOffset, "prefixOffset"))
      return failure();

    bool isDotProduct = *(std::prev(shapeC.end(), 1)) == 1;
    isDotProduct &= *(std::prev(shapeC.end(), 2)) == 1;

    LLVM_DEBUG(llvm::dbgs()
               << "first matmul = " << maybeFirstMatMul.value() << "\n");
    LLVM_DEBUG(llvm::dbgs() << "hasReduceOp = " << hasReduceOp << "\n");
    LLVM_DEBUG(llvm::dbgs() << "isKVCache: " << (bool)lastKVIndex << "\n");
    LLVM_DEBUG(llvm::dbgs() << "isCausal = " << isCausal << "\n");
    LLVM_DEBUG(llvm::dbgs()
               << "isPrefixCausal = " << (bool)prefixOffset << "\n");
    if (isDotProduct && hasReduceOp)
      return failure();
    if (!isDotProduct && !hasReduceOp)
      return failure();

    // if softmax is done in different precision than GEMMs then there must be
    // cast operation on one of the uses of first GEMM
    if (succeeded(maybesoftmaxOutputCastOp)) {
      FailureOr<Type> softmaxInputCast = getSoftmaxType(matC, softmaxInput);
      if (failed(softmaxInputCast)) {
        LLVM_DEBUG(llvm::dbgs() << "softmax input cast not found\n");
        return failure();
      }
      if (softmaxInputCast.value() != softmaxType) {
        LLVM_DEBUG(
            llvm::dbgs()
            << "softmax type on input cast and output cast does not match\n");
        return failure();
      }
    }

    // populate struct to aggregate attention matcher values and pass it to
    // rewriter
    AttentionMatcherValues matched;
    matched.isCausal = isCausal;
    // Only a genuine band survives here: getCausal reports 0 for the full
    // triangle, and prefix causal owns the upper bound itself.
    matched.causalLookBack =
        (succeeded(causal) && !prefixOffset) ? causal->lookBack : 0;
    matched.prefixOffset = prefixOffset;
    matched.softmaxType = softmaxType;
    matched.softmaxValues = softmaxMatcherValues;
    matched.lse = lse;
    matched.causalMaskInput = causalMaskInput;
    matched.lastKVIndex = lastKVIndex;
    matched.kvMaskSelect = kvMaskSelect;
    matched.causalMaskSelect = causalMaskSelect;
    matched.tentativePeel = tentativePeel;
    matched.gemmG = gemmG;
    matched.lookBack = lookBack;
    matched.lastKVClipMin = lastKVClipMin;
    matched.lastKVClipMax = lastKVClipMax;
    matched.preSoftmaxElementwiseFinder = preSoftmaxElementwiseFinder;
    return matched;
  }

  void rewrite(tosa::MatMulOp op, const AttentionMatcherValues &matched,
               PatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    auto outputType = cast<RankedTensorType>(op.getType());
    RankedTensorType lseType;
    Value lse = matched.lse;
    Value lseOrig;
    SmallVector<ReassociationIndices> reassocIndicesLSE;

    if (lse) {
      // rock.attention expects lse to have the shape = {B, SEQ_LEN_Q}
      // Collapse all leading dimensions into one, and last two dimensions
      // into another
      // Rank 5: [batch, heads, splitKV, seq_q, 1] ->
      //         [batch*heads*splitKV, seq_q]
      // Rank 4: [batch, heads, seq_q, 1] -> [batch*heads, seq_q]
      // Rank 3: [batch*heads, seq_q, 1] -> [batch*heads, seq_q]
      int rank = cast<ShapedType>(lse.getType()).getRank();
      ReassociationIndices leadingDims, trailingDims;
      for (int i = 0; i < rank - 2; ++i)
        leadingDims.push_back(i);
      trailingDims = {rank - 2, rank - 1};
      reassocIndicesLSE = {leadingDims, trailingDims};

      lseOrig = lse;
      lse = tensor::CollapseShapeOp::create(rewriter, op.getLoc(), lse,
                                            reassocIndicesLSE);

      lseType = cast<RankedTensorType>(lse.getType());
    }
    ElementwiseRegionFinder<tosa::MatMulOp> preSoftmaxElementwiseFinder =
        matched.preSoftmaxElementwiseFinder;
    SmallVector<Value> elementwiseOtherArgs =
        preSoftmaxElementwiseFinder.getElementwiseArgs();
    // causalMaskInput would be equal to kvCacheInput if there is no causal
    // mask and kvCacheInput would be same as softmaxInput if there is no
    // kv-cache. see match() for details
    Value causalMaskInput = matched.causalMaskInput;
    tosa::MatMulOp firstMatMulOp =
        preSoftmaxElementwiseFinder.getFirstGemmBasedOp().value();
    Value lastKVIndex = matched.lastKVIndex;
    Value prefixOffset = matched.prefixOffset;
    bool isCausal = matched.isCausal;
    TypeAttr softmaxTypeAttr = TypeAttr::get(matched.softmaxType);

    // Helper to broadcast and reshape a block arg tensor to one entry per
    // attention group; match() already checked the shapes are compatible
    // against this same group count.
    int64_t gemmG = matched.gemmG;
    auto prepareBlockArgTensor = [&](Value &val) {
      if (!val)
        return;
      // Broadcast if dimension doesn't match output
      if (cast<ShapedType>(val.getType()).getShape()[0] != gemmG) {
        auto maybeNew = addBroadcastForBlockArg(rewriter, val, gemmG);
        if (succeeded(maybeNew))
          val = maybeNew.value();
      }
      // Reshape {batch, groupsPerBatch} -> {batch * groupsPerBatch}
      int64_t rank = cast<ShapedType>(val.getType()).getRank();
      if (rank == 2) {
        SmallVector<ReassociationIndices> reassocIndices = {{0, 1}};
        val = tensor::CollapseShapeOp::create(rewriter, op.getLoc(), val,
                                              reassocIndices);
      }
      assert(cast<ShapedType>(val.getType()).getShape()[0] == gemmG &&
             "per-group tensor does not match the attention groups");
    };

    prepareBlockArgTensor(lastKVIndex);
    prepareBlockArgTensor(prefixOffset);

    // Preserve clipping that was stripped while identifying the underlying
    // lastValidKVIndex block argument.
    if (lastKVIndex && matched.lastKVClipMin && matched.lastKVClipMax) {
      auto indexTy = cast<RankedTensorType>(lastKVIndex.getType());
      Type elementType = indexTy.getElementType();
      auto clipMinAttr = DenseElementsAttr::get(
          indexTy,
          rewriter.getIntegerAttr(elementType, *matched.lastKVClipMin));
      Value clipMin =
          tosa::ConstOp::create(rewriter, loc, indexTy, clipMinAttr);
      lastKVIndex =
          tosa::MaximumOp::create(rewriter, loc, indexTy, lastKVIndex, clipMin);

      auto clipMaxAttr = DenseElementsAttr::get(
          indexTy,
          rewriter.getIntegerAttr(elementType, *matched.lastKVClipMax));
      Value clipMax =
          tosa::ConstOp::create(rewriter, loc, indexTy, clipMaxAttr);
      lastKVIndex =
          tosa::MinimumOp::create(rewriter, loc, indexTy, lastKVIndex, clipMax);
    }

    UnitAttr causalAttr = isCausal ? rewriter.getUnitAttr() : nullptr;

    // A banded causal mask becomes the causalLookBack attribute, which lets the
    // N-loop skip the key blocks below the band instead of loading them and
    // masking every element. match() already restricted this to a genuine band
    // under plain causal masking, narrow enough for verifyCausalLookBack to
    // accept and to fit in i32, so there is nothing left to reject here.
    assert(matched.causalLookBack >= 0 &&
           matched.causalLookBack <= std::numeric_limits<int32_t>::max() &&
           "match() must bound causalLookBack; rewrite() cannot fail");
    IntegerAttr causalLookBackAttr;
    if (matched.causalLookBack > 0)
      causalLookBackAttr = rewriter.getI32IntegerAttr(
          static_cast<int32_t>(matched.causalLookBack));
    ElementwiseRegionFinder<tosa::MatMulOp> elemwiseRegion =
        matched.preSoftmaxElementwiseFinder;

    IntegerAttr numHeadsQ, numHeadsKV;
    Value queries, keys, values;
    std::tie(queries, keys, values, numHeadsQ, numHeadsKV) =
        getGQAValues(rewriter, firstMatMulOp.getA(), firstMatMulOp.getB(),
                     op.getB(), /*hasLse=*/static_cast<bool>(lse));

    IntegerAttr lookBackAttr;
    if (matched.lookBack)
      lookBackAttr = rewriter.getI32IntegerAttr(*matched.lookBack);

    rock::AttentionOp attnOp = rock::AttentionOp::create(
        rewriter, loc, outputType, lseType, queries, keys, values,
        elementwiseOtherArgs, lastKVIndex, prefixOffset,
        /*numHeadsQ=*/numHeadsQ,
        /*numHeadsKV=*/numHeadsKV,
        /*qTransposed=*/nullptr,
        /*kTransposed=*/nullptr,
        /*vTransposed=*/nullptr,
        /*oTransposed=*/nullptr, causalAttr,
        /*splitKV=*/rewriter.getI32IntegerAttr(1), lookBackAttr,
        causalLookBackAttr, softmaxTypeAttr,
        /*params0=*/nullptr, /*params1=*/nullptr);
    // Tag the peeled KV bound and the select that implements the same mask, so
    // DetectFlashDecoding can keep the bound and drop the select, or drop the
    // bound and keep the select, depending on whether the split is removed.
    // The mark has to be set before the body is cloned below.
    if (matched.tentativePeel) {
      for (tosa::SelectOp select :
           {matched.kvMaskSelect, matched.causalMaskSelect}) {
        if (!select)
          continue;
        rewriter.modifyOpInPlace(select, [&] {
          select->setAttr(rock::kKVMaskSelectAttr, rewriter.getUnitAttr());
        });
      }
      attnOp->setAttr(rock::kTentativeKVPeelAttr, rewriter.getUnitAttr());
      if (matched.causalMaskSelect)
        attnOp->setAttr(rock::kTentativeCausalAttr, rewriter.getUnitAttr());
    }
    Block *preSoftmaxElemwiseBlock = &attnOp.getPreSoftmaxBody().emplaceBlock();
    {
      PatternRewriter::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(preSoftmaxElemwiseBlock);
      elemwiseRegion.rewrite(causalMaskInput, rewriter, preSoftmaxElemwiseBlock,
                             loc);
    }
    tosa::AddOp addOp;
    Value expandedOutLse;
    if (lse) {
      // Reverse the collapse operation
      expandedOutLse = tensor::ExpandShapeOp::create(
          rewriter, op.getLoc(), lseOrig.getType(), attnOp->getResult(1),
          reassocIndicesLSE);

      // collecting AddOp before the first replace
      addOp = lseOrig.getDefiningOp<tosa::AddOp>();

      // all users have to be moved after the expand shape
      moveUsersAfterExpandShape(rewriter, op.getLoc(),
                                expandedOutLse.getDefiningOp(), addOp);
    }
    if (auto attr = op->getAttrOfType<StringAttr>("perf_config"))
      attnOp->setAttr("perf_config", attr);

    rewriter.replaceOp(op, attnOp->getResult(0));
    if (lse) {
      rewriter.replaceOp(addOp, expandedOutLse);
    }
  }

  LogicalResult matchAndRewrite(tosa::MatMulOp op,
                                PatternRewriter &rewriter) const override {
    FailureOr<AttentionMatcherValues> maybeMatch = match(op);
    if (failed(maybeMatch)) {
      return failure();
    }
    rewrite(op, *maybeMatch, rewriter);
    return success();
  }
};

template <typename TosaReduceOp>
typename std::enable_if_t<
    std::is_same<TosaReduceOp, tosa::ReduceSumOp>::value ||
        std::is_same<TosaReduceOp, tosa::ReduceMaxOp>::value,
    LogicalResult> static matchAndRewriteReductions(TosaReduceOp op,
                                                    rock::ReduceMethod rMethod,
                                                    Attribute outputInitVal,
                                                    ConversionPatternRewriter
                                                        &rw) {
  Location loc = op->getLoc();

  int32_t blockSize = 256;
  auto elementCount =
      cast<ShapedType>(op.getInput().getType()).getNumElements();
  int32_t gridSize = (elementCount + blockSize - 1) / blockSize;
  auto numCU = rock::getNumCU(op);
  if (succeeded(numCU)) {
    gridSize = std::min((int32_t)(20 * numCU.value()), gridSize);
  }

  auto rockReduce = rock::ReduceOp::create(
      rw, loc, op.getInput(), rw.getAttr<rock::ReduceMethodAttr>(rMethod),
      rw.getIndexAttr(op.getAxis()));

  func::FuncOp func = op->template getParentOfType<func::FuncOp>();
  SetVector<int64_t> resIndices = traceToRes(op.getOutput(), func);
  if (resIndices.empty())
    return op.emitOpError(
        "can't trace the reduction output to a kernel result");

  for (int64_t resNumber : resIndices) {
    func.setResultAttr(resNumber, rock::PrefillAttr::getMnemonic(),
                       outputInitVal);
  }
  rw.replaceOp(op, rockReduce.getResult());
  return success();
}

class ReduceSumConverter final : public OpConversionPattern<tosa::ReduceSumOp> {
public:
  using OpConversionPattern<tosa::ReduceSumOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(tosa::ReduceSumOp op,
                                tosa::ReduceSumOp::Adaptor adaptor,
                                ConversionPatternRewriter &rw) const final {
    Type elementType =
        cast<ShapedType>(op.getInput().getType()).getElementType();
    Attribute outputInitVal = rw.getZeroAttr(elementType);
    return matchAndRewriteReductions(op, rock::ReduceMethod::Sum, outputInitVal,
                                     rw);
  }
};

class ReduceMaxConverter final : public OpConversionPattern<tosa::ReduceMaxOp> {
public:
  using OpConversionPattern<tosa::ReduceMaxOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(tosa::ReduceMaxOp op,
                                tosa::ReduceMaxOp::Adaptor adaptor,
                                ConversionPatternRewriter &rw) const final {
    Type elementType =
        cast<ShapedType>(op.getInput().getType()).getElementType();
    Attribute outputInitVal;
    if (elementType.isF32()) {
      outputInitVal = rw.getFloatAttr(
          elementType, APFloat::getInf(APFloat::IEEEsingle(), true));
    } else {
      return rw.notifyMatchFailure(op, "We only support F32 reduce-max.");
    }
    return matchAndRewriteReductions(op, rock::ReduceMethod::Max, outputInitVal,
                                     rw);
  }
};

// We identify the dummy pattern tosa.mul with implicit broadcasting
// and rewrite it to be rock.transform broadcast
class MulSplatOneRewritePattern final : public OpRewritePattern<tosa::MulOp> {
public:
  using OpRewritePattern<tosa::MulOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tosa::MulOp op,
                                PatternRewriter &rw) const final {
    Location loc = op.getLoc();
    TypedValue<TensorType> inp1 = op.getInput1();
    TypedValue<TensorType> inp2 = op.getInput2();
    TypedValue<TensorType> out = op.getOutput();

    TypedValue<TensorType> bcastInput;
    if (mlir::rock::isConstantOne(inp1))
      bcastInput = inp2;
    if (mlir::rock::isConstantOne(inp2)) {
      if (bcastInput) {
        return rw.notifyMatchFailure(op, "both inputs are splat ones");
      }
      bcastInput = inp1;
    }
    if (bcastInput) {
      Value bcast =
          rock::insertBroadcast(rw, loc, bcastInput, out.getType().getShape());
      rw.replaceOp(op, bcast);
      return success();
    }
    return rw.notifyMatchFailure(op, "none of the inputs are splat ones");
  }
};

// Insert rock.transform (broadcast) on TOSA elementwise op operands whose
// shapes don't match the result shape.
class ElementwiseBroadcastInserter final : public RewritePattern {
public:
  ElementwiseBroadcastInserter(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    // Only handle TOSA elementwise ops with 2+ operands and a single result.
    if (!isa<tosa::TosaDialect>(op->getDialect()) || !isElementwiseOp(op) ||
        op->getNumOperands() < 2 || op->getNumResults() != 1)
      return failure();

    auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!resultType)
      return failure();

    bool changed = false;
    for (OpOperand &operand : op->getOpOperands()) {
      // tosa.mul's shift operand (operand #2) must stay scalar per TOSA spec.
      if (isa<tosa::MulOp>(op) && operand.getOperandNumber() == 2)
        continue;
      auto operandType = dyn_cast<RankedTensorType>(operand.get().getType());
      if (!operandType)
        continue;
      // Skip if shapes already match.
      if (operandType.getShape() == resultType.getShape())
        continue;
      // Only broadcast same-rank operands (TOSA requires same rank).
      if (operandType.getRank() != resultType.getRank())
        continue;

      Value broadcasted = rock::insertBroadcast(
          rewriter, op->getLoc(), operand.get(), resultType.getShape());
      if (broadcasted != operand.get()) {
        rewriter.modifyOpInPlace(op, [&]() { operand.set(broadcasted); });
        changed = true;
      }
    }
    return success(changed);
  }
};

class ExpandStridesConverter final : public OpRewritePattern<tosa::CustomOp> {
public:
  using OpRewritePattern<tosa::CustomOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tosa::CustomOp op,
                                PatternRewriter &rw) const final {
    if (op.getDomainName() != ROCK_CUSTOMOP_DOMAIN_NAME)
      return rw.notifyMatchFailure(op, "domain isn't rocmlir");
    if (op.getOperatorName() != ROCK_CUSTOMOP_EXPAND_STRIDES)
      return rw.notifyMatchFailure(op, "isn't an expand_strides op");

    Location loc = op.getLoc();
    Value input = op->getOperand(0);
    auto inputType = cast<RankedTensorType>(input.getType());
    auto outputType = cast<RankedTensorType>(op.getResult(0).getType());
    int64_t rank = inputType.getRank();

    SmallVector<StringRef> dimNames;
    SmallVector<StringRef> outDimNames;
    for (int64_t i = 0; i < rank; ++i) {
      dimNames.push_back(
          rw.getStringAttr("dim" + std::to_string(i)).getValue());
      outDimNames.push_back(
          rw.getStringAttr("exp" + std::to_string(i)).getValue());
    }

    rock::BottomUpTMBuilder padBuilder(rw, dimNames, inputType.getShape(), loc);
    for (int64_t i = 0; i < rank; ++i) {
      if (inputType.getDimSize(i) == outputType.getDimSize(i)) {
        padBuilder.passThrough(dimNames[i]);
      } else {
        if (outputType.getDimSize(i) < inputType.getDimSize(i))
          return rw.notifyMatchFailure(op, "output dim " + std::to_string(i) +
                                               " is smaller than input dim");
        int64_t rightPad = outputType.getDimSize(i) - inputType.getDimSize(i);
        padBuilder.pad(outDimNames[i], dimNames[i], /*left=*/0, rightPad);
      }
    }
    rock::TransformMapAttr padAttr = padBuilder.get();
    Value padded = rock::TransformOp::create(rw, loc, input, padAttr);
    rw.replaceOp(op, padded);

    return success();
  }
};

} // namespace

void tosa::populateTosaToRockConversionPatterns(MLIRContext *context,
                                                RewritePatternSet &patterns) {
  patterns.add<ForwardConvConverter<tosa::Conv2DOp>,
               ForwardConvConverter<tosa::Conv3DOp>, BackwardConvConverter,
               MatMulConverter, MatmulTBlockScaledConverter,
               ScaledMatmulConverter, ReduceSumConverter, ReduceMaxConverter>(
      context);
}

void tosa::populateTosaToRockAttentionConversionPatterns(
    MLIRContext *context, RewritePatternSet &patterns) {
  patterns.add<AttentionRewritePattern>(context);
}

void tosa::populateTosaToRockGemmGemmConversionPatterns(
    MLIRContext *context, RewritePatternSet &patterns) {
  patterns.add<GemmElementwiseGemmRewritePattern>(context);
}

void tosa::populateTosaToRockConvGemmConversionPatterns(
    MLIRContext *context, RewritePatternSet &patterns) {
  patterns.add<ConvElementwiseGemmRewritePattern>(context);
}

void tosa::populateTosaToRockTensorConversionPatterns(
    MLIRContext *context, RewritePatternSet &patterns) {
  patterns.add<TransposeRewritePattern, CollapseExpandRewritePattern,
               MulSplatOneRewritePattern, ElementwiseBroadcastInserter,
               ExpandStridesConverter>(context);
}
