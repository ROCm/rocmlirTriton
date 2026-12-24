//===- LowerNonGemmToBlockwise.cpp - Tile a standalone nongemm kernel ---===//
//
// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//
//
// Tiles a standalone nongemm kernel: a graph of views and elementwise ops,
// optionally ending in a single `rock.reduce`. Each workgroup's share of the
// work becomes a `rock.load_marker` per leaf input and a `rock.store_marker`
// on the way out, with a `rock.blockwise_reduce` in between when there is a
// reduction; `rock-to-ttir` turns those into `tt.load`, `tt.store` and
// `tt.reduce`.
//
// Both kinds of kernel are tiled over the same canonical `M x N` view:
//
//   with a reduce:  M rows of the reduced tensor by the reduced extent N
//   without one:    1 x (total elements), or rows of the length that makes
//                   a transposed input contiguous down a column
//
// and the same schedule, `rock.nongemm_params`, which is the whole of it:
// `tritongpu-coalesce` derives the blocked layout of the load from the tile,
// and that layout is what decides whether a `tt.reduce` combines in
// registers, across the lanes of a wave, or through LDS.
//
// The one structural difference is where the index of a chunk of N comes
// from. A reduction has to accumulate its chunks in one workgroup to keep a
// single writer per output row, so chunks become an `scf.for`. A map has no
// such tie, so its chunks go to the grid and there is no loop.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Rock/IR/AmdArchDb.h"
#include "mlir/Dialect/Rock/IR/GetRockInfo.h"
#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/Dialect/Rock/IR/TransformMapBuilder.h"
#include "mlir/Dialect/Rock/Passes.h"
#include "mlir/Dialect/Rock/utility/loweringUtils.h"
#include "mlir/Dialect/Rock/utility/transformMapUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"

#include "NonGemmUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace rock {
#define GEN_PASS_DEF_ROCKLOWERNONGEMMTOBLOCKWISEPASS
#include "mlir/Dialect/Rock/Passes.h.inc"
} // namespace rock
} // namespace mlir

using namespace mlir;
using namespace mlir::rock;

namespace {

struct RockLowerNonGemmToBlockwisePass
    : public rock::impl::RockLowerNonGemmToBlockwisePassBase<
          RockLowerNonGemmToBlockwisePass> {
  using rock::impl::RockLowerNonGemmToBlockwisePassBase<
      RockLowerNonGemmToBlockwisePass>::RockLowerNonGemmToBlockwisePassBase;
  void runOnOperation() override;

private:
  /// The schedule to tile with, over a canonical `numRows x numCols` view.
  /// Fills `rock.nongemm_params` in when the function does not carry one, and
  /// validates rather than overrides one that it does.
  FailureOr<NonGemmParamsAttr> resolveParams(func::FuncOp func,
                                             Operation *errorOp, bool hasReduce,
                                             Type elemType, int64_t numRows,
                                             int64_t numCols);
  /// Tile a kernel that ends in `reduceOp`, gridding over rows and walking the
  /// reduced axis in a loop.
  LogicalResult lowerReduce(func::FuncOp func, ReduceOp reduceOp,
                            StoreOp storeOp);
  /// Tile a kernel that is a pure map, gridding over the flattened elements
  /// or, when an input is read through a transpose, over rows of them.
  /// One grid, sized by the largest output, serves every store.
  LogicalResult lowerMap(func::FuncOp func, ArrayRef<StoreOp> stores);

  /// Lanes per wave, from the `arch` option or from the kernel's `rock.arch`.
  int64_t waveSize = 0;
  /// Last-level cache bytes for the same arch, which decides whether a 2-D
  /// map is big enough for the grouped grid walk to pay.
  int64_t lastLevelCacheSize = 0;
  /// DRAM channel-interleave window in bytes for the same arch, which sets the
  /// stride-conflict threshold and target contiguous run length.
  int64_t dramInterleaveBytes = 0;
};

/// Names `d0 .. d(rank-1)`, kept alive by the caller for the builders that
/// take `StringRef`s.
struct DimNames {
  SmallVector<SmallString<4>> storage;
  SmallVector<StringRef> names;

  explicit DimNames(int64_t rank) : storage(rank) {
    names.reserve(rank);
    for (int64_t i = 0; i < rank; ++i) {
      storage[i] = ("d" + Twine(i)).str();
      names.push_back(storage[i]);
    }
  }
};

} // namespace

/// Place `b` so that a view built on `v` dominates every use of `v`. A view of
/// a block argument goes after `anchor`, the `tt.get_program_id` the tile
/// markers need, since inserting at the top of the block would put the view
/// before it.
static void setInsertionPointForViewOf(OpBuilder &b, Value v,
                                       Operation *anchor) {
  if (Operation *defOp = v.getDefiningOp())
    b.setInsertionPointAfter(defOp);
  else
    b.setInsertionPointAfter(anchor);
}

/// View `v`, of rank >= 1, as a 2-D `rows x cols` tensor by merging its last
/// `numColDims` dimensions into the columns and every leading one into the
/// rows. A rank-1 input gains a unit row dimension instead, since there is
/// nothing to merge.
static Value viewAs2D(OpBuilder &b, Location loc, Value v, Operation *anchor,
                      int64_t numColDims = 1) {
  auto vType = cast<RankedTensorType>(v.getType());
  int64_t rank = vType.getRank();

  OpBuilder::InsertionGuard guard(b);
  setInsertionPointForViewOf(b, v, anchor);

  DimNames dims(rank);
  ArrayRef<StringRef> rowDims = ArrayRef(dims.names).drop_back(numColDims);
  ArrayRef<StringRef> colDims = ArrayRef(dims.names).take_back(numColDims);
  BottomUpTMBuilder builder(b, dims.names, vType.getShape(), loc);
  if (rowDims.empty())
    builder.addDim("row", 0, 1);
  else if (rowDims.size() > 1)
    builder.merge("row", 0, rowDims);
  if (colDims.size() > 1)
    builder.merge("col", 1, colDims);
  // A side that is a single dimension passes through. A `Merge` of it would
  // be a degenerate one, which the pointer-arith expansion does not accept.
  SmallVector<StringRef, 2> outNames, inNames;
  SmallVector<uint32_t, 2> outDims;
  if (rowDims.size() == 1) {
    outNames.push_back("row");
    outDims.push_back(0);
    inNames.push_back(rowDims.front());
  }
  if (colDims.size() == 1) {
    outNames.push_back("col");
    outDims.push_back(1);
    inNames.push_back(colDims.front());
  }
  if (!outNames.empty())
    builder.passThrough(outNames, outDims, inNames);
  return TransformOp::create(b, loc, v, builder.get());
}

/// Pad a 2-D `v` out to `paddedRows x paddedCols`. The padded lanes read as
/// the identity of the reduction (`PreserveMaskedLoadSemantics` fills a masked
/// load feeding a sum with zero) and are masked off on the store side, so the
/// padding costs correctness nothing.
static Value padTo(OpBuilder &b, Location loc, Value v, int64_t paddedRows,
                   int64_t paddedCols, Operation *anchor) {
  auto vType = cast<RankedTensorType>(v.getType());
  int64_t rows = vType.getDimSize(0), cols = vType.getDimSize(1);
  if (rows == paddedRows && cols == paddedCols)
    return v;

  OpBuilder::InsertionGuard guard(b);
  setInsertionPointForViewOf(b, v, anchor);

  BottomUpTMBuilder builder(b, {"row", "col"}, vType.getShape(), loc);
  builder.pad({"row", "col"}, {0, paddedRows - rows, 0, paddedCols - cols});
  return TransformOp::create(b, loc, v, builder.get());
}

/// View a rank-`r` store destination as the flat list of outputs it is, then
/// pad it out to the rows the grid covers.
static Value viewDestAsPaddedRows(OpBuilder &b, Location loc, Value dest,
                                  int64_t paddedRows, Operation *anchor) {
  auto destType = cast<RankedTensorType>(dest.getType());
  int64_t rank = destType.getRank();

  OpBuilder::InsertionGuard guard(b);
  setInsertionPointForViewOf(b, dest, anchor);

  Value flat = dest;
  if (rank > 1) {
    DimNames dims(rank);
    BottomUpTMBuilder merger(b, dims.names, destType.getShape(), loc);
    merger.merge("row", 0, dims.names);
    flat = TransformOp::create(b, loc, dest, merger.get());
  }

  int64_t rows = cast<RankedTensorType>(flat.getType()).getDimSize(0);
  if (rows == paddedRows)
    return flat;
  BottomUpTMBuilder padder(b, {"row"}, {rows}, loc);
  padder.pad("row_padded", "row", 0, paddedRows - rows);
  return TransformOp::create(b, loc, flat, padder.get());
}

/// Merge `v` to 1-D then pad it out to `paddedSize`, the flat space a map
/// kernel's grid covers. The padded lanes are masked off on both sides, so
/// what they read does not matter.
static Value flattenAndPad(OpBuilder &b, Location loc, Value v,
                           int64_t paddedSize, Operation *anchor) {
  auto vType = cast<RankedTensorType>(v.getType());

  OpBuilder::InsertionGuard guard(b);
  setInsertionPointForViewOf(b, v, anchor);

  Value flat = v;
  if (vType.getRank() > 1) {
    DimNames dims(vType.getRank());
    BottomUpTMBuilder merger(b, dims.names, vType.getShape(), loc);
    merger.merge("flat", 0, dims.names);
    flat = TransformOp::create(b, loc, v, merger.get());
  }

  int64_t numElems = cast<RankedTensorType>(flat.getType()).getDimSize(0);
  if (numElems == paddedSize)
    return flat;
  BottomUpTMBuilder padder(b, {"flat"}, {numElems}, loc);
  padder.pad("padded", "flat", 0, paddedSize - numElems);
  return TransformOp::create(b, loc, flat, padder.get());
}

/// The view from a workgroup's tile coordinates to the padded flat space of a
/// map kernel. There is no loop here: a map's chunks are independent, so the
/// chunk index is the workgroup id itself.
static ArrayAttr buildFlatTileView(OpBuilder &b, Location loc, int64_t gridSize,
                                   int64_t tileSize) {
  TopDownTMBuilder builder(b, {"bid", "tile_elem"}, {gridSize, tileSize}, loc);
  builder.unmerge("elem", 0, {"bid", "tile_elem"}, {gridSize, tileSize});
  return b.getArrayAttr({builder.get()});
}

/// View `flat`, a flat input or destination of a map, as rows of `numCols`
/// elements.
static Value viewAsRows(OpBuilder &b, Location loc, Value flat, int64_t numCols,
                        Operation *anchor) {
  // When `flat` is the `Merge` of a shaped value whose trailing dimensions
  // make up a row, group the dimensions of that value instead. Splitting what
  // was only just merged would leave a division in every index, which hides
  // the contiguity of the pointer from `tritongpu-coalesce`.
  auto flattenOp = flat.getDefiningOp<TransformOp>();
  if (flattenOp && flattenOp.getTransform().getOps().size() == 1 &&
      flattenOp.getTransform().getOps().front().getType() ==
          TransformType::Merge) {
    Value shaped = flattenOp.getInput();
    ArrayRef<int64_t> shape =
        cast<RankedTensorType>(shaped.getType()).getShape();
    int64_t numColDims = 0, cols = 1;
    while (cols < numCols && numColDims < static_cast<int64_t>(shape.size()))
      cols *= shape[shape.size() - ++numColDims];
    if (cols == numCols)
      return viewAs2D(b, loc, shaped, anchor, numColDims);
  }

  // A smaller output, or an input of one, need not hold whole rows.
  int64_t numElems = cast<RankedTensorType>(flat.getType()).getDimSize(0);
  int64_t numRows = llvm::divideCeil(numElems, numCols);
  flat = flattenAndPad(b, loc, flat, numRows * numCols, anchor);

  OpBuilder::InsertionGuard guard(b);
  setInsertionPointForViewOf(b, flat, anchor);

  BottomUpTMBuilder builder(b, {"flat"}, {numRows * numCols}, loc);
  builder.unmerge({"row", "col"}, {0, 1}, "flat", {numRows, numCols});
  return TransformOp::create(b, loc, flat, builder.get());
}

/// The view from a workgroup's tile coordinates to the padded rows of a map
/// kernel tiled in 2-D. The grid covers both axes, so the workgroup id splits
/// into a block of rows and a block of columns.
///
/// With `group > 1` consecutive workgroups walk `group` row blocks of one
/// column block before the next column block, rather than along a row of
/// blocks, so the tiles in flight read longer runs of the transposed input.
static ArrayAttr buildGridTileView(OpBuilder &b, Location loc,
                                   int64_t rowBlocks, int64_t colBlocks,
                                   int64_t rowsPerBlock, int64_t colsPerBlock,
                                   int64_t group) {
  if (group > 1) {
    assert(rowBlocks % group == 0 && "a group must tile the row blocks");
    int64_t numGroups = rowBlocks / group;
    TopDownTMBuilder split(b, {"bid", "row_iter", "col_iter"},
                           {rowBlocks * colBlocks, rowsPerBlock, colsPerBlock},
                           loc);
    split.merge({"group", "col_block", "row_in_group"}, {0, 1, 2}, "bid",
                {numGroups, colBlocks, group});
    split.passThrough({"row_iter", "col_iter"}, {3, 4},
                      {"row_iter", "col_iter"});
    TransformMapAttr splitAttr = split.get();

    TopDownTMBuilder join = TopDownTMBuilder::below(split, splitAttr);
    join.unmerge("row", 0, {"group", "row_in_group", "row_iter"},
                 {numGroups, group, rowsPerBlock});
    join.unmerge("col", 1, {"col_block", "col_iter"},
                 {colBlocks, colsPerBlock});
    return b.getArrayAttr({splitAttr, join.get()});
  }

  TopDownTMBuilder split(b, {"bid", "row_iter", "col_iter"},
                         {rowBlocks * colBlocks, rowsPerBlock, colsPerBlock},
                         loc);
  split.merge({"row_block", "col_block"}, {0, 1}, "bid",
              {rowBlocks, colBlocks});
  split.passThrough({"row_iter", "col_iter"}, {2, 3}, {"row_iter", "col_iter"});
  TransformMapAttr splitAttr = split.get();

  TopDownTMBuilder join = TopDownTMBuilder::below(split, splitAttr);
  join.unmerge("row", 0, {"row_block", "row_iter"}, {rowBlocks, rowsPerBlock});
  join.unmerge("col", 1, {"col_block", "col_iter"}, {colBlocks, colsPerBlock});
  return b.getArrayAttr({splitAttr, join.get()});
}

/// The view from a workgroup's tile coordinates to the padded 2-D input.
/// When the reduction is cut into `numIters` chunks, the iteration number
/// joins the workgroup id as a second index, supplied by the loop.
static ArrayAttr buildInputTileView(OpBuilder &b, Location loc,
                                    int64_t gridSize, int64_t numIters,
                                    int64_t rowsPerBlock,
                                    int64_t colsPerBlock) {
  SmallVector<StringRef> upperNames{"bid"};
  SmallVector<int64_t> upperBounds{gridSize};
  if (numIters > 1) {
    upperNames.push_back("iter");
    upperBounds.push_back(numIters);
  }
  upperNames.append({"row_iter", "col_iter"});
  upperBounds.append({rowsPerBlock, colsPerBlock});

  TopDownTMBuilder builder(b, upperNames, upperBounds, loc);
  builder.unmerge("row", 0, {"bid", "row_iter"}, {gridSize, rowsPerBlock});
  if (numIters > 1)
    builder.unmerge("col", 1, {"iter", "col_iter"}, {numIters, colsPerBlock});
  else
    builder.passThrough({"col"}, {1}, {"col_iter"});
  return b.getArrayAttr({builder.get()});
}

/// The view from a workgroup's output coordinates to the padded output rows.
static ArrayAttr buildOutputTileView(OpBuilder &b, Location loc,
                                     int64_t gridSize, int64_t rowsPerBlock) {
  TopDownTMBuilder builder(b, {"bid", "row_iter"}, {gridSize, rowsPerBlock},
                           loc);
  builder.unmerge("row", 0, {"bid", "row_iter"}, {gridSize, rowsPerBlock});
  return b.getArrayAttr({builder.get()});
}

/// Walk back from `root` through the fusion ops feeding it and collect the
/// top of each input's transform chain, which is what becomes a
/// `rock.load_marker`, along with the fusion ops themselves, which the loop
/// form has to move into the loop body.
static LogicalResult collectInputs(Value root, Operation *errorOp,
                                   llvm::SetVector<Value> &leaves,
                                   llvm::SetVector<Operation *> &chain) {
  SmallVector<Value> worklist{root};
  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (!seen.insert(current).second)
      continue;
    Operation *def = current.getDefiningOp();
    // A block argument, a view of one, or a constant is a leaf: the load
    // lowering traces the rest of the chain itself.
    if (!def || isa<TransformOp>(def) || isa<arith::ConstantOp>(def)) {
      leaves.insert(current);
      continue;
    }
    if (isFusionOp(def)) {
      chain.insert(def);
      worklist.append(def->getOperands().begin(), def->getOperands().end());
      continue;
    }
    return errorOp->emitError(
               "unsupported op in a nongemm kernel; expected only elementwise "
               "ops and views, got: ")
           << def->getName();
  }
  // The walk runs backwards from the root, so put the ops back into
  // program order before anything moves them.
  SmallVector<Operation *> ordered(chain.begin(), chain.end());
  llvm::sort(ordered, [](Operation *lhs, Operation *rhs) {
    return lhs->isBeforeInBlock(rhs);
  });
  chain.clear();
  chain.insert(ordered.begin(), ordered.end());
  return success();
}

/// Reject an input whose last axis is neither the contiguous one nor a
/// broadcast. The reduce axis being last says nothing about the memory
/// layout, and `tritongpu-coalesce` derives the blocked layout from the
/// pointer's contiguity, not from our axis numbering: were the last axis
/// strided, the tile shape chosen here would be exactly backwards.
///
/// Kernel arguments are flat by the time they get here, so the composed chain
/// maps the view's coordinates to a single buffer offset, and "contiguous" is
/// simply that stepping the last coordinate by one steps the offset by one. A
/// step of zero is a broadcast along the reduced axis, which is uniform
/// rather than strided and so is allowed as well.
static LogicalResult checkLastAxisIsContiguous(Value leaf, Operation *errorOp) {
  SmallVector<TransformMapAttr> transforms;
  auto [underlying, _] = untransform(leaf, transforms);
  if (!isa<BlockArgument>(underlying) &&
      !matchPattern(underlying, m_Constant()))
    return errorOp->emitError(
        "reduction input does not trace back to a kernel argument");
  // An untransformed input is the buffer itself, so it is contiguous.
  if (transforms.empty())
    return success();

  auto leafType = cast<RankedTensorType>(leaf.getType());
  int64_t rank = leafType.getRank();
  // A unit last axis has no second element to be contiguous with.
  if (leafType.getDimSize(rank - 1) < 2)
    return success();

  AffineMap composed = composeTransforms(transforms);
  if (composed.getNumResults() != 1)
    return errorOp->emitError(
               "expected the reduction input to view a flat kernel argument, "
               "but its transform chain ends in ")
           << composed.getNumResults() << " dimensions";

  MLIRContext *ctx = errorOp->getContext();
  auto offsetAt = [&](int64_t lastCoord) -> std::optional<int64_t> {
    SmallVector<Attribute> coords(rank,
                                  IntegerAttr::get(IndexType::get(ctx), 0));
    coords[rank - 1] = IntegerAttr::get(IndexType::get(ctx), lastCoord);
    SmallVector<Attribute> results;
    if (failed(composed.constantFold(coords, results)) || results.size() != 1)
      return std::nullopt;
    auto intAttr = dyn_cast<IntegerAttr>(results[0]);
    if (!intAttr)
      return std::nullopt;
    return intAttr.getInt();
  };

  std::optional<int64_t> first = offsetAt(0), second = offsetAt(1);
  if (!first || !second)
    return errorOp->emitError(
        "could not establish whether the reduction input is contiguous along "
        "the reduced axis");
  int64_t stride = *second - *first;
  // Stride 0 is a `Broadcast` along the reduced axis, as in the `x - mean`
  // the mean itself was reduced out of. Every lane of a row then reads the
  // same element, which is uniform rather than strided and says nothing about
  // the tile: the shape is decided by whichever inputs do vary along the
  // axis.
  if (stride != 1 && stride != 0)
    return errorOp->emitError("reduction input is strided by ")
           << stride
           << " along the reduced axis; the tile shape this pass picks "
              "assumes that axis is the contiguous one";
  return success();
}

/// Check that `view`, one of the links carrying a reduction result to its
/// store, only reshapes it row-major and never moves an element.
///
/// Those views get dropped, because `rock-lower-stores` wants the store
/// source to be the marker itself, and both sides of the store are
/// re-expressed in one flat space instead. Dropping a view is only sound when
/// the view does nothing: element `i` in row-major order has to stay element
/// `i`.
///
/// The views that normally show up here are not user ops. `rock.reduce` keeps
/// the reduced axis at extent one and `rock-flatten-tosa-func-args` makes the
/// kernel's result rank 1, so the frontend leaves a `Merge` behind to join the
/// two. What this rules out is a view that reorders, such as the
/// `PassThrough` a `tosa.transpose` after the reduction would become: the
/// types would still line up after dropping it, and every output would be
/// written to the wrong address.
///
/// `Merge` and `Unmerge` are row-major by definition, so the test is
/// structural: nothing but those and `PassThrough` may appear, and reading
/// the transforms in order of their upper dimensions must walk the lower
/// dimensions in order too. A permutation shows up as `PassThrough` whose
/// lower dimensions are out of order, padding or broadcasting as a transform
/// type that is not on the list.
static LogicalResult checkViewIsRowMajorReshape(TransformOp view,
                                                Operation *errorOp) {
  SmallVector<std::pair<uint32_t, SmallVector<uint32_t>>> byUpperDim;
  for (TransformAttr op : view.getTransform().getOps()) {
    switch (op.getType()) {
    case TransformType::PassThrough:
    case TransformType::Merge:
    case TransformType::Unmerge:
      break;
    default:
      return errorOp->emitError(
                 "the views between the reduction and its rock.store must "
                 "only reshape the result, but one of them is a ")
             << stringifyEnum(op.getType());
    }
    // A `PassThrough` carries its dimensions pairwise, so each pair stands on
    // its own; `Merge` and `Unmerge` relate one dimension on one side to a run
    // of them on the other.
    if (op.getType() == TransformType::PassThrough) {
      for (auto [upper, lower] :
           llvm::zip(op.getUpperDims(), op.getLowerDims()))
        byUpperDim.emplace_back(upper, SmallVector<uint32_t>{lower});
    } else {
      byUpperDim.emplace_back(*llvm::min_element(op.getUpperDims()),
                              SmallVector<uint32_t>(op.getLowerDims()));
    }
  }

  llvm::sort(byUpperDim, [](const auto &lhs, const auto &rhs) {
    return lhs.first < rhs.first;
  });

  uint32_t expected = 0;
  for (auto &[upperDim, lowerDims] : byUpperDim) {
    for (uint32_t lowerDim : lowerDims) {
      if (lowerDim != expected)
        return errorOp->emitError(
                   "the views between the reduction and its rock.store "
                   "reorder the result: dimension ")
               << lowerDim << " of " << view.getInput().getType()
               << " is read out of order";
      ++expected;
    }
  }
  return success();
}

/// Trace a reduction result to the `rock.store` it feeds, collecting the
/// views on the way there and vetting each one as it is crossed.
///
/// Views are expected: `rock-flatten-tosa-func-args` reshapes the kernel's
/// results, so a reduction is usually followed by one. They are collected
/// because this pass drops them, and vetted here for the same reason -- the
/// walk is the only place that knows which views are on the path, so asking
/// as each is crossed both answers at once and names the first one that is
/// not inert. An elementwise op on the way is post-reduce fusion, which this
/// pipeline does not support.
static FailureOr<StoreOp>
traceReduceToStore(Value reduced, Operation *errorOp,
                   SmallVectorImpl<TransformOp> &views) {
  StoreOp found;
  Value current = reduced;
  while (true) {
    TransformOp nextView;
    for (Operation *user : current.getUsers()) {
      if (auto storeOp = dyn_cast<StoreOp>(user)) {
        if (found && found != storeOp)
          return errorOp->emitError(
              "reduction result feeds more than one rock.store");
        found = storeOp;
        continue;
      }
      if (auto viewOp = dyn_cast<TransformOp>(user)) {
        if (nextView)
          return errorOp->emitError(
              "the reduction result is viewed in more than one way before "
              "being stored");
        nextView = viewOp;
        continue;
      }
      return errorOp->emitError(
                 "post-reduce fusion is not supported; the reduction result "
                 "must reach a rock.store through views only, but it is used "
                 "by: ")
             << user->getName();
    }
    if (!nextView)
      break;
    if (failed(checkViewIsRowMajorReshape(nextView, errorOp)))
      return failure();
    views.push_back(nextView);
    current = nextView.getResult();
  }
  if (!found)
    return errorOp->emitError("reduction result does not reach a rock.store");
  if (found.getSource() != current)
    return errorOp->emitError(
        "expected the last view of the reduction result to be the source of "
        "its rock.store");
  return found;
}

/// How many elements `flat`, a map's input before padding, reads in one
/// contiguous run, or nothing when it is not a view of a kernel argument that
/// reads each element once.
static std::optional<int64_t> contiguousRun(Value flat) {
  SmallVector<TransformMapAttr> transforms;
  auto [underlying, _] = untransform(flat, transforms);
  if (!isa<BlockArgument>(underlying))
    return std::nullopt;
  FailureOr<bool> nonInjective = isInputNonInjective(flat);
  if (failed(nonInjective) || *nonInjective)
    return std::nullopt;
  // The length of the contiguous run from the start of the view;
  // `ignoreDataType` lifts the cap of one 128-bit load on it.
  return getMaxVectorization(flat, /*dim=*/0, std::nullopt,
                             /*ignoreDataType=*/true)
      .max;
}

/// The cache modifier for the load of `flat`, a map's input before padding.
/// Streaming (`cs`) keeps the loaded lines out of the caches, which is only
/// right when no other workgroup wants them: the input must read each element
/// once and be contiguous over the whole tile. A transposed or broadcast
/// input shares its cache lines between workgroups, and streaming it
/// refetches them every time.
static rock::CacheModifier mapLoadCacheModifier(Value flat, int64_t tileSize) {
  int64_t numElems = cast<RankedTensorType>(flat.getType()).getDimSize(0);
  std::optional<int64_t> run = contiguousRun(flat);
  return run && *run >= std::min(tileSize, numElems)
             ? rock::CacheModifier::CS
             : rock::CacheModifier::NONE;
}

/// The row length to view a map's flat result with, or 0 to keep it flat.
///
/// A flat tile walks the result in row-major order. An input read through a
/// transpose is strided along that walk, so a tile touches one cache line per
/// element and every load is a scalar. Viewed as rows of the right length the
/// same input is contiguous down a column instead: a 2-D tile then reads it
/// in runs, and `tritongpu-coalesce` lays its load out along the rows.
///
/// For an input whose contiguous run is shorter than the flat tile, the row
/// length is the step of the flat index that moves its buffer offset on by
/// one run. Inputs that disagree are settled by the bytes they read.
struct MapRowLayout {
  int64_t rowLength = 0;
  /// Byte stride between adjacent columns of the winning transposed input.
  int64_t transposedStrideBytes = 0;
  /// Contiguous bytes read per output row from the winning transposed input.
  int64_t transposedRunBytes = 0;
};

static MapRowLayout chooseMapRowLength(ArrayRef<Value> flatLeaves,
                                       int64_t numElements,
                                       int64_t flatTileSize) {
  // A row length has to divide the result.
  SmallVector<int64_t> divisors;
  for (int64_t d = 2; d * d <= numElements; ++d) {
    if (numElements % d != 0)
      continue;
    divisors.push_back(d);
    if (d * d != numElements)
      divisors.push_back(numElements / d);
  }
  llvm::sort(divisors);

  MLIRContext *ctx = flatLeaves.front().getContext();
  struct LayoutStats {
    int64_t bytes = 0;
    int64_t transposedStrideBytes = 0;
    int64_t transposedRunBytes = 0;
  };
  llvm::SmallMapVector<int64_t, LayoutStats, 2> statsByRowLength;
  for (Value flat : flatLeaves) {
    // An input of a smaller output is read by the first blocks only.
    if (cast<RankedTensorType>(flat.getType()).getDimSize(0) != numElements)
      continue;
    std::optional<int64_t> run = contiguousRun(flat);
    if (!run || *run >= std::min(flatTileSize, numElements))
      continue;

    SmallVector<TransformMapAttr> transforms;
    auto [underlying, _] = untransform(flat, transforms);
    AffineMap composed = composeTransforms(transforms);
    if (composed.getNumResults() != 1)
      continue;
    auto offsetAt = [&](int64_t index) -> std::optional<int64_t> {
      SmallVector<Attribute> results;
      if (failed(composed.constantFold(
              {IntegerAttr::get(IndexType::get(ctx), index)}, results)))
        return std::nullopt;
      auto intAttr = dyn_cast<IntegerAttr>(results[0]);
      return intAttr ? std::optional<int64_t>(intAttr.getInt()) : std::nullopt;
    };

    std::optional<int64_t> first = offsetAt(0);
    if (!first)
      continue;
    std::optional<int64_t> colStep = offsetAt(*run);
    for (int64_t rowLength : divisors) {
      if (rowLength <= *run || rowLength % *run != 0)
        continue;
      std::optional<int64_t> next = offsetAt(rowLength);
      if (!next || *next - *first != *run)
        continue;
      auto argType = cast<RankedTensorType>(underlying.getType());
      int64_t argElemBytes = std::max<int64_t>(
          1, llvm::divideCeil(argType.getElementTypeBitWidth(), 8));
      LayoutStats &st = statsByRowLength[rowLength];
      st.bytes += argType.getNumElements() * argElemBytes;
      if (colStep && st.transposedStrideBytes == 0) {
        st.transposedStrideBytes = std::abs(*colStep - *first) * argElemBytes;
        st.transposedRunBytes = (*run) * argElemBytes;
      }
      break;
    }
  }

  MapRowLayout best;
  int64_t bestBytes = 0;
  for (auto [rowLength, st] : statsByRowLength) {
    if (st.bytes > bestBytes) {
      best.rowLength = rowLength;
      best.transposedStrideBytes = st.transposedStrideBytes;
      best.transposedRunBytes = st.transposedRunBytes;
      bestBytes = st.bytes;
    }
  }
  return best;
}

/// The element type the tile is sized against: the widest of everything the
/// kernel touches. A thread wants `128 / elementBits` elements for a
/// full-width load, and sizing to the widest type keeps the register
/// footprint of the tile within what that budget intends, at the cost of
/// leaving a narrower operand's load short of full width.
static Type widestElementType(ArrayRef<Value> values) {
  Type widest;
  for (Value v : values) {
    Type elemType = getElementTypeOrSelf(v.getType());
    if (!widest ||
        elemType.getIntOrFloatBitWidth() > widest.getIntOrFloatBitWidth())
      widest = elemType;
  }
  return widest;
}

FailureOr<NonGemmParamsAttr> RockLowerNonGemmToBlockwisePass::resolveParams(
    func::FuncOp func, Operation *errorOp, bool hasReduce, Type elemType,
    int64_t numRows, int64_t numCols) {
  // Copied out of the pass options because an `Option<int64_t>` does not
  // stream into a diagnostic.
  int64_t maxCols = maxTileCols;

  // Validate a schedule the IR already carries rather than overriding it: a
  // silently ignored `params` would hide a wrong tile behind a passing test.
  // It rides on the function, not on the reduce: a nongemm kernel without a
  // reduce needs the same schedule and has no op to hang it on.
  auto params = func->getAttrOfType<NonGemmParamsAttr>(
      rock::NonGemmParamsAttr::getFuncAttrName());
  if (!params) {
    params = chooseNonGemmParams(func.getContext(), elemType, hasReduce,
                                 numRows, numCols, waveSize, maxCols);
    func->setAttr(rock::NonGemmParamsAttr::getFuncAttrName(), params);
    return params;
  }

  // A tile only means anything against a thread count, and the thread count
  // is not ours to pick: it follows the `numWarps` the Triton pipeline runs
  // with, which this pass cannot set.
  if (params.getNumWaves() != kNonGemmNumWaves)
    return errorOp->emitError("rock.nongemm_params has numWaves ")
           << params.getNumWaves() << ", but a nongemm kernel is launched "
           << kNonGemmNumWaves
           << " waves to a workgroup; a tile chosen for any other thread "
              "count would not be the one that runs";
  // Same reasoning for numStages: nothing carries it to the Triton pipeline
  // yet, so it keeps the `TritonOptions::numStages` default.
  if (params.getNumStages() != kNonGemmNumStages)
    return errorOp->emitError("rock.nongemm_params has numStages ")
           << params.getNumStages()
           << ", but nothing propagates it to the Triton pipeline yet, so "
              "the loop is scheduled with "
           << kNonGemmNumStages << " stages whatever this says";
  // Rows exist to make a cross-lane combine cheap. A map has none, so rows
  // would only cap the vector width each thread loads with.
  if (!hasReduce && numRows == 1 && params.getRowsPerBlock() != 1)
    return errorOp->emitError("rock.nongemm_params has rowsPerBlock ")
           << params.getRowsPerBlock()
           << ", but a nongemm kernel with no reduce is tiled over its "
              "flattened elements, where rows buy nothing and only cap the "
              "vector width";
  if (params.getRowsPerBlock() >
      static_cast<int64_t>(llvm::bit_ceil(static_cast<uint64_t>(numRows))))
    return errorOp->emitError("rock.nongemm_params has rowsPerBlock ")
           << params.getRowsPerBlock() << ", more rows than the " << numRows
           << " the kernel has";
  if (params.getColsPerBlock() > maxCols)
    return errorOp->emitError("rock.nongemm_params has colsPerBlock ")
           << params.getColsPerBlock() << ", wider than the " << maxCols
           << "-element limit on what one workgroup holds in registers";
  // Groups reorder the 2-D grid of a map; a reduction or a flat map has a
  // grid with nothing to group.
  int64_t group = params.getGridGroupSize();
  if (group > 1 && (hasReduce || numRows == 1))
    return errorOp->emitError("rock.nongemm_params has gridGroupSize ")
           << group << ", but only a map tiled in 2-D walks its grid in groups";
  int64_t rowBlocks = llvm::divideCeil(numRows, params.getRowsPerBlock());
  if (group > 1 && rowBlocks % group != 0)
    return errorOp->emitError("rock.nongemm_params has gridGroupSize ")
           << group << ", which does not divide the " << rowBlocks
           << " row blocks of the grid";
  return params;
}

LogicalResult RockLowerNonGemmToBlockwisePass::lowerReduce(
    func::FuncOp func, ReduceOp reduceOp, StoreOp expectedStore) {
  if (reduceOp.getReduceMethod() != ReduceMethod::Sum)
    return reduceOp.emitError(
        "only sum reductions are supported by the nongemm pipeline");

  auto inType = cast<RankedTensorType>(reduceOp.getIn().getType());
  if (!inType.hasStaticShape())
    return reduceOp.emitError("reduction input must have a static shape");

  int64_t rank = inType.getRank();
  int64_t axis = reduceOp.getAxis().getSExtValue();
  if (axis != rank - 1)
    return reduceOp.emitError("only last-axis reductions are supported, got "
                              "axis ")
           << axis << " of a rank-" << rank << " input";

  int64_t numCols = inType.getDimSize(rank - 1);
  int64_t numRows = inType.getNumElements() / numCols;

  SmallVector<TransformOp> resultViews;
  FailureOr<StoreOp> maybeStore =
      traceReduceToStore(reduceOp.getResult(), reduceOp, resultViews);
  if (failed(maybeStore))
    return failure();
  StoreOp storeOp = *maybeStore;
  // The kernel's only store has to be the one the reduction feeds; anything
  // else would be a second output, which this pipeline does not tile.
  if (storeOp != expectedStore)
    return reduceOp.emitError(
        "the reduction does not feed the kernel's rock.store");
  llvm::SetVector<Value> leaves;
  llvm::SetVector<Operation *> chainOps;
  if (failed(collectInputs(reduceOp.getIn(), reduceOp, leaves, chainOps)))
    return failure();
  for (Value leaf : leaves) {
    auto leafType = cast<RankedTensorType>(leaf.getType());
    if (leafType.getShape() != inType.getShape())
      return reduceOp.emitError(
                 "every reduction input must have the shape of the reduced "
                 "tensor, got ")
             << leafType << " for " << inType;
    if (failed(checkLastAxisIsContiguous(leaf, reduceOp)))
      return failure();
  }

  SmallVector<Value> sizedBy(leaves.begin(), leaves.end());
  sizedBy.push_back(reduceOp.getIn());
  sizedBy.push_back(storeOp.getSource());
  FailureOr<NonGemmParamsAttr> maybeParams =
      resolveParams(func, reduceOp, /*hasReduce=*/true,
                    widestElementType(sizedBy), numRows, numCols);
  if (failed(maybeParams))
    return failure();
  NonGemmParamsAttr params = *maybeParams;

  int64_t rowsPerBlock = params.getRowsPerBlock();
  int64_t colsPerBlock = params.getColsPerBlock();
  // A reduction wider than one tile is summed a tile at a time in a loop, so
  // the register footprint stays put however long the reduction is.
  int64_t numIters = llvm::divideCeil(numCols, colsPerBlock);
  int64_t gridSize = llvm::divideCeil(numRows, rowsPerBlock);
  int64_t paddedRows = gridSize * rowsPerBlock;
  int64_t paddedCols = numIters * colsPerBlock;

  OpBuilder b(func.getContext());
  Location loc = reduceOp.getLoc();

  func->setAttr(rock::GridSizeAttr::getMnemonic(),
                b.getI32IntegerAttr(gridSize));

  b.setInsertionPointToStart(&func.getBody().front());
  Value bid = triton::GetProgramIdOp::create(b, loc, triton::ProgramIDDim::X);
  Operation *bidOp = bid.getDefiningOp();

  // Inputs: view as 2-D and pad out to what the grid and the loop cover.
  ArrayAttr inputView = buildInputTileView(b, loc, gridSize, numIters,
                                           rowsPerBlock, colsPerBlock);
  SmallVector<Value> paddedLeaves;
  for (Value leaf : leaves)
    paddedLeaves.push_back(padTo(b, loc, viewAs2D(b, loc, leaf, bidOp),
                                 paddedRows, paddedCols, bidOp));

  auto tileTypeOf = [&](Value v) {
    return RankedTensorType::get(
        {rowsPerBlock, colsPerBlock},
        cast<RankedTensorType>(v.getType()).getElementType());
  };

  // Mark the tile each workgroup loads and retype the elementwise ops in
  // between onto it. A reduction straight off an input has no elementwise op
  // for `propagateOutputType` to walk, so the caller is told which marker
  // replaced the reduction's own operand.
  //
  // Without a loop the elementwise ops stay where they are, so each marker is
  // placed next to the view it reads in order to dominate them. Inside a loop
  // the markers come first and the elementwise ops move down to follow them.
  auto markTiles = [&](ValueRange extraIndices,
                       bool anchorAtEachLeaf) -> Value {
    Value directInput;
    for (auto [leaf, padded] : llvm::zip(leaves, paddedLeaves)) {
      OpBuilder::InsertionGuard guard(b);
      if (anchorAtEachLeaf)
        setInsertionPointForViewOf(b, padded, bidOp);
      auto loadMarker =
          LoadMarkerOp::create(b, loc, tileTypeOf(leaf), padded, inputView,
                               extraIndices, rock::CacheModifier::CS);
      if (leaf == reduceOp.getIn())
        directInput = loadMarker.getResult();
      propagateOutputType(leaf, loadMarker.getResult());
    }
    return directInput ? directInput : reduceOp.getIn();
  };

  Value tile;
  if (numIters == 1) {
    tile = markTiles(ValueRange{bid}, /*anchorAtEachLeaf=*/true);
  } else {
    auto tileType = tileTypeOf(reduceOp.getIn());
    Type elemType = tileType.getElementType();

    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(reduceOp);
    // Each lane keeps a running sum in registers and the whole workgroup
    // combines once, after the loop, so there is still only one cross-lane
    // reduction however long the reduction is.
    Value zero =
        arith::ConstantOp::create(b, loc, tileType, b.getZeroAttr(tileType));
    Value lower = arith::ConstantIntOp::create(b, loc, b.getI32Type(), 0);
    Value upper =
        arith::ConstantIntOp::create(b, loc, b.getI32Type(), numIters);
    Value step = arith::ConstantIntOp::create(b, loc, b.getI32Type(), 1);
    auto loop =
        scf::ForOp::create(b, loc, lower, upper, step, ValueRange{zero});

    b.setInsertionPointToStart(loop.getBody());
    Value chunk = markTiles(ValueRange{bid, loop.getInductionVar()},
                            /*anchorAtEachLeaf=*/false);
    // The elementwise ops still sit where they were, ahead of the loop; the
    // tile they now read is only defined inside it.
    for (Operation *op : chainOps)
      op->moveBefore(b.getInsertionBlock(), b.getInsertionPoint());

    Value acc = loop.getRegionIterArg(0);
    Value sum = isa<FloatType>(elemType)
                    ? arith::AddFOp::create(b, loc, acc, chunk).getResult()
                    : arith::AddIOp::create(b, loc, acc, chunk).getResult();
    scf::YieldOp::create(b, loc, ValueRange{sum});
    tile = loop.getResult(0);
  }

  // The reduction itself. `rock.blockwise_reduce` drops the reduced axis,
  // which is what the flattened output view below expects.
  b.setInsertionPoint(reduceOp);
  Value tileSum =
      BlockwiseReduceOp::create(b, loc, tile, b.getIndexAttr(1),
                                b.getAttr<ReduceMethodAttr>(ReduceMethod::Sum));

  // Output: both sides of the store move into one flat, padded row space, the
  // same shape the elementwise pipeline settles on. The views that used to
  // reshape the result are dropped, which the row-major check above licensed.
  auto resultType = cast<RankedTensorType>(reduceOp.getResult().getType());
  auto paddedResultType =
      RankedTensorType::get({paddedRows}, resultType.getElementType());
  auto storeMarker = StoreMarkerOp::create(
      b, loc, paddedResultType, tileSum,
      buildOutputTileView(b, loc, gridSize, rowsPerBlock), ValueRange{bid});
  storeOp.getSourceMutable().assign(storeMarker.getResult());
  storeOp.getDestMutable().assign(
      viewDestAsPaddedRows(b, loc, storeOp.getDest(), paddedRows, bidOp));

  for (TransformOp view : llvm::reverse(resultViews))
    view.erase();
  reduceOp.erase();
  return success();
}

LogicalResult
RockLowerNonGemmToBlockwisePass::lowerMap(func::FuncOp func,
                                          ArrayRef<StoreOp> stores) {
  StoreOp storeOp = stores.front();
  llvm::SetVector<Value> leaves;
  SmallVector<Value> roots;
  int64_t numElements = 0;
  for (StoreOp store : stores) {
    Value root = store.getSource();
    auto rootType = dyn_cast<RankedTensorType>(root.getType());
    if (!rootType || !rootType.hasStaticShape())
      return store.emitError(
          "the stored value of a nongemm kernel must be a statically shaped "
          "tensor");
    // `rock-regularize-nongemm` pushes every view down to the leaves, so what
    // is left above the store is the elementwise graph itself. A view here
    // means the kernel is a plain copy, which has no tile to choose and no
    // fusion op to hang a marker on.
    Operation *rootOp = root.getDefiningOp();
    if (!rootOp || !isFusionOp(rootOp))
      return store.emitError(
          "a nongemm kernel with no reduce must compute its stored value with "
          "at least one elementwise op");
    // The tile and the grid are chosen once, over the flattened elements of
    // the largest output. A smaller one is padded out to that space and so
    // masked down to its own elements, which the first blocks write.
    numElements = std::max(numElements, rootType.getNumElements());
    roots.push_back(root);

    llvm::SetVector<Value> rootLeaves;
    llvm::SetVector<Operation *> chainOps;
    if (failed(collectInputs(root, store, rootLeaves, chainOps)))
      return failure();
    for (Value leaf : rootLeaves) {
      auto leafType = cast<RankedTensorType>(leaf.getType());
      if (leafType.getShape() != rootType.getShape())
        return store.emitError("every input of a nongemm kernel must have the "
                               "shape of its result, got ")
               << leafType << " for " << rootType;
    }
    leaves.insert(rootLeaves.begin(), rootLeaves.end());
  }

  OpBuilder b(func.getContext());
  Location loc = storeOp.getLoc();
  b.setInsertionPointToStart(&func.getBody().front());
  Value bid = triton::GetProgramIdOp::create(b, loc, triton::ProgramIDDim::X);
  Operation *bidOp = bid.getDefiningOp();

  auto flatten = [&](Value v) {
    int64_t size = cast<RankedTensorType>(v.getType()).getNumElements();
    return flattenAndPad(b, loc, v, size, bidOp);
  };
  SmallVector<Value> flatLeaves;
  for (Value leaf : leaves)
    flatLeaves.push_back(flatten(leaf));

  // A map has no reduced axis, so its canonical view is one row holding every
  // element: the whole tile budget goes to the columns, and `rowsPerBlock`
  // falls out of the schedule as 1. The exception is a map that reads an
  // input through a transpose, which is viewed as rows short enough for a
  // 2-D tile to follow that input down the columns.
  SmallVector<Value> sizedBy(leaves.begin(), leaves.end());
  sizedBy.append(roots);
  Type elemType = widestElementType(sizedBy);
  int64_t flatTileSize =
      chooseNonGemmParams(func.getContext(), elemType, /*hasReduce=*/false,
                          /*numRows=*/1, numElements, waveSize, maxTileCols)
          .getColsPerBlock();
  // A schedule pinned to one row asks for the flat tile, and gets it.
  auto pinned = func->getAttrOfType<NonGemmParamsAttr>(
      rock::NonGemmParamsAttr::getFuncAttrName());
  MapRowLayout rowLayout =
      pinned && pinned.getRowsPerBlock() == 1
          ? MapRowLayout{}
          : chooseMapRowLength(flatLeaves, numElements, flatTileSize);
  int64_t numCols = rowLayout.rowLength ? rowLayout.rowLength : numElements;
  int64_t numRows = numElements / numCols;
  FailureOr<NonGemmParamsAttr> maybeParams = resolveParams(
      func, storeOp, /*hasReduce=*/false, elemType, numRows, numCols);
  if (failed(maybeParams))
    return failure();
  int64_t rowsPerBlock = maybeParams->getRowsPerBlock();
  int64_t colsPerBlock = maybeParams->getColsPerBlock();

  // Chunks of a map are independent, so they go to the grid rather than to a
  // loop: there is no accumulator to carry between them.
  int64_t rowBlocks = llvm::divideCeil(numRows, rowsPerBlock);
  int64_t colBlocks = llvm::divideCeil(numCols, colsPerBlock);
  int64_t gridSize = rowBlocks * colBlocks;
  func->setAttr(rock::GridSizeAttr::getMnemonic(),
                b.getI32IntegerAttr(gridSize));

  bool tiledByRows = numRows > 1;
  SmallVector<int64_t> tileShape{colsPerBlock};
  SmallVector<int64_t> paddedShape{gridSize * colsPerBlock};
  ArrayAttr tileView;
  if (tiledByRows) {
    tileShape = {rowsPerBlock, colsPerBlock};
    paddedShape = {rowBlocks * rowsPerBlock, colBlocks * colsPerBlock};
    int64_t group = maybeParams->getGridGroupSize();
    if (group == 0) {
      int64_t footprintBytes = 0;
      auto addBytes = [&](Value v) {
        auto type = cast<RankedTensorType>(v.getType());
        footprintBytes += llvm::divideCeil(
            type.getNumElements() * type.getElementTypeBitWidth(), 8);
      };
      llvm::for_each(leaves, addBytes);
      llvm::for_each(roots, addBytes);
      int64_t elemBytes =
          std::max<int64_t>(1, elemType.getIntOrFloatBitWidth() / 8);
      int64_t outputStrideBytes = numCols * elemBytes;
      int64_t transposedRunBytes = rowLayout.transposedRunBytes
                                       ? rowLayout.transposedRunBytes
                                       : elemBytes;
      group = chooseGridGroupSize(rowBlocks, rowsPerBlock, transposedRunBytes,
                                  rowLayout.transposedStrideBytes,
                                  outputStrideBytes, footprintBytes,
                                  lastLevelCacheSize, dramInterleaveBytes);
      // Record a group the lowering picked, as it does the tile, so the IR
      // shows the schedule that runs. A pinned 0 asked for the choice and is
      // left as written.
      if (!pinned && group > 1)
        func->setAttr(
            rock::NonGemmParamsAttr::getFuncAttrName(),
            NonGemmParamsAttr::get(func.getContext(), rowsPerBlock,
                                   colsPerBlock, maybeParams->getNumWaves(),
                                   maybeParams->getNumStages(), group));
    }
    tileView = buildGridTileView(b, loc, rowBlocks, colBlocks, rowsPerBlock,
                                 colsPerBlock, group);
  } else {
    tileView = buildFlatTileView(b, loc, gridSize, colsPerBlock);
  }
  // Take a flat value into the padded space the tile view indexes.
  auto pad = [&](Value flat) {
    if (!tiledByRows)
      return flattenAndPad(b, loc, flat, paddedShape[0], bidOp);
    return padTo(b, loc, viewAsRows(b, loc, flat, numCols, bidOp),
                 paddedShape[0], paddedShape[1], bidOp);
  };

  for (auto [leaf, flat] : llvm::zip(leaves, flatLeaves)) {
    Value padded = pad(flat);
    auto tileType = RankedTensorType::get(
        tileShape, cast<RankedTensorType>(leaf.getType()).getElementType());
    // The rows of a 2-D tile are short runs whose cache lines the
    // neighbouring tiles read too, so none of its loads is streamed.
    rock::CacheModifier cacheModifier =
        tiledByRows ? rock::CacheModifier::NONE
                    : mapLoadCacheModifier(flat, colsPerBlock);

    OpBuilder::InsertionGuard guard(b);
    setInsertionPointForViewOf(b, padded, bidOp);
    auto loadMarker = LoadMarkerOp::create(b, loc, tileType, padded, tileView,
                                           ValueRange{bid}, cacheModifier);
    propagateOutputType(leaf, loadMarker.getResult());
  }

  for (StoreOp store : stores) {
    Value root = store.getSource();
    b.setInsertionPoint(store);
    auto paddedResultType = RankedTensorType::get(
        paddedShape, cast<RankedTensorType>(root.getType()).getElementType());
    auto storeMarker = StoreMarkerOp::create(
        b, store.getLoc(), paddedResultType, root, tileView, ValueRange{bid});
    store.getSourceMutable().assign(storeMarker.getResult());
    store.getDestMutable().assign(pad(flatten(store.getDest())));
  }
  return success();
}

void RockLowerNonGemmToBlockwisePass::runOnOperation() {
  func::FuncOp func = getOperation();
  if (!isStandaloneNonGemmKernel(func))
    return;

  SmallVector<ReduceOp> reduceOps;
  func.walk([&](ReduceOp op) { reduceOps.push_back(op); });
  if (reduceOps.size() > 1) {
    func.emitError("a nongemm kernel must hold at most one rock.reduce, found ")
        << reduceOps.size();
    return signalPassFailure();
  }

  SmallVector<StoreOp> stores;
  func.walk([&](StoreOp op) { stores.push_back(op); });
  if (stores.empty()) {
    func.emitError("a nongemm kernel must hold at least one rock.store");
    return signalPassFailure();
  }
  // A reduction has one output. A second store could only hold the reduced
  // result again, a value from before the reduction, which is a different
  // size and so wants a grid of its own, or one computed from the result,
  // which is post-reduce fusion.
  if (!reduceOps.empty() && stores.size() != 1) {
    func.emitError("a nongemm kernel with a rock.reduce must hold exactly one "
                   "rock.store, found ")
        << stores.size();
    return signalPassFailure();
  }

  // The option wins when it is given, which is how the pipelines pass the
  // arch down; otherwise the kernel's own `rock.arch` answers, which is what
  // a lit test running this pass alone relies on.
  StringRef archName = arch;
  if (archName.empty()) {
    FailureOr<StringAttr> funcArch = rock::getArchOnFunc(func);
    if (succeeded(funcArch))
      archName = funcArch->getValue();
  }
  if (archName.empty()) {
    func.emitError("rock-lower-nongemm-to-blockwise needs an arch to know the "
                   "wave size, from its option or from rock.arch");
    return signalPassFailure();
  }
  waveSize = rock::getWaveSize(archName);
  lastLevelCacheSize = rock::getLastLevelCacheSize(archName);
  dramInterleaveBytes = rock::getDramInterleaveBytes(archName);

  LogicalResult result =
      reduceOps.empty() ? lowerMap(func, stores)
                        : lowerReduce(func, reduceOps.front(), stores.front());
  if (failed(result))
    return signalPassFailure();
}
