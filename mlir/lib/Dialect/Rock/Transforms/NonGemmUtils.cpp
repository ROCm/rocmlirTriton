//===- NonGemmUtils.cpp - Common helpers for the nongemm passes ---------===//
//
// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//

#include "NonGemmUtils.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>

using namespace mlir;
using namespace mlir::rock;

bool mlir::rock::isStandaloneNonGemmKernel(func::FuncOp funcOp) {
  return funcOp->hasAttr(rock::KernelAttr::getMnemonic()) &&
         funcOp->hasAttr(rock::NonGemmAttr::getMnemonic());
}

bool mlir::rock::hasReduce(func::FuncOp funcOp) {
  return funcOp.walk([](ReduceOp) { return WalkResult::interrupt(); })
      .wasInterrupted();
}

NonGemmParamsAttr
mlir::rock::chooseNonGemmParams(MLIRContext *ctx, Type elemType, bool hasReduce,
                                int64_t numRows, int64_t numCols,
                                int64_t waveSize, int64_t maxTileCols) {
  // The widest load a lane can issue is 128 bits. Expressed in elements, this
  // is how many of them a thread wants to hold for the load to be a single
  // `dwordx4` rather than a string of narrower ones.
  int64_t vecWidth = std::max<int64_t>(
      1, 128 / std::max<unsigned>(1, elemType.getIntOrFloatBitWidth()));
  int64_t threads = kNonGemmNumWaves * waveSize;
  // What one workgroup holds when every lane issues one full-width load.
  int64_t budget = threads * vecWidth;

  // A reduction is allowed to overspend that budget, up to the register limit
  // `maxTileCols`: its row has to be summed by one workgroup to keep a single
  // writer per output, so a long row buys fewer, fatter blocks. A map is
  // under no such obligation, and a tile past the budget would only mean
  // fewer blocks each doing more, so it stops there.
  int64_t cap = hasReduce ? maxTileCols : budget;
  // A map with rows is tiled in 2-D so that an input read through a transpose
  // is contiguous down the rows while the result is along the columns. Its
  // tile has a fixed area, square unless the view is narrower, the fastest of
  // those measured: the cost is the workgroup count and the LDS round trip
  // between the two layouts, not the width of one load.
  if (!hasReduce && numRows > 1) {
    cap = elemType.getIntOrFloatBitWidth() >= 32 ? 32 : 64;
    budget = cap * cap;
  }
  int64_t colsPerBlock =
      std::min<int64_t>(llvm::bit_ceil(static_cast<uint64_t>(numCols)),
                        llvm::bit_ceil(static_cast<uint64_t>(cap)));

  // Spend the rest of the tile on rows, so a thread ends up with about
  // `vecWidth` elements whatever the reduction extent is. A short reduction
  // therefore packs many rows into a workgroup and keeps the combining inside
  // a wave; a long one drops to a single row and combines through LDS once.
  // A map has `numRows == 1` and so lands at one row here.
  int64_t rowsPerBlock = llvm::bit_ceil(
      static_cast<uint64_t>(std::max<int64_t>(1, budget / colsPerBlock)));
  rowsPerBlock = std::min<int64_t>(
      rowsPerBlock, llvm::bit_ceil(static_cast<uint64_t>(numRows)));

  return NonGemmParamsAttr::get(ctx, rowsPerBlock, colsPerBlock,
                                kNonGemmNumWaves, kNonGemmNumStages,
                                /*gridGroupSize=*/0);
}

int64_t mlir::rock::chooseGridGroupSize(
    int64_t rowBlocks, int64_t rowsPerBlock, int64_t transposedRunBytes,
    int64_t transposedStrideBytes, int64_t outputStrideBytes,
    int64_t footprintBytes, int64_t cacheBytes, int64_t dramInterleaveBytes) {
  int64_t strideThreshold = dramInterleaveBytes / 2;
  // A kernel whose buffers stay in the last-level cache does not go back to
  // DRAM between neighbouring tiles, and a transposed input whose row stride
  // is not aligned to the conflict threshold already spreads across channels
  // under the plain walk.
  if (rowBlocks <= 1 || footprintBytes <= cacheBytes || strideThreshold <= 0 ||
      transposedStrideBytes <= 0 ||
      transposedStrideBytes % strideThreshold != 0)
    return 1;
  // When only the transposed input conflicts, saturate the full interleave
  // window; when both strides conflict (or the transposed stride only hits
  // half the window), balance at half the window.
  int64_t targetBytes = (transposedStrideBytes % dramInterleaveBytes == 0 &&
                         outputStrideBytes % strideThreshold != 0)
                            ? dramInterleaveBytes
                            : strideThreshold;
  int64_t bytesPerRowBlock = std::max<int64_t>(
      1, rowsPerBlock * std::max<int64_t>(1, transposedRunBytes));
  int64_t target = std::max<int64_t>(1, targetBytes / bytesPerRowBlock);
  target = std::min(target, rowBlocks);
  // The group has to tile the row blocks exactly for the walk to stay a
  // transform map, so settle for the largest group size that divides them.
  for (int64_t group = target; group > 1; --group)
    if (rowBlocks % group == 0)
      return group;
  return 1;
}
