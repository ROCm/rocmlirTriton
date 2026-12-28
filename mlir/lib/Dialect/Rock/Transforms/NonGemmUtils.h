//===- NonGemmUtils.h - Common helpers for the nongemm passes -----------===//
//
// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//
//
// A nongemm kernel is a graph of views and elementwise ops, optionally ending
// in a single `rock.reduce`, with no GEMM/conv/attention root. These are the
// helpers the passes that lower one share.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_ROCK_TRANSFORMS_NONGEMMUTILS_H
#define MLIR_DIALECT_ROCK_TRANSFORMS_NONGEMMUTILS_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SetVector.h"

namespace mlir {
namespace rock {

/// Waves per workgroup for a standalone nongemm kernel.
///
/// This is not a free choice. The Triton pipeline a nongemm kernel is
/// finished off by decides the real launch block size, as
/// `numWarps * warpSize` in `compileUtils.cpp`, and `numWarps` is never filled
/// from a perf config for a kernel with no GEMM op, so it keeps the `init(4)`
/// default of `TritonOptions::numWarps`. The tile is chosen against the thread
/// count that implies, so this constant has to track that default; it is not a
/// knob. The same goes for `kNonGemmNumStages` and `TritonOptions::numStages`,
/// which decides whether the loop over a long reduction is software-pipelined.
///
/// Recording both in `rock.nongemm_params` and then wiring that attribute into
/// `TritonOptions` is what would connect the two instead of keeping them in
/// step by hand; see `docs/nongemm-kernel-pipeline.md`.
constexpr int64_t kNonGemmNumWaves = 4;
constexpr int64_t kNonGemmNumStages = 2;

/// Whether `funcOp` is a standalone nongemm kernel, the kind the nongemm
/// pipeline owns.
bool isStandaloneNonGemmKernel(func::FuncOp funcOp);

/// Whether this nongemm kernel ends in a reduction. The two cases share a
/// pipeline but not a tile shape: a reduce grids over rows and walks the
/// reduced axis in a loop, a pure map grids over the flattened elements.
bool hasReduce(func::FuncOp funcOp);

/// The schedule to lower a nongemm kernel with, over its canonical `M x N`
/// view: `numRows` rows of `numCols` elements, where a kernel with no reduce
/// is `1 x totalElements`.
///
/// The tile shape is the whole schedule, because `tritongpu-coalesce` derives
/// the blocked layout of the load from it and that layout is what decides how
/// a `tt.reduce` combines. With `budget = numWaves * waveSize * vecWidth`,
/// the elements one workgroup holds when every lane issues one full-width
/// load, picking
///
///   colsPerBlock = min(nextPow2(numCols), hasReduce ? maxTileCols : budget)
///   rowsPerBlock = clamp(nextPow2(budget / colsPerBlock),
///                        1, nextPow2(numRows))
///
/// keeps the elements each thread holds near a full-width load, and falls out
/// as one workgroup per row for a long reduction and many rows per workgroup
/// for a short one. Only a reduction may spend past the budget, up to the
/// register limit `maxTileCols`: its row has to be summed by one workgroup to
/// keep a single writer per output. A map has `numRows == 1`, so the clamp
/// hands it `rowsPerBlock == 1` with no special case: with no cross-lane
/// combine to pay for, rows buy nothing and only cap the vector width.
///
/// The exception is a map that reads an input through a transpose, which
/// passes `numRows > 1`: it gets a tile of fixed area, 32 x 32 for elements
/// of 32 bits or more and 64 x 64 below that, with the columns clamped to the
/// view and the rows taking up what a narrow view leaves.
NonGemmParamsAttr chooseNonGemmParams(MLIRContext *ctx, Type elemType,
                                      bool hasReduce, int64_t numRows,
                                      int64_t numCols, int64_t waveSize,
                                      int64_t maxTileCols);

/// The `gridGroupSize` a 2-D map gets when `rock.nongemm_params` leaves it at
/// 0. Grouping is enabled only when the kernel's buffers (`footprintBytes`)
/// exceed the arch's last-level cache (`cacheBytes`) and the transposed
/// input's row stride (`transposedStrideBytes`) is a multiple of half the
/// arch's DRAM interleave window (`dramInterleaveBytes / 2`).
///
/// When enabled, the target contiguous run on the transposed input is
/// `dramInterleaveBytes` if the transposed stride is a full multiple of it and
/// the output row stride (`outputStrideBytes`) does not conflict, or
/// `dramInterleaveBytes / 2` otherwise. The resulting group count is lowered to
/// the largest divisor of `rowBlocks`.
int64_t chooseGridGroupSize(int64_t rowBlocks, int64_t rowsPerBlock,
                            int64_t transposedRunBytes,
                            int64_t transposedStrideBytes,
                            int64_t outputStrideBytes, int64_t footprintBytes,
                            int64_t cacheBytes, int64_t dramInterleaveBytes);

} // namespace rock
} // namespace mlir

#endif // MLIR_DIALECT_ROCK_TRANSFORMS_NONGEMMUTILS_H
