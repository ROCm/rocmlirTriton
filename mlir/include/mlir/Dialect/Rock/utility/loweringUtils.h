//===- loweringUtils.h - functions that often come up during lowering or turing
//---------------===//
//
// Part of the MLIR Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef ROCK_UTILITY_LOWERINGUTILS_H
#define ROCK_UTILITY_LOWERINGUTILS_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/NarrowTypeEmulationConverter.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Rock/IR/RockTuningParamAttrInterface.h"
#include "mlir/Dialect/Rock/IR/RockTypes.h"
#include "mlir/Dialect/Rock/IR/TransformMapBuilder.h"
#include "mlir/Dialect/Rock/Tuning/GridwiseGemmParams.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "llvm/Support/LogicalResult.h"

#include <optional>

namespace mlir {
class ModuleOp;
class Operation;
class Type;

namespace rock {
struct ConvolutionDims;

namespace layout {
/// Struct containing the {g,m,n} block coordinates of a block
/// with a given bid. I.e., block bid will compute C[g_block, m_block, n_block]
/// output
struct GridCoordinates {
  Value g_block;
  Value m_block;
  Value n_block;
};

/// Struct containing the {g,m,n,split} block coordinates of a block
/// with a given bid.
struct AttnGridCoordinates : GridCoordinates {
  Value split_block;
};
} // namespace layout

// This function will create views of the register buffer of the loaded tile
// of a matrix in global memory. Those views will provide sub-tiles of the
// respective hierarchy within the GPU.
FailureOr<ArrayAttr> getLoadRegsAsTileViews(OpBuilder &b, Location loc,
                                            Value globalBuffer, StringRef dName,
                                            ArrayRef<int64_t> bidGridLengths,
                                            int64_t kPerBlock,
                                            int64_t dPerBlock, bool isKFirst);

/// Whether DetectFlashDecoding accepts this splitKV value (a power of 2).
/// TosaToRock uses the same rule to decide whether the KV split will be
/// removed, so keep the two in sync by sharing this function.
inline bool isSupportedSplitKV(int64_t splitKV) {
  return splitKV > 0 && (splitKV & (splitKV - 1)) == 0;
}

/// Marks a tosa.select that implements the KV-cache (last valid index) mask
/// inside a rock.attention preSoftmax body. Set by TosaToRock when the KV split
/// is still visible; DetectFlashDecoding removes the select when it removes the
/// split (the peeled bound takes over), and keeps it otherwise.
inline constexpr llvm::StringLiteral kKVMaskSelectAttr = "rock.kv_mask_select";

/// Marks a rock.attention op whose lastValidKVIndex was peeled while the KV
/// split was still visible. The peeled bound is only correct if the split is
/// removed. DetectFlashDecoding keeps it in that case and clears it otherwise
/// (the masked select in the body then does the work on global positions).
inline constexpr llvm::StringLiteral kTentativeKVPeelAttr =
    "rock.tentative_kv_peel";

/// Marks a rock.attention op whose causal mask (the `causal` and
/// `causalLookBack` attributes) was peeled tentatively with the KV bound. Same
/// rules as kTentativeKVPeelAttr: kept if the split is removed, cleared
/// otherwise.
inline constexpr llvm::StringLiteral kTentativeCausalAttr =
    "rock.tentative_causal";

// Return true if this shaped type will occupy more than 4 GB (2 ^ 32 bytes)
// in memory.
bool is4GBMemoryType(ShapedType type);

/// Return true if `type` can be lowered as an atomic RMW by the Rock-to-Triton
/// pipeline. Integer types are lowered directly or through LLVM's cmpxchg
/// fallback. Floating-point types must be at least 16 bits wide because
/// narrower types are represented as integers after Triton type conversion
/// and therefore cannot preserve floating-point atomic semantics.
bool isAtomicRMWTypeSupported(Type type);

/// Validate every field shared by Rock GEMM tuning parameter attributes.
/// `requirePow2MN` and `requirePow2K` select the stricter tile constraints
/// required by gemm+gemm, scaled GEMMs, and targets without non-power-of-two K
/// support. Emits an error on `op` for the first invalid field.
LogicalResult validatePerfConfig(Operation *op,
                                 RockTuningParamAttrInterface params,
                                 bool requirePow2MN, bool requirePow2K);

/// Whether an mPerBlock x nPerBlock tile can be split across `numCTAs` CTAs
/// while giving every CTA at least a 16x16 WMMA tile.
bool isTileSplittableAcrossCTAs(int64_t mPerBlock, int64_t nPerBlock,
                                int64_t numCTAs);

// Heuristic to determine if every element in the output would be written by the
// backward data convolution algorithm.
bool isEveryElementWrittenBwdData(ArrayRef<int64_t> strideDims,
                                  ArrayRef<int64_t> dilationDims,
                                  ArrayRef<int64_t> filterDims);

/// Populate a vector of kernel IDs to be used by a backward data convolution
/// algorithm. Several GEMMs may be needed to realize a complete backward data
/// convolution (all created within a single kernel function).
///
/// A kernel ID denotes an actual implicit GEMM kernels to
/// partipate the backward data convolution.
SmallVector<int64_t> backwardDataKernelIds(ArrayRef<int64_t> strideDims,
                                           ArrayRef<int64_t> dilationDims,
                                           ArrayRef<int64_t> filterDims);

/// Filter phase (`iTilda`) of backward data kernel `kernelId` in each spatial
/// dimension. Kernel IDs enumerate the phases with the last dimension varying
/// fastest.
SmallVector<int64_t> backwardDataTildaIndices(ArrayRef<int64_t> strideDims,
                                              ArrayRef<int64_t> dilationDims,
                                              int64_t kernelId);

/// Number of filter taps that backward data kernel `kernelId` covers in each
/// spatial dimension, or 0 where it covers none. The GEMM for `kernelId` has a
/// K of the output channel count times the product of these, and kernel IDs
/// with equal tap counts read the same view of the output gradient.
SmallVector<int64_t> backwardDataDotSlices(ArrayRef<int64_t> strideDims,
                                           ArrayRef<int64_t> dilationDims,
                                           ArrayRef<int64_t> filterDims,
                                           int64_t kernelId);

/// Apply padding to a matrix in its `firstDim` and `secondDim` if applicable.
Value padMatrix(Value matrix, OpBuilder &b, Location loc, StringRef firstDim,
                int64_t firstDimPad, StringRef secondDim, int64_t secondDimPad);

// Apply padding to a vector in its `firstDim` if applicable.
Value padVector(Value vector, OpBuilder &b, Location loc, StringRef firstDim,
                int64_t firstDimPad);

/// Normalize the argument into the form requested.
/// If a group dimension is not present, add one.
/// If doTranspose is true, meaning the user's transpose requests don't match
/// what the underlying gridwise gemm expects, transpose the matrix to match,
/// using firstDim as the name of the first dimension in the new value and
/// secondDim as the name of the second dimesion.
Value normalizeMatrix(Value matrix, OpBuilder &b, Location loc,
                      bool doTranspose, StringRef firstDim,
                      StringRef secondDim);

// Get gridSize
FailureOr<IntegerAttr> getGridSize(Operation *op);

// Get blockSize
FailureOr<IntegerAttr> getBlockSize(Operation *op);

FailureOr<SetVector<StoreOp>> traceRootOutputToStoreOps(Value output);

// Check that `newStoreMethod` is compatible with the store's current method
// and element type, then update the store and set a prefill attribute on the
// function argument that its destination traces back to. AtomicAdd -> zero,
// AtomicMax -> -inf/INT_MIN.
LogicalResult setStoreMethodAndPrefill(OpBuilder &builder, StoreOp storeOp,
                                       StoreMethod newStoreMethod);

// Trace root output back to its function arguments by
// tracing through rock.store operations to find the
// destination tensor, then traces that back to function arguments.
FailureOr<SmallVector<BlockArgument>> traceRootOutputToArgs(Value output,
                                                            func::FuncOp func);

// Trace value to a block argument, going through view-like operations
FailureOr<BlockArgument> findBlockArgument(Value value);

llvm::FailureOr<ArrayAttr>
computeOutputTransforms(OpBuilder &b, Location loc, int64_t mPerBlock,
                        int64_t nPerBlock, ArrayRef<int64_t> bidGridLengths);

ArrayAttr computeOutputLseTransforms(OpBuilder &b, Location loc,
                                     int64_t mPerBlock,
                                     ArrayRef<int64_t> bidGridLengths);

Type getAccType(Type elemA, Type elemB);

Value loadTile(OpBuilder &b, Location loc, Value in, Value kIter,
               StringRef dName, rock::layout::GridCoordinates gridCoords,
               int64_t kPerBlock, int64_t dPerBlock, bool isKFirst,
               SmallVector<int64_t, 3> &bidGridLengths,
               mlir::rock::CacheModifier cache);

Value createZeroAccBuffer(PatternRewriter &rewriter, Location loc,
                          ArrayRef<int64_t> shape, Type accType);

/// Insert rock.transform with Broadcast dims to expand dimensions of
/// `inp` to match `outShape`. Returns `inp` unchanged if no broadcast needed.
Value insertBroadcast(OpBuilder &b, Location loc, Value inp,
                      ArrayRef<int64_t> outShape);

/// Return the dense elements of a tensor arith.constant, or a null attribute
/// when `value` is not such a constant. Vector constants are not matched.
DenseElementsAttr getDenseTensorConstantAttr(Value value);

/// Return true when `value` is a dense, non-splat tensor constant. This helper
/// only classifies the value; callers decide whether compiler-owned storage is
/// required.
bool isDenseNonSplatConstant(Value value);

bool isFusionOp(Operation *op);

// Returns true if `op` should be followed during forward tracing from a
// FusionRoot result through the fusion chain. This includes fusion ops
// (arith/math elementwise), view-like ops (rock.transform, etc.), and
// rock.reduce.
bool isForwardTraceOp(Operation *op);

/// Walk the fusion chain from `root` (the FusionRoot result) and collect
/// operands of fusion ops that are NOT in the FusionRoot-result chain. These
/// are "extra inputs" to output fusions (e.g., the second operand of
/// `arith.addf %gemm_result, %extra_input`). Returns a map from original
/// value to itself; callers update the mapped values after normalize+pad.

struct FusionInfo {
  DenseMap<Value, Value> extraInputs;
  DenseSet<Value> chainValues;
  SmallVector<Operation *> fusionOps;
  /// `rock.reduce` readers of the chain. Kept apart from `fusionOps` because a
  /// reduction is not an element-wise op: it changes the output shape, so the
  /// extra-input and output-type machinery must not treat it as one. Callers
  /// asking "is there any output fusion?" need to check both.
  SmallVector<Operation *> reduceOps;
};

FusionInfo collectFusionInfo(Value root);
DenseMap<Value, Value> collectFusionExtraInputs(Value root);

/// After propagateOutputType has updated the FusionRoot-chain operands and
/// result types in fusion ops, this replaces the extra input operands with
/// their padded versions using the provided map (original -> padded).
void replaceFusionExtraInputs(Value root,
                              const DenseMap<Value, Value> &inputMap);

/// Propagate a new output type through the fusion chain.
/// Reshape a ranked-tensor splat constant to `targetShape` in place, keeping
/// its element type and splat value. Elementwise bodies are retiled and
/// re-split by several passes, and each time the constants riding along in
/// them have to follow; both the value attribute and the result type must move
/// together or the constant no longer verifies. A no-op for non-tensor
/// constants; fails for non-splat tensors, which cannot be reshaped, so the
/// caller can emit a diagnostic with its own context.
LogicalResult reshapeSplatConstant(arith::ConstantOp constOp,
                                   ArrayRef<int64_t> targetShape);

/// Replace an elementwise body's references to splat constants defined in an
/// enclosing scope with copies inside the body, so the body is self-contained.
/// This has to be re-applied wherever a pass depends on it rather than assumed
/// from an earlier pass: the greedy rewriter's folder CSEs constants across
/// parent-ancestor regions, so it hoists such copies straight back out again.
/// Fails on captured values that are not splat constants.
LogicalResult inlineExternalConstants(OpBuilder &builder, Operation *op,
                                      Block &block);

/// Substitute `targetShape` throughout a purely elementwise body (an
/// inter-gemm / pre-softmax region) whose block argument types the caller has
/// just changed. Inlines captured constants first, then reshapes the body's
/// splat constants - the other leaves - and retypes each op's result from its
/// first operand, which SSA dominance guarantees has already been visited, so
/// joins that never touch the first-GEMM argument are covered too. Element
/// types are preserved throughout; only shapes move. Fails if a non-splat
/// constant blocks the reshape, leaving the caller to add context to the
/// diagnostic.
LogicalResult retypeElementwiseBodyShapes(OpBuilder &builder, Operation *op,
                                          Block &block,
                                          ArrayRef<int64_t> targetShape);

/// Replaces uses of `oldRoot` in fusion ops (arith.*, math.*) with `newRoot`,
/// and updates each fusion op's result type to carry the new shape while
/// preserving its original element type. Continues recursively through the
/// fusion chain. This is needed when the root value's type changes (e.g., due
/// to padding in GemmToGridwise) and downstream fusion ops need their operands
/// and result types updated accordingly.
void propagateOutputType(Value oldRoot, Value newRoot);

/// Result of tracing a fusion root output: stores, output views, and extra
/// fusion inputs collected from the fusion chain.
struct OutputsAndFusionInputs {
  SetVector<StoreOp> stores;
  SmallVector<Value> outputViews;
  DenseMap<Value, Value> fusionInputMap;
};

/// Trace a fusion root output to its store ops, collecting the output views
/// (store destinations) and any extra fusion inputs (operands of fusion ops
/// that are not part of the gemm-result chain, e.g. the bias in arith.addf).
FailureOr<OutputsAndFusionInputs> traceOutputsAndFusionInputs(Value rootOut);

/// Create a NarrowTypeEmulationConverter targeting i8 with memref conversions
/// and unrealized_conversion_cast materializations.  Used by both
/// RockConvertNarrowTypeSignaturesPass and RockEmulateNarrowTypesPass.
arith::NarrowTypeEmulationConverter create4BitTypeConverter();

/// Mark the module containing `op` (or `op` itself if it is a ModuleOp) with
/// the `rock.not_applicable` attribute, signaling that the current
/// (kernel x perf-config x hardware) combination cannot be compiled for a
/// structural reason (e.g. LDS overflow, unsupported fusion+SplitK, ...).
/// The pass should still call `signalPassFailure()` so the pipeline halts;
/// consumers (tuning driver) inspect this attribute on PM failure to
/// distinguish a "not-applicable" config from a real compilation bug.
void markAsNotApplicable(Operation *op);

/// Fail with an "exceeds LDS limit" error, and mark `moduleOp` not applicable,
/// when `sharedMemSize` bytes of shared memory do not fit in the LDS of
/// `arch`. generateLDSBlacklist.py matches on the wording of that error.
LogicalResult checkSharedMemoryFitsLDS(ModuleOp moduleOp, int64_t sharedMemSize,
                                       StringRef arch);

} // end namespace rock
} // end namespace mlir
#endif
