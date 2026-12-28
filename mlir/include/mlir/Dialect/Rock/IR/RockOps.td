//===- RockOps.td - Rock operation definitions ---------*- tablegen -*-===//
//
// Part of the MLIR Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines MLIR Rock operations.
//
//===----------------------------------------------------------------------===//

#ifndef ROCK_OPS
#define ROCK_OPS

include "mlir/Dialect/Rock/IR/RockAttrDefs.td"
include "mlir/Dialect/Rock/IR/RockConvInterface.td"
include "mlir/Dialect/Rock/IR/RockGemmGemmWrapperInterface.td"
include "mlir/Dialect/Rock/IR/RockGemmWrapperInterface.td"
include "mlir/Dialect/Rock/IR/RockWriterOpInterface.td"
include "mlir/Dialect/Rock/IR/RockTuningParamAttrInterface.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferIntRangeInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/LoopLikeInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/VectorInterfaces.td"
include "mlir/Interfaces/ViewLikeInterface.td"

// Base class for Rock dialect ops.
class Rock_Op<string mnemonic, list<Trait> traits = []> :
    Op<Rock_Dialect, mnemonic, traits> {
  let extraClassDeclaration = [{
  }];
}

def TransformMapArrayAttr : TypedArrayAttrBase<Rock_TransformMapAttr,
  "Coordinate transforms array attribute, giving the sequence of transform maps applicable to a value, uppermost to lowermost"> {}

def ArgTransformsAttr : TypedArrayAttrBase<TransformMapArrayAttr,
  "An array of arrays of transformations, one per operation argument">;

class ArgTransforms<int n> : ConfinedAttr<ArgTransformsAttr, [ArrayCount<n>]>;

class IndexArrayLength<int n> : ConfinedAttr<IndexArrayAttr, [ArrayMinCount<n>]>;

defvar commonConvAttrs = (ins IndexArrayLength<4>:$padding,
    IndexArrayLength<2>:$strides, IndexArrayLength<2>:$dilations,
    OptionalAttr<RockTuningParamAttrInterface>:$params);

class Rock_ConvOpBase<string mnemonic>
    : Rock_Op<mnemonic, [Pure,
                         DeclareOpInterfaceMethods<RockGemmWrapperInterface>,
                         DeclareOpInterfaceMethods<RockConvInterface>,
                         RockFusionRoot]> {
  let results = (outs AnyRankedTensor:$result);
}

defvar GemmInputTypes = [F32, F16, BF16, I<4>, I8, F8E5M2FNUZ, F8E4M3FNUZ,
                         F8E5M2, F8E4M3FN, F4E2M1FN, F8E8M0FNU];
// This can be extended for quantization.
defvar GemmOutputTypes = [F32, F16, BF16, I32, I8, F8E5M2FNUZ, F8E4M3FNUZ, F8E5M2, F8E4M3FN];
defvar GemmAccumulatorTypes = [F32, F16, BF16, I32];
// Integer widths used for pointer offset arithmetic (i32, or i64 when a
// transform chain's linearized index domain can exceed 32 bits).
defvar PtrTypes = [I32, I64];

def Rock_ConvOp : Rock_ConvOpBase<"conv"> {
  let arguments = !con((ins RankedTensorOf<GemmInputTypes>:$filter,
                           RankedTensorOf<GemmInputTypes>:$input),
                       commonConvAttrs);
  let summary = "N-D convolution forward";
  let description = [{
    The `rock.conv` op computes N-D forward convolution.
    Takes filter and input tensors, produces the output feature map as $result.
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    `(` operands `)` attr-dict
    `:` type(operands) `->` type($result)
  }];
}

def Rock_ConvBwdDataOp : Rock_ConvOpBase<"conv_bwd_data">
{
  let arguments = !con((ins RankedTensorOf<GemmInputTypes>:$filter,
                           RankedTensorOf<GemmInputTypes>:$gradient),
                       commonConvAttrs);
  let summary = "N-D convolution backward data";
  let description = [{
    The `rock.conv_bwd_data` op computes N-D convolution backward data.
    Takes filter and gradient (from the forward output) tensors, produces the
    gradient with respect to the input as $result.

    Multiple implicit GEMM kernels may be needed for the correct computation
    of the result (e.g. when stride > 1). The ConvToGemm pass expands a single
    `conv_bwd_data` into the required set of GEMM + store pairs within the
    same function.
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    `(` operands `)` attr-dict
    `:` type(operands) `->` type($result)
  }];
}

def Rock_GemmOp
    : Rock_Op<"gemm", [Pure,
                       DeclareOpInterfaceMethods<RockGemmWrapperInterface>,
                       RockFusionRoot, AttrSizedOperandSegments]>,
      Arguments<(ins Arg<TensorOf<GemmInputTypes>, "matrix A">:$a,
          Arg<TensorOf<GemmInputTypes>, "matrix B">:$b,
          Optional<TensorOf<[F8E8M0FNU, F8E4M3FN]>>:$scaleA,
          Optional<TensorOf<[F8E8M0FNU, F8E4M3FN]>>:$scaleB,
          UnitAttr:$aTransposed, UnitAttr:$bTransposed, UnitAttr:$oTransposed,
          UnitAttr:$aScaleTransposed, UnitAttr:$bScaleTransposed,
          OptionalAttr<I64Attr>:$quantBlockSize,
          OptionalAttr<RockTuningParamAttrInterface>:$params)>,
      Results<(outs AnyRankedTensor:$c)> {
  let summary = "General matrix multiplication (GEMM)";
  let description = [{
    Performs the operation c = A * B.

    If none of the `transposed` attributes are set, then A is [G] x M x K,
    B is [G] x K x N, and c is [G] x M x N, where G is the optional group
    dimension (which is assumed to be 1 if not set).

    The transpose attributes allow for the non-group dimensions of the matrix to be
    transposed. For example, if `aTransposed` is set, then the argument A should be
    a [G] x K x M memory. Note that `oTransposed` transposes the result of this op.

    When `scaleA` and `scaleB` are present, this op performs a block-scaled GEMM
    (MXFP-style). The `quantBlockSize` attribute specifies the number of
    consecutive elements along the K dimension that share a single scale factor.
    The scale tensors have shape [G] x M x ceil(K / quantBlockSize) for `scaleA`
    and [G] x N x ceil(K / quantBlockSize) for `scaleB`.
    `f8E8M0FNU` (E8M0) is the gfx950 / MXFP scale: each byte encodes a
    power-of-two exponent, value = 2^(byte - 127). `rocmlir-gen` defaults
    `quantBlockSize` to 32, but E8M0 can also be used with block size 16.
    This matches V_MFMA_SCALE_F32_*_F8F6F4 and, on gfx1250,
    `v_wmma_scale` (block 32) / `v_wmma_scale16` (block 16). `f8E4M3FN` is
    the gfx1250 WMMA scale and works at `quantBlockSize` 16 (`v_wmma_scale16`)
    or 32 (`v_wmma_scale`). Do not bitcast `f8E4M3FN` to `i8`: `i8` means E8M0.

    Both gfx1250 scale instructions accept the same mixed f8/f4 pairs:
    E8M0 on both sides for any mix of `f8E4M3FN`, `f8E5M2`, and `f4E2M1FN`;
    `f8E4M3FN` on both sides only for fp4 x fp4; and a mixed scale pair only
    when the fp4 side uses `f8E4M3FN` and the fp8 side uses E8M0. The
    instruction can encode fp6 as well, but Triton does not lower it, so
    fp6 is not a gemm input.

    The parameters `gridSize` and `params` are optional as
    they can be inferred by a tuning process or a heuristic, but they must be
    set before the `gemm` is lowered into the `gridwise_gemm` stage of the code
    generation pipeline.
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    (`tr` $aTransposed^)? $a (`scaled` `by` (`tr` $aScaleTransposed^)? $scaleA^)? `*` (`tr` $bTransposed^)? $b (`scaled` `by` (`tr` $bScaleTransposed^)? $scaleB^)?
    attr-dict
    `:` type($a) (`scaled` `by` type($scaleA)^)? `*` type($b) (`scaled` `by` type($scaleB)^)? `->` type($c)
  }];
}

def Rock_ReduceOp
    : Rock_Op<"reduce", [Pure, AllElementTypesMatch<["in", "result"]>,
                         DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Arguments<(ins Arg<AnyRankedTensor, "input">:$in,
          ReduceMethodAttr:$reduceMethod, IndexAttr:$axis)>,
      Results<(outs AnyRankedTensor:$result)> {
  let summary = "Axes-wide reduction operation";
  let description = [{
    Reduces `in` along `axis`, keeping that axis in the result with a length of
    one.

    A standalone reduce kernel carries its schedule on the function, as
    `rock.nongemm_params`, not on this op: a nongemm kernel without a reduce
    needs the same schedule and has no op to hang it on.
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    enum($reduceMethod) $in attr-dict `:` type($in) `->` type($result)
  }];
}

def Rock_AttentionOp
    : Rock_Op<
          "attention", [RecursiveMemoryEffects, RecursivelySpeculatable,
                        DeclareOpInterfaceMethods<RockGemmGemmWrapperInterface>,
                        RockFusionRoot, AttrSizedOperandSegments]>,
      Arguments<(ins TensorOf<[F32, F16, BF16, I8]>:$queries,
          TensorOf<[F32, F16, BF16, I8]>:$keys,
          TensorOf<[F32, F16, BF16]>:$values,
          Variadic<AnyTensor>:$preSoftmaxElemWiseInputs,
          Optional<TensorOf<[I32]>>:$lastValidKVIndex,
          Optional<TensorOf<[I32]>>:$prefixOffset, I32Attr:$numHeadsQ,
          I32Attr:$numHeadsKV, UnitAttr:$qTransposed, UnitAttr:$kTransposed,
          UnitAttr:$vTransposed, UnitAttr:$oTransposed, UnitAttr:$causal,
          I32Attr:$splitKV, OptionalAttr<I32Attr>:$slidingWindowLookBack,
          OptionalAttr<I32Attr>:$causalLookBack,
          OptionalAttr<TypeAttr>:$softmaxType,
          OptionalAttr<RockTuningParamAttrInterface>:$params0,
          OptionalAttr<RockTuningParamAttrInterface>:$params1,
          DefaultValuedOptionalAttr<BoolAttr,
                                    "false">:$preSoftmaxHasSplitKVTransforms)>,
      Results<(outs TensorOf<[F32, F16, BF16]>:$result,
          Optional<TensorOf<[F32, F16, BF16]>>:$lse)> {
  let summary = "Attention operation of transformer models";
  let description = [{
    Performs the operation out = SOFTMAX(preSoftmaxBody(queries * keys, preSoftmaxElemWiseInputs)) * values.

    This operation performs attention mechanism of transformer models. There is an optional element-wise 
    fusion just before the softmax, defined by `preSoftmaxBody` with inputs `preSoftmaxElemWiseInputs`.

    If none of the `transposed` attributes are set, then `queries` is [G] x seq_q x head_qk,
    `keys` is [G] x head_qk x seq_k, `values` is [G] x seq_k x head_v and `out` is [G] x seq_q x head_v, 
    where G is the optional group dimension (which is assumed to be 1 if not set).

    The transpose attributes allow for the non-group dimensions of the matrix to be
    transposed. For example, if `qTransposed` is set, then the argument `queries` should be
    a [G] x head_qk x seq_q memory.

    If causal is enabled, we implement causal masking.

    If causal is enabled AND prefixOffset is not null, we implement prefix
    causal masking where: mask = key_pos > (query_pos + offset). The offset is
    expected to be non-negative; the comparison is unsigned (`ugt`), so key 0
    is never masked.
    The prefixOffset can be either:
    - A scalar (shape [1]): a single global offset applied to all sequences
    - A tensor of shape [G]: per-group/batch offsets, allowing different prefix
      lengths for each sequence in the batch

    `lastValidKVIndex` is the zero-based, inclusive index of the last valid
    position along the K/V sequence-length dimension, not the number of cached
    entries. For a value `P`, key positions `[0, P]` are valid before other
    masks are applied.

    Without `slidingWindowLookBack`, attention is non-sliding. If it is set to
    `L`, it specifies a strictly positive look-back index distance from
    `lastValidKVIndex`. Key positions `[max(0, P - L), P]` are attended to,
    including the current position, so the window contains up to `L + 1` key
    positions. Earlier positions are masked with -inf. This requires
    `lastValidKVIndex` to be set, and `L` must satisfy
    `1 <= L <= maxSeqLen - 1`.

    LSE (log-sum-exp) is an optional output typically used for flash decoding.
    For flash decoding, you can pass splitKV > 1, the default value is 1, which means flash decoding is disabled. 
    Flash decoding multiplies the number of blocks by splitKV. Note that "lse" has to be non-null for splitKV > 1. 
    However, "lse" can be non-null even if splitKV = 1.

    The `preSoftmaxHasSplitKVTransforms` attribute indicates whether the preSoftmaxBody inputs 
    have splitKV transforms applied. It is set to true by DetectFlashDecoding when it detects 
    and removes splitKV patterns. This prevents GridwiseGemmToBlockwise from unnecessarily 
    re-applying splitKV transforms when the IR is generated directly (e.g., via rocmlir-gen) 
    without flash decoding detection.

    The parameters `gridSize`, and `blockSize` are optional as they can be
    inferred by a tuning process or a heuristic, but they must be set before
    the `attention` is lowered into the `gridwise_attention` stage of the
    code generation pipeline.
  }];
  let hasVerifier = 1;
  let regions = (region AnyRegion:$preSoftmaxBody);
  let assemblyFormat = [{
    `{` `\n`
        ` ` `qk` `=` (`tr` $qTransposed^)? $queries `*` (`tr` $kTransposed^)? $keys `:` type($queries) `,` type($keys) `\n`
        (`lastValidKVIndex` `=` `(` $lastValidKVIndex^ `:` type($lastValidKVIndex) `)` `\n`)?
        (`prefixOffset` `=` `(` $prefixOffset^ `:` type($prefixOffset) `)` `\n`)?
        (`slidingWindowLookBack` `=` $slidingWindowLookBack^ `\n`)?
        (`causalLookBack` `=` $causalLookBack^ `\n`)?
        (`causal` `\n` $causal^)?
        (`qk` `=` `elementwise` (`otherIns` `(` $preSoftmaxElemWiseInputs^ `:` type($preSoftmaxElemWiseInputs) `)`)? $preSoftmaxBody^ `\n`)?
        `softmax` `(` `qk` `)` `*` (`tr` $vTransposed^)? $values `:` type($values) `\n`
    `}` attr-dict `->` type($result) (`,` type($lse)^)?
  }];
}

def Rock_GemmElementwiseGemmOp
    : Rock_Op<"gemm_elementwise_gemm",
              [RecursiveMemoryEffects, RecursivelySpeculatable,
               DeclareOpInterfaceMethods<RockGemmGemmWrapperInterface>,
               RockFusionRoot]>,
      AllElementTypesMatch<["a", "b"]>,
      Arguments<(ins TensorOf<[F32, F16, BF16]>:$a,
          TensorOf<[F32, F16, BF16]>:$b, TensorOf<[F32, F16, BF16]>:$c,
          Variadic<AnyTensor>:$elemwiseInputs, UnitAttr:$aTransposed,
          UnitAttr:$bTransposed, UnitAttr:$cTransposed, UnitAttr:$oTransposed,
          UnitAttr:$causal, OptionalAttr<RockTuningParamAttrInterface>:$params0,
          OptionalAttr<RockTuningParamAttrInterface>:$params1)>,
      Results<(outs TensorOf<[F32, F16, BF16]>:$result)> {
  let summary = "GEMM-elementwise-GEMM operation";
  let description = [{
    Performs the operation out = preSecondGemmBody(a * b, elemwiseInputs) * c.

    This operation performs fused GEMM-elementwise-GEMM. There is an optional element-wise
    fusion just before the second GEMM, defined by `preSecondGemmBody` with inputs `elemwiseInputs`.

    If none of the `transposed` attributes are set, then `a` is [G] x M x K,
    `b` is [G] x K x N, `c` is [G] x N x O and `out` is [G] x M x O, where G is the
    optional group dimension (which is assumed to be 1 if not set).

    The transpose attributes allow for the non-group dimensions of the matrix to be
    transposed. For example, if `aTransposed` is set, then the argument `a` should be
    a [G] x K x M memory.

    If causal is enabled, the first gemm's result is masked with zeros where
    the N position is ahead of the M position (zero being the additive
    identity of the second gemm, where softmax attention masks with -inf),
    and N-loop iterations that are entirely above the diagonal are skipped.

    The parameters `gridSize`, and `blockSize` are optional as they can be
    inferred by a tuning process or a heuristic, but they must be set before
    the `gemm_elementwise_gemm` is lowered into the `gridwise_attention`
    stage of the code generation pipeline.
  }];
  let hasVerifier = 1;
  let regions = (region AnyRegion:$preSecondGemmBody);
  let assemblyFormat = [{
    `{` `\n`
        ` ` `ab` `=` (`tr` $aTransposed^)? $a `*` (`tr` $bTransposed^)? $b `:` type($a) `,` type($b) `\n`
        (`causal` `\n` $causal^)?
        (`ab` `=` `elementwise` (`otherIns` `(` $elemwiseInputs^ `:` type($elemwiseInputs) `)`)? $preSecondGemmBody^ `\n`)?
        `out` `=` `ab` `*` (`tr` $cTransposed^)? $c `:` type($c) `\n`
    `}` attr-dict `->` type($result)
  }];
}

def Rock_ConvElementwiseGemmOp
    : Rock_Op<"conv_elementwise_gemm",
              [RecursiveMemoryEffects, RecursivelySpeculatable,
               DeclareOpInterfaceMethods<RockGemmGemmWrapperInterface>,
               RockFusionRoot]>,
      AllElementTypesMatch<["filter", "input"]>,
      Arguments<(ins TensorOf<[F32, F16, BF16]>:$filter,
          TensorOf<[F32, F16, BF16]>:$input, TensorOf<[F32, F16, BF16]>:$c,
          Variadic<AnyTensor>:$elemwiseInputs, UnitAttr:$cTransposed,
          UnitAttr:$oTransposed, IndexArrayLength<4>:$padding,
          IndexArrayLength<2>:$strides, IndexArrayLength<2>:$dilations,
          OptionalAttr<RockTuningParamAttrInterface>:$params0,
          OptionalAttr<RockTuningParamAttrInterface>:$params1)>,
      Results<(outs TensorOf<[F32, F16, BF16]>:$result)> {
  let summary = "CONV-elementwise-GEMM operation";
  let description = [{
    Performs the operation out = preSecondGemmBody(conv_forward(filter, input), elemwiseInputs) * c.

    This operation performs fused CONV-elementwise-GEMM. There is an optional element-wise
    fusion just before the second GEMM, defined by `preSecondGemmBody` with inputs `elemwiseInputs`.

    If none of the `transposed` attributes are set, then `c` is [G] x N x O and the result is
    [G] x M x O, where G is the optional group dimension (which is assumed to be 1 if not set).
    Note that input and filter layouts are defined by attributes "input_layout" and "filter_layout".

    The convolution must be ungrouped: the verifier requires the filter's `g`
    dimension to be 1, and the filter and input to agree on `g` and on the
    channels per group. A grouped convolution has no conv+gemm form, because
    the second GEMM has to contract over all `g * k` channels the convolution
    produced, whereas lowering makes `g` a batch dimension and reduces within
    each group separately.

    The transpose attributes allow for the non-group dimensions of the matrix to be
    transposed. For example, if `cTransposed` is set, then the argument `c` should be
    a [G] x O x M memory.

    The parameters `gridSize`, and `blockSize` are optional as they can be
    inferred by a tuning process or a heuristic, but they must be set before
    the `conv_elementwise_gemm` is lowered into the `gridwise_attention`
    stage of the code generation pipeline.
  }];
  let hasVerifier = 1;
  let regions = (region AnyRegion:$preSecondGemmBody);
  let assemblyFormat = [{
    `{` `\n`
        ` ` `ab` `=` `conv` `(` $filter `,` $input `)` `:` type($filter) `,` type($input) `\n`
        (`ab` `=` `elementwise` (`otherIns` `(` $elemwiseInputs^ `:` type($elemwiseInputs) `)`)? $preSecondGemmBody^ `\n`)?
        `out` `=` (`tr` $oTransposed^)? `ab` `*` (`tr` $cTransposed^)? $c `:` type($c) `\n`
    `}` attr-dict `->` type($result)
  }];
}

def Rock_TransformOp
    : Rock_Op<"transform", [Pure, ViewLikeOpInterface,
                            AllElementTypesMatch<["input", "output"]>,
                            DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Arguments<(ins AnyRankedTensor:$input, Rock_TransformMapAttr:$transform)>,
      Results<(outs AnyRankedTensor:$output)> {
  let summary = "Tensor transformation";
  let description = [{
    Create a view `output` of the tensor `input` with the same element type
    such that, when the coordinates used to index into `output` are passed through
    the coordinate transformations `transforms` from left to right,
    they become coordinates into the `input` tensor.

    Both `input` and `output` are ranked tensors. rocmlirTriton works at the
    tensor level throughout, so memref operands (which this op accepted back
    when it was part of rocMLIR) are rejected.
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    $input `by` $transform attr-dict `:` type($input) `to` type($output)
  }];

  let extraClassDeclaration = [{
    Value getViewSource() { return getInput(); }
  }];
}

// untile
def Rock_UntileOp
    : Rock_Op<"untile", [Pure, AllElementTypesMatch<["source", "result"]>]>,
      Arguments<(ins AnyRankedTensor:$source)>,
      Results<(outs AnyRankedTensor:$result)> {
  let summary = "Convert a tile tensor back to a full tensor type";
  let description = [{
    The rock.untile op maps a tile tensor (e.g., from a BlockwiseLoadOp) to a
    full tensor type. It is used in InsertOutputFusionLoads to bridge loaded
    tiles back to full tensor types so that fusion ops can operate on them.
    LowerStores removes these ops when converting back to tile-level operations.
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    $source attr-dict `:` type($source) `->` type($result)
  }];
}

// store_marker
def Rock_StoreMarkerOp
    : Rock_Op<"store_marker", [Pure,
                               AllElementTypesMatch<["source", "result"]>]>,
      Arguments<(ins AnyRankedTensor:$source, TransformMapArrayAttr:$extraViews,
          Variadic<I32>:$extraIndices)>,
      Results<(outs AnyRankedTensor:$result)> {
  let summary =
      "Mark a tile tensor with output transforms and map to full tensor type";
  let description = [{
    The rock.store_marker op marks a tile tensor (e.g., from a GEMM loop result)
    with the transform information needed to write it to global memory, and
    produces the corresponding full tensor type. This op is a placeholder that:
    1. Maps from tile type (source) to full tensor type (result)
    2. Carries the output transforms (extraViews) computed during ToBlockwise
    3. Carries the grid coordinates (extraIndices) for the tile position

    In LowerStores, this op is combined with rock.store to create the final
    rock.blockwise_store with proper transform chains.

    Example:
      %tile = scf.for ... -> tensor<16x16xf32>  // GEMM loop result
      %full = rock.store_marker %tile views [<transforms>] [%g, %m, %n]
                : tensor<16x16xf32> -> tensor<1x128x128xf32>
      %fused = arith.addf %full, %bias : tensor<1x128x128xf32>
      %out = rock.store %fused to %dest by set
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    $source `views` $extraViews (`[` $extraIndices^ `]`)? attr-dict
    `:` type($source) `->` type($result)
  }];
}

// load_marker
def Rock_LoadMarkerOp
    : Rock_Op<"load_marker", [Pure,
                              AllElementTypesMatch<["source", "result"]>]>,
      Arguments<(ins AnyRankedTensor:$source, TransformMapArrayAttr:$extraViews,
          Variadic<I32>:$extraIndices, CacheModifierAttr:$cacheModifier)>,
      Results<(outs AnyRankedTensor:$result)> {
  let summary = "Mark a tensor with tiling transforms for later load lowering";
  let description = [{
    The rock.load_marker op is the dual of rock.store_marker. It marks a source
    tensor (which may be the result of transforms and/or fusion ops tracing back
    to a block argument or dense non-splat constant) with the tiling information
    needed to create an actual rock.blockwise_load.

    This op is a placeholder introduced by:
    1. ToBlockwise passes (GridwiseGemmToBlockwise, GridwiseAttnToBlockwise)
       for the GEMM/Attention input loads. In this case, the source is the
       GEMM input (possibly through a fusion chain), extraViews are the tiling
       transforms, extraIndices are grid coordinates, and the result type is
       the tile type (consumed by rock.blockwise_gemm).
    2. InsertOutputFusionLoads for extra fusion inputs in the output chain.
       In this case, the source is the extra input, extraViews are the output
       tiling transforms, extraIndices are grid coordinates, and the result
       type is the full tensor type (consumed by fusion ops).

    LowerLoads converts this op into an actual rock.blockwise_load by tracing
    back through the source chain (transforms, fusion ops, and a block argument
    or dense non-splat constant root) and combining all transforms.

    Example (GEMM input, tile result):
      %a = rock.transform %arg0 by <pre_transforms>
      %tile = rock.load_marker %a views [<tiling>] [%kIter, %g, %m, %n]
                : tensor<1x128x128xf16> -> tensor<64x64xf16>

    Example (output fusion extra input, full result):
      %bias_t = rock.transform %arg_bias by <transforms>
      %bias = rock.load_marker %bias_t views [<output_tiling>] [%g, %m, %n]
                : tensor<1x128x128xf16> -> tensor<1x128x128xf16>
      %fused = arith.addf %gemm_full, %bias
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    $source `views` $extraViews (`[` $extraIndices^ `]`)? attr-dict
    `:` type($source) `->` type($result)
  }];
}

// store
def Rock_StoreOp
    : Rock_Op<"store", [Pure,
                        AllElementTypesMatch<["source", "dest", "result"]>]>,
      Arguments<(ins AnyRankedTensor:$source, AnyRankedTensor:$dest,
          Optional<AnyRankedTensor>:$resultAlias,
          StoreMethodAttr:$storeMethod)>,
      Results<(outs AnyRankedTensor:$result)> {
  let summary = "Store tensor result to destination";
  let description = [{
    The rock.store op is a placeholder marking where stores to global memory need to happen. 
    This op is used to specify that the output of a given operation (i.e., rock.gemm) will be stored into 
    a different (tensor) location. This is needed because we have rock.transform ops that are used to 
    modify the way we load/store to memory, whereas ops like rock.gemm return a tensor result which do 
    not take into account the rock.transform ops, so rock.store ops allow us to indicate that writing to 
    the output will occur according to what the rock.transform op indicates.
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    $source `to` $dest (`alias` $resultAlias^)? `by` enum($storeMethod)
    attr-dict `:` type($source) `->` type($result) `to` type($dest)
    (`alias` type($resultAlias)^)?
  }];
  let extraClassDeclaration = [{
    Value getResultAliasOrDest() {
      Value resultAlias = getResultAlias();
      return resultAlias ? resultAlias : getDest();
    }
  }];
}

// gridwise_gemm
def Rock_GridwiseGemmOp
    : Rock_Op<"gridwise_gemm", [Pure, RockFusionRoot,
                                AttrSizedOperandSegments]>,
      Arguments<(ins Arg<TensorRankOf<GemmInputTypes, [3]>, "matrix A view">:$a,
          Arg<TensorRankOf<GemmInputTypes, [3]>, "matrix B view">:$b,
          Optional<TensorRankOf<[F8E8M0FNU, F8E4M3FN], [3]>>:$scaleA,
          Optional<TensorRankOf<[F8E8M0FNU, F8E4M3FN], [3]>>:$scaleB,
          OptionalAttr<I64Attr>:$quantBlockSize, Rock_GemmParamsAttr:$params)>,
      Results<(outs AnyRankedTensor:$c)> {
  let summary = "Gridwise GEMM";
  let description = [{
    The `rock.gridwise_gemm` op computes gridwise GEMM.

    When `scaleA` and `scaleB` are present, this op performs a block-scaled GEMM.
    The `quantBlockSize` attribute specifies the number of consecutive elements
    along the K dimension that share a single scale factor. Each scale tensor
    has its K dimension reduced by a factor of `quantBlockSize` relative to the
    corresponding data tensor (i.e., kScale = ceil(K / quantBlockSize)).
    `f8E8M0FNU` (E8M0) is the gfx950 / MXFP scale: each byte encodes a
    power-of-two exponent, value = 2^(byte - 127), and the block size is 32.
    `f8E4M3FN` is the gfx1250 WMMA scale and works at `quantBlockSize` 16
    (`v_wmma_scale16`) or 32 (`v_wmma_scale`). Do not bitcast `f8E4M3FN` to
    `i8`: `i8` means E8M0.
  }];
  let assemblyFormat = [{
    `(` $a `,` $b
        (`,` $scaleA^)? (`,` $scaleB^)? `)`
    attr-dict
    `:` type($a) `,` type($b)
       (`,` type($scaleA)^)? (`,` type($scaleB)^)?
    `->` type($c)
  }];
  let hasVerifier = 1;
}

// gridwise_attention
def Rock_GridwiseAttentionOp
    : Rock_Op<"gridwise_attention", [RecursiveMemoryEffects,
                                     RecursivelySpeculatable, RockFusionRoot,
                                     AttrSizedOperandSegments]>,
      Arguments<(ins TensorRankOf<[F32, F16, BF16, I8], [3]>:$queries,
          TensorRankOf<[F32, F16, BF16, I8], [3]>:$keys,
          TensorRankOf<[F32, F16, BF16], [3]>:$values,
          Variadic<AnyRankedTensor>:$preSoftmaxElemWiseInputs,
          Optional<TensorRankOf<[I32], [1]>>:$lastValidKVIndex,
          Optional<TensorRankOf<[I32], [1]>>:$prefixOffset, UnitAttr:$causal,
          I32Attr:$splitKV, OptionalAttr<I32Attr>:$slidingWindowLookBack,
          OptionalAttr<I32Attr>:$causalLookBack, UnitAttr:$disableQBypassLDS,
          OptionalAttr<IndexAttr>:$prePadG0M,
          OptionalAttr<IndexAttr>:$prePadG0N,
          OptionalAttr<IndexAttr>:$numRepeatsGQA,
          OptionalAttr<TypeAttr>:$softmaxType, Rock_GemmParamsAttr:$params0,
          Rock_GemmParamsAttr:$params1,
          DefaultValuedOptionalAttr<BoolAttr, "true">:$enableSoftmax,
          DefaultValuedOptionalAttr<BoolAttr,
                                    "false">:$preSoftmaxHasSplitKVTransforms)>,
      Results<(outs TensorOf<[F32, F16, BF16]>:$result,
          Optional<TensorOf<[F32, F16, BF16]>>:$lse)> {
  let summary = "Gridwise attention";
  let description = [{
    The `rock.gridwise_attention` op computes gridwise attention.

    `lastValidKVIndex` and `slidingWindowLookBack` use the same inclusive
    KV-cache index and look-back distance semantics as `rock.attention`.
    Prefix-causal masking (`causal` plus `prefixOffset`) uses unsigned `ugt`,
    so key 0 is never rejected.
  }];
  let regions = (region AnyRegion:$preSoftmaxBody);
  let assemblyFormat = [{
    `(` operands `)` `preSoftmaxOps` `=` $preSoftmaxBody attr-dict `:` type(operands)
    `->` type($result) (`,` type($lse)^)?
  }];
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    // Block arg 0 of preSoftmaxBody is the first GEMM output (QK product).
    BlockArgument getPreSoftmaxQKArgument() {
      Region &region = getPreSoftmaxBody();
      if (region.empty())
        return nullptr;
      return region.front().getArgument(0);
    }
  }];
}

// yield
def Rock_YieldOp :
    Rock_Op<"yield", [Pure, Terminator, ReturnLike]> {
  let summary = "yield for Rock loops";

  let description = [{
    Op that terminates the Rock looping constructs (currently transforming for).

    If the loops produce any values, then this op's arguments should match the types
    of those values. Otherwise, this op is implicit and can be omitted.

    Note that, in a transforming_for, you don't need to yield back the lower coordinates,
    as these are managed implicitly.
  }];

  // Yoinked from affine.yield
  let arguments = (ins Variadic<AnyType>:$operands);

  let builders = [OpBuilder<(ins),
                            [{ build($_builder, $_state, ValueRange{}); }]>];

  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}

defvar SupportedMemoryElems = [F32, F16, BF16, I1, I<4>, I8, I16, I32,
                               F8E5M2FNUZ, F8E4M3FNUZ, F8E5M2, F8E4M3FN,
                               F4E2M1FN, F8E8M0FNU];
defvar NativeMemoryOpTypes =
    [F32, F16, BF16, I<4>, I8, I16, I32, F8E5M2FNUZ, F8E4M3FNUZ, F8E5M2,
     F8E4M3FN, F4E2M1FN, F8E8M0FNU,
     VectorOfLengthAndType<[2, 4, 8, 16, 32], [F32, I32, F4E2M1FN, F8E8M0FNU]>,
     VectorOfLengthAndType<[2, 4, 8, 16], [F16, BF16]>,
     VectorOfLengthAndType<[2, 4, 8, 16, 32, 64], [I8, F8E5M2FNUZ, F8E4M3FNUZ,
                                                   F8E5M2, F8E4M3FN]>];

defvar LdsBufferTypes = GemmInputTypes # [VectorOfRankAndType<[1], GemmInputTypes>];

// blockwise_gemm
def Rock_BlockwiseGemmOp
    : Rock_Op<
          "blockwise_gemm", [Pure, AttrSizedOperandSegments,
                             DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Arguments<(ins TensorOf<GemmInputTypes>:$matrixA,
          TensorOf<GemmInputTypes>:$matrixB, TensorOf<GemmOutputTypes>:$matrixC,
          Optional<TensorOf<[F8E8M0FNU, F8E4M3FN, I8]>>:$matrixScaleA,
          Optional<TensorOf<[F8E8M0FNU, F8E4M3FN, I8]>>:$matrixScaleB,
          OptionalAttr<I64Attr>:$quantBlockSize,
          OptionalAttr<TypeAttr>:$matrixAOrigElemType,
          OptionalAttr<TypeAttr>:$matrixBOrigElemType,
          OptionalAttr<BoolAttr>:$matrixAKPack,
          OptionalAttr<BoolAttr>:$matrixBKPack)>,
      Results<(outs TensorOf<GemmOutputTypes>:$result)> {
  let summary = "Blockwise GEMM";
  let description = [{
    The `rock.blockwise_gemm` op does GEMM at workgroup (block) level.

    When `matrixScaleA` and `matrixScaleB` are present, this op performs a
    block-scaled GEMM. The `quantBlockSize` attribute specifies the number of
    consecutive elements along the K dimension that share a single scale factor.
    Each scale tensor has its K dimension reduced by a factor of `quantBlockSize`
    relative to the corresponding data tensor (i.e., kScale = ceil(K / quantBlockSize)).
    `f8E8M0FNU` (E8M0) is the gfx950 / MXFP scale: each byte encodes a
    power-of-two exponent, value = 2^(byte - 127), and the block size is 32.
    `i8` is that same E8M0 encoding after a bitcast. `f8E4M3FN` is the gfx1250
    WMMA scale and works at block size 16 (`v_wmma_scale16`) or 32
    (`v_wmma_scale`). Do not bitcast `f8E4M3FN` to `i8`. An `f8E4M3FN` scale is
    legal for fp4 x fp4 on both sides, or for mixed fp8/fp4 when it sits on
    the fp4 operand and the fp8 operand uses E8M0.

    During RockToTTIR lowering, this op maps to `tt.dot_scaled` when scales are
    present. The scale element type is preserved: `i8` is E8M0 for the gfx950
    V_MFMA_SCALE_F32_*_F8F6F4 path, and `f8E4M3FN` is the gfx1250 WMMA scale.

    We might lower to `tt.dot_scaled` even if there are no scales as well, when
    `matrixAOrigElemType` or `matrixBOrigElemType` are defined. This is to avoid
    using `tt.dot` if we changed the datatype of A or B, it would be represented
    as i8 but it's really `matrixAOrigElemType`/`matrixBOrigElemType`.
    
    When LegalizeFloatTypes converts sub-byte float types (e.g.
    f4E2M1FN) to integer types (i4, then packed to i8),
    `matrixAOrigElemType`/`matrixBOrigElemType` preserve the original float type
    for tt.dot_scaled. `matrixAKPack`/`matrixBKPack` indicate whether the
    packing dimension was K (true) or D (false).
  }];
  let assemblyFormat = [{
    `(` $matrixA  (`scaled` `by` $matrixScaleA^)? `,`
        $matrixB (`scaled` `by` $matrixScaleB^)? `,`
        $matrixC `)` attr-dict
    `:` type($matrixA) (`scaled` `by` type($matrixScaleA)^)? `,`
        type($matrixB) (`scaled` `by` type($matrixScaleB)^)? `,`
        type($matrixC)
    `->` type($result)
  }];
  let extraClassDeclaration = [{
    /// Index of the contraction (K) dimension.
    static constexpr unsigned getKDimIdx(bool isA) { return isA ? 1 : 0; }

    /// Index of the non-contraction dimension (M for `matrixA`, N for
    /// `matrixB`).
    static constexpr unsigned getDDimIdx(bool isA) { return isA ? 0 : 1; }

    /// Size of this block's contraction (K) dimension.
    int64_t getKDim() {
      return ::llvm::cast<::mlir::ShapedType>(getMatrixA().getType())
          .getShape()[getKDimIdx(/*isA=*/true)];
    }
  }];
  let hasVerifier = 1;
}

// blockwise_load
def Rock_BlockwiseLoadOp
    : Rock_Op<
          "blockwise_load", [Pure, AllElementTypesMatch<["source", "result"]>,
                             DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Arguments<(ins Arg<TensorOf<NativeMemoryOpTypes>,
                         "source global memory">:$source,
          Variadic<I32>:$sourceIndices, CacheModifierAttr:$cacheModifier)>,
      Results<(outs AnyRankedTensor:$result)> {
  let summary = "Blockwise load from global memory";
  let description = [{
    The `rock.blockwise_load` op loads at workgroup (block) level.
    We will load data from global memory.

    The `cacheModifier` attribute is a cache modifier hint (mirroring
    triton::CacheModifier) forwarded to the lowered tt.load.
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    $source (`[` $sourceIndices^ `]`)? attr-dict
    `:` type($source) `->` type($result)
  }];
}

// blockwise_load_ptr
def Rock_BlockwiseLoadPtrOp
    : Rock_Op<"blockwise_load_ptr", [AllShapesMatch<["pointerTensor",
                                                     "maskTensor", "result"]>]>,
      Arguments<(ins Arg<RankedTensorOf<PtrTypes>,
                         "Pointer tensor", [MemRead]>:$pointerTensor,
          Arg<RankedTensorOf<[I1]>, "Mask tensor">:$maskTensor,
          CacheModifierAttr:$cacheModifier)>,
      Results<(outs TensorOf<NativeMemoryOpTypes>:$result)> {
  let summary = "Blockwise load from global memory";
  let description = [{
    The `cacheModifier` attribute is a cache modifier hint (mirroring
    triton::CacheModifier) forwarded to the lowered tt.load.
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    $pointerTensor `[` $maskTensor `]` attr-dict
    `:` type($pointerTensor) `,` type($maskTensor) `->` type($result)
  }];
}

/// Marking rock.blockwise_store as Pure currently makes sense, but
/// it might be risky in the future if we implement mega-kernel support.
/// Consider the following example:
///
/// %result = rock.blockwise_store %tile, %dest
/// ...
/// global GPU sync
/// ...
/// %tile = rock.blockwise_load %tileSrc
///
/// Where %tileSrc overlaps %dest in memory. This might not make sense logically,
/// as rock.blockwise_store doesn't store to %dest, it just returns %result.
///
/// See more details in: 
/// https://github.com/ROCm/rocmlirTriton/pull/165#issuecomment-4379381305

// blockwise_store
def Rock_BlockwiseStoreOp
    : Rock_Op<"blockwise_store",
              [Pure, AttrSizedOperandSegments,
               DeclareOpInterfaceMethods<RockWriterOpInterface>,
               AllElementTypesMatch<["source", "dest", "result"]>]>,
      Arguments<(ins Arg<TensorOf<NativeMemoryOpTypes>, "source">:$source,
          Arg<TensorOf<NativeMemoryOpTypes>, "destination view">:$dest,
          Optional<AnyRankedTensor>:$resultAlias, Variadic<I32>:$extraIndices,
          StoreMethodAttr:$storeMethod)>,
      Results<(outs AnyRankedTensor:$result)> {
  let summary = "Write out values to transformed destination";

  let description = [{
  }];

  let assemblyFormat = [{
    attr-dict $source  `->` $dest (`alias` $resultAlias^)?
    (`[` $extraIndices^ `]`)? `by` enum($storeMethod)
    `:` type($source) `->` type($dest) (`alias` type($resultAlias)^)?
    `->` type($result)
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    Value getResultAliasOrDest() {
      Value resultAlias = getResultAlias();
      return resultAlias ? resultAlias : getDest();
    }
  }];
}

// blockwise_store_ptr
def Rock_BlockwiseStorePtrOp
    : Rock_Op<"blockwise_store_ptr",
              [AllShapesMatch<["pointerTensor", "maskTensor", "source"]>]>,
      Arguments<(ins Arg<RankedTensorOf<PtrTypes>,
                         "Pointer tensor", [MemWrite]>:$pointerTensor,
          Arg<RankedTensorOf<[I1]>, "Mask tensor">:$maskTensor,
          Arg<TensorOf<NativeMemoryOpTypes>, "source">:$source,
          StoreMethodAttr:$storeMethod)> {
  let summary = "Write out values to transformed destination";

  let description = [{
  }];

  let assemblyFormat = [{
    attr-dict $source  `->` $pointerTensor `(` $maskTensor `)` `by` enum($storeMethod)
    `:` type($source) `->` type($pointerTensor) `(` type($maskTensor) `)`
  }];
  let hasVerifier = 1;
}

def Rock_TransformsToPtrOp
    : Rock_Op<"transforms_to_ptr", [Pure, AllShapesMatch<["pointers", "mask"]>,
                                    DeclareOpInterfaceMethods<
                                        InferTypeOpInterface>]>,
      Arguments<(ins Arg<TensorOf<NativeMemoryOpTypes>, "source">:$source,
          Variadic<I32>:$extraIndices)>,
      Results<(outs RankedTensorOf<PtrTypes>:$pointers,
          RankedTensorOf<[I1]>:$mask)> {
  let summary = "Convert transforms to pointer and mask tensors";

  let description = [{
    Converts a transformed tensor into pointer and mask tensors.
    The pointer tensor contains i32 offsets and the mask tensor contains i1 validity flags.
  }];

  let hasVerifier = 1;
  let assemblyFormat = [{
    attr-dict $source (`[` $extraIndices^ `]`)?
    `:` type($source) `->` type($pointers) `,` type($mask)
  }];
}

// blockwise_reduction
def Rock_BlockwiseReduceOp
    : Rock_Op<"blockwise_reduce",
              [Pure, AllElementTypesMatch<["input", "result"]>,
               DeclareOpInterfaceMethods<InferTypeOpInterface>]>,
      Arguments<(ins AnyRankedTensor:$input, IndexAttr:$axis,
          ReduceMethodAttr:$reduceMethod)>,
      Results<(outs AnyRankedTensor:$result)> {
  let summary = "Blockwise reduce operation";
  let description = [{
    The `rock.blockwise_reduce` op does reduce at a blockwise level and
    to fill all elements of the input tensor with reduced values. 
  }];
  let hasVerifier = 1;
  let assemblyFormat = [{
    enum($reduceMethod) $input attr-dict `:` type($input) `->` type($result)
  }];
}

def Rock_CastToPtrOp
    : Rock_Op<"cast_to_ptr", [Pure, AllShapesMatch<["src", "result"]>]> {
  let summary = "Cast a tensor to a pointer tensor";

  let description = [{
    Casts a tensor to a pointer tensor representation.
  }];

  let arguments = (ins RankedTensorOf<PtrTypes>:$src);

  let results = (outs AnyRankedTensor:$result);

  let hasVerifier = 1;
  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

def Rock_ExtractPtrOp : Rock_Op<"extract_ptr", [Pure]> {
  let summary = "Extract a pointer from a tensor as an i32 or i64 placeholder";

  let description = [{
    The `rock.extract_ptr` op extracts the base pointer from a tensor and
    returns it as an i32 or i64 placeholder for the real !tt.ptr. Its width is
    chosen to match the offset arithmetic it feeds (i64 when 64-bit indexing is
    required) so the base+offset add type-checks; RockTensorToTritonPtr later
    replaces it with either the actual !tt.ptr kernel argument or a pointer to
    an internal GPU global for a dense non-splat constant.
  }];

  let arguments = (ins AnyRankedTensor:$source);

  let results = (outs AnyTypeOf<PtrTypes>:$result);

  let hasVerifier = 1;
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

#endif // ROCK_OPS
