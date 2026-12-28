//===- Pipelines.h - Rock pipelines ---------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This header file defines prototypes of all sparse tensor pipelines.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_ROCK_PIPELINES_H_
#define MLIR_DIALECT_ROCK_PIPELINES_H_

#include "mlir/Dialect/Rock/utility/KnobUtils.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"

using namespace mlir::detail;
using namespace llvm::cl;

namespace mlir {
namespace rock {

//===----------------------------------------------------------------------===//
// Building and Registering.
//===----------------------------------------------------------------------===//

//===--- Highlevel Pipeline
//------------------------------------------------===//
struct HighlevelOptions : public PassPipelineOptions<HighlevelOptions> {

  PassOptions::Option<bool> disableRock{
      *this, "disable-rock",
      desc("Disable Rock dialect targeting when bufferizing"), init(false)};
  /// Only affects the Rock (kernel) path; the CPU path lowered by
  /// `rocmlir-custom-tosa-to-linalg` always keeps IEEE NaN semantics.
  PassOptions::Option<bool> disableFastMath{
      *this, "disable-fast-math",
      desc("Preserve IEEE NaN semantics when `rock-tosa-to-elementwise` "
           "lowers float-to-int casts (by default those lowerings assume no "
           "NaN operand)"),
      init(false)};
};

/// Adds the `highlevel` pipeline to the `OpPassManager`.
void buildHighlevelPipeline(OpPassManager &pm,
                            const HighlevelOptions &options = {});

//===--- Kernel Pipeline --------------------------------------------------===//
struct KernelOptions : public PassPipelineOptions<KernelOptions> {

  PassOptions::Option<std::string> arch{
      *this, "arch", desc("AMDGPU ISA version: e.g. gfx908"), init("")};
  /// When false (default), run `rock-allow-fast-math-flags` twice. The first
  /// run is before `rock-to-ttir`, so a redundant rounded cast folds away
  /// before that pass rejects it. The second is right after `rock-to-ttir`,
  /// ahead of `rock-fold-clamp-to-triton`, which relies on the `nnan` flags it
  /// attaches, and it also flags the reduction combiners `rock-to-ttir`
  /// creates. Set to true to skip both runs
  /// and to hold `rock-to-ttir` to IEEE f32 dots.
  PassOptions::Option<bool> disableFastMath{
      *this, "disable-fast-math",
      desc("Skip `rock-allow-fast-math-flags` (and with it the clamp fold) "
           "(by default the pass runs and tags floating-point ops with "
           "fastmath flags like `arcp`/`contract`/`reassoc`/`nsz`/`afn` for "
           "reciprocal-style and FMA-friendly lowering), and keep every f32 "
           "`tt.dot` at IEEE precision"),
      init(false)};
};

/// Adds the GEMM/conv/attention `kernel` pipeline to the `OpPassManager`.
void buildKernelPipeline(OpPassManager &pm, const KernelOptions &options = {});

/// Adds the standalone nongemm pipeline to the `OpPassManager`. A nongemm
/// kernel is a graph of views and elementwise ops, optionally ending in a
/// single `rock.reduce`, with no GEMM/conv/attention root; it needs no tuning
/// parameters.
void buildNonGemmPipeline(OpPassManager &pm, const KernelOptions &options = {});

/// Adds final passes common to kernel pipelines
void buildKernelPipelineTail(OpPassManager &pm,
                             const KernelOptions &options = {});

//===--- Triton Pipeline --------------------------------------------------===//
struct TritonOptions : public PassPipelineOptions<TritonOptions> {

  PassOptions::Option<std::string> arch{
      *this, "arch", desc("AMDGPU ISA version: e.g. gfx908"), init("")};
  PassOptions::Option<int> numWarps{*this, "numWarps", desc("Number of warps"),
                                    init(4)};
  PassOptions::Option<int> numCTAs{*this, "numCTAs", desc("Number of CTAs"),
                                   init(1)};
  PassOptions::Option<int> fmaWaveSplitK{
      *this, "fmaWaveSplitK",
      desc("RDNA FP32 K slices per CTA; allows reassociation (1 disables)"),
      init(1)};
  PassOptions::Option<int> numStages{*this, "numStages",
                                     desc("Number of stages"), init(2)};
  PassOptions::Option<int> matrixInstrNonkdim{
      *this, "matrixInstrNonkdim", desc("Matrix instruction non-k dimension"),
      init(16)};
  PassOptions::Option<int> kpack{*this, "kpack", desc("kpack"), init(1)};
  PassOptions::Option<bool> allowFlushDenorm{
      *this, "allowFlushDenorm", desc("Whether to allow flush denorm"),
      init(true)};

  // Triton knobs.
  PassOptions::Option<int64_t> useAsyncCopy{
      *this, "useAsyncCopy",
      desc("Override async-copy schedule (kKnobDefault=arch default, "
           "0=off, 1=on)"),
      init(kKnobDefault)};
  PassOptions::Option<int64_t> useBlockPingpong{
      *this, "useBlockPingpong",
      desc("Override block-pingpong schedule (kKnobDefault=arch default, "
           "0=off, 1=on)"),
      init(kKnobDefault)};
  PassOptions::Option<int64_t> useInThreadTranspose{
      *this, "useInThreadTranspose",
      desc("Override in-thread-transpose pass (kKnobDefault=arch default, "
           "0=off, 1=on)"),
      init(kKnobDefault)};
  PassOptions::Option<int64_t> useBufferOps{
      *this, "useBufferOps",
      desc("Override use-buffer-ops (kKnobDefault=on, 0=off, 1=on)"),
      init(kKnobDefault)};
  PassOptions::Option<int64_t> useBufferAtomics{
      *this, "useBufferAtomics",
      desc("Override use-buffer-atomics (kKnobDefault=on, 0=off, 1=on; "
           "requires useBufferOps to be on)"),
      init(kKnobDefault)};
  // Debug-only, intentionally not part of the perfConfig
  // It can still bet via:
  // `rocmlir-opt
  // --pass-pipeline='builtin.module(rock-triton-pipeline{bufferOpsAnalyzeSmallTensorRange=1
  // ...})'`.
  PassOptions::Option<int64_t> bufferOpsAnalyzeSmallTensorRange{
      *this, "bufferOpsAnalyzeSmallTensorRange",
      desc("Override small-tensor range analysis in convert-to-buffer-ops "
           "(kKnobDefault=off, 0=off, 1=on; requires useBufferOps to be on). "
           "Debug-only override; not a perfConfig knob."),
      init(kKnobDefault)};
  PassOptions::Option<int64_t> useReductionLayout{
      *this, "useReductionLayout",
      desc("Gate the rock-set-reduction-layout pass (warp redistribution "
           "onto the reduction dim). kKnobDefault=-1 (heuristic, currently "
           "off), 0=off, 1=on. Not tuned; opt-in via the perfConfig."),
      init(kKnobDefault)};
  PassOptions::Option<int64_t> useOptimizeEpilogue{
      *this, "useOptimizeEpilogue",
      desc("Gate Triton's OptimizeEpilogue pass. kKnobDefault=-1 uses the "
           "rocMLIR store-tail heuristic, 0=off, 1=unconditionally on. Not "
           "tuned."),
      init(kKnobDefault)};
  PassOptions::Option<int64_t> useCuMode{
      *this, "useCuMode",
      desc("Wavefront execution mode on architectures that support both WGP "
           "and CU mode (rock::supportsWgpMode). kKnobDefault=-1 keeps the "
           "compiler default (WGP), 0=WGP, 1=CU. Ignored elsewhere. Must match "
           "the backend pipeline's useCuMode."),
      init(kKnobDefault)};
};

/// Adds the `triton` pipeline to the `OpPassManager`.
void buildTritonPipeline(OpPassManager &pm, const TritonOptions &options = {});

//===--- Backend Pipeline -------------------------------------------------===//
//
// GPU-only compilation phase. Takes Triton/LLVM-dialect kernels and produces
// a HSACO binary in the `triton.hsaco` module attribute.
struct BackendOptions : public PassPipelineOptions<BackendOptions> {

  PassOptions::Option<std::string> triple{
      *this, "triple", desc("AMDGPU target triple: amdgcn-amd-amdhsa"),
      init("")};
  PassOptions::Option<std::string> chip{
      *this, "chip", desc("AMDGPU ISA version: e.g. gfx908"), init("")};
  PassOptions::Option<std::string> features{
      *this, "features", desc("AMDGPU target features"), init("")};
  PassOptions::Option<int32_t> optLevel{
      *this, "opt-level", desc("GPU compiler optimization level"), init(3)};
  PassOptions::Option<bool> compile{
      *this, "compile", desc("should the serailization pass be run"),
      init(true)};
  PassOptions::Option<int> numWarps{*this, "numWarps", desc("Number of warps"),
                                    init(4)};
  PassOptions::Option<int> numCTAs{*this, "numCTAs", desc("Number of CTAs"),
                                   init(1)};
  PassOptions::Option<int> wavesPerEU{*this, "wavesPerEU",
                                      desc("Number of waves per EU"), init(0)};
  PassOptions::Option<bool> enableFpFusion{
      *this, "enableFpFusion", desc("Whether to enable FP fusion"), init(true)};
  PassOptions::Option<bool> allowFlushDenorm{
      *this, "allowFlushDenorm", desc("Whether to allow flush denorm"),
      init(true)};
  PassOptions::Option<std::string> llvmFnAttrs{
      *this, "llvmFnAttrs",
      desc("Debug-only override: comma-separated LLVM function attributes "
           "(name or name=value) applied to the kernel after Triton's "
           "attributes."),
      init("")};
  PassOptions::Option<int> useExpertScheduling{
      *this, "useExpertScheduling",
      desc("Override AMDGPU expert-scheduling codegen flag "
           "(kKnobDefault=arch default (on for gfx1250), 0=off, 1=on). "
           "Debug-only override; not a perfConfig knob."),
      init(kKnobDefault)};
  PassOptions::Option<int64_t> useCuMode{
      *this, "useCuMode",
      desc("Wavefront execution mode on architectures that support both WGP "
           "and CU mode (rock::supportsWgpMode). kKnobDefault=-1 keeps the "
           "compiler default (WGP), 0=WGP, 1=CU. Ignored elsewhere. Must match "
           "the triton pipeline's useCuMode."),
      init(kKnobDefault)};
};

/// Adds the `backend` pipeline (GPU compilation only) to the `OpPassManager`.
void buildBackendPipeline(OpPassManager &pm,
                          const BackendOptions &options = {});

/// Adds the CPU/host lowering pass sequence to the `OpPassManager`.
void buildHostLoweringPipeline(OpPassManager &pm,
                               StringRef dumpCpuSchedules = "");

/// Registers all pipelines for the `rock` dialect.
void registerPipelines();

} // namespace rock
} // namespace mlir

#endif // MLIR_DIALECT_ROCK_PIPELINES_H_
