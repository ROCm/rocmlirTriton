//===- AmdArchDb.h - Database of AMD GPU features ------------------===//
//
// Part of the MLIR Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_ROCK_IR_AMDARCHDB_H
#define MLIR_DIALECT_ROCK_IR_AMDARCHDB_H

#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include <optional>
#include <tuple>

namespace mlir {

namespace triton {
namespace amdgpu {
enum class ISAFamily;
} // namespace amdgpu
} // namespace triton

namespace rock {

/// Result of checking matrix acceleration support
enum class MatrixAccelKind {
  None,       /// No hardware acceleration available
  MFMA,       /// AMD CDNA Matrix Fused Multiply-Add
  WMMA,       /// AMD RDNA Wave Matrix Multiply-Accumulate
  ScaledMFMA, /// AMD CDNA4 Scaled Matrix Fused Multiply-Add (F8/F6/F4 with scales)
  ScaledWMMA  /// AMD gfx1250 Scaled Wave Matrix Multiply-Accumulate (F8/F4 with scales)
};

/// Whether this operand and scale combination is legal for scaled WMMA on
/// `arch`, as Triton's WmmaScaleIntrinsic::supportsScaleTypes decides it for
/// the arch's WMMA version. An arch with no scaled WMMA instruction in
/// Triton's table has no legal pair. Only gfx1250 has one today
/// (`v_wmma_scale*` and `v_wmma_scale16*`, the block-32 and block-16 forms of
/// the 16x16x128 f8f6f4 instruction), and both block sizes accept the same
/// pairs.
///
/// `scaleA` / `scaleB` element types are `f8E8M0FNU`, `f8E4M3FN`, or `i8` (the
/// E8M0 bitcast). fp8 operands need an E8M0 scale; fp4 operands take either,
/// but fp4 x fp4 needs the same scale format on both sides. The instruction
/// can also encode f6 (f6E2M3FN / f6E3M2FN), but Triton does not lower those
/// encodings, so they are rejected here.
bool isLegalScaledWmmaTypeCombo(StringRef arch, Type elemA, Type scaleA,
                                Type elemB, Type scaleB);

/// Check if hardware matrix acceleration (MFMA or WMMA) is available
/// for the given architecture and data types.
///
/// \param arch The target architecture string (e.g., "gfx942", "gfx1100")
/// \param inputTypeA Element type of the first input matrix
/// \param inputTypeB Element type of the second input matrix
/// \param scaleAType Optional scale tensor type for input A. If provided
///                   (non-null), indicates this is a scaled GEMM operation.
/// \param scaleBType Optional scale tensor type for input B. If provided
///                   (non-null), indicates this is a scaled GEMM operation.
/// \param quantBlockSize Optional scale block size. If provided, scaled WMMA
///                   needs the instruction for that block size (16 or 32);
///                   otherwise either block size is enough.
/// \return The kind of matrix acceleration available, or None if not supported
///
/// Scaled GEMM behavior (when scaleAType or scaleBType is provided):
/// - If input types don't match requirements, falls back to regular
///   (non-scaled) MFMA/WMMA if available for the given types
MatrixAccelKind
getMatrixAccelKind(StringRef arch, Type inputTypeA, Type inputTypeB,
                   Type scaleAType = Type(), Type scaleBType = Type(),
                   std::optional<int64_t> quantBlockSize = std::nullopt);

/// Get the matrix acceleration kind for a GEMM operation.
/// Note: This does not check for scale types - use the full getMatrixAccelKind()
/// with explicit scale types for scaled operations.
MatrixAccelKind getMatrixAccelKind(StringRef arch,
                                   RockGemmWrapperInterface gemmOp);

/// Extract the bare gfx token from an architecture string, stripping any
/// target-triple prefix and `:feature` suffixes.
std::tuple<StringRef, unsigned> parseArchString(StringRef arch);

/// Whether `arch` names a chip Rock can target, i.e. one Triton assigns an
/// ISA family. The other queries here treat an unknown chip as a programming
/// error, so input from outside the compiler should be checked with this
/// first.
bool isKnownArch(StringRef arch);

/// Extract the ISAFamily and chip name from an architecture string. The chip
/// name is the bare gfx token (e.g. "gfx1100"), with any target-triple prefix
/// and `:feature` suffixes stripped.
std::tuple<triton::amdgpu::ISAFamily, StringRef> getArch(StringRef arch);

/// Whether this architecture belongs to the CDNA (data-center, "big GPU")
/// line. Mirrors Triton's `triton::amdgpu::isCDNA`, which counts gfx1250 as
/// CDNA even though its matrix instructions are WMMA.
bool isCDNA(StringRef arch);

/// Whether this architecture belongs to the RDNA (consumer) line. Mirrors
/// Triton's `triton::amdgpu::isRDNA`. Note that gfx906 (GCN5_1) is in neither
/// line, so `isCDNA` and `isRDNA` are not complements.
bool isRDNA(StringRef arch);

/// The MFMA instruction-set generation of this arch (2 for CDNA2 .. 4 for
/// CDNA4), as Triton's MfmaIntrinsic::selectFor takes it; 0 without MFMA.
int getMfmaVersion(StringRef arch);

/// The WMMA instruction-set generation of this arch (1 for RDNA3, 2 for RDNA4,
/// 3 for CDNA5), as Triton's WmmaIntrinsic::selectFor takes it; 0 without WMMA.
int getWmmaVersion(StringRef arch);

/// Check if hardware matrix acceleration is available for the given GEMM op.
/// Returns true if any acceleration (MFMA, WMMA, ScaledMFMA, ScaledWMMA)
/// is available for the operation's types on the specified architecture.
bool hasAccel(StringRef arch, RockGemmWrapperInterface gemmOp);

/// Same as above but for gemm+gemm
std::pair<MatrixAccelKind, MatrixAccelKind>
getMatrixAccelKind(StringRef arch, RockGemmGemmWrapperInterface gemmOp);

/// Same as above but for gemm+gemm
bool hasAccel(StringRef arch, RockGemmGemmWrapperInterface gemmOp);

/// The K extent of the narrowest matrix instruction this arch offers for the
/// given operand types, at an instruction tile of `instrNonKDim` x
/// `instrNonKDim`. Fails when the arch has no matrix instruction for them,
/// which callers should read as "no instruction constrains K here" rather than
/// as an error.
///
/// `instrNonKDim` is the `matrixInstrNonkdim` perf-config field, and is ignored
/// on WMMA, whose instructions are all 16x16.
FailureOr<int64_t> getAccelInstrMinKDim(StringRef arch, Type inputTypeA,
                                        Type inputTypeB, uint32_t instrNonKDim,
                                        Type scaleAType = Type(),
                                        Type scaleBType = Type());

/// Same as above, for the operand types of a GEMM operation.
FailureOr<int64_t> getAccelInstrMinKDim(StringRef arch,
                                        RockGemmWrapperInterface gemmOp,
                                        uint32_t instrNonKDim);

/// Get minimum number of CUs per arch
int64_t getMinNumCU(StringRef arch);

/// Get maximum number of chiplets per arch
int64_t getMaxNumChiplets(StringRef arch);

/// Infer the active chiplet count from the architecture and live CU count.
int64_t inferNumChiplets(StringRef arch, int64_t numCUs);

/// Get maximum number of waves per EU per arch, from LLVM's AMDGPU target
/// parser.
int64_t getMaxWavesPerEU(StringRef arch);

/// Get the SIMD VGPR file size per execution unit for this arch, at the wave
/// size Triton compiles for, from LLVM's AMDGPU target parser. This is the
/// register file the backend allocates against, so a budget derived from it
/// matches what compiles without spilling.
int64_t getVGPRsPerEU(StringRef arch);

/// Whether Triton emits a WMMA instruction that multiplies `elemA` by `elemB`
/// and accumulates in the 16-bit float type `accType` (f16 or bf16). Read from
/// Triton's WMMA intrinsic table, and only on WMMA v3 and later: the table also
/// has 16-bit accumulators on v1 / v2 (gfx11 / gfx12), but Triton's
/// chooseWmmaInstruction (AccelerateAMDMatmul.cpp) does not offer them there
/// and widens such an accumulator to f32. Instructions the target's variant
/// disables (gfx1250-strict's restricted WMMA) do not count.
bool supports16BitAccumulation(StringRef arch, Type elemA, Type elemB,
                               Type accType);

/// Whether this architecture has any FP8 matrix-acceleration intrinsics
/// (MFMA on CDNA3+, WMMA on RDNA4+ / GFX1250). Independent of any specific
/// operation; useful for gating test suites that require an FP8 hardware
/// reference (e.g. hipBLASLt validation).
bool archSupportsAccelFp8(StringRef arch);

/// Whether this architecture has scaled-GEMM matrix acceleration (scaled
/// MFMA on CDNA4 / gfx950, scaled WMMA on GFX1250).
bool archSupportsScaledGemm(StringRef arch);

/// Whether this architecture accepts `f8E4M3FN` block scales. Only gfx1250
/// (WMMA version 3) does: both `v_wmma_scale` (block 32) and `v_wmma_scale16`
/// (block 16) have a scale-format field. Scaled MFMA (gfx950) reads every
/// scale as E8M0, and other architectures have no scaled matrix instruction.
bool archSupportsE4M3BlockScales(StringRef arch);

/// Whether this architecture can lower a scaled GEMM whose sub-byte (fp4)
/// operand is packed along the non-K (M/N) dimension rather than K.
bool archSupportsNonKPackedScaledInput(StringRef arch);

/// Get wave size
int64_t getWaveSize(StringRef arch);

/// Get LDS size
int64_t getLDSSize(StringRef arch);

/// Get the size in bytes of the last-level cache for this chip (the AMD
/// Infinity Cache / MALL where present, otherwise the L2), taking the maximum
/// across the cache configurations that chip ships in. Chips whose caches AMD
/// has not published are estimated from their closest published sibling, or
/// fall back to the maximum across their ISA family.
int64_t getLastLevelCacheSize(StringRef arch);

/// Width in bits of the num_records field of a buffer resource descriptor (V#)
/// on this arch, from LLVM's AMDGPU target parser: 32 on most targets, 45 on
/// those whose descriptor carries a wider extent (gfx1250).
int64_t getBufferNumRecordsWidth(StringRef arch);

/// Whether the architecture supports multi-CTA
bool supportsMultiCTALaunch(StringRef arch);

/// Get maximum number of CTAs for cluster launch.
/// Returns 1 if multi-CTA is not supported.
int64_t getMaxNumCTAs(StringRef arch);

/// Get the maximum supported `kpack` perf-config value for this arch.
int64_t getMaxKpack(StringRef arch);

/// Whether a non-power-of-two `kPerBlock` perf-config value may be used on this
/// arch, i.e. whether the K loop may be peeled into power-of-two segments.
bool supportsNonPow2KPerBlock(StringRef arch);

/// Whether an f32 `tt.dot` should be emulated with the 3xBF16 trick
/// (`InputPrecision::BF16x3`) instead of being issued as an IEEE f32 dot.
/// This is the heuristic behind the `useBf16x3ForF32` perfConfig knob's `-1`
/// setting; an explicit `0`/`1` in the perfConfig overrides it.
bool preferBf16x3ForF32Dot(StringRef arch);

/// Whether this architecture can run a kernel in either WGP or CU wavefront
/// execution mode, i.e. whether the choice made by the `useCuMode` perfConfig
/// knob means anything.
///
/// This asks LLVM's AMDGPU target parser for the `supports-wgp` feature of the
/// GPU rather than keeping a list of architectures here, so it follows LLVM:
/// true for gfx10, gfx11 (including gfx115x), gfx12 and gfx13; false for gfx9
/// (CDNA) and for gfx125x, which only has CU mode.
bool supportsWgpMode(StringRef arch);

/// Resolves the tri-state `useCuMode` knob (`kKnobDefault`, `0`, or `1`) to
/// whether kernels for `arch` are compiled in CU mode.
///
/// `kKnobDefault` keeps the compiler's own default, which is WGP mode, so the
/// default behaviour never depends on this knob. A request for CU mode on an
/// architecture that does not support choosing (see `supportsWgpMode`) is
/// ignored, so it is always safe to pass the knob through unconditionally.
///
/// CU mode is a property of the whole kernel, and two things depend on it: the
/// kernel descriptor's `workgroup_processor_mode` bit, and Triton's barrier
/// lowering, which may drop the L0 vector-cache invalidate only when all waves
/// of a workgroup share one L0. Both must be derived from this one function so
/// they cannot disagree.
bool resolveCuMode(StringRef arch, int64_t useCuMode);

/// Check if architecture supports TDM (Tensor Descriptor Memory)
bool supportsTDM(StringRef arch);

/// Whether emitting a `__ocml_tanh_f32` call on this architecture ends up as
/// the native `v_tanh_f32` instruction.
///
/// This is a question about Triton, not about the hardware. The rewrite that
/// turns the call into `llvm.amdgcn.tanh.f32` lives in Triton's
/// `convert-builtin-func-to-llvm` pass
/// (`third_party/amd/lib/TritonAMDGPUToLLVM/BuiltinFuncToLLVM.cpp`) and is
/// gated on `ISAFamily::CDNA5` exactly, so this mirrors that gate rather
/// than LLVM's `FeatureTanhInsts`.
///
/// Implemented as an exhaustive switch over the ISA families rather than an
/// equality against GFX1250, so that a Triton bump adding a family fails to
/// compile until someone re-reads that gate. Nothing else catches it moving.
bool tritonLowersTanhToNativeInst(StringRef arch);

} // namespace rock
} // namespace mlir

#endif // MLIR_DIALECT_ROCK_IR_AMDARCHDB_H
