//===-- mlir-c/Dialect/MIGraphX.h - C API for MIGraphX dialect --------*- C
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_C_DIALECT_MIGRAPHX_H
#define MLIR_C_DIALECT_MIGRAPHX_H

#include "mlir-c/IR.h"
#include "mlir-c/Pass.h"

#ifdef __cplusplus
extern "C" {
#endif

// Version 2: Use bare pointer ABI (kernels take just a pointer to the data
// buffer, not an entire memref struct). Also introduces this constant.
// Version 3: mlirMIGraphXAddBackendPipeline() to get full arch name instead of
// split strings of triple/chip/features
// Version 4: The MLIR shaped type is added to better represent MIGRaphX's
// native type
// Version 5: Breaking changes:
//   - mlirMIGraphXAddBackendPipeline() now takes a MlirMIGraphXBackendOptions*
//     (arch, perfConfig, optLevel) instead of separate arch/perfConfig args.
//   - mlirGetKernelAttrs() returns uint32_t[3] {block_size, grid_size,
//     cluster_size} instead of uint32_t[2] {block_size, grid_size}.
//   - Removed: mlirGetKernelInfo(), mlirMIGraphXAddApplicabilityPipeline().
// Version 6: Adds mlirMIGraphXLDSUsageFitsArch() to check whether the
// estimated LDS usage of a GEMM+GEMM/attention problem fits within the target
// arch's shared-memory capacity.
// Version 7: Adds the `rock.lds_carveout` kernel attribute,
// mlirMIGraphXGetLDSSize() and mlirMIGraphXLDSUsageFitsArchWithCarveout() for
// architectures with a configurable L1/LDS split.
// Version 8: Adds MlirMIGraphXConvolveOptions, MlirMIGraphXConvolveKind,
// mlirMIGraphXAddHighLevelPipelineWithConvolve(),
// mlirMIGraphXAddBackendPipelineWithConvolve() and
// mlirMIGraphXGetConvolveKind() for on-chip convolution chain fusion.
//
// In this tree the version 7 and 8 entry points are compatibility
// implementations: architectures have a fixed LDS size, the convolve options
// leave the pipelines unchanged, and mlirMIGraphXGetConvolveKind() reports
// MlirMIGraphXConvolveNone. A tree that supports them provides the real
// behavior behind the same signatures.
#define MLIR_MIGRAPHX_DIALECT_API_VERSION 8

typedef struct MlirMIGraphXBackendOptions {
  const char *arch;
  const char *perfConfig;
  int optLevel; // optimization level for LLVM backend (0, 1, 2 or 3)
} MlirMIGraphXBackendOptions;

// All fields default to 0, which leaves the pipelines as they are without it.
// Pass the same values to the high-level and the backend pipeline.
typedef struct MlirMIGraphXConvolveOptions {
  // Let qualifying convolutions and chains of convolutions stay in one kernel
  // where supported. Convolutions that do not qualify are unaffected. The perf
  // config's numCTAs is then the cluster size of a chain, and a convolution
  // that is not part of one gets no cluster.
  bool useConvolve;
} MlirMIGraphXConvolveOptions;

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(MIGraphX, migraphx);

// Types

MLIR_CAPI_EXPORTED MlirTypeID rocmlirMIXRShapedTypeGetTypeId(void);

MLIR_CAPI_EXPORTED bool rocmlirIsAMIXRShapedType(MlirType type);

MLIR_CAPI_EXPORTED MlirType rocmlirMIXRShapedTypeGet(intptr_t rank,
                                                     const int64_t *shape,
                                                     const int64_t *strides,
                                                     MlirType elementType);

MLIR_CAPI_EXPORTED MlirType rocmlirMIXRShapedTypeAsTensor(MlirType type);

// Returns block_size, grid_size and cluster_size as uint32_t[3]
//
// `grid_size` counts clusters, not workgroups, and `cluster_size` is the
// number of workgroups in each cluster (1 for a kernel without clusters).
// Launch the kernel with
//   gridDim.x  = grid_size * cluster_size   (workgroups)
//   blockDim.x = block_size                 (threads per workgroup)
// and, when cluster_size > 1, with a cluster dimension of
// {cluster_size, 1, 1} (for example through hipDrvLaunchKernelEx), so that
// grid_size * block_size * cluster_size work-items are dispatched in total.
MLIR_CAPI_EXPORTED void mlirGetKernelAttrs(MlirModule module, uint32_t *attrs);

// Returns the size of compiled binary if called with null ptr
// and return the compiled binary when buffer is provided
MLIR_CAPI_EXPORTED bool mlirGetBinary(MlirModule module, size_t *size,
                                      char *bin);

// Returns true if the estimated peak LDS (shared memory) usage of the given
// GEMM+GEMM/Attention problem on `arch` fits within that arch's shared-memory
// capacity. This is a conservative gate: it returns false both when the
// estimate exceeds the arch capacity and when no estimate can be produced.
// When `module` is null, `elementType` supplies the output element bit width of
// the GEMM/Attention op. For mixed-type fusions, provide `module` so the check
// can use the concrete lowered types.
// If `module` is non-null, it must be a MIGraphX/MIXR-level module; this API
// lowers the module through the MIGraphX and Rock high-level pipelines before
// checking the concrete lowered kernel.
// Note: A well-formed but unsupported architecture is a caller error and
// results in undefined behavior, so callers must pass a supported `gfx*` arch.
MLIR_CAPI_EXPORTED bool mlirMIGraphXLDSUsageFitsArch(int64_t gemmO,
                                                     const char *arch,
                                                     MlirType elementType,
                                                     MlirModule module);

// Same problem-size estimate as mlirMIGraphXLDSUsageFitsArch() with a null
// `module`, checked against the LDS budget at `ldsCarveout`: -1 for the driver
// default, otherwise a percentage in [0, 100] of the architecture's L1/LDS
// pool. Returns false for an invalid carveout. Architectures without a
// configurable split ignore the carveout.
MLIR_CAPI_EXPORTED bool mlirMIGraphXLDSUsageFitsArchWithCarveout(
    int64_t gemmO, const char *arch, int32_t ldsCarveout, MlirType elementType);

// Returns the bytes of LDS (shared memory) a kernel compiled for `arch` may use
// when launched with `ldsCarveout`: -1 for the default budget, or a percentage
// in [0, 100] of the L1/LDS pool. Architectures without a configurable split
// return their fixed LDS size for every carveout. Returns -1 if `arch` is null
// or unsupported, or the carveout is invalid.
MLIR_CAPI_EXPORTED int64_t mlirMIGraphXGetLDSSize(const char *arch,
                                                  int32_t ldsCarveout);

// pipelines

// MLIR pass threading is controlled by the MlirContext associated with `pm`.
// These pipeline builders do not change that context-wide policy. Callers
// that already compile independent modules in parallel can avoid nested pass
// parallelism by creating the context with threading disabled or by calling
// mlirContextEnableMultithreading(context, false) before constructing or
// running pass managers and before sharing the context across threads.

/// Add the high-level pipeline that creates something that can be tuned.
/// Architecture, num_cu and num_chiplets information should be set on the
/// kernel function being compiled.
MLIR_CAPI_EXPORTED void mlirMIGraphXAddHighLevelPipeline(MlirPassManager pm);

/// Adds a full compile pipeline to the pass manager. This pipeline may either
/// receive the results of the high-level pipeline.
MLIR_CAPI_EXPORTED bool
mlirMIGraphXAddBackendPipeline(MlirPassManager pm,
                               const MlirMIGraphXBackendOptions *opts);

/// Like mlirMIGraphXAddHighLevelPipeline, honoring `convolve` (NULL requests
/// nothing).
MLIR_CAPI_EXPORTED void mlirMIGraphXAddHighLevelPipelineWithConvolve(
    MlirPassManager pm, const MlirMIGraphXConvolveOptions *convolve);

/// Like mlirMIGraphXAddBackendPipeline, honoring `convolve` (NULL requests
/// nothing). Returns false, with a diagnostic, if `convolve` is invalid or does
/// not fit `opts`.
MLIR_CAPI_EXPORTED bool mlirMIGraphXAddBackendPipelineWithConvolve(
    MlirPassManager pm, const MlirMIGraphXBackendOptions *opts,
    const MlirMIGraphXConvolveOptions *convolve);

/// How the convolve options would lower the kernel in `module`.
typedef enum MlirMIGraphXConvolveKind {
  MlirMIGraphXConvolveNone,   // not at all: the kernel keeps its usual lowering
  MlirMIGraphXConvolveSingle, // a single convolution
  MlirMIGraphXConvolveChain,  // a chain of convolutions kept on chip
} MlirMIGraphXConvolveKind;

/// Classifies `module` after the high-level pipeline ran with `useConvolve`
/// set. For a chain, the config's numCTAs is the cluster size; `numCTAs` is the
/// size requested (0 for any) and a chain that cannot use it is not one.
MLIR_CAPI_EXPORTED MlirMIGraphXConvolveKind
mlirMIGraphXGetConvolveKind(MlirModule module, int numCTAs);
#ifdef __cplusplus
}
#endif

#endif // MLIR_C_DIALECT_MIGRAPHX_H
