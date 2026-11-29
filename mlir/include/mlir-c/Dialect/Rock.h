//===-- mlir-c/Dialect/Rock.h - C API for Rock dialect ---- C--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------===//

#ifndef MLIR_C_DIALECT_ROCK_H
#define MLIR_C_DIALECT_ROCK_H

#include "mlir-c/Dialect/RockEnums.h"
#include "mlir-c/Pass.h"

#ifdef __cplusplus
extern "C" {
#endif

// Version 1: Add tuning API
// Version 2: expose quick tuning list separately, move to unsigned ints.
// Version 3: mlirRockTuningSpaceCreateWithMaxNumCTAs() bounds the numCTAs the
// tuning space tries.
// Version 4: mlirRockTuningSpaceCreateWithOptions() takes numCTAs and
// warp-specialization requests; mlirRockGetMaxNumCTAs() reports the arch's
// cluster limit; mlirRockSetLDSCarveout() and mlirRockGetLDSCarveout() own the
// `rock.lds_carveout` kernel attribute; mlirRockTuningGetKeyWithOptions() keys
// the tuning problem by those requests.
//
// In this tree the version 3 and 4 entry points are compatibility
// implementations: the options are validated but do not change the tuning
// space, and only the driver-default carveout (-1) is accepted. A tree that
// supports them provides the real behavior behind the same signatures.
#define MLIR_ROCK_C_API_VERSION 4

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(Rock, rock);

#define DEFINE_C_API_STRUCT(name, storage)                                     \
  struct name {                                                                \
    storage *ptr;                                                              \
  };                                                                           \
  typedef struct name name

DEFINE_C_API_STRUCT(MlirRockTuningSpace, void);
DEFINE_C_API_STRUCT(MlirRockTuningParam, void);
DEFINE_C_API_STRUCT(MlirRockTuningTable, void);
// DEFINE_C_API_STRUCT(MlirRockGemmWrapperInterface, void);
DEFINE_C_API_STRUCT(MlirRockTuningKey, const void);

// Create full range of the tuning params space
MLIR_CAPI_EXPORTED MlirRockTuningSpace
mlirRockTuningSpaceCreate(MlirModule module, RocmlirTuningParamSetKind kind);

// Like mlirRockTuningSpaceCreate, but the full and exhaustive spaces try
// numCTAs values 1, 2, 4, ... up to `maxNumCTAs`, capped by what the arch
// supports.
MLIR_CAPI_EXPORTED MlirRockTuningSpace mlirRockTuningSpaceCreateWithMaxNumCTAs(
    MlirModule module, RocmlirTuningParamSetKind kind, int64_t maxNumCTAs);

// What a caller can ask of the tuning space. All fields default to 0, which
// leaves the space as mlirRockTuningSpaceCreate would build it.
typedef struct RocmlirTuningSpaceOptions {
  // Same as the argument of mlirRockTuningSpaceCreateWithMaxNumCTAs.
  int64_t maxNumCTAs;
  // 0: leave numCTAs to the space. 1: only unclustered candidates. A power of
  // two N > 1: candidates also appear with min(N, the arch maximum) CTAs.
  int64_t numCTAsRequest;
  RocmlirWarpSpecializeMode warpSpecialize;
} RocmlirTuningSpaceOptions;

// Like mlirRockTuningSpaceCreate, honoring `options`. Returns a null space
// (ptr == NULL) if `options` is invalid: a negative or non-power-of-two
// numCTAsRequest, or an unknown warpSpecialize mode.
MLIR_CAPI_EXPORTED MlirRockTuningSpace mlirRockTuningSpaceCreateWithOptions(
    MlirModule module, RocmlirTuningParamSetKind kind,
    const RocmlirTuningSpaceOptions *options);

// The largest number of CTAs in a cluster `arch` can launch; 1 if it has no
// multi-CTA launch.
MLIR_CAPI_EXPORTED int64_t mlirRockGetMaxNumCTAs(MlirStringRef arch);

// Request an L1/LDS carveout for every kernel in `module`: -1 for the driver
// default (no carveout), otherwise a percentage in [0, 100]. The caller must
// launch with the same value (read it back with mlirRockGetLDSCarveout).
// Returns false, with a diagnostic, if the value is invalid or unsupported.
MLIR_CAPI_EXPORTED bool mlirRockSetLDSCarveout(MlirModule module,
                                               int32_t carveout);

// The carveout `module` was set to, or -1 if none. Returns false, with a
// diagnostic, if the module carries an invalid or conflicting carveout.
MLIR_CAPI_EXPORTED bool mlirRockGetLDSCarveout(MlirModule module,
                                               int32_t *carveout);

// Returns the number of parameters in the given tuning space.
MLIR_CAPI_EXPORTED unsigned
mlirRockTuningGetNumParams(MlirRockTuningSpace params);

// Allocate memory for a single instance of the tuning params
MLIR_CAPI_EXPORTED MlirRockTuningParam mlirRockTuningParamCreate(void);

// Destroy given params allocation
MLIR_CAPI_EXPORTED
void mlirRockTuningParamDestroy(MlirRockTuningParam param);

// Destroy the tuning params space
MLIR_CAPI_EXPORTED
void mlirRockTuningSpaceDestroy(MlirRockTuningSpace params);

// Get tuning params at the given position in the tuning parameter set and
// return it into `dest`. Returns false on failure. This will not modify
// `params` and will copy into `param`, overwriting it.
MLIR_CAPI_EXPORTED
bool mlirRockTuningParamGet(MlirRockTuningSpace params, unsigned pos,
                            MlirRockTuningParam param);

// The recommended buffer size for a parameter string. The canonical serialized
// perfConfig form is `prefix:key=value,...` with every field spelled out (see
// `getPerfConfigStr` in RockAttrDefs.td). The widest schema is gemm+gemm
// (`attn:`, 19 fields -- the gemm 18 plus `nPerBlockG1`): its key names plus
// `=`/`,`/prefix account for ~279 bytes, and adding the widest possible int64
// value (19 digits + sign) for every field is ~659 bytes, so 1024 fits any
// config with room to spare (typical configs are ~320 bytes).
#define ROCMLIR_TUNING_PARAM_STRING_BUFSZ 1024

// Generate the string representation of `param`. This representation will be
// copied into `buf`, which should point to `bufLen` bytes of memory. This
// function returns the true length of the parameter string, excluding the
// trailing null which is not guaranteed to be inserted - it is the caller's
// responsibility to ensure that the returned size is less than the size of the
// provided buffer and to handle the case where the buffer was too small (in
// which case, per strncpy(), no null terminator will be added to the buffer.)
MLIR_CAPI_EXPORTED
size_t mlirRockTuningParamToString(MlirRockTuningParam param, char *buf,
                                   size_t bufLen);

// Set the tuning params of the given module using provided perf string
MLIR_CAPI_EXPORTED
bool mlirRockTuningSetFromStr(MlirModule module, MlirStringRef perfStr);

// Opaque pointer to tuning table storage. This could be used as an abstraction
// to access the database. Initially, it's pointing to a memory map for now.
MLIR_CAPI_EXPORTED
MlirRockTuningTable mlirRockTuningTableCreate(void);

// Destroy (close) the tuning table storage
MLIR_CAPI_EXPORTED
void mlirRockTuningTableDestroy(MlirRockTuningTable table);

// Update the table entry. This API tries to register/update the tuning result
// of a single problem into the tuning table. Current policy is only storing
// the best performing tuning parameter to simplify the underlying
// implementation, which can be revisited in the future. Returns true if the
// table was actually updated, and false if a better-performing entry exists.
MLIR_CAPI_EXPORTED
bool mlirRockTuningUpdateTable(MlirRockTuningTable perfTable,
                               MlirStringRef problemKey, MlirStringRef perfStr,
                               float time);

// Search the tuning table and get the stored best value for the given problem.
// The definition of the tuning problem is internally described and opaque to
// the users.
MLIR_CAPI_EXPORTED
bool mlirRockTuningSetFromTable(MlirRockTuningTable perfTable,
                                MlirModule module);

// The recommended buffer size for a .tuning key
#define ROCMLIR_TUNING_KEY_BUFSZ 2048

// Produces a string representation of the tuning table key for the problem
// found within `module`. The representation will be copied into `buf`, which
// should point to `bufLen` bytes of memory. This function returns the true
// length of the problem string, excluding the terminating null - it is the
// caller's responsibility to ensure that the returned size is less than the
// size of the provided buffer and to handle the case where the buffer was too
// small (in which case, per strncpy(), no null terminator will be added to the
// buffer).
//
// If the problem cannot be converted into a key for some reason (this shouldn't
// happen), returns (size_t)(-1).
MLIR_CAPI_EXPORTED size_t mlirRockTuningGetKey(MlirModule module, char *buf,
                                               size_t bufLen);

// Like mlirRockTuningGetKey, but the key also records the numCTAs and
// warp-specialization requests in `options`, so a config tuned under one
// request is not reused under another. NULL `options` is the plain key.
MLIR_CAPI_EXPORTED size_t mlirRockTuningGetKeyWithOptions(
    MlirModule module, const RocmlirTuningSpaceOptions *options, char *buf,
    size_t bufLen);

// Checks whether input or output fusion is legal or not
MLIR_CAPI_EXPORTED
bool mlirIsModuleFusible(MlirModule module, MlirStringRef perfStr);

// Returns the number of arguments which require pre-filling the
// associated memory
MLIR_CAPI_EXPORTED
size_t mlirGetNumPrefillArgs(MlirModule module);

// Returns vectors of argument indices and the corresponding values
// which need to be used for pre-filling the associated memory
MLIR_CAPI_EXPORTED
void mlirGetPrefillArgsInfo(MlirModule module, size_t *indices,
                            MlirAttribute *initValues, size_t length);

// NOT IMPLEMENTED: returns `never` unconditionally.
MLIR_CAPI_EXPORTED
enum RocmlirSplitKSelectionLikelihood
mlirIsSplitKFaster(int64_t gDim, int64_t mDim, int64_t nDim, int64_t kDim,
                   int64_t numCUs, RocmlirTuningParamSetKind tuningLevel);

// NOT IMPLEMENTED: always returns 0.
MLIR_CAPI_EXPORTED
size_t mlirGetNumAuxBuffers(MlirModule module);

// NOT IMPLEMENTED: no-op.
MLIR_CAPI_EXPORTED
void mlirGetAuxBuffersInfo(MlirModule module, size_t *sizes,
                           MlirAttribute *initValues, size_t length);

#ifdef __cplusplus
}
#endif

#endif // MLIR_C_DIALECT_ROCK_H
