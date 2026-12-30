//===- MIGraphX.cpp - C Interface for MIGraphX dialect---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir-c/Dialect/Rock.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Pass.h"
#include "mlir/CAPI/Registration.h"
#include "mlir/CAPI/Wrap.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Rock/IR/AmdArchDb.h"
#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/Dialect/Rock/Tuning/ConvContext.h"
#include "mlir/Dialect/Rock/Tuning/RockTuning.h"
#include "mlir/Dialect/Rock/utility/compileUtils.h"
#include "mlir/Dialect/Rock/utility/fusionUtils.h"
#include "mlir/Support/LogicalResult.h"
#include <cassert>

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(Rock, rock, mlir::rock::RockDialect)
DEFINE_C_API_PTR_METHODS(MlirRockTuningSpace, mlir::rock::TuningParamSet)
DEFINE_C_API_PTR_METHODS(MlirRockTuningParam, mlir::rock::ParamEntry)
DEFINE_C_API_PTR_METHODS(MlirRockTuningTable, mlir::rock::TuningTable)

using namespace mlir;

MLIR_CAPI_EXPORTED MlirRockTuningSpace
mlirRockTuningSpaceCreate(MlirModule module, RocmlirTuningParamSetKind kind) {
  RocmlirTuningSpaceOptions options = {};
  return mlirRockTuningSpaceCreateWithOptions(module, kind, &options);
}

MLIR_CAPI_EXPORTED MlirRockTuningSpace mlirRockTuningSpaceCreateWithOptions(
    MlirModule module, RocmlirTuningParamSetKind kind,
    const RocmlirTuningSpaceOptions *options) {
  if (!options)
    return wrap(static_cast<rock::TuningParamSet *>(nullptr));
  int64_t request = options->numCTAsRequest;
  if (request < 0 || (request != 0 && (request & (request - 1)) != 0)) {
    llvm::errs() << "numCTAsRequest must be 0 or a power of two, got "
                 << request << "\n";
    return wrap(static_cast<rock::TuningParamSet *>(nullptr));
  }
  if (options->warpSpecialize != RocmlirWarpSpecializeOff &&
      options->warpSpecialize != RocmlirWarpSpecializeTune &&
      options->warpSpecialize != RocmlirWarpSpecializeForce) {
    llvm::errs() << "unknown warpSpecialize mode " << options->warpSpecialize
                 << "\n";
    return wrap(static_cast<rock::TuningParamSet *>(nullptr));
  }
  rock::TuningSpaceOptions ourOptions;
  ourOptions.numCTAsRequest = request;
  rock::TuningParamSetKind ourKind;
  switch (kind) {
  case RocmlirTuningParamSetKindQuick:
    ourKind = rock::TuningParamSetKind::Quick;
    break;
  case RocmlirTuningParamSetKindFull:
    ourKind = rock::TuningParamSetKind::Full;
    break;
  case RocmlirTuningParamSetKindExhaustive:
    ourKind = rock::TuningParamSetKind::Exhaustive;
    break;
  }
  auto mod = unwrap(module);
  return wrap(rock::createTunableParamSpace(mod, ourKind, ourOptions));
}

MLIR_CAPI_EXPORTED int64_t mlirRockGetMaxNumCTAs(MlirStringRef arch) {
  return rock::getMaxNumCTAs(unwrap(arch));
}

MLIR_CAPI_EXPORTED bool mlirRockSetLDSCarveout(MlirModule module,
                                               int32_t carveout) {
  if (carveout == -1)
    return true;
  unwrap(module).emitError("LDS carveout is not supported, got ") << carveout;
  return false;
}

MLIR_CAPI_EXPORTED bool mlirRockGetLDSCarveout(MlirModule module,
                                               int32_t *carveout) {
  *carveout = -1;
  return true;
}

MLIR_CAPI_EXPORTED
unsigned mlirRockTuningGetNumParams(MlirRockTuningSpace params) {
  auto *tuningSpace = unwrap(params);
  return tuningSpace->tuningRange.size();
}

MLIR_CAPI_EXPORTED MlirRockTuningParam mlirRockTuningParamCreate() {
  rock::ParamEntry *param = new rock::ParamEntry();
  return wrap(param);
}

MLIR_CAPI_EXPORTED
void mlirRockTuningParamDestroy(MlirRockTuningParam param) {
  delete (unwrap(param));
}

MLIR_CAPI_EXPORTED
void mlirRockTuningSpaceDestroy(MlirRockTuningSpace params) {
  delete (unwrap(params));
}

MLIR_CAPI_EXPORTED
bool mlirRockTuningParamGet(MlirRockTuningSpace params, unsigned pos,
                            MlirRockTuningParam param) {
  auto *tuningSpace = unwrap(params);
  auto *paramEntry = unwrap(param);
  return rock::tuningGetParam(tuningSpace, pos, paramEntry);
}

MLIR_CAPI_EXPORTED
size_t mlirRockTuningParamToString(MlirRockTuningParam param, char *buf,
                                   size_t bufLen) {
  auto *paramEntry = unwrap(param);
  SmallString<ROCMLIR_TUNING_PARAM_STRING_BUFSZ> perfConfig;
  paramEntry->param.getPerfConfigStr(perfConfig);
  strncpy(buf, perfConfig.c_str(), bufLen);
  return perfConfig.size();
}

MLIR_CAPI_EXPORTED
bool mlirRockTuningSetFromStr(MlirModule module, MlirStringRef perfStr) {
  auto mod = unwrap(module);
  StringRef perfConfig = unwrap(perfStr);
  return rock::tuningSetStr(mod, perfConfig);
}

MLIR_CAPI_EXPORTED
MlirRockTuningTable mlirRockTuningTableCreate() {
  struct rock::TuningTable *newTable = rock::tuningTableCreate();
  return wrap(newTable);
}

MLIR_CAPI_EXPORTED
void mlirRockTuningTableDestroy(MlirRockTuningTable table) {
  delete unwrap(table);
}

MLIR_CAPI_EXPORTED
bool mlirRockTuningUpdateTable(MlirRockTuningTable perfTable,
                               MlirStringRef problemKey, MlirStringRef perfStr,
                               float time) {
  StringRef problem = unwrap(problemKey);
  StringRef perfConfig = unwrap(perfStr);
  auto *pTable = unwrap(perfTable);
  return rock::tuningTableUpdate(pTable, problem, perfConfig, time);
}

MLIR_CAPI_EXPORTED
bool mlirRockTuningSetFromTable(MlirRockTuningTable perfTable,
                                MlirModule module) {
  auto *pTable = unwrap(perfTable);
  auto mod = unwrap(module);
  SmallString<ROCMLIR_TUNING_PARAM_STRING_BUFSZ> perfConfig;
  if (failed(rock::tuningTableLookup(pTable, mod, perfConfig)))
    return false;
  return rock::tuningSetStr(mod, perfConfig);
}

MLIR_CAPI_EXPORTED size_t mlirRockTuningGetKey(MlirModule module, char *buf,
                                               size_t bufLen) {
  auto mod = unwrap(module);
  SmallString<ROCMLIR_TUNING_KEY_BUFSZ> perfStr;
  if (failed(rock::getTuningProblemStr(mod, perfStr)))
    return (size_t)(-1);
  strncpy(buf, perfStr.c_str(), bufLen);
  return perfStr.size();
}

MLIR_CAPI_EXPORTED size_t mlirRockTuningGetKeyWithOptions(
    MlirModule module, const RocmlirTuningSpaceOptions *options, char *buf,
    size_t bufLen) {
  if (!options)
    return mlirRockTuningGetKey(module, buf, bufLen);
  rock::TuningSpaceOptions ourOptions;
  ourOptions.numCTAsRequest = options->numCTAsRequest;
  SmallString<ROCMLIR_TUNING_KEY_BUFSZ> perfStr;
  if (failed(rock::getTuningProblemStr(unwrap(module), ourOptions, perfStr)))
    return (size_t)(-1);
  strncpy(buf, perfStr.c_str(), bufLen);
  return perfStr.size();
}

MLIR_CAPI_EXPORTED
enum RocmlirSplitKSelectionLikelihood
mlirIsSplitKFaster(int64_t gDim, int64_t mDim, int64_t nDim, int64_t kDim,
                   int64_t numCUs, RocmlirTuningParamSetKind tuningLevel) {
  // Note for whenever this is implemented: quick tuning should return never.
  // Unless at some point we decide to add split-k perfConfigs to quick tuning.
  return RocmlirSplitKSelectionLikelihood::never;
}

MLIR_CAPI_EXPORTED
bool mlirIsModuleFusible(MlirModule module, MlirStringRef perfStr) {
  auto mod = unwrap(module);
  StringRef perfConfig = unwrap(perfStr);
  return rock::isModuleFusible(mod, perfConfig);
}

MLIR_CAPI_EXPORTED
size_t mlirGetNumPrefillArgs(MlirModule module) {
  auto result = rock::getPrefillArrayFromBinary(unwrap(module));
  if (failed(result))
    return 0;
  auto arr = result.value();
  return arr ? arr.size() : 0;
}

MLIR_CAPI_EXPORTED
void mlirGetPrefillArgsInfo(MlirModule module, size_t *indices,
                            MlirAttribute *initValues, size_t length) {
  auto result = rock::getPrefillArrayFromBinary(unwrap(module));
  if (failed(result))
    return;
  auto arr = result.value();
  if (!arr)
    return;
  assert(arr.size() >= length && "length cannot exceed the attr size");
  for (size_t i = 0; i < length; ++i) {
    auto dict = mlir::cast<mlir::DictionaryAttr>(arr[i]);
    indices[i] = mlir::cast<mlir::IntegerAttr>(dict.get("index"))
                     .getValue()
                     .getZExtValue();
    initValues[i] = wrap(dict.get("value"));
  }
}

MLIR_CAPI_EXPORTED
size_t mlirGetNumAuxBuffers(MlirModule module) { return 0; }

MLIR_CAPI_EXPORTED
void mlirGetAuxBuffersInfo(MlirModule module, size_t *sizes,
                           MlirAttribute *initValues, size_t length) {}
