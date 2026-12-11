//===- TritonToHsaco.cpp - Convert Triton LLVM IR to HSACO binary --------===//
//
// Part of the rocMLIR Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file provides:
// 1. A translation that converts Triton LLVM dialect IR to HSACO binary format
// 2. A pass wrapper that can be used in pipelines
//
// It implements the functionality from Triton's make_llir(), make_amdgcn(),
// and make_hsaco() in compiler.py.
//
//===----------------------------------------------------------------------===//

#include "mlir/Translation/TritonToHsaco.h"
#include <dlfcn.h>

#include "mlir/Dialect/Rock/IR/AmdArchDb.h"
#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/Dialect/Rock/Passes.h"
#include "mlir/Dialect/Rock/utility/KnobUtils.h"

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/GPU/GPUToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/ROCDL/ROCDLToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"
#include "mlir/Tools/mlir-translate/Translation.h"
#include "mlir/Translation/KernelMetadataTranslation.h"

#include "Dialect/TritonAMDGPU/IR/TargetFeatures.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/Sys/GetEnv.h"

#include "mlir/Pass/Pass.h"
#include "llvm/ADT/Any.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/FloatingPointMode.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Config/Targets.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DiagnosticHandler.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Linker/Linker.h"
#include "llvm/MC/MCAsmBackend.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCObjectFileInfo.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/MC/MCParser/MCAsmParser.h"
#include "llvm/MC/MCParser/MCTargetAsmParser.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/AMDGPUTargetParser.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Instrumentation/AddressSanitizer.h"
#include "llvm/Transforms/Scalar/ADCE.h"

#include <array>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/InstIterator.h>
#include <mutex>

// LLD for linking
#include "lld/Common/Driver.h"
LLD_HAS_DRIVER(elf)

#define DEBUG_TYPE "triton-to-hsaco"

// Forward declaration for Triton's BreakStructPhiNodesPass (same as llvm.cc)
// Implementation is in lib/Target/LLVMIR/LLVMIRBreakPhiStruct.cpp
namespace llvm {
struct BreakStructPhiNodesPass
    : OptionalPassInfoMixin<BreakStructPhiNodesPass> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
  static StringRef name() { return "BreakStructPhiNodesPass"; }
};
} // namespace llvm

using namespace mlir;

namespace {

#include "TritonAmdDeviceLibs.cpp.inc"

struct EmbeddedDeviceLibrary {
  StringRef filename;
  StringRef symbolPrefix;
};

// Keep dependents before their providers: linking OCML can introduce OCKL
// references that must be visible when deciding whether to link OCKL.
constexpr std::array<EmbeddedDeviceLibrary, 2> embeddedDeviceLibraries = {
    {{"ocml.bc", "__ocml_"}, {"ockl.bc", "__ockl_"}}};

/// Deliberate divergence from upstream Triton, which verifies unconditionally
/// in llvm.cc's to_module() and its codegen pipeline: two full IR walks over
/// IR our own lowering just produced. Keep the check only in assert-enabled
/// builds.
#ifndef NDEBUG
constexpr bool kVerifyLLVMIR = true;
#else
constexpr bool kVerifyLLVMIR = false;
#endif

//===----------------------------------------------------------------------===//
// Helper functions
//===----------------------------------------------------------------------===//

/// Diagnostic handler that swallows one specific LLVM optimization-failure
/// warning emitted by the AMDGPU backend.
///
/// The default `llvm::DiagnosticHandler` (installed by `LLVMContextImpl`)
/// is a no-op stub whose `handleDiagnostics` returns `false`, causing
/// `LLVMContext::diagnose` to fall through to its built-in stderr printer.
/// For a `DS_Error` diagnostic, `diagnose` records `HasErrors` on the
/// handler (it no longer aborts the process); the caller is responsible for
/// inspecting that flag and failing. Returning `false` here preserves that
/// built-in behaviour for every diagnostic that doesn't match the predicate
class SuppressWarningHandler : public llvm::DiagnosticHandler {
public:
  bool handleDiagnostics(const llvm::DiagnosticInfo &diag) override {
    auto *optDiag = llvm::dyn_cast<llvm::DiagnosticInfoOptimizationBase>(&diag);
    if (!optDiag)
      return false;

    std::string msg = optDiag->getMsg();
    if (diag.getKind() == llvm::DK_OptimizationFailure &&
        diag.getSeverity() == llvm::DS_Warning &&
        llvm::StringRef(msg).starts_with(
            "failed to meet occupancy target given by 'amdgpu-waves-per-eu'"))
      return true;

    return false;
  }
};

//===----------------------------------------------------------------------===//
// make_llir (part 2) - LLVM-IR (MLIR) -> LLVM-IR (LLVM)
//===----------------------------------------------------------------------===//

/// Initialize LLVM targets (call once) - from init_targets in llvm.cc
void initializeLLVMTargets() {
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUTargetMC();
    LLVMInitializeAMDGPUAsmParser();
    LLVMInitializeAMDGPUAsmPrinter();
  });
  // Disable LLVM's internal parallelism. Triton kernels produce small LLVM
  // modules where pass-level parallelism is not beneficial, and LLVM's
  // global thread pool is not fork-safe: a forked child inherits the pool's
  // state but not its threads, causing SIGABRT on use or cleanup.
  llvm::parallel::strategy = llvm::hardware_concurrency(1);
}

void enableFPContraction(llvm::Module &module) {
  for (llvm::Function &function : module)
    for (llvm::Instruction &instruction : llvm::instructions(function))
      if (instruction.getOpcode() == llvm::Instruction::FAdd ||
          instruction.getOpcode() == llvm::Instruction::FSub ||
          instruction.getOpcode() == llvm::Instruction::FMul)
        instruction.setHasAllowContract(true);
}

/// Create LLVM target machine - from createTargetMachine in llvm.cc
std::unique_ptr<llvm::TargetMachine>
createTargetMachine(llvm::Module &module, StringRef proc, bool enableFpFusion,
                    const std::string &features, bool asmComments,
                    const std::string &abi = "") {
  std::string error;
  auto *target =
      llvm::TargetRegistry::lookupTarget(module.getTargetTriple(), error);
  if (!target) {
    llvm::errs() << "Target lookup failed: " << error << "\n";
    return nullptr;
  }

  llvm::TargetOptions opt;
  if (enableFpFusion)
    enableFPContraction(module);
  opt.TrapUnreachable = true;
  opt.MCOptions.AsmVerbose = asmComments;
  opt.MCOptions.PreserveAsmComments = asmComments;
  opt.MCOptions.ABIName = abi;
  std::unique_ptr<llvm::TargetMachine> machine(target->createTargetMachine(
      module.getTargetTriple(), proc, features, opt, llvm::Reloc::PIC_,
      std::nullopt, llvm::CodeGenOptLevel::Aggressive));
  return machine;
}

/// Add control constant to module (for device library compatibility)
void addControlConstant(llvm::Module &module, const char *name, int bitwidth,
                        int value) {
  using llvm::GlobalVariable;

  llvm::Type *type =
      llvm::IntegerType::getIntNTy(module.getContext(), bitwidth);
  auto *initializer = llvm::ConstantInt::get(type, value, /*isSigned=*/false);
  auto *constant = new llvm::GlobalVariable(
      module, type, /*isConstant=*/true,
      llvm::GlobalValue::LinkageTypes::LinkOnceODRLinkage, initializer, name,
      /*before=*/nullptr, llvm::GlobalValue::ThreadLocalMode::NotThreadLocal,
      /*AddressSpace=*/4);
  constant->setAlignment(llvm::MaybeAlign(bitwidth / 8));
  constant->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Local);
  constant->setVisibility(
      llvm::GlobalValue::VisibilityTypes::ProtectedVisibility);
}

/// Set ISA version control constant
void setISAVersion(llvm::Module &module, const std::string &arch) {
  llvm::AMDGPU::IsaVersion version = llvm::AMDGPU::getIsaVersion(arch);
  int isaVersion =
      version.Major * 1000 + version.Minor * 100 + version.Stepping;
  addControlConstant(module, "__oclc_ISA_version", /*bitwidth=*/32, isaVersion);
}

/// Set ABI version control constant
void setABIVersion(llvm::Module &module, int version) {
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(module.getContext());
  auto *abi = new llvm::GlobalVariable(
      module, i32Ty, /*isConstant=*/true,
      llvm::GlobalValue::LinkageTypes::LinkOnceODRLinkage,
      llvm::ConstantInt::get(i32Ty, version), "__oclc_ABI_version", nullptr,
      llvm::GlobalValue::ThreadLocalMode::NotThreadLocal, /*AddressSpace=*/4);
  abi->setVisibility(llvm::GlobalValue::VisibilityTypes::ProtectedVisibility);
  abi->setAlignment(llvm::MaybeAlign(4));
  abi->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Local);

  module.addModuleFlag(llvm::Module::Error, "amdhsa_code_object_version",
                       version);
}

/// Mirrors the arch half of upstream compiler.py
/// `is_coexec_scheduler_enabled(arch)`. The `knobs.amd.use_coexec_scheduler`
/// override it checks first is deliberately not mirrored; see
/// docs/bump_triton_version.md section 8.1.
bool isCoexecSchedulerSupported(llvm::StringRef arch) {
  return arch.starts_with("gfx1250");
}

/// Set code-generation attributes shared by all emitted functions.
///
/// Device-library definitions are linked before this runs because some can
/// remain outlined. Those functions execute under the kernel's denormal mode
/// and must follow the same expert-scheduling policy.
void setModuleFunctionAttributes(llvm::Module &module, bool allowFlushDenorm,
                                 bool enableExpertScheduling) {
  // Deliberate divergence from upstream Triton: compiler.py stamps the legacy
  // "denormal-fp-math-f32" string attribute. LLVM has since moved the denormal
  // controls to the `denormal_fpenv` enum attribute and only honours the string
  // spelling through the auto-upgrade that runs when a module is parsed. A
  // module built in memory therefore keeps it as an inert string and stays on
  // the IEEE default. Express upstream's intended mode explicitly instead.
  llvm::DenormalMode floatMode = allowFlushDenorm
                                     ? llvm::DenormalMode::getPreserveSign()
                                     : llvm::DenormalMode::getIEEE();
  llvm::AttrBuilder denormalAttr(module.getContext());
  denormalAttr.addDenormalFPEnvAttr(
      llvm::DenormalFPEnv(llvm::DenormalMode::getIEEE(), floatMode));

  // compiler.py passes "amdgpu-expert-scheduling-mode" as a
  // translate_to_asm flag, which the Python llvm.cc binding applies by
  // mutating LLVM's process-global cl::opt. rocmlir-tuning-driver compiles
  // configs concurrently in one process, so stamp the backend's per-function
  // attribute instead. SIInsertWaitcnts reads it when the global option was not
  // set on the process command line.
  for (llvm::Function &fn : module) {
    if (fn.isDeclaration())
      continue;
    fn.addFnAttr("amdgpu-expert-scheduling-mode",
                 enableExpertScheduling ? "true" : "false");
    fn.removeFnAttr(llvm::Attribute::DenormalFPEnv);
    fn.addFnAttrs(denormalAttr);
  }
}

/// Set kernel-specific function attributes.
void setKernelAttributes(llvm::Module &module, StringRef archStr,
                         StringRef features, int numWarps, int wavesPerEU,
                         int numCTAs, bool enableAsan, bool cuMode,
                         StringRef llvmFnAttrs) {
  int waveSize = rock::getWaveSize(archStr);
  int totalThreads = numWarps * waveSize;

  // Match compiler.py: the kernel is the only non-declaration function with
  // external linkage; instrumentation helpers (e.g. ConSan) use internal
  // linkage. If none is found, we cannot produce a valid HSACO.
  llvm::Function *kernelFn = nullptr;
  for (llvm::Function &fn : module) {
    if (!fn.isDeclaration() && fn.hasExternalLinkage()) {
      kernelFn = &fn;
      break;
    }
  }

  kernelFn->setCallingConv(llvm::CallingConv::AMDGPU_KERNEL);
  kernelFn->addFnAttr("amdgpu-cluster-dims", std::to_string(numCTAs) + ",1,1");
  kernelFn->addFnAttr("amdgpu-flat-work-group-size",
                      "1," + std::to_string(totalThreads));

  kernelFn->addFnAttr("uniform-work-group-size", "true");

  // Work around an AMDGPU register-allocator miscompile that corrupts SGPRs
  // spilled into VGPR lanes.
  //
  // Under enough register pressure, SILowerSGPRSpills parks SGPRs in individual
  // lanes of a VGPR (SI_SPILL_S32_TO_VGPR, i.e. v_writelane/v_readlane) and
  // flags the holder WWM. If pressure keeps climbing, RegAllocGreedy then
  // spills those holders to scratch -- and emits a reload of a WWM slot with no
  // matching store, so every scalar living in that holder's lanes comes back as
  // whatever the previous process left in scratch. Observed on gfx90a, gfx942
  // and gfx950 in fp16 and int8 convolutions: the corrupted value was a buffer
  // descriptor base, giving a null-pointer global load and a GPU memory fault;
  // when it lands on a loop bound instead, the kernel hangs, and when it lands
  // on an index it would silently compute the wrong answer.
  //
  // SIPreAllocateWWMRegs honors this attribute by assigning and reserving the
  // lane holders before allocation, so the allocator can neither reuse nor
  // spill them and the faulty path is never reached. It is self-limiting: the
  // pass body only acts on SI_SPILL_S32_TO_VGPR, so a kernel that never spills
  // SGPRs into lanes is unaffected.
  //
  // TODO: This is containment, not a fix; the allocator defect still needs
  // repairing upstream. Drop this once that lands.
  kernelFn->addFnAttr("amdgpu-prealloc-sgpr-spill-vgprs");

  if (wavesPerEU > 0) {
    std::string wavesStr =
        std::to_string(wavesPerEU) + ", " + std::to_string(wavesPerEU);
    kernelFn->addFnAttr("amdgpu-waves-per-eu", wavesStr);
  }

  // gfx1250 coexec scheduler hint. Mirrors upstream compiler.py make_llir():
  //   if is_coexec_scheduler_enabled(options.arch) and options.num_warps <= 4:
  //       kernel_fn.add_fn_attr("amdgpu-sched-strategy", "coexec")
  // Added after waves-per-eu, matching upstream order.
  if (isCoexecSchedulerSupported(archStr) && numWarps <= 4) {
    kernelFn->addFnAttr("amdgpu-sched-strategy", "coexec");
  }

  // ASan support and CU mode.
  // Only stamp `target-features` on the kernel when the caller actually has
  // something to override with (`+xnack` for asan, `+cumode` for CU mode).
  // Stamping an empty override causes LLVM's per-function subtarget lookup to
  // key off a bare `"target-features"=""` attribute and silently *ignore* the
  // TM-level `-mattr`. Upstream Triton only touches `target-features` in these
  // two cases (see `add_fn_target_feature("+xnack")` and
  // `add_fn_target_feature("+cumode")` in compiler.py).
  //
  // A per-function `target-features` replaces the TM-level feature string
  // rather than adding to it, so the kernel's string starts from `features`.
  //
  // `+cumode` makes the backend set the kernel descriptor's
  // `workgroup_processor_mode` bit to 0. The caller has already checked that
  // the architecture supports choosing (`rock::resolveCuMode`).
  std::string kernelFeatures = features.str();
  if (cuMode) {
    if (!kernelFeatures.empty())
      kernelFeatures += ",";
    kernelFeatures += "+cumode";
  }
  if (enableAsan || cuMode)
    kernelFn->addFnAttr("target-features", kernelFeatures);
  if (enableAsan)
    kernelFn->addFnAttr(llvm::Attribute::SanitizeAddress);

  // Debug-only developer overrides, applied last so they win over the
  // attributes stamped above. Mirrors the experimental `llvm_fn_attrs` loop in
  // compiler.py make_llir():
  //   for name, value in options.llvm_fn_attrs:
  //       kernel_fn.remove_fn_attr(name)
  //       kernel_fn.add_fn_attr(name, value)
  // A bare `name` produces a valueless attribute; `name=value` sets a value
  // (an empty value, e.g. `name=`, is also treated as valueless).
  if (!llvmFnAttrs.empty()) {
    llvm::SmallVector<StringRef> attrs;
    llvmFnAttrs.split(attrs, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
    for (StringRef attr : attrs) {
      std::pair<StringRef, StringRef> kv = attr.split('=');
      StringRef name = kv.first.trim();
      if (name.empty())
        continue;
      StringRef value = kv.second.trim();
      kernelFn->removeFnAttr(name);
      if (value.empty())
        kernelFn->addFnAttr(name);
      else
        kernelFn->addFnAttr(name, value);
    }
  }

  // set_all_fn_arg_inreg in compiler.py
  if (!archStr.starts_with("gfx1250")) {
    for (llvm::Argument &arg : kernelFn->args()) {
      if (!arg.hasByRefAttr() && !arg.hasNestAttr()) {
        arg.addAttr(llvm::Attribute::InReg);
      }
    }
  }
}

/// Check if architecture has architected SGPRs
bool hasArchitectedSGPRs(const llvm::Triple &triple, StringRef archStr) {
  std::string error;
  auto *target = llvm::TargetRegistry::lookupTarget(triple, error);
  if (!target)
    return false;

  std::unique_ptr<llvm::MCSubtargetInfo> sti(
      target->createMCSubtargetInfo(triple, archStr, ""));
  return sti && sti->checkFeatures("+architected-sgprs");
}

bool linkDeviceLibraryModule(llvm::Module &module,
                             std::unique_ptr<llvm::Module> libMod,
                             StringRef identifier) {
  llvm::Linker linker(module);

  libMod->setTargetTriple(module.getTargetTriple());
  libMod->setDataLayout(module.getDataLayout());

  llvm::StringSet<> externalFns;
  for (llvm::Function &fn : libMod->functions()) {
    if (!fn.isDeclaration())
      externalFns.insert(fn.getName());
  }

  if (linker.linkInModule(std::move(libMod),
                          llvm::Linker::Flags::LinkOnlyNeeded)) {
    llvm::errs() << "Failed to link library " << identifier << "\n";
    return false;
  }

  // Mark linked-in functions as internal
  for (llvm::Function &fn : module.functions()) {
    if (externalFns.contains(fn.getName()))
      fn.setLinkage(llvm::GlobalValue::InternalLinkage);
  }
  return true;
}

/// Link external device libraries supplied explicitly by a caller.
bool linkExternalDeviceLibraries(llvm::Module &module,
                                 const std::vector<std::string> &paths) {
  for (const std::string &path : paths) {
    llvm::SMDiagnostic err;
    std::unique_ptr<llvm::Module> libMod = llvm::getLazyIRFileModule(
        path, err, module.getContext(), /*ShouldLazyLoadMetadata=*/true);
    if (!libMod) {
      llvm::errs() << "Failed to parse library at " << path << "\n";
      return false;
    }
    if (!linkDeviceLibraryModule(module, std::move(libMod), path))
      return false;
  }
  return true;
}

/// Link an embedded Triton device library directly from the host binary.
bool linkEmbeddedDeviceLibrary(llvm::Module &module, StringRef filename) {
  const llvm::StringMap<StringRef> &libraries = getDeviceLibraries();
  auto library = libraries.find(filename);
  if (library == libraries.end()) {
    llvm::errs() << "Packaged AMD device library is missing: " << filename
                 << "\n";
    return false;
  }

  auto buffer = llvm::MemoryBuffer::getMemBuffer(
      library->getValue(), filename, /*RequiresNullTerminator=*/false);
  llvm::SMDiagnostic err;
  std::unique_ptr<llvm::Module> libMod =
      llvm::getLazyIRModule(std::move(buffer), err, module.getContext(),
                            /*ShouldLazyLoadMetadata=*/true);
  if (!libMod) {
    llvm::errs() << "Failed to parse packaged AMD device library " << filename
                 << ": " << err.getMessage() << "\n";
    return false;
  }
  return linkDeviceLibraryModule(module, std::move(libMod), filename);
}

bool validateDeviceLibSymbols(llvm::Module &module) {
  bool valid = true;
  for (llvm::GlobalValue &value : module.global_values()) {
    if (!value.isDeclaration() || value.use_empty())
      continue;
    StringRef name = value.getName();
    bool isDeviceLibSymbol =
        name.starts_with("__oclc_") ||
        llvm::any_of(embeddedDeviceLibraries, [&](const auto &library) {
          return name.starts_with(library.symbolPrefix);
        });
    if (isDeviceLibSymbol) {
      llvm::errs() << "Unresolved AMD device library symbol after linking: "
                   << name << "\n";
      valid = false;
    }
  }
  return valid;
}

/// Keep heavily replicated device-library call sites out of line.
///
/// Triton scalarizes tensor elementwise operations before LLVM translation, so
/// a per-thread tile can contain dozens or hundreds of identical device-library
/// calls.
/// Inlining a nontrivial callee at every site multiplies code size and makes
/// tile values live across a call interfere with every temporary in each
/// cloned callee body. Outlining does not shorten those values' semantic
/// lifetimes, but keeps the callee's temporaries out of the caller's register
/// allocation scope at the cost of call and preservation overhead. Apply the
/// call-count x body-size budget independently to each basic block so dense
/// fusion regions can be outlined without preventing calls in sparse regions
/// from taking the normal always-inline path.
///
/// This downstream-only step has no upstream Triton counterpart; preserve it
/// when reconciling make_llir() as documented in
/// docs/bump_triton_version.md section 5.2.
void disableHighDuplicationDeviceLibInlining(llvm::Module &module) {
  constexpr uint64_t minCallSites = 128;
  constexpr uint64_t duplicatedInstructionBudget = 1024;

  llvm::DenseMap<llvm::Function *,
                 llvm::SmallVector<llvm::CallBase *, /*InlineCapacity=*/2>>
      directCallSites;
  for (llvm::Function &caller : module) {
    for (llvm::BasicBlock &block : caller) {
      directCallSites.clear();
      for (llvm::Instruction &inst : block) {
        auto *call = llvm::dyn_cast<llvm::CallBase>(&inst);
        if (!call)
          continue;
        auto *callee = llvm::dyn_cast<llvm::Function>(
            call->getCalledOperand()->stripPointerCasts());
        if (callee)
          directCallSites[callee].push_back(call);
      }

      for (auto &[callee, callSites] : directCallSites) {
        uint64_t callCount = callSites.size();
        if (callCount < minCallSites || callee->isDeclaration() ||
            !callee->hasInternalLinkage())
          continue;
        StringRef name = callee->getName();
        if (llvm::none_of(embeddedDeviceLibraries, [&](const auto &library) {
              return name.starts_with(library.symbolPrefix);
            }))
          continue;
        uint64_t instructionCount = callee->getInstructionCount();
        if (callCount * instructionCount <= duplicatedInstructionBudget)
          continue;

        LLVM_DEBUG(llvm::dbgs() << "keeping replicated calls to " << name
                                << " out of line in one basic block: "
                                << callCount << " call sites x "
                                << instructionCount << " instructions\n");
        for (llvm::CallBase *call : callSites)
          call->setIsNoInline();
      }
    }
  }
}

std::optional<llvm::OptimizationLevel> mapToLevel(unsigned optLevel) {
  switch (optLevel) {
  case 0:
    return llvm::OptimizationLevel::O0;
  case 1:
    return llvm::OptimizationLevel::O1;
  case 2:
    return llvm::OptimizationLevel::O2;
  case 3:
    return llvm::OptimizationLevel::O3;
  }
  return std::nullopt;
}

/// Run LLVM optimization passes - matches optimize_module in llvm.cc
void optimizeModule(llvm::Module &module, llvm::TargetMachine *tm,
                    StringRef arch, llvm::OptimizationLevel optLevel,
                    bool enableAsan) {
  llvm::LoopAnalysisManager lam;
  llvm::FunctionAnalysisManager fam;
  llvm::CGSCCAnalysisManager cgam;
  llvm::ModuleAnalysisManager mam;

  // Disable the VectorCombine pass. Mirrors upstream compiler.py make_llir(),
  // which now calls `llvm.optimize_module(..., disable_vector_combine=True)`;
  // in llvm.cc that registers a should-run callback skipping VectorCombinePass.
  // VectorCombinePass::name() returns the C++ class name, not the registry
  // name "vector-combine".
  llvm::PassInstrumentationCallbacks passInstrCb;
  passInstrCb.registerShouldRunOptionalPassCallback(
      [](llvm::StringRef passName, llvm::Any) {
        return passName != "VectorCombinePass";
      });

  llvm::PipelineTuningOptions tuningOptions;
  tuningOptions.LoopUnrolling = true;
  tuningOptions.LoopInterleaving = true;
  tuningOptions.LoopVectorization = true;
  tuningOptions.SLPVectorization = true;

  llvm::PassBuilder pb(tm, tuningOptions, /*PGOOpt=*/std::nullopt,
                       &passInstrCb);

  pb.registerModuleAnalyses(mam);
  pb.registerCGSCCAnalyses(cgam);
  pb.registerFunctionAnalyses(fam);
  pb.registerLoopAnalyses(lam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);

  llvm::ModulePassManager mpm;
  pb.registerVectorizerStartEPCallback(
      [&](llvm::FunctionPassManager &fpm, llvm::OptimizationLevel level) {
        // Triton generates large structure of scalars which may pessimise
        // optimizations, we run a pass to break up phi of struct to make
        // sure all the struct are removed for the following passes.
        fpm.addPass(llvm::BreakStructPhiNodesPass());
        fpm.addPass(llvm::InstCombinePass());
      });

  // Add address sanitizer if enabled
  if (enableAsan) {
    llvm::AddressSanitizerOptions asanOpts;
    mpm.addPass(llvm::AddressSanitizerPass(asanOpts));
  }

  mpm.addPass(pb.buildPerModuleDefaultPipeline(optLevel));

  // --- rocmlirTriton pass ----
  // Upstream's optimize_module adds nothing after the default pipeline, so keep
  // this when reconciling with llvm.cc.
  //
  // A GEMM whose M overhangs mPerBlock has accumulator tiles that lie entirely
  // outside the output, leaving a closed K-loop cycle of phi, insertelement,
  // wmma and extractelement. Every instruction in it has a use - the next one
  // around the cycle - so only ADCE, which holds instructions dead until proven
  // live from a side-effecting root, can reclaim it.
  //
  // It has to run after buildPerModuleDefaultPipeline: the dead lanes only
  // become separable once BreakStructPhiNodesPass splits the aggregate
  // accumulator phi, which happens after the pipeline's own ADCE.
  if (optLevel != llvm::OptimizationLevel::O0)
    mpm.addPass(llvm::createModuleToFunctionPassAdaptor(llvm::ADCEPass()));

  mpm.run(module, mam);
}

/// Clean up metadata (cleanup_bitcode_metadata in compiler.py)
void cleanupBitcodeMetadata(llvm::Module &module) {
  if (auto *ident = module.getNamedMetadata("llvm.ident"))
    module.eraseNamedMetadata(ident);
  if (auto *openclVersion = module.getNamedMetadata("opencl.ocl.version"))
    module.eraseNamedMetadata(openclVersion);
}

/// Disable inlining of print related functions (disable_print_inline)
void disablePrintInline(llvm::Module &module) {
  // List of functions name prefixes we want to forbid inline.
  std::array<const char *, 2> prefixes = {"__ockl_fprintf", "__ockl_printf"};

  for (llvm::Function &f : module) {
    if (!f.hasName())
      continue;
    llvm::StringRef name = f.getName();

    auto isNamePrefixed = [&name](const char *prefix) {
      return name.starts_with(prefix);
    };

    if (llvm::any_of(prefixes, isNamePrefixed))
      f.addFnAttr(llvm::Attribute::NoInline);
  }
}

/// Mirrors upstream compiler.py `is_expert_scheduling_enabled(arch)`. gfx1250
/// is the only arch with AMDGPU expert-scheduling codegen support. Upstream
/// enables it there by default but honors the optional
/// `knobs.amd.use_expert_scheduling` (env `TRITON_HIP_USE_EXPERT_SCHEDULING`)
/// override
bool isExpertSchedulingEnabled(llvm::StringRef arch, int useExpertScheduling) {
  if (!arch.starts_with("gfx1250"))
    return false;
  if (useExpertScheduling == mlir::rock::kKnobDefault)
    return true;
  return useExpertScheduling != 0;
}

llvm::Triple getAMDTargetTriple(const std::string &arch) {
  llvm::AMDGPU::GPUKind gpuKind = llvm::AMDGPU::parseArchAMDGCN(arch);
  llvm::Triple::SubArchType subArch = llvm::AMDGPU::getSubArch(gpuKind);
  return llvm::Triple(llvm::Triple::amdgpu, subArch, llvm::Triple::AMD,
                      llvm::Triple::AMDHSA);
}

std::unique_ptr<llvm::Module>
mlirToLLVM(ModuleOp module, llvm::LLVMContext &llvmContext,
           const mlir::rock::TritonToHsacoOptions &options,
           const llvm::Triple &triple) {
  // llvm.cc's to_module() calls translateModuleToLLVMIR with verification
  // always enabled, see kVerifyLLVMIR.
  std::unique_ptr<llvm::Module> llvmModule =
      translateModuleToLLVMIR(module, llvmContext, "LLVMDialectModule",
                              /*disableVerification=*/!kVerifyLLVMIR);
  if (!llvmModule) {
    llvm::errs() << "Failed to translate module to LLVM IR\n";
    return nullptr;
  }

  const std::string &arch = options.arch;
  llvmModule->setTargetTriple(triple);

  std::string features = options.features;
  // Upstream Triton has an explicit `enable_asan` knob and derives the target
  // feature from it, because asan on AMDGPU requires XNACK: instrumented
  // accesses read shadow memory that the GPU reaches through unified memory,
  // which needs XNACK's recoverable page faults, and `xnack` is part of the
  // target ID the loader matches against the device. See
  // `attach_datalayout`, `add_fn_target_feature("+xnack")` and `make_hsaco` in
  // compiler.py. We are handed only the feature string, so we read that
  // implication backwards and take `+xnack` as the request for asan.
  bool enableAsan = (StringRef(options.features).contains("+xnack"));
  // Upstream Triton rejects this combination too (compiler.py:
  // "wgp_cu_mode='cu' is not supported together with TRITON_ENABLE_ASAN").
  if (enableAsan && options.cuMode) {
    llvm::errs() << "CU mode is not supported together with ASan (+xnack)\n";
    return nullptr;
  }
  bool enableExpertScheduling =
      isExpertSchedulingEnabled(arch, options.useExpertScheduling);
  auto tm =
      createTargetMachine(*llvmModule, arch, options.enableFpFusion, features,
                          /*asmComments=*/false);
  if (!tm) {
    return nullptr;
  }
  llvmModule->setDataLayout(tm->createDataLayout());

  // Set AMD-specific control constants
  setISAVersion(*llvmModule, arch);
  setABIVersion(*llvmModule, 500);

  int waveSize = rock::getWaveSize(arch);
  addControlConstant(*llvmModule, "__oclc_finite_only_opt", 8, 0);
  addControlConstant(*llvmModule, "__oclc_correctly_rounded_sqrt32", 8, 1);
  addControlConstant(*llvmModule, "__oclc_unsafe_math_opt", 8, 0);
  addControlConstant(*llvmModule, "__oclc_wavefrontsize64", 8, waveSize == 64);

  int numWarps = options.numWarps;
  if (auto totalNumWarps =
          module->getAttrOfType<IntegerAttr>("ttg.total-num-warps")) {
    if (numWarps != totalNumWarps.getInt()) {
      LLVM_DEBUG(llvm::dbgs()
                 << "ttg.total-num-warps != rock.num_waves ("
                 << totalNumWarps.getInt() << " != " << numWarps << ")\n");
      LLVM_DEBUG(llvm::dbgs()
                 << "This can happen due to warp-specialization\n");
    }
    numWarps = totalNumWarps.getInt();
  }

  int numCTAs = triton::gpu::TritonGPUDialect::getNumCTAs(module);
  if (numCTAs != options.numCTAs) {
    LLVM_DEBUG(llvm::dbgs()
               << "numCTAs mismatch: TritonGPUDialect::getNumCTAs=" << numCTAs
               << " vs options.numCTAs=" << options.numCTAs << "\n");
  }

  // Preserve explicit caller-provided libraries, then satisfy any remaining
  // OCML/OCKL references from the copies packaged into rockCompiler.
  if (!linkExternalDeviceLibraries(*llvmModule, options.externLibPaths))
    return nullptr;

  auto needsLib = [&](StringRef prefix) -> bool {
    return llvm::any_of(llvmModule->functions(), [&](llvm::Function &fn) {
      return fn.hasExternalLinkage() && !fn.hasExactDefinition() &&
             !fn.use_empty() && fn.getName().starts_with(prefix);
    });
  };
  for (const EmbeddedDeviceLibrary &library : embeddedDeviceLibraries) {
    if (needsLib(library.symbolPrefix) &&
        !linkEmbeddedDeviceLibrary(*llvmModule, library.filename))
      return nullptr;
  }

  if (!validateDeviceLibSymbols(*llvmModule))
    return nullptr;

  // Stamp shared attributes only after linking so outlined device-library
  // definitions use the same backend policy as the kernel. Apply
  // kernel-specific attributes afterward so llvmFnAttrs overrides remain last.
  setModuleFunctionAttributes(*llvmModule, options.allowFlushDenorm,
                              enableExpertScheduling);
  setKernelAttributes(*llvmModule, arch, features, numWarps, options.wavesPerEU,
                      numCTAs, enableAsan, options.cuMode, options.llvmFnAttrs);

  disableHighDuplicationDeviceLibInlining(*llvmModule);

  std::optional<llvm::OptimizationLevel> optLevel =
      mapToLevel(options.optLevel);
  if (!optLevel.has_value()) {
    llvm::errs() << "Invalid optimization level: " << options.optLevel << "\n";
    return nullptr;
  }

  optimizeModule(*llvmModule, tm.get(), arch, optLevel.value(), enableAsan);

  if (hasArchitectedSGPRs(triple, arch)) {
    for (llvm::Function &fn : *llvmModule) {
      if (!fn.isDeclaration() && fn.hasExternalLinkage()) {
        fn.removeFnAttr("amdgpu-no-workgroup-id-x");
        fn.removeFnAttr("amdgpu-no-workgroup-id-y");
        fn.removeFnAttr("amdgpu-no-workgroup-id-z");
        break;
      }
    }
  }

  // TODO: Add MFMA Schedule pass based on options

  cleanupBitcodeMetadata(*llvmModule);
  disablePrintInline(*llvmModule);
  return llvmModule;
}

//===----------------------------------------------------------------------===//
// make_amdgcn - LLVM IR to AMDGCN assembly
//===----------------------------------------------------------------------===//

struct TritonAMDGPUCodegenOptions {
  uint32_t abiVersion;
  const char *triple;
  const char *processor;
  const char *features;
  const char *abi;
  const char *flags;
  const char *disabledPasses;
  uint8_t enableFPFusion;
  uint8_t disableOptimization;
  uint8_t canonicalizeGEP;
  uint8_t dumpIR;
  uint8_t enableTiming;
  // Read only by triton_amdgpu_translate_mir_to_asm.
  uint8_t enableMISched;
  uint8_t emitObject;
};

/// RAII container for triton_amd_codegen library
class TritonAMDGPUCodegenLibrary {
public:
  using CompileFn = int (*)(const char *llvmIR, size_t llvmIRSize,
                            const TritonAMDGPUCodegenOptions *options,
                            char **amdgcn, size_t *amdgcnSize, char **error);
  using AssembleFn = int (*)(const char *assembly, size_t assemblySize,
                             const char *triple, const char *processor,
                             const char *features, char **object,
                             size_t *objectSize, char **error);
  using FreeFn = void (*)(void *pointer);
  using RevFn = char (*)();

  CompileFn compile;
  AssembleFn assemble;
  void (*free)(void *pointer);
  const char *(*revision)();

  static const TritonAMDGPUCodegenLibrary &getLibrary() {
    if (library)
      return *library;
    library = new TritonAMDGPUCodegenLibrary();
    return *library;
  }

private:
  TritonAMDGPUCodegenLibrary() {
#ifdef _WIN32
    const char *libraryName = "triton_amd_codegen.dll";
#else
    const char *libraryName = "libtriton_amd_codegen.so";
#endif

    handle = dlopen(libraryName, RTLD_LOCAL | RTLD_NOW);
    if (char *error = dlerror())
      llvm::errs() << "Error in dlopen: " << error << '\n';

    compile =
        reinterpret_cast<CompileFn>(dlsym(handle, "triton_amdgpu_compile"));
    assemble =
        reinterpret_cast<AssembleFn>(dlsym(handle, "triton_amdgpu_assemble"));
    free =
        reinterpret_cast<void (*)(void *)>(dlsym(handle, "triton_amdgpu_free"));
    revision = reinterpret_cast<const char *(*)()>(
        dlsym(handle, "triton_amdgpu_revision"));
    if (!compile || !assemble || !free || !revision)
      llvm::errs() << "Error finding symbols: " << dlerror() << '\n';
  }

  ~TritonAMDGPUCodegenLibrary() { dlclose(handle); }

  // Disable copy and move
  TritonAMDGPUCodegenLibrary(const TritonAMDGPUCodegenLibrary &) = delete;
  TritonAMDGPUCodegenLibrary &
  operator=(const TritonAMDGPUCodegenLibrary &) = delete;
  TritonAMDGPUCodegenLibrary(TritonAMDGPUCodegenLibrary &&) = delete;
  TritonAMDGPUCodegenLibrary &operator=(TritonAMDGPUCodegenLibrary &&) = delete;

  inline static TritonAMDGPUCodegenLibrary *library = nullptr;
  void *handle = nullptr;
};

std::string compileAMDGPU(llvm::Module &module, const llvm::Triple &triple,
                          const std::string &processor,
                          const std::string &features, const std::string &flags,
                          bool enableFPFusion) {
  std::string llvmBitcode;
  llvm::raw_string_ostream stream(llvmBitcode);
  llvm::WriteBitcodeToFile(module, stream);

  TritonAMDGPUCodegenOptions codegenOptions{
      .abiVersion = 2,
      .triple = triple.str().c_str(),
      .processor = processor.c_str(),
      .features = features.c_str(),
      .abi = "",
      .flags = flags.c_str(),
      .disabledPasses = "",
      .enableFPFusion = enableFPFusion,
      .disableOptimization = 0,
      .canonicalizeGEP = 0,
      .dumpIR = 0,
      .enableTiming = 0,
      .enableMISched = 0,
      .emitObject = 0,
  };
  char *amdgcnAsm = nullptr;
  size_t amdgcnAsmSize = 0;
  char *error = nullptr;

  const auto &library = TritonAMDGPUCodegenLibrary::getLibrary();
  if (library.compile(llvmBitcode.data(), llvmBitcode.size(), &codegenOptions,
                      &amdgcnAsm, &amdgcnAsmSize, &error) != 0) {
    llvm::errs() << "Failed compiling to AMDGCN: " << error << '\n';
    library.free(error);
    return "";
  }

  std::string amdgcnAsmStr(amdgcnAsm, amdgcnAsmSize);
  library.free(amdgcnAsm);
  return amdgcnAsmStr;
}

/// Translate LLVM IR module to AMDGCN assembly string
std::string makeAMDGCN(llvm::Module &module,
                       const mlir::rock::TritonToHsacoOptions &options,
                       const llvm::Triple &triple) {

  std::string features;
  std::string flags;
  if (options.arch == "gfx1250" &&
      isExpertSchedulingEnabled(options.arch, options.useExpertScheduling)) {
    flags = "amdgpu-anti-hints-for-va-vdst";
  }

  std::string amdgcnAsm = compileAMDGPU(module, triple, options.arch, features,
                                        flags, options.enableFpFusion);
  return amdgcnAsm;
}

//===----------------------------------------------------------------------===//
// make_hsaco - AMDGCN assembly to HSACO binary
//===----------------------------------------------------------------------===//

/// Assemble AMDGCN assembly to object code (amd.assemble_amdgcn)
std::string assembleAMDGCN(const std::string &assembly,
                           const llvm::Triple &triple,
                           const std::string &processor,
                           const std::string &features) {
  char *objectFile = nullptr;
  size_t objectFileSize = 0;
  char *error = nullptr;
  const auto &library = TritonAMDGPUCodegenLibrary::getLibrary();
  if (library.assemble(assembly.c_str(), assembly.size(), triple.str().c_str(),
                       processor.c_str(), features.c_str(), &objectFile,
                       &objectFileSize, &error) != 0) {
    llvm::errs() << "Failed to assemble AMDGCN: " << error << '\n';
    library.free(error);
    return "";
  }
  std::string objectFileStr(objectFile, objectFileSize);
  library.free(objectFile);
  return objectFileStr;
}

// Copy of lldInvoke() in
// triton_amd.cc lldInvoke
std::optional<std::string> lldInvoke(const char *inPath, const char *outPath) {
  // NOTE: lld supports linking any target even if LLVM is not built with the
  // target support. So AMDGPU target is not necessary (needed only for
  // triton_amd_codegen library).

  // IMPORTANT: LLD's CommonLinkerContext uses a global static pointer (not
  // thread_local) to store the linker context. This means lldMain is NOT
  // thread-safe - concurrent calls will race on the global context pointer.
  // We must serialize all LLD invocations with a mutex.
  static std::mutex lldMutex;
  std::lock_guard<std::mutex> lock(lldMutex);

  std::array args = {"ld.lld", "--threads=1", "-shared", inPath, "-o", outPath};
  std::string errString;
  llvm::raw_string_ostream errStream(errString);
  auto lldRes = lld::lldMain(args, llvm::outs(), errStream,
                             {{lld::Gnu, &lld::elf::link}});
  bool noErrors = (!lldRes.retCode && lldRes.canRunAgain);
  if (!noErrors) {
    errStream.flush();
    return errString;
  }
  return std::nullopt;
}

/// Link object file to HSACO using LLD (amd.link_hsaco)
std::string linkHSACO(const std::string &objectCode) {
  int tempObjFd = -1;
  llvm::SmallString<128> tempObjFilename;
  if (llvm::sys::fs::createTemporaryFile("kernel", "o", tempObjFd,
                                         tempObjFilename)) {
    llvm::errs() << "Failed to create temporary object file\n";
    return "";
  }
  llvm::FileRemover cleanupObj(tempObjFilename);
  {
    llvm::raw_fd_ostream tempObjOs(tempObjFd, true);
    tempObjOs << objectCode;
    tempObjOs.flush();
  }

  llvm::SmallString<128> tempHsacoFilename;
  if (llvm::sys::fs::createTemporaryFile("kernel", "hsaco",
                                         tempHsacoFilename)) {
    llvm::errs() << "Failed to create temporary HSACO file\n";
    return "";
  }
  llvm::FileRemover cleanupHsaco(tempHsacoFilename);

  // Use lldMain for safe re-entry support (matches triton_amd.cc)
  auto errOpt = lldInvoke(tempObjFilename.c_str(), tempHsacoFilename.c_str());
  if (errOpt) {
    llvm::errs() << "LLD invocation error: " << *errOpt << "\n";
    return "";
  }

  auto hsacoFile =
      llvm::MemoryBuffer::getFile(tempHsacoFilename, /*IsText=*/false);
  if (!hsacoFile) {
    llvm::errs() << "Failed to read HSACO file\n";
    return "";
  }

  StringRef buffer = (*hsacoFile)->getBuffer();
  return buffer.str();
}

/// Convert AMDGCN assembly to HSACO binary - make_hsaco in compiler.py
std::string makeHSACO(const std::string &amdgcnAsm, const llvm::Triple &triple,
                      const std::string &arch, const std::string &features) {
  // Assemble to object code
  auto objectCode = assembleAMDGCN(amdgcnAsm, triple, arch, features);
  if (objectCode.size() == 0) {
    return "";
  }

  // Link to HSACO
  return linkHSACO(objectCode);
}

} // namespace

//===----------------------------------------------------------------------===//
// Public API
//===----------------------------------------------------------------------===//

namespace mlir {
namespace rock {

FailureOr<std::string>
translateTritonToHsaco(ModuleOp module, const TritonToHsacoOptions &options) {
  initializeLLVMTargets();
  llvm::LLVMContext llvmContext;
  llvm::Triple triple = getAMDTargetTriple(options.arch);

  auto llvmModule = mlirToLLVM(module, llvmContext, options, triple);
  if (!llvmModule)
    return failure();

  if (triton::tools::getBoolEnv("LLVM_IR_ENABLE_DUMP")) {
    llvm::errs() << "// -----// LLVM IR Dump //----- //\n";
    llvmModule->print(llvm::errs(), nullptr);
    llvm::errs() << "\n";
  }

  auto amdgcnAsm = makeAMDGCN(*llvmModule, options, triple);
  if (amdgcnAsm.empty()) {
    llvm::errs() << "Failed to generate AMDGCN assembly\n";
    return failure();
  }

  if (triton::tools::getBoolEnv("AMDGCN_ENABLE_DUMP")) {
    llvm::errs() << "// -----// AMDGCN Dump //----- //\n" << amdgcnAsm << "\n";
  }

  // make_hsaco (compiler.py)
  std::string hsacoFeatures;
  bool enableAsan = (options.features.find("+xnack") != options.features.npos);
  if (enableAsan)
    hsacoFeatures = "+xnack";
  auto hsaco = makeHSACO(amdgcnAsm, triple, options.arch, hsacoFeatures);
  if (hsaco.empty()) {
    llvm::errs() << "Failed to make HSACO assembly\n";
    return failure();
  }

  return hsaco;
}

void registerTritonToHsacoTranslation() {
  TranslateFromMLIRRegistration registration(
      "triton-to-hsaco", "Translate Triton LLVM IR to HSACO binary",
      [](ModuleOp module, raw_ostream &output) {
        // Default options - in practice these would come from command line
        TritonToHsacoOptions options;
        auto hsacoOrErr = translateTritonToHsaco(module, options);
        if (failed(hsacoOrErr))
          return failure();
        output.write(hsacoOrErr->data(), hsacoOrErr->size());
        return success();
      },
      [](DialectRegistry &registry) {
        registry.insert<mlir::gpu::GPUDialect, mlir::LLVM::LLVMDialect>();
        mlir::registerBuiltinDialectTranslation(registry);
        mlir::registerGPUDialectTranslation(registry);
        mlir::registerROCDLDialectTranslation(registry);
        mlir::registerLLVMDialectTranslation(registry);
        registerKernelMetadataDialectTranslation(registry);
      });
}

//===----------------------------------------------------------------------===//
// Pass Wrapper
//===----------------------------------------------------------------------===//

#define GEN_PASS_DEF_TRITONTOHSACOPASS
#include "mlir/Dialect/Rock/Passes.h.inc"

namespace {

/// Pass wrapper that calls the TritonToHsaco translation.
/// This allows the translation to be used in pass pipelines.
class TritonToHsacoPass
    : public impl::TritonToHsacoPassBase<TritonToHsacoPass> {
public:
  using TritonToHsacoPassBase::TritonToHsacoPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();

    // Build options from pass parameters
    TritonToHsacoOptions options;
    options.arch = arch.getValue();
    options.features = features.getValue();
    options.optLevel = optLevel.getValue();
    options.numWarps = numWarps.getValue();
    options.numCTAs = numCTAs.getValue();
    options.wavesPerEU = wavesPerEU.getValue();
    options.enableFpFusion = enableFpFusion.getValue();
    options.allowFlushDenorm = allowFlushDenorm.getValue();
    options.scalarizePackedFops = scalarizePackedFops.getValue();
    options.llvmFnAttrs = llvmFnAttrs.getValue();
    options.useExpertScheduling = useExpertScheduling.getValue();
    options.cuMode = cuMode.getValue();

    // Call the translation
    auto hsacoOrErr = translateTritonToHsaco(module, options);
    if (failed(hsacoOrErr)) {
      signalPassFailure();
      return;
    }

    // Store the HSACO binary as a module attribute
    auto hsacoAttr = StringAttr::get(module.getContext(), *hsacoOrErr);
    module->setAttr("triton.hsaco", hsacoAttr);
  }
};

} // namespace
} // namespace rock
} // namespace mlir
