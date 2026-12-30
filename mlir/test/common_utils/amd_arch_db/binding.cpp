//===- binding.cpp - pybind11 binding for AmdArchDb (test-only) -----------===//
//
// Part of the MLIR Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Pure-plumbing pybind11 binding over the arch-string helpers in
// `mlir/Dialect/Rock/IR/AmdArchDb.h`. Per-arch semantics live there.
//
// AmdArchDb aborts on a chip Triton has no ISA family for (an arch Rock
// dropped, or a typo). That would take the Python interpreter down with it, so
// every query here checks `isKnownArch` first and raises ValueError instead.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Rock/IR/AmdArchDb.h"

#include "Dialect/TritonAMDGPU/IR/TargetFeatures.h"

#include <pybind11/pybind11.h>

#include <cstdint>
#include <string>
#include <tuple>

namespace py = pybind11;

namespace {
/// `arch`, if AmdArchDb can answer questions about it; ValueError otherwise.
const std::string &knownArch(const std::string &arch) {
  if (!mlir::rock::isKnownArch(arch))
    throw py::value_error("unsupported AMD GPU architecture '" + arch + "'");
  return arch;
}
} // namespace

PYBIND11_MODULE(amd_arch_db, m) {
  m.doc() = "rocmlirTriton AmdArchDb bindings (in-tree test helper). "
            "See mlir/Dialect/Rock/IR/AmdArchDb.h for per-function semantics. "
            "Every query raises ValueError on an architecture Rock does not "
            "support; check with is_known_arch first to avoid that.";

  using mlir::triton::amdgpu::ISAFamily;
  py::enum_<ISAFamily>(m, "ISAFamily")
      .value("Unknown", ISAFamily::Unknown)
      .value("CDNA2", ISAFamily::CDNA2)
      .value("CDNA3", ISAFamily::CDNA3)
      .value("CDNA4", ISAFamily::CDNA4)
      .value("RDNA3", ISAFamily::RDNA3)
      .value("RDNA4m", ISAFamily::RDNA4m)
      .value("RDNA4", ISAFamily::RDNA4)
      .value("CDNA5", ISAFamily::CDNA5);

  m.def(
      "is_known_arch",
      [](const std::string &arch) { return mlir::rock::isKnownArch(arch); },
      py::arg("arch"));

  m.def(
      "get_isa_family",
      [](const std::string &arch) {
        return std::get<0>(mlir::rock::getArch(knownArch(arch)));
      },
      py::arg("arch"));

  m.def(
      "is_cdna",
      [](const std::string &arch) {
        return mlir::rock::isCDNA(knownArch(arch));
      },
      py::arg("arch"));

  m.def(
      "is_rdna",
      [](const std::string &arch) {
        return mlir::rock::isRDNA(knownArch(arch));
      },
      py::arg("arch"));

  m.def(
      "arch_supports_accel_fp8",
      [](const std::string &arch) {
        return mlir::rock::archSupportsAccelFp8(knownArch(arch));
      },
      py::arg("arch"));

  m.def(
      "arch_supports_scaled_gemm",
      [](const std::string &arch) {
        return mlir::rock::archSupportsScaledGemm(knownArch(arch));
      },
      py::arg("arch"));

  m.def(
      "arch_supports_non_k_packed_scaled_input",
      [](const std::string &arch) {
        return mlir::rock::archSupportsNonKPackedScaledInput(knownArch(arch));
      },
      py::arg("arch"));

  m.def(
      "prefer_bf16x3_for_f32_dot",
      [](const std::string &arch) {
        return mlir::rock::preferBf16x3ForF32Dot(knownArch(arch));
      },
      py::arg("arch"));

  m.def(
      "get_wave_size",
      [](const std::string &arch) {
        return mlir::rock::getWaveSize(knownArch(arch));
      },
      py::arg("arch"));

  m.def(
      "get_vgprs_per_eu",
      [](const std::string &arch) {
        return mlir::rock::getVGPRsPerEU(knownArch(arch));
      },
      py::arg("arch"));

  m.def(
      "get_max_kpack",
      [](const std::string &arch) {
        return mlir::rock::getMaxKpack(knownArch(arch));
      },
      py::arg("arch"));

  m.def(
      "supports_non_pow2_k_per_block",
      [](const std::string &arch) {
        return mlir::rock::supportsNonPow2KPerBlock(knownArch(arch));
      },
      py::arg("arch"));

  m.def(
      "infer_num_chiplets",
      [](const std::string &arch, int64_t numCUs) {
        return mlir::rock::inferNumChiplets(knownArch(arch), numCUs);
      },
      py::arg("arch"), py::arg("num_cus"));
}
