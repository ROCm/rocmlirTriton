// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Verify that multi-CTA tuning candidates are opt-in on MI450 (gfx1250) and
// bounded by --max-num-ctas (capped at 16), while non-MI450 architectures
// never emit numCTAs > 1.

// Default (no --max-num-ctas): gfx1250 stays at numCTAs=1.
// RUN: rocmlir-gen --arch gfx1250 --operation=gemm -t f16 -g 1 -m 256 -k 256 -n 256 --emit-tuning-space=full \
// RUN:   | FileCheck %s --check-prefix=DEFAULT --implicit-check-not='numCTAs=2' --implicit-check-not='numCTAs=4' --implicit-check-not='numCTAs=8' --implicit-check-not='numCTAs=16'
// DEFAULT: numCTAs=1,

// Opt-in with --max-num-ctas=4 on gfx1250: includes 1, 2, 4 and excludes 8, 16.
// RUN: rocmlir-gen --arch gfx1250 --operation=gemm -t f16 -g 1 -m 256 -k 256 -n 256 --emit-tuning-space=full --max-num-ctas=4 \
// RUN:   | FileCheck %s --check-prefix=MAX4 --implicit-check-not='numCTAs=8' --implicit-check-not='numCTAs=16'
// MAX4-DAG: numCTAs=1,
// MAX4-DAG: numCTAs=2,
// MAX4-DAG: numCTAs=4,

// Cap at arch maximum (16) on gfx1250 when --max-num-ctas=32 is passed.
// RUN: rocmlir-gen --arch gfx1250 --operation=gemm -t f16 -g 1 -m 256 -k 256 -n 256 --emit-tuning-space=full --max-num-ctas=32 \
// RUN:   | FileCheck %s --check-prefix=CAP16 --implicit-check-not='numCTAs=32'
// CAP16: numCTAs=16,

// Non-MI450 archs ignore --max-num-ctas > 1 and stay at numCTAs=1.
// RUN: rocmlir-gen --arch gfx950 --operation=gemm -t f16 -g 1 -m 256 -k 256 -n 256 --emit-tuning-space=full --max-num-ctas=4 \
// RUN:   | FileCheck %s --check-prefix=GFX950 --implicit-check-not='numCTAs=2' --implicit-check-not='numCTAs=4'
// GFX950: numCTAs=1,
