// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// KV-cache attention with a visible KV split and NO LSE output. Without the LSE
// the chunks can't be merged, so rock-detect-flash-decoding must leave the
// split alone. TosaToRock marks the KV-cache mask select and tags the op with
// rock.tentative_kv_peel; the pass has to drop the tentative lastValidKVIndex
// and keep the select in the body. (The op has no LSE result, which the pass
// used to read the type of when it rebuilt the op.)
//
// The input is the MIGraphX module of the non-power-of-2 no-LSE e2e test. The
// RUN lines only inspect the IR dumps; nothing is executed.

// RUN: rocmlir-gen -fut mlir_attention --arch %arch --clone-harness %S/../../fusion/pr-e2e/attention/mixr-attention-flash-decoding-nonpow2-split-nolse-kvcache.mlir | rocmlir-driver -kernel-pipeline=migraphx,highlevel -host-pipeline=migraphx,highlevel -mlir-print-ir-after=tosa-to-rock 2>&1 | FileCheck %s --check-prefix=TOSA
// RUN: rocmlir-gen -fut mlir_attention --arch %arch --clone-harness %S/../../fusion/pr-e2e/attention/mixr-attention-flash-decoding-nonpow2-split-nolse-kvcache.mlir | rocmlir-driver -kernel-pipeline=migraphx,highlevel -host-pipeline=migraphx,highlevel -mlir-print-ir-after=rock-detect-flash-decoding 2>&1 | FileCheck %s --check-prefix=DETECT

// TOSA: IR Dump After TosaToRockPass
// TOSA: rock.kv_mask_select
// TOSA: rock.tentative_kv_peel

// DETECT: IR Dump After RockDetectFlashDecodingPass
// DETECT-NOT: lastValidKVIndex
// DETECT-NOT: rock.kv_mask_select
// DETECT-NOT: rock.tentative_kv_peel
// DETECT: tosa.select
// DETECT: splitKV = 1 : i32
