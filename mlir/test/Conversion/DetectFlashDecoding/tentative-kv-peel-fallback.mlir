// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Non-power-of-2 split (3 chunks of 128) with a KV-cache past-length mask.
// TosaToRock marks the mask select and tags the attention op with
// rock.tentative_kv_peel, but rock-detect-flash-decoding cannot remove this
// split (3 is not a power of 2), so the peel must not survive. The tentative
// lastValidKVIndex is dropped and the marked select stays in the body, so each
// chunk compares its keys against the global past length.
//
// The input is the MIGraphX module of the non-power-of-2 KV-cache e2e test. The
// RUN lines only inspect the IR dumps; nothing is executed.

// RUN: rocmlir-gen -fut mlir_attention --arch %arch --clone-harness %S/../../fusion/pr-e2e/attention/mixr-attention-flash-decoding-nonpow2-split-kvcache.mlir | rocmlir-driver -kernel-pipeline=migraphx,highlevel -host-pipeline=migraphx,highlevel -mlir-print-ir-after=tosa-to-rock 2>&1 | FileCheck %s --check-prefix=TOSA
// RUN: rocmlir-gen -fut mlir_attention --arch %arch --clone-harness %S/../../fusion/pr-e2e/attention/mixr-attention-flash-decoding-nonpow2-split-kvcache.mlir | rocmlir-driver -kernel-pipeline=migraphx,highlevel -host-pipeline=migraphx,highlevel -mlir-print-ir-after=rock-detect-flash-decoding 2>&1 | FileCheck %s --check-prefix=DETECT

// TOSA: IR Dump After TosaToRockPass
// TOSA: rock.kv_mask_select
// TOSA: rock.tentative_kv_peel

// DETECT: IR Dump After RockDetectFlashDecodingPass
// DETECT-NOT: lastValidKVIndex
// DETECT-NOT: rock.kv_mask_select
// DETECT-NOT: rock.tentative_kv_peel
// DETECT: tosa.select
// DETECT: splitKV = 1 : i32
