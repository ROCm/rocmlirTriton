// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Power-of-2 split (splitKV = 2) with a KV-cache past-length mask. TosaToRock
// peels the mask into lastValidKVIndex, but it does so tentatively: the mask
// select is marked and the attention op carries rock.tentative_kv_peel. Because
// rock-detect-flash-decoding removes the split here, the chunks are stitched
// back together, the positions are global, and the marked select is removed.
// lastValidKVIndex stays, and the split is restored as splitKV = 2.
//
// The input is the MIGraphX module of the power-of-2 KV-cache e2e test. The
// RUN lines only inspect the IR dumps; nothing is executed.

// RUN: rocmlir-gen -fut mlir_attention --arch %arch --clone-harness %S/../../fusion/pr-e2e/attention/mixr-attention-flash-decoding-kvcache.mlir | rocmlir-driver -kernel-pipeline=migraphx,highlevel -host-pipeline=migraphx,highlevel -mlir-print-ir-after=tosa-to-rock 2>&1 | FileCheck %s --check-prefix=TOSA
// RUN: rocmlir-gen -fut mlir_attention --arch %arch --clone-harness %S/../../fusion/pr-e2e/attention/mixr-attention-flash-decoding-kvcache.mlir | rocmlir-driver -kernel-pipeline=migraphx,highlevel -host-pipeline=migraphx,highlevel -mlir-print-ir-after=rock-detect-flash-decoding 2>&1 | FileCheck %s --check-prefix=DETECT

// TOSA: IR Dump After TosaToRockPass
// TOSA: rock.kv_mask_select
// TOSA: rock.tentative_kv_peel

// DETECT: IR Dump After RockDetectFlashDecodingPass
// DETECT: lastValidKVIndex
// DETECT: splitKV = 2 : i32
// DETECT-NOT: rock.kv_mask_select
// DETECT-NOT: rock.tentative_kv_peel
// DETECT-NOT: tosa.select
