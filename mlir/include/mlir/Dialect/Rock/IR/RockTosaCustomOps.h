// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
#ifndef ROCK_TOSA_CUSTOM_OPS_H
#define ROCK_TOSA_CUSTOM_OPS_H

// Header to define "domain_name" and "operator_name"s attributes for
// tosa::CustomOp representing rocMLIR operations.

#define ROCK_CUSTOMOP_DOMAIN_NAME "rocmlir"

// For consistency, this should match ConvOpBwdDataType in RockAttrDefs.td
#define ROCK_CUSTOMOP_CONV_BWD_DATA "conv_bwd_data"
#define ROCK_CUSTOMOP_UNSIGNED_DIV "unsigned_div"
#define ROCK_CUSTOMOP_UNSIGNED_MAX "unsigned_max"
#define ROCK_CUSTOMOP_UNSIGNED_CAST "unsigned_cast"
#define ROCK_CUSTOMOP_FP_TO_INT_CAST "fp_to_int_cast"
#define ROCK_CUSTOMOP_EXPAND_STRIDES "expand_strides"
// Block-scaled matmul that tosa.matmul_t_block_scaled can't express: operands
// (A [b, m, k], A scale [b, m, k / block], B [b, n, k], B scale
// [b, n, k / block]), with a "block_size" i64 attribute.
#define ROCK_CUSTOMOP_SCALED_MATMUL "scaled_matmul"

#endif // ROCK_TOSA_CUSTOM_OPS_H
