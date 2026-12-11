// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=migraphx -arch=gfx90a /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=MIGRAPHX --match-full-lines --strict-whitespace
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=gpu -arch=gfx90a /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=GPU --match-full-lines --strict-whitespace
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=gpu -nongemm -arch=gfx90a /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=GPU_NONGEMM --match-full-lines --strict-whitespace --implicit-check-not=rock-affix-params
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=triton -arch=gfx942 /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=TRITON --match-full-lines --strict-whitespace
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=triton -arch=gfx1250 /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=TRITON_GFX1250 --match-full-lines --strict-whitespace
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=triton -arch=gfx1100 /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=TRITON_RDNA --match-full-lines --strict-whitespace
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=triton -arch=gfx1201 /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=TRITON_RDNA --match-full-lines --strict-whitespace
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=triton -arch=gfx1170 /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=TRITON_RDNA --match-full-lines --strict-whitespace
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=triton -arch=gfx942 -allow-flush-denorm=false /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=NOFTZ
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=binary -arch=gfx90a /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=BINARY --strict-whitespace
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=binary -arch=gfx942 /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=BINARY --strict-whitespace
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=binary -arch=gfx950 /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=BINARY --strict-whitespace
// RUN: rocmlir-driver -dump-pipelines -kernel-pipeline=highlevel -arch=gfx90a /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=HIGHLEVEL --match-full-lines --strict-whitespace

// `-disable-fast-math` has to reach every pass that takes it, in each phase
// that has one and on the host pipeline as well as the kernel one. Asserting on
// the constructed pipeline rather than on generated code is what catches a phase
// that was never wired up at all: a code-level test can pass by accident when
// an earlier phase already forced the shape the later one would have produced.
// RUN: rocmlir-driver -dump-pipelines -disable-fast-math -kernel-pipeline=migraphx -arch=gfx90a /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=NOFAST_MIGRAPHX
// RUN: rocmlir-driver -dump-pipelines -disable-fast-math -kernel-pipeline=highlevel -arch=gfx90a /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=NOFAST_HIGHLEVEL

// The gpu phase both drops a pass and sets an option, so the absence is checked
// over the whole dump rather than at a point: rock-allow-fast-math-flags exists
// only to hand out flags this mode is refusing to hand out.
// RUN: rocmlir-driver -dump-pipelines -disable-fast-math -kernel-pipeline=gpu -arch=gfx90a /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=NOFAST_GPU --implicit-check-not=rock-allow-fast-math-flags

// The host pipeline runs the same migraphx phase against the CPU reference, and
// it is threaded separately in the driver, so it needs its own check.
// RUN: rocmlir-driver -dump-pipelines -disable-fast-math -host-pipeline=migraphx -arch=gfx90a /dev/null -o /dev/null 2>&1 | sed -e 's/,/,\n/g' | FileCheck %s --check-prefix=NOFAST_HOST

// NOFAST_MIGRAPHX:migraphx-to-tosa{disable-fast-math=true}
// NOFAST_HIGHLEVEL:rock-tosa-to-elementwise{disable-fast-math=true}
// NOFAST_GPU:rock-to-ttir{disable-fast-math=true}
// NOFAST_HOST:migraphx-to-tosa{disable-fast-math=true}

// GPU_NONGEMM:Kernel pipeline:
// GPU_NONGEMM-NEXT:builtin.module(func.func(rock-regularize-nongemm),
// GPU_NONGEMM-NEXT:remove-dead-values{canonicalize=true},
// GPU_NONGEMM-NEXT:cse,
// GPU_NONGEMM-NEXT:func.func(rock-lower-nongemm-to-blockwise{arch=amdgcn-amd-amdhsa:gfx90a maxTileCols=2048}),
// GPU_NONGEMM-NEXT:remove-dead-values{canonicalize=true},
// GPU_NONGEMM-NEXT:func.func(rock-regularize-input),

// COM: Do not put a leading space between the colon and the pass you're looking for
// MIGRAPHX:Kernel MIGraphX pipeline:
// MIGRAPHX-NEXT:builtin.module(func.func(migraphx-realize-int4,
// MIGRAPHX-NEXT:migraphx-transform,
// MIGRAPHX-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// MIGRAPHX-NEXT:migraphx-to-tosa{disable-fast-math=false},
// MIGRAPHX-NEXT:cse,
// MIGRAPHX-NEXT:migraphx-tosa-simplify))

// GPU:Kernel pipeline:
// GPU-NEXT:builtin.module(func.func(rock-affix-params),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-lower-reduce),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-regularize-output),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-regularize-inter-gemm-fusion),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-conv-to-gemm),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-fusion-splitk-regularization),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-gemm-to-gridwise),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-attn-to-gridwise),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-decompose-nonpow2-tiles),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-gridwise-attn-to-blockwise),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-gridwise-gemm-to-blockwise),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-decompose-nonpow2-k),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-fuse-sibling-loops),
// GPU-NEXT:cse,
// GPU-NEXT:func.func(rock-insert-output-fusion-loads),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-regularize-input),
// GPU-NEXT:cse,
// GPU-NEXT:func.func(rock-lower-loads),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-lower-stores),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-add-triton-metadata),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-legalize-math-for-triton{disable-fast-math=false}),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(math-extend-to-supported-types{extra-types={f16} target-type=f32}),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-allow-fast-math-flags),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:func.func(rock-legalize-float-types),
// GPU-NEXT:remove-dead-values{canonicalize=true},
// GPU-NEXT:rock-serialize-host-funcs,
// GPU-NEXT:arith-emulate-unsupported-floats{source-types={f4E2M1FN,
// GPU-NEXT:f8E4M3FN,
// GPU-NEXT:f8E4M3FNUZ,
// GPU-NEXT:f8E5M2FNUZ,
// GPU-NEXT:f8E5M2,
// GPU-NEXT:f8E8M0FNU} target-type=f32},
// GPU-NEXT:arith-expand{include-bf16=false include-f4e2m1=true include-f8e4m3fn=false include-f8e5m2=false include-f8e8m0=true include-flush-denormals=false include-min-max-f=false include-min-max-i=false},
// GPU-NEXT:func.func(rock-analyze-memory-use,
// GPU-NEXT:rock-lower-blockwise-to-ptr,
// GPU-NEXT:rock-preserve-masked-load-semantics,
// GPU-NEXT:rock-collapse-contiguous-merges,
// GPU-NEXT:remove-dead-values{{.*}},
// GPU-NEXT:rock-incremental-pointer-arith,
// GPU-NEXT:remove-dead-values{{.*}},
// GPU-NEXT:rock-transforms-to-pointer-arith,
// GPU-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// GPU-NEXT:rock-to-ttir{disable-fast-math=false},
// GPU-NEXT:rock-allow-fast-math-flags,
// GPU-NEXT:remove-dead-values{{.*}},
// GPU-NEXT:rock-fold-clamp-to-triton,
// GPU-NEXT:remove-dead-values{{.*}}),
// GPU-NEXT:rock-tensor-to-triton-ptr,
// GPU-NEXT:tt.func(canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// GPU-NEXT:cse))

// TRITON:Kernel pipeline:
// TRITON-NEXT:builtin.module(inline{default-pipeline=canonicalize inlining-threshold=4294967295 max-iterations=4 },
// TRITON-NEXT:triton-rewrite-tensor-descriptor-to-pointer,
// TRITON-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON-NEXT:triton-combine,
// TRITON-NEXT:rock-narrow-redundant-loads,
// TRITON-NEXT:triton-reorder-broadcast,
// TRITON-NEXT:cse,
// TRITON-NEXT:triton-licm,
// TRITON-NEXT:symbol-dce,
// TRITON-NEXT:triton-loop-unroll,
// TRITON-NEXT:convert-triton-to-tritongpu{enable-source-remat=false num-ctas=1 num-warps=4 target=hip:gfx942 threads-per-warp=64},
// TRITON-NEXT:tritongpu-coalesce,
// TRITON-NEXT:tritongpu-F32DotTC{emu-tf32=false},
// TRITON-NEXT:tritongpu-remove-layout-conversions{disable-remat-splitting=false},
// TRITON-NEXT:tritongpu-optimize-thread-locality,
// TRITON-NEXT:tritonamdgpu-accelerate-matmul{gfx-arch=gfx942 kPack=1 matrix-instruction-size=16},
// TRITON-NEXT:rock-set-matmul-output-transpose,
// TRITON-NEXT:tritongpu-remove-layout-conversions{disable-remat-splitting=false},
// TRITON-NEXT:tritonamdgpu-optimize-epilogue,
// TRITON-NEXT:tritongpu-optimize-dot-operands{hoist-layout-conversion=true},
// TRITON-NEXT:tt.func(tritonamdgpu-hoist-layout-conversions),
// TRITON-NEXT:tt.func(tritonamdgpu-sink-layout-conversions),
// TRITON-NEXT:tritongpu-fuse-nested-loops,
// TRITON-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON-NEXT:triton-licm,
// TRITON-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON-NEXT:tritonamdgpu-optimize-descriptor-encoding,
// TRITON-NEXT:tritonamdgpu-schedule-loops{num_stages=2},
// TRITON-NEXT:tritonamdgpu-pipeline{use_async_copy=false use_pingpong=true},
// TRITON-NEXT:tritonamdgpu-convert-tensor-ops,
// TRITON-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON-NEXT:tritongpu-remove-layout-conversions{disable-remat-splitting=false},
// TRITON-NEXT:tritongpu-reduce-data-duplication,
// TRITON-NEXT:tt.func(tritonamdgpu-in-thread-transpose),
// TRITON-NEXT:tritongpu-remove-layout-conversions{disable-remat-splitting=false},
// TRITON-NEXT:tt.func(tritonamdgpu-move-up-prologue-loads),
// TRITON-NEXT:tritonamdgpu-block-pingpong{num-stages=2},
// TRITON-NEXT:tt.func(tritonamdgpu-canonicalize-pointers{enable-large-tensor-ptr-canon=false}),
// TRITON-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON-NEXT:tritonamdgpu-convert-buffer-ops{allow-buffer-atomics=true analyze-small-tensor-ofst=false gfx-arch=gfx942},
// TRITON-NEXT:tt.func(tritonamdgpu-optimize-buffer-op-ptr),
// TRITON-NEXT:tritonamdgpu-fold-true-cmpi,
// TRITON-NEXT:tt.func(tritonamdgpu-prepare-if-combining),
// TRITON-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON-NEXT:cse,
// TRITON-NEXT:symbol-dce,
// TRITON-NEXT:tritonamdgpu-update-async-wait-count{gfx-arch=gfx942},
// TRITON-NEXT:convert-warp-pipeline{gfx-arch=gfx942},
// TRITON-NEXT:rock-set-reduction-layout{num-stages=2 use-reduction-layout=-1},
// TRITON-NEXT:convert-scf-to-cf{allow-pattern-rollback=true},
// TRITON-NEXT:convert-index-to-llvm{index-bitwidth=0},
// TRITON-NEXT:allocate-amdgpu-shared-memory{arch=gfx942},
// TRITON-NEXT:triton-amdgpu-membar{gfx-arch=gfx942},
// TRITON-NEXT:tritongpu-global-scratch-memory-allocation,
// TRITON-NEXT:rock-check-lds-limit{arch=gfx942},
// TRITON-NEXT:convert-triton-amdgpu-to-llvm{cu-mode=false ftz=true gfx-arch=gfx942},
// TRITON-NEXT:triton-amdgpu-convert-warp-specialize-to-llvm{gfx-arch=gfx942},
// TRITON-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON-NEXT:cse,
// TRITON-NEXT:convert-cf-to-llvm{index-bitwidth=0},
// TRITON-NEXT:convert-arith-to-llvm{index-bitwidth=0},
// TRITON-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON-NEXT:cse,
// TRITON-NEXT:symbol-dce,
// TRITON-NEXT:convert-builtin-func-to-llvm{ftz=true gfx-arch=gfx942},
// TRITON-NEXT:reconcile-unrealized-casts,
// TRITON-NEXT:llvm.func(rock-fold-oob-buffer-ops),
// TRITON-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON-NEXT:cse)

// TRITON_GFX1250:Kernel pipeline:
// TRITON_GFX1250-NEXT:builtin.module(inline{default-pipeline=canonicalize inlining-threshold=4294967295 max-iterations=4 },
// TRITON_GFX1250-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_GFX1250-NEXT:triton-combine,
// TRITON_GFX1250-NEXT:rock-narrow-redundant-loads,
// TRITON_GFX1250-NEXT:triton-reorder-broadcast,
// TRITON_GFX1250-NEXT:cse,
// TRITON_GFX1250-NEXT:triton-licm,
// TRITON_GFX1250-NEXT:symbol-dce,
// TRITON_GFX1250-NEXT:triton-loop-unroll,
// TRITON_GFX1250-NEXT:convert-triton-to-tritongpu{enable-source-remat=false num-ctas=1 num-warps=4 target=hip:gfx1250 threads-per-warp=32},
// TRITON_GFX1250-NEXT:tritongpu-coalesce,
// TRITON_GFX1250-NEXT:tritongpu-F32DotTC{emu-tf32=false},
// TRITON_GFX1250-NEXT:tritongpu-remove-layout-conversions{disable-remat-splitting=false},
// TRITON_GFX1250-NEXT:tritongpu-optimize-thread-locality,
// TRITON_GFX1250-NEXT:tritonamdgpu-accelerate-matmul{gfx-arch=gfx1250 kPack=1 matrix-instruction-size=16},
// TRITON_GFX1250-NEXT:rock-set-matmul-output-transpose,
// TRITON_GFX1250-NEXT:tritongpu-remove-layout-conversions{disable-remat-splitting=false},
// TRITON_GFX1250-NEXT:tritonamdgpu-optimize-epilogue,
// TRITON_GFX1250-NEXT:tritongpu-optimize-dot-operands{hoist-layout-conversion=true},
// TRITON_GFX1250-NEXT:tt.func(tritonamdgpu-hoist-layout-conversions),
// TRITON_GFX1250-NEXT:tt.func(tritonamdgpu-sink-layout-conversions),
// TRITON_GFX1250-NEXT:tritongpu-fuse-nested-loops,
// TRITON_GFX1250-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_GFX1250-NEXT:triton-licm,
// TRITON_GFX1250-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_GFX1250-NEXT:tritonamdgpu-optimize-descriptor-encoding,
// TRITON_GFX1250-NEXT:tritonamdgpu-schedule-loops{num_stages=2},
// TRITON_GFX1250-NEXT:tritonamdgpu-pipeline{use_async_copy=true use_pingpong=false},
// TRITON_GFX1250-NEXT:tritonamdgpu-coalesce-async-copy{gfx-arch=gfx1250},
// TRITON_GFX1250-NEXT:tritonamdgpu-convert-tensor-ops,
// TRITON_GFX1250-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_GFX1250-NEXT:tritongpu-remove-layout-conversions{disable-remat-splitting=false},
// TRITON_GFX1250-NEXT:tritongpu-reduce-data-duplication,
// TRITON_GFX1250-NEXT:tt.func(tritonamdgpu-move-up-prologue-loads),
// TRITON_GFX1250-NEXT:tt.func(tritonamdgpu-canonicalize-pointers{enable-large-tensor-ptr-canon=false}),
// TRITON_GFX1250-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_GFX1250-NEXT:tritonamdgpu-convert-buffer-ops{allow-buffer-atomics=true analyze-small-tensor-ofst=false gfx-arch=gfx1250},
// TRITON_GFX1250-NEXT:tt.func(tritonamdgpu-optimize-buffer-op-ptr),
// TRITON_GFX1250-NEXT:tritonamdgpu-fold-true-cmpi,
// TRITON_GFX1250-NEXT:tt.func(tritonamdgpu-prepare-if-combining),
// TRITON_GFX1250-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_GFX1250-NEXT:cse,
// TRITON_GFX1250-NEXT:symbol-dce,
// TRITON_GFX1250-NEXT:tritonamdgpu-update-async-wait-count{gfx-arch=gfx1250},
// TRITON_GFX1250-NEXT:convert-warp-pipeline{gfx-arch=gfx1250},
// TRITON_GFX1250-NEXT:rock-set-reduction-layout{num-stages=2 use-reduction-layout=-1},
// TRITON_GFX1250-NEXT:convert-scf-to-cf{allow-pattern-rollback=true},
// TRITON_GFX1250-NEXT:convert-index-to-llvm{index-bitwidth=0},
// TRITON_GFX1250-NEXT:allocate-amdgpu-shared-memory{arch=gfx1250},
// TRITON_GFX1250-NEXT:triton-amdgpu-membar{gfx-arch=gfx1250},
// TRITON_GFX1250-NEXT:tritongpu-global-scratch-memory-allocation,
// TRITON_GFX1250-NEXT:rock-check-lds-limit{arch=gfx1250},
// TRITON_GFX1250-NEXT:convert-triton-amdgpu-to-llvm{cu-mode=false ftz=true gfx-arch=gfx1250},
// TRITON_GFX1250-NEXT:triton-amdgpu-convert-warp-specialize-to-llvm{gfx-arch=gfx1250},
// TRITON_GFX1250-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_GFX1250-NEXT:cse,
// TRITON_GFX1250-NEXT:convert-cf-to-llvm{index-bitwidth=0},
// TRITON_GFX1250-NEXT:convert-arith-to-llvm{index-bitwidth=0},
// TRITON_GFX1250-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_GFX1250-NEXT:cse,
// TRITON_GFX1250-NEXT:symbol-dce,
// TRITON_GFX1250-NEXT:convert-builtin-func-to-llvm{ftz=true gfx-arch=gfx1250},
// TRITON_GFX1250-NEXT:reconcile-unrealized-casts,
// TRITON_GFX1250-NEXT:llvm.func(rock-fold-oob-buffer-ops),
// TRITON_GFX1250-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_GFX1250-NEXT:cse)

// gfx1100, gfx1170, and gfx1201 run the same pipeline, so they share a single check prefix:
// TRITON_RDNA:Kernel pipeline:
// TRITON_RDNA-NEXT:builtin.module(inline{default-pipeline=canonicalize inlining-threshold=4294967295 max-iterations=4 },
// TRITON_RDNA-NEXT:triton-rewrite-tensor-descriptor-to-pointer,
// TRITON_RDNA-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_RDNA-NEXT:triton-combine,
// TRITON_RDNA-NEXT:rock-narrow-redundant-loads,
// TRITON_RDNA-NEXT:triton-reorder-broadcast,
// TRITON_RDNA-NEXT:cse,
// TRITON_RDNA-NEXT:triton-licm,
// TRITON_RDNA-NEXT:symbol-dce,
// TRITON_RDNA-NEXT:triton-loop-unroll,
// TRITON_RDNA-NEXT:convert-triton-to-tritongpu{enable-source-remat=false num-ctas=1 num-warps=4 target=hip:{{gfx1100|gfx1170|gfx1201}} threads-per-warp=32},
// TRITON_RDNA-NEXT:tritongpu-coalesce,
// TRITON_RDNA-NEXT:tritongpu-F32DotTC{emu-tf32=false},
// TRITON_RDNA-NEXT:tritongpu-remove-layout-conversions{disable-remat-splitting=false},
// TRITON_RDNA-NEXT:tritongpu-optimize-thread-locality,
// TRITON_RDNA-NEXT:tritonamdgpu-accelerate-matmul{gfx-arch={{gfx1100|gfx1170|gfx1201}} kPack=1 matrix-instruction-size=16},
// TRITON_RDNA-NEXT:rock-set-matmul-output-transpose,
// TRITON_RDNA-NEXT:tritongpu-remove-layout-conversions{disable-remat-splitting=false},
// TRITON_RDNA-NEXT:tritonamdgpu-optimize-epilogue,
// TRITON_RDNA-NEXT:tritongpu-optimize-dot-operands{hoist-layout-conversion=true},
// TRITON_RDNA-NEXT:tt.func(tritonamdgpu-hoist-layout-conversions),
// TRITON_RDNA-NEXT:tt.func(tritonamdgpu-sink-layout-conversions),
// TRITON_RDNA-NEXT:tritongpu-fuse-nested-loops,
// TRITON_RDNA-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_RDNA-NEXT:triton-licm,
// TRITON_RDNA-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_RDNA-NEXT:tritonamdgpu-optimize-descriptor-encoding,
// TRITON_RDNA-NEXT:tritonamdgpu-schedule-loops{num_stages=2},
// TRITON_RDNA-NEXT:tritonamdgpu-pipeline{use_async_copy=false use_pingpong=false},
// TRITON_RDNA-NEXT:rock-roll-dot-k{arch={{gfx1100|gfx1170|gfx1201}}},
// TRITON_RDNA-NEXT:tritonamdgpu-convert-tensor-ops,
// TRITON_RDNA-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_RDNA-NEXT:tritongpu-remove-layout-conversions{disable-remat-splitting=false},
// TRITON_RDNA-NEXT:tritongpu-reduce-data-duplication,
// TRITON_RDNA-NEXT:tt.func(tritonamdgpu-in-thread-transpose),
// TRITON_RDNA-NEXT:tritongpu-remove-layout-conversions{disable-remat-splitting=false},
// TRITON_RDNA-NEXT:tt.func(tritonamdgpu-move-up-prologue-loads),
// TRITON_RDNA-NEXT:tt.func(tritonamdgpu-canonicalize-pointers{enable-large-tensor-ptr-canon=false}),
// TRITON_RDNA-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_RDNA-NEXT:tritonamdgpu-convert-buffer-ops{allow-buffer-atomics=true analyze-small-tensor-ofst=false gfx-arch={{gfx1100|gfx1170|gfx1201}}},
// TRITON_RDNA-NEXT:tt.func(tritonamdgpu-optimize-buffer-op-ptr),
// TRITON_RDNA-NEXT:tritonamdgpu-fold-true-cmpi,
// TRITON_RDNA-NEXT:tt.func(tritonamdgpu-prepare-if-combining),
// TRITON_RDNA-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_RDNA-NEXT:cse,
// TRITON_RDNA-NEXT:symbol-dce,
// TRITON_RDNA-NEXT:tritonamdgpu-update-async-wait-count{gfx-arch={{gfx1100|gfx1170|gfx1201}}},
// TRITON_RDNA-NEXT:convert-warp-pipeline{gfx-arch={{gfx1100|gfx1170|gfx1201}}},
// TRITON_RDNA-NEXT:rock-set-reduction-layout{num-stages=2 use-reduction-layout=-1},
// TRITON_RDNA-NEXT:convert-scf-to-cf{allow-pattern-rollback=true},
// TRITON_RDNA-NEXT:convert-index-to-llvm{index-bitwidth=0},
// TRITON_RDNA-NEXT:allocate-amdgpu-shared-memory{arch={{gfx1100|gfx1170|gfx1201}}},
// TRITON_RDNA-NEXT:triton-amdgpu-membar{gfx-arch={{gfx1100|gfx1170|gfx1201}}},
// TRITON_RDNA-NEXT:tritongpu-global-scratch-memory-allocation,
// TRITON_RDNA-NEXT:rock-check-lds-limit{arch={{gfx1100|gfx1170|gfx1201}}},
// TRITON_RDNA-NEXT:convert-triton-amdgpu-to-llvm{cu-mode=false ftz=true gfx-arch={{gfx1100|gfx1170|gfx1201}}},
// TRITON_RDNA-NEXT:triton-amdgpu-convert-warp-specialize-to-llvm{gfx-arch={{gfx1100|gfx1170|gfx1201}}},
// TRITON_RDNA-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_RDNA-NEXT:cse,
// TRITON_RDNA-NEXT:convert-cf-to-llvm{index-bitwidth=0},
// TRITON_RDNA-NEXT:convert-arith-to-llvm{index-bitwidth=0},
// TRITON_RDNA-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_RDNA-NEXT:cse,
// TRITON_RDNA-NEXT:symbol-dce,
// TRITON_RDNA-NEXT:convert-builtin-func-to-llvm{ftz=true gfx-arch={{gfx1100|gfx1170|gfx1201}}},
// TRITON_RDNA-NEXT:reconcile-unrealized-casts,
// TRITON_RDNA-NEXT:llvm.func(rock-fold-oob-buffer-ops),
// TRITON_RDNA-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// TRITON_RDNA-NEXT:cse)

// `ftz` on the two Triton-to-LLVM conversion passes is bound to
// TritonOptions::allowFlushDenorm rather than hardcoded, so flipping the option
// has to flip both passes. Otherwise exp2 and friends keep flushing denormals
// even when the kernel asked for IEEE behaviour.
//
// Only the flipped value is checked here. The default is already pinned by the
// TRITON block above, which matches `ftz=true` on both passes for this same
// arch; what this adds is that the value follows the option, which a hardcoded
// `true` would also satisfy above but not here.
// NOFTZ:convert-triton-amdgpu-to-llvm{cu-mode=false ftz=false gfx-arch=gfx942}
// NOFTZ:convert-builtin-func-to-llvm{ftz=false gfx-arch=gfx942}

// `--kernel-pipeline=binary` is now strictly the GPU-only compile: it must
// produce `gpu.binary` (via TritonToHsaco + RockEmitGpuBinary) but must NOT
// chain in any host-side lowering.  Host lowering is opt-in via
// `--host-pipeline=backend` (covered by runner-pipelines.mlir).
// BINARY:Kernel pipeline:
// BINARY-NEXT:builtin.module(resolve-kernel-launch-params,
// BINARY-NEXT:llvm.func(rock-prepare-llvm{allow-flush-denorm=true}),
// BINARY-NEXT:triton-to-hsaco{allow-flush-denorm=true arch={{gfx90a|gfx942|gfx950}} cu-mode=false enable-fp-fusion=true features= llvm-fn-attrs= num-ctas=1 num-warps=4 opt-level=3 scalarize-packed-fops=false triple=amdgcn-amd-amdhsa use-expert-scheduling=-1 waves-per-eu=0},
// BINARY-NEXT:rock-emit-gpu-binary{arch={{gfx90a|gfx942|gfx950}} features= opt-level=3 triple=amdgcn-amd-amdhsa})

// HIGHLEVEL:Kernel Highlevel pipeline:
// HIGHLEVEL-NEXT:builtin.module(rock-flatten-tosa-func-args,
// HIGHLEVEL-NEXT:func.func(tosa-to-tensor,
// HIGHLEVEL-NEXT:tosa-to-rock,
// HIGHLEVEL-NEXT:rock-view-to-transform,
// HIGHLEVEL-NEXT:rock-detect-flash-decoding,
// HIGHLEVEL-NEXT:rocmlir-custom-tosa-decompose,
// HIGHLEVEL-NEXT:rocmlir-promote-softmax-precision,
// HIGHLEVEL-NEXT:rock-tosa-to-elementwise{disable-fast-math=false}),
// HIGHLEVEL-NEXT:func.func(tosa-optional-decompositions),
// HIGHLEVEL-NEXT:func.func(canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true}),
// HIGHLEVEL-NEXT:func.func(tosa-infer-shapes{convert-function-boundaries=false fold-shape-expressions=false}),
// HIGHLEVEL-NEXT:func.func(tosa-make-broadcastable),
// HIGHLEVEL-NEXT:func.func(tosa-to-linalg-named{prefer-conv2d-kernel-layout-hwcf=false}),
// HIGHLEVEL-NEXT:func.func(canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true}),
// HIGHLEVEL-NEXT:func.func(tosa-layerwise-constant-fold{aggressive-reduce-constant=false}),
// HIGHLEVEL-NEXT:func.func(tosa-make-broadcastable),
// HIGHLEVEL-NEXT:func.func(tosa-to-linalg{aggressive-reduce-constant=false allow-non-finites=false disable-tosa-decompositions=false}),
// HIGHLEVEL-NEXT:func.func(tosa-to-tensor,
// HIGHLEVEL-NEXT:tosa-to-scf,
// HIGHLEVEL-NEXT:tosa-to-arith{include-apply-rescale=false use-32-bit=false},
// HIGHLEVEL-NEXT:linalg-fuse-elementwise-ops,
// HIGHLEVEL-NEXT:linalg-fold-unit-extent-dims{use-rank-reducing-slices=false},
// HIGHLEVEL-NEXT:rock-view-to-transform,
// HIGHLEVEL-NEXT:rock-fold-broadcast,
// HIGHLEVEL-NEXT:canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true}),
// HIGHLEVEL-NEXT:convert-tensor-to-linalg,
// HIGHLEVEL-NEXT:func.func(rock-sort-dimensions-memory-layout),
// HIGHLEVEL-NEXT:rock-insert-output-stores,
// HIGHLEVEL-NEXT:func.func(rock-annotate-fusions))
