// RUN: rocmlir-opt -convert-triton-to-tritongpu="target=hip:gfx1201 num-warps=8 threads-per-warp=32" -rock-fma-wave-split-k-layout -verify-diagnostics --split-input-file %s

tt.func @zero_split(%a: tensor<4x32x8xf32>, %b: tensor<4x8x16xf32>, %acc: tensor<4x32x16xf32>) -> tensor<4x32x16xf32> {
  // expected-error @+1 {{invalid rock.wave_split_k for dot shape or CTA layout}}
  %d = tt.dot %a, %b, %acc {rock.wave_split_k = 0 : i64} : tensor<4x32x8xf32> * tensor<4x8x16xf32> -> tensor<4x32x16xf32>
  tt.return %d : tensor<4x32x16xf32>
}

// -----

tt.func @wrong_batch(%a: tensor<4x32x8xf32>, %b: tensor<4x8x16xf32>, %acc: tensor<4x32x16xf32>) -> tensor<4x32x16xf32> {
  // expected-error @+1 {{invalid rock.wave_split_k for dot shape or CTA layout}}
  %d = tt.dot %a, %b, %acc {rock.wave_split_k = 2 : i64} : tensor<4x32x8xf32> * tensor<4x8x16xf32> -> tensor<4x32x16xf32>
  tt.return %d : tensor<4x32x16xf32>
}

// -----

tt.func @wrong_type(%a: tensor<4x32x8xf32>, %b: tensor<4x8x16xf32>, %acc: tensor<4x32x16xf32>) -> tensor<4x32x16xf32> {
  // expected-error @+1 {{expected an i64 rock.wave_split_k}}
  %d = tt.dot %a, %b, %acc {rock.wave_split_k = "4"} : tensor<4x32x8xf32> * tensor<4x8x16xf32> -> tensor<4x32x16xf32>
  tt.return %d : tensor<4x32x16xf32>
}