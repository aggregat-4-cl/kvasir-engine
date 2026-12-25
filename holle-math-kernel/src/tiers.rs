//! Compute-tier kernels: AVX2+FMA, SSE4.2 and Scalar-4x.
//!
//! Every AVX2/SSE entry point carries the matching `#[target_feature]` and is
//! only reached through `ComputeTier`, which `cpu_caps::detect` derives from
//! CPUID + XGETBV. The crate itself is compiled for baseline x86-64.

use crate::cpu_caps::ComputeTier;
use crate::scalar_math::{exp_f32, ln_f32, silu_f32, sin_cos_f32, sqrt_f32};
use alloc::vec::Vec;

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------
pub fn rmsnorm(tier: ComputeTier, x: &[f32], weight: &[f32], out: &mut [f32], eps: f32) {
    let n = out.len().min(x.len()).min(weight.len());
    if n == 0 {
        return;
    }
    let sum_sq = unsafe {
        match tier {
            ComputeTier::Avx2Fma => sum_sq_avx2(x.as_ptr(), n),
            ComputeTier::Sse42 => sum_sq_sse(x.as_ptr(), n),
            ComputeTier::Scalar4x => sum_sq_scalar(x.as_ptr(), n),
        }
    };
    let inv = 1.0 / sqrt_f32(sum_sq / (n as f32) + eps);
    unsafe {
        match tier {
            ComputeTier::Avx2Fma => {
                scale_avx2(x.as_ptr(), weight.as_ptr(), out.as_mut_ptr(), n, inv)
            }
            ComputeTier::Sse42 => scale_sse(x.as_ptr(), weight.as_ptr(), out.as_mut_ptr(), n, inv),
            ComputeTier::Scalar4x => {
                scale_scalar(x.as_ptr(), weight.as_ptr(), out.as_mut_ptr(), n, inv)
            }
        }
    }
}

/// Sum of squares using the selected SIMD tier. Used for the adaptive
/// Rydberg RMS threshold without a scalar f64 loop per token.
pub fn sum_squares(tier: ComputeTier, x: &[f32]) -> f32 {
    let n = x.len();
    if n == 0 {
        return 0.0;
    }
    unsafe {
        match tier {
            ComputeTier::Avx2Fma => sum_sq_avx2(x.as_ptr(), n),
            ComputeTier::Sse42 => sum_sq_sse(x.as_ptr(), n),
            ComputeTier::Scalar4x => sum_sq_scalar(x.as_ptr(), n),
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn sum_sq_avx2(x: *const f32, n: usize) -> f32 {
    use core::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.add(i));
        acc = _mm256_fmadd_ps(v, v, acc);
        i += 8;
    }
    let mut s = hsum256(acc);
    while i < n {
        let v = *x.add(i);
        s += v * v;
        i += 1;
    }
    s
}

#[target_feature(enable = "sse4.2")]
unsafe fn sum_sq_sse(x: *const f32, n: usize) -> f32 {
    use core::arch::x86_64::*;
    let mut acc = _mm_setzero_ps();
    let mut i = 0;
    while i + 4 <= n {
        let v = _mm_loadu_ps(x.add(i));
        acc = _mm_add_ps(acc, _mm_mul_ps(v, v));
        i += 4;
    }
    let mut s = hsum128(acc);
    while i < n {
        let v = *x.add(i);
        s += v * v;
        i += 1;
    }
    s
}

#[inline]
unsafe fn sum_sq_scalar(x: *const f32, n: usize) -> f32 {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        let v0 = *x.add(i);
        let v1 = *x.add(i + 1);
        let v2 = *x.add(i + 2);
        let v3 = *x.add(i + 3);
        a0 += v0 * v0;
        a1 += v1 * v1;
        a2 += v2 * v2;
        a3 += v3 * v3;
        i += 4;
    }
    let mut s = (a0 + a1) + (a2 + a3);
    while i < n {
        let v = *x.add(i);
        s += v * v;
        i += 1;
    }
    s
}

#[target_feature(enable = "avx2,fma")]
unsafe fn scale_avx2(x: *const f32, w: *const f32, out: *mut f32, n: usize, inv: f32) {
    use core::arch::x86_64::*;
    let vinv = _mm256_set1_ps(inv);
    let mut i = 0;
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(x.add(i));
        let wv = _mm256_loadu_ps(w.add(i));
        _mm256_storeu_ps(out.add(i), _mm256_mul_ps(_mm256_mul_ps(xv, vinv), wv));
        i += 8;
    }
    while i < n {
        *out.add(i) = *x.add(i) * inv * *w.add(i);
        i += 1;
    }
}

#[target_feature(enable = "sse4.2")]
unsafe fn scale_sse(x: *const f32, w: *const f32, out: *mut f32, n: usize, inv: f32) {
    use core::arch::x86_64::*;
    let vinv = _mm_set1_ps(inv);
    let mut i = 0;
    while i + 4 <= n {
        let xv = _mm_loadu_ps(x.add(i));
        let wv = _mm_loadu_ps(w.add(i));
        _mm_storeu_ps(out.add(i), _mm_mul_ps(_mm_mul_ps(xv, vinv), wv));
        i += 4;
    }
    while i < n {
        *out.add(i) = *x.add(i) * inv * *w.add(i);
        i += 1;
    }
}

#[inline]
unsafe fn scale_scalar(x: *const f32, w: *const f32, out: *mut f32, n: usize, inv: f32) {
    let mut i = 0;
    while i + 4 <= n {
        *out.add(i) = *x.add(i) * inv * *w.add(i);
        *out.add(i + 1) = *x.add(i + 1) * inv * *w.add(i + 1);
        *out.add(i + 2) = *x.add(i + 2) * inv * *w.add(i + 2);
        *out.add(i + 3) = *x.add(i + 3) * inv * *w.add(i + 3);
        i += 4;
    }
    while i < n {
        *out.add(i) = *x.add(i) * inv * *w.add(i);
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// RoPE (Llama half-split layout) in place
// ---------------------------------------------------------------------------
/// Applies rotary position embeddings to `data` laid out as
/// `[seq_len][n_heads * head_dim]`. Frequencies: theta^(-2i/head_dim).
pub fn rope_inplace(
    tier: ComputeTier,
    data: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    theta: f32,
) {
    if head_dim < 2 || head_dim % 2 != 0 || theta <= 0.0 {
        return;
    }
    let half = head_dim / 2;
    let stride = n_heads * head_dim;
    if data.len() < seq_len * stride {
        return;
    }
    let ln_theta = ln_f32(theta);
    // Frequencies are shared by all positions and heads: precompute once.
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        let exponent = (2.0 * i as f32) / (head_dim as f32);
        inv_freq.push(exp_f32(-exponent * ln_theta));
    }
    let _ = tier; // rotation is scalar sin/cos dominated; identical across tiers.
    for pos in 0..seq_len {
        let row = &mut data[pos * stride..(pos + 1) * stride];
        for h in 0..n_heads {
            let head = &mut row[h * head_dim..(h + 1) * head_dim];
            for i in 0..half {
                let angle = (pos as f32) * inv_freq[i];
                let (s, c) = sin_cos_f32(angle);
                let a = head[i];
                let b = head[i + half];
                head[i] = a * c - b * s;
                head[i + half] = b * c + a * s;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Softmax in place
// ---------------------------------------------------------------------------
pub fn softmax_inplace(tier: ComputeTier, x: &mut [f32]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f64;
    for v in x.iter_mut() {
        let e = exp_f32(*v - max_v);
        *v = e;
        sum += e as f64;
    }
    let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
    // Tier-specific scaling loop; exponent/sum are shared to keep the three
    // tiers numerically identical for attention probabilities.
    unsafe {
        match tier {
            ComputeTier::Avx2Fma => scale_inplace_avx2(x.as_mut_ptr(), n, inv),
            ComputeTier::Sse42 => scale_inplace_sse(x.as_mut_ptr(), n, inv),
            ComputeTier::Scalar4x => scale_inplace_scalar(x.as_mut_ptr(), n, inv),
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn scale_inplace_avx2(x: *mut f32, n: usize, s: f32) {
    use core::arch::x86_64::*;
    let vs = _mm256_set1_ps(s);
    let mut i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.add(i));
        _mm256_storeu_ps(x.add(i), _mm256_mul_ps(v, vs));
        i += 8;
    }
    while i < n {
        *x.add(i) *= s;
        i += 1;
    }
}

#[target_feature(enable = "sse4.2")]
unsafe fn scale_inplace_sse(x: *mut f32, n: usize, s: f32) {
    use core::arch::x86_64::*;
    let vs = _mm_set1_ps(s);
    let mut i = 0;
    while i + 4 <= n {
        let v = _mm_loadu_ps(x.add(i));
        _mm_storeu_ps(x.add(i), _mm_mul_ps(v, vs));
        i += 4;
    }
    while i < n {
        *x.add(i) *= s;
        i += 1;
    }
}

#[inline]
unsafe fn scale_inplace_scalar(x: *mut f32, n: usize, s: f32) {
    let mut i = 0;
    while i + 4 <= n {
        *x.add(i) *= s;
        *x.add(i + 1) *= s;
        *x.add(i + 2) *= s;
        *x.add(i + 3) *= s;
        i += 4;
    }
    while i < n {
        *x.add(i) *= s;
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// SwiGLU: silu(gate) * up
// ---------------------------------------------------------------------------
pub fn swiglu(tier: ComputeTier, gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = out.len().min(gate.len()).min(up.len());
    unsafe {
        match tier {
            ComputeTier::Avx2Fma => swiglu_avx2(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n),
            ComputeTier::Sse42 => swiglu_sse(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n),
            ComputeTier::Scalar4x => swiglu_scalar(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n),
        }
    }
}

// SiLU uses an accurate scalar exp; the tier loops unroll 8/4/4 elements.
#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu_avx2(g: *const f32, u: *const f32, out: *mut f32, n: usize) {
    let mut i = 0;
    while i + 8 <= n {
        for k in 0..8 {
            *out.add(i + k) = silu_f32(*g.add(i + k)) * *u.add(i + k);
        }
        i += 8;
    }
    while i < n {
        *out.add(i) = silu_f32(*g.add(i)) * *u.add(i);
        i += 1;
    }
}

#[target_feature(enable = "sse4.2")]
unsafe fn swiglu_sse(g: *const f32, u: *const f32, out: *mut f32, n: usize) {
    let mut i = 0;
    while i + 4 <= n {
        for k in 0..4 {
            *out.add(i + k) = silu_f32(*g.add(i + k)) * *u.add(i + k);
        }
        i += 4;
    }
    while i < n {
        *out.add(i) = silu_f32(*g.add(i)) * *u.add(i);
        i += 1;
    }
}

#[inline]
unsafe fn swiglu_scalar(g: *const f32, u: *const f32, out: *mut f32, n: usize) {
    let mut i = 0;
    while i + 4 <= n {
        *out.add(i) = silu_f32(*g.add(i)) * *u.add(i);
        *out.add(i + 1) = silu_f32(*g.add(i + 1)) * *u.add(i + 1);
        *out.add(i + 2) = silu_f32(*g.add(i + 2)) * *u.add(i + 2);
        *out.add(i + 3) = silu_f32(*g.add(i + 3)) * *u.add(i + 3);
        i += 4;
    }
    while i < n {
        *out.add(i) = silu_f32(*g.add(i)) * *u.add(i);
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// Dense tetrahedral-row matvec: y[r] = dot(W[r], x) + bias[r]
// ---------------------------------------------------------------------------
/// Computes `rows` outputs (`rows` is a multiple of 4, `k_pad` a multiple of 8)
/// for a row-major matrix with stride `row_stride >= k_pad`.
///
/// # Safety
/// Pointers must cover the described ranges; `tier` must be supported by the
/// host CPU.
pub unsafe fn matvec_rows(
    tier: ComputeTier,
    data: *const f32,
    row_stride: usize,
    rows: usize,
    k_pad: usize,
    x: *const f32,
    bias: *const f32,
    out: *mut f32,
) {
    match tier {
        ComputeTier::Avx2Fma => matvec_rows_avx2(data, row_stride, rows, k_pad, x, bias, out),
        ComputeTier::Sse42 => matvec_rows_sse(data, row_stride, rows, k_pad, x, bias, out),
        ComputeTier::Scalar4x => matvec_rows_scalar(data, row_stride, rows, k_pad, x, bias, out),
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_rows_avx2(
    data: *const f32,
    row_stride: usize,
    rows: usize,
    k_pad: usize,
    x: *const f32,
    bias: *const f32,
    out: *mut f32,
) {
    use core::arch::x86_64::*;
    let mut r = 0;
    while r + 4 <= rows {
        let r0 = data.add(r * row_stride);
        let r1 = data.add((r + 1) * row_stride);
        let r2 = data.add((r + 2) * row_stride);
        let r3 = data.add((r + 3) * row_stride);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut j = 0;
        while j < k_pad {
            let xv = _mm256_loadu_ps(x.add(j));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(j)), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(j)), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(j)), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(j)), xv, a3);
            j += 8;
        }
        let mut o0 = hsum256(a0);
        let mut o1 = hsum256(a1);
        let mut o2 = hsum256(a2);
        let mut o3 = hsum256(a3);
        if !bias.is_null() {
            o0 += *bias.add(r);
            o1 += *bias.add(r + 1);
            o2 += *bias.add(r + 2);
            o3 += *bias.add(r + 3);
        }
        *out.add(r) = o0;
        *out.add(r + 1) = o1;
        *out.add(r + 2) = o2;
        *out.add(r + 3) = o3;
        r += 4;
    }
}

#[target_feature(enable = "sse4.2")]
unsafe fn matvec_rows_sse(
    data: *const f32,
    row_stride: usize,
    rows: usize,
    k_pad: usize,
    x: *const f32,
    bias: *const f32,
    out: *mut f32,
) {
    use core::arch::x86_64::*;
    let mut r = 0;
    while r + 4 <= rows {
        let r0 = data.add(r * row_stride);
        let r1 = data.add((r + 1) * row_stride);
        let r2 = data.add((r + 2) * row_stride);
        let r3 = data.add((r + 3) * row_stride);
        let mut a0 = _mm_setzero_ps();
        let mut a1 = _mm_setzero_ps();
        let mut a2 = _mm_setzero_ps();
        let mut a3 = _mm_setzero_ps();
        let mut j = 0;
        while j < k_pad {
            let xv = _mm_loadu_ps(x.add(j));
            a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(r0.add(j)), xv));
            a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_loadu_ps(r1.add(j)), xv));
            a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_loadu_ps(r2.add(j)), xv));
            a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_loadu_ps(r3.add(j)), xv));
            j += 4;
        }
        let mut o0 = hsum128(a0);
        let mut o1 = hsum128(a1);
        let mut o2 = hsum128(a2);
        let mut o3 = hsum128(a3);
        if !bias.is_null() {
            o0 += *bias.add(r);
            o1 += *bias.add(r + 1);
            o2 += *bias.add(r + 2);
            o3 += *bias.add(r + 3);
        }
        *out.add(r) = o0;
        *out.add(r + 1) = o1;
        *out.add(r + 2) = o2;
        *out.add(r + 3) = o3;
        r += 4;
    }
}

#[inline]
unsafe fn matvec_rows_scalar(
    data: *const f32,
    row_stride: usize,
    rows: usize,
    k_pad: usize,
    x: *const f32,
    bias: *const f32,
    out: *mut f32,
) {
    let mut r = 0;
    while r < rows {
        let row = data.add(r * row_stride);
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut j = 0;
        while j < k_pad {
            a0 += *row.add(j) * *x.add(j);
            a1 += *row.add(j + 1) * *x.add(j + 1);
            a2 += *row.add(j + 2) * *x.add(j + 2);
            a3 += *row.add(j + 3) * *x.add(j + 3);
            j += 4;
        }
        let mut o = (a0 + a1) + (a2 + a3);
        if !bias.is_null() {
            o += *bias.add(r);
        }
        *out.add(r) = o;
        r += 1;
    }
}

/// Row-horizontal sum helpers. Kept outside target_feature fns so tests can
/// reuse them if needed; inlined at -O3.
#[inline]
unsafe fn hsum256(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    hsum128(_mm_add_ps(lo, hi))
}

#[inline]
unsafe fn hsum128(v: core::arch::x86_64::__m128) -> f32 {
    use core::arch::x86_64::*;
    let shuf = _mm_movehdup_ps(v);
    let sums = _mm_add_ps(v, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

// ---------------------------------------------------------------------------
// Sparse column-major axpy for the FFN down projection
// ---------------------------------------------------------------------------
/// Accumulates `sum_{k in indices[..count]} h[k] * column(k)` into `y`.
/// `y` must be zeroed by the caller and `out_stride` must be a multiple of 8.
///
/// # Safety
/// `indices` must be valid columns; `data` must hold `max_index+1` columns of
/// `out_stride` floats; `tier` must be supported by the host CPU.
pub unsafe fn down_accumulate(
    tier: ComputeTier,
    data: *const f32,
    out_stride: usize,
    h: *const f32,
    indices: *const u32,
    count: usize,
    y: *mut f32,
) {
    match tier {
        ComputeTier::Avx2Fma => down_accumulate_avx2(data, out_stride, h, indices, count, y),
        ComputeTier::Sse42 => down_accumulate_sse(data, out_stride, h, indices, count, y),
        ComputeTier::Scalar4x => down_accumulate_scalar(data, out_stride, h, indices, count, y),
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn down_accumulate_avx2(
    data: *const f32,
    out_stride: usize,
    h: *const f32,
    indices: *const u32,
    count: usize,
    y: *mut f32,
) {
    use core::arch::x86_64::*;
    // Keep eight output vectors (64 floats) live in registers across all
    // active columns. Each weight column is streamed once in 256-byte chunks
    // while `y` is loaded/stored only once per 64-float block instead of once
    // per column. Per-lane accumulation order is unchanged (ascending index),
    // so results remain bit-identical to the scalar reference.
    let mut j0 = 0usize;
    while j0 + 64 <= out_stride {
        let mut a0 = _mm256_loadu_ps(y.add(j0));
        let mut a1 = _mm256_loadu_ps(y.add(j0 + 8));
        let mut a2 = _mm256_loadu_ps(y.add(j0 + 16));
        let mut a3 = _mm256_loadu_ps(y.add(j0 + 24));
        let mut a4 = _mm256_loadu_ps(y.add(j0 + 32));
        let mut a5 = _mm256_loadu_ps(y.add(j0 + 40));
        let mut a6 = _mm256_loadu_ps(y.add(j0 + 48));
        let mut a7 = _mm256_loadu_ps(y.add(j0 + 56));
        let mut k = 0usize;
        while k + 1 < count {
            let i0 = *indices.add(k) as usize;
            let i1 = *indices.add(k + 1) as usize;
            let s0 = _mm256_set1_ps(*h.add(i0));
            let s1 = _mm256_set1_ps(*h.add(i1));
            let c0 = data.add(i0 * out_stride + j0);
            let c1 = data.add(i1 * out_stride + j0);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(c0), s0, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(c0.add(8)), s0, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(c0.add(16)), s0, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(c0.add(24)), s0, a3);
            a4 = _mm256_fmadd_ps(_mm256_loadu_ps(c0.add(32)), s0, a4);
            a5 = _mm256_fmadd_ps(_mm256_loadu_ps(c0.add(40)), s0, a5);
            a6 = _mm256_fmadd_ps(_mm256_loadu_ps(c0.add(48)), s0, a6);
            a7 = _mm256_fmadd_ps(_mm256_loadu_ps(c0.add(56)), s0, a7);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(c1), s1, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(c1.add(8)), s1, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(c1.add(16)), s1, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(c1.add(24)), s1, a3);
            a4 = _mm256_fmadd_ps(_mm256_loadu_ps(c1.add(32)), s1, a4);
            a5 = _mm256_fmadd_ps(_mm256_loadu_ps(c1.add(40)), s1, a5);
            a6 = _mm256_fmadd_ps(_mm256_loadu_ps(c1.add(48)), s1, a6);
            a7 = _mm256_fmadd_ps(_mm256_loadu_ps(c1.add(56)), s1, a7);
            k += 2;
        }
        if k < count {
            let idx = *indices.add(k) as usize;
            let scale = _mm256_set1_ps(*h.add(idx));
            let col = data.add(idx * out_stride + j0);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(col), scale, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(8)), scale, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(16)), scale, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(24)), scale, a3);
            a4 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(32)), scale, a4);
            a5 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(40)), scale, a5);
            a6 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(48)), scale, a6);
            a7 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(56)), scale, a7);
        }
        _mm256_storeu_ps(y.add(j0), a0);
        _mm256_storeu_ps(y.add(j0 + 8), a1);
        _mm256_storeu_ps(y.add(j0 + 16), a2);
        _mm256_storeu_ps(y.add(j0 + 24), a3);
        _mm256_storeu_ps(y.add(j0 + 32), a4);
        _mm256_storeu_ps(y.add(j0 + 40), a5);
        _mm256_storeu_ps(y.add(j0 + 48), a6);
        _mm256_storeu_ps(y.add(j0 + 56), a7);
        j0 += 64;
    }
    while j0 + 8 <= out_stride {
        let mut a = _mm256_loadu_ps(y.add(j0));
        let mut k = 0usize;
        while k < count {
            let idx = *indices.add(k) as usize;
            let scale = _mm256_set1_ps(*h.add(idx));
            let col = data.add(idx * out_stride + j0);
            a = _mm256_fmadd_ps(_mm256_loadu_ps(col), scale, a);
            k += 1;
        }
        _mm256_storeu_ps(y.add(j0), a);
        j0 += 8;
    }
    // Rare tail for non-multiple-of-8 output strides: original column loop.
    while j0 < out_stride {
        let mut k = 0usize;
        while k < count {
            let idx = *indices.add(k) as usize;
            *y.add(j0) += *data.add(idx * out_stride + j0) * *h.add(idx);
            k += 1;
        }
        j0 += 1;
    }
}

#[target_feature(enable = "sse4.2")]
unsafe fn down_accumulate_sse(
    data: *const f32,
    out_stride: usize,
    h: *const f32,
    indices: *const u32,
    count: usize,
    y: *mut f32,
) {
    use core::arch::x86_64::*;
    for k in 0..count {
        let idx = *indices.add(k) as usize;
        let scale = _mm_set1_ps(*h.add(idx));
        let col = data.add(idx * out_stride);
        let mut j = 0;
        while j < out_stride {
            let yv = _mm_loadu_ps(y.add(j));
            let cv = _mm_loadu_ps(col.add(j));
            _mm_storeu_ps(y.add(j), _mm_add_ps(yv, _mm_mul_ps(cv, scale)));
            j += 4;
        }
    }
}

#[inline]
unsafe fn down_accumulate_scalar(
    data: *const f32,
    out_stride: usize,
    h: *const f32,
    indices: *const u32,
    count: usize,
    y: *mut f32,
) {
    for k in 0..count {
        let idx = *indices.add(k) as usize;
        let scale = *h.add(idx);
        let col = data.add(idx * out_stride);
        let mut j = 0;
        while j < out_stride {
            *y.add(j) += *col.add(j) * scale;
            *y.add(j + 1) += *col.add(j + 1) * scale;
            *y.add(j + 2) += *col.add(j + 2) * scale;
            *y.add(j + 3) += *col.add(j + 3) * scale;
            j += 4;
        }
    }
}

/// Dense variant of [`down_accumulate`]: accumulates columns
/// `col_start..col_end` without an index list. Used when Rydberg is disabled so
/// the with/without benchmark compares the same column-major axpy kernel.
///
/// # Safety
/// Same requirements as [`down_accumulate`]; `col_end <= padded_cols`.
pub unsafe fn down_accumulate_range(
    tier: ComputeTier,
    data: *const f32,
    out_stride: usize,
    h: *const f32,
    col_start: usize,
    col_end: usize,
    y: *mut f32,
) {
    match tier {
        ComputeTier::Avx2Fma => down_range_avx2(data, out_stride, h, col_start, col_end, y),
        ComputeTier::Sse42 => down_range_sse(data, out_stride, h, col_start, col_end, y),
        ComputeTier::Scalar4x => down_range_scalar(data, out_stride, h, col_start, col_end, y),
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn down_range_avx2(
    data: *const f32,
    out_stride: usize,
    h: *const f32,
    col_start: usize,
    col_end: usize,
    y: *mut f32,
) {
    use core::arch::x86_64::*;
    // Same 64-float register blocking as `down_accumulate_avx2`, with a
    // contiguous column range instead of an index list.
    let mut j0 = 0usize;
    while j0 + 64 <= out_stride {
        let mut a0 = _mm256_loadu_ps(y.add(j0));
        let mut a1 = _mm256_loadu_ps(y.add(j0 + 8));
        let mut a2 = _mm256_loadu_ps(y.add(j0 + 16));
        let mut a3 = _mm256_loadu_ps(y.add(j0 + 24));
        let mut a4 = _mm256_loadu_ps(y.add(j0 + 32));
        let mut a5 = _mm256_loadu_ps(y.add(j0 + 40));
        let mut a6 = _mm256_loadu_ps(y.add(j0 + 48));
        let mut a7 = _mm256_loadu_ps(y.add(j0 + 56));
        for idx in col_start..col_end {
            let scale = _mm256_set1_ps(*h.add(idx));
            let col = data.add(idx * out_stride + j0);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(col), scale, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(8)), scale, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(16)), scale, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(24)), scale, a3);
            a4 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(32)), scale, a4);
            a5 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(40)), scale, a5);
            a6 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(48)), scale, a6);
            a7 = _mm256_fmadd_ps(_mm256_loadu_ps(col.add(56)), scale, a7);
        }
        _mm256_storeu_ps(y.add(j0), a0);
        _mm256_storeu_ps(y.add(j0 + 8), a1);
        _mm256_storeu_ps(y.add(j0 + 16), a2);
        _mm256_storeu_ps(y.add(j0 + 24), a3);
        _mm256_storeu_ps(y.add(j0 + 32), a4);
        _mm256_storeu_ps(y.add(j0 + 40), a5);
        _mm256_storeu_ps(y.add(j0 + 48), a6);
        _mm256_storeu_ps(y.add(j0 + 56), a7);
        j0 += 64;
    }
    while j0 + 8 <= out_stride {
        let mut a = _mm256_loadu_ps(y.add(j0));
        for idx in col_start..col_end {
            let scale = _mm256_set1_ps(*h.add(idx));
            let col = data.add(idx * out_stride + j0);
            a = _mm256_fmadd_ps(_mm256_loadu_ps(col), scale, a);
        }
        _mm256_storeu_ps(y.add(j0), a);
        j0 += 8;
    }
    while j0 < out_stride {
        for idx in col_start..col_end {
            *y.add(j0) += *data.add(idx * out_stride + j0) * *h.add(idx);
        }
        j0 += 1;
    }
}

#[target_feature(enable = "sse4.2")]
unsafe fn down_range_sse(
    data: *const f32,
    out_stride: usize,
    h: *const f32,
    col_start: usize,
    col_end: usize,
    y: *mut f32,
) {
    use core::arch::x86_64::*;
    for idx in col_start..col_end {
        let scale = _mm_set1_ps(*h.add(idx));
        let col = data.add(idx * out_stride);
        let mut j = 0;
        while j < out_stride {
            let yv = _mm_loadu_ps(y.add(j));
            let cv = _mm_loadu_ps(col.add(j));
            _mm_storeu_ps(y.add(j), _mm_add_ps(yv, _mm_mul_ps(cv, scale)));
            j += 4;
        }
    }
}

#[inline]
unsafe fn down_range_scalar(
    data: *const f32,
    out_stride: usize,
    h: *const f32,
    col_start: usize,
    col_end: usize,
    y: *mut f32,
) {
    for idx in col_start..col_end {
        let scale = *h.add(idx);
        let col = data.add(idx * out_stride);
        let mut j = 0;
        while j < out_stride {
            *y.add(j) += *col.add(j) * scale;
            *y.add(j + 1) += *col.add(j + 1) * scale;
            *y.add(j + 2) += *col.add(j + 2) * scale;
            *y.add(j + 3) += *col.add(j + 3) * scale;
            j += 4;
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic Rydberg blocking (branchless SIMD masks + apex renormalisation)
// ---------------------------------------------------------------------------

/// Statistics produced by one Rydberg pass over the SwiGLU hidden vector.
#[derive(Clone, Copy, Debug, Default)]
pub struct RydbergPassStats {
    /// Number of active hidden nodes stored in the compacted index list.
    pub active_count: usize,
    /// Base (non-apex) nodes belonging to real hidden channels.
    pub candidates: usize,
    /// Candidate base branches switched off.
    pub blocked: usize,
    /// Tetrahedra whose apex absorbed non-zero dropped energy.
    pub renorm_events: usize,
}

/// Branchless apex renormalisation: the apex absorbs the L2 energy of blocked
/// base branches, preserving the tetrahedron's squared norm exactly.
/// When no energy was dropped the apex bit pattern is returned untouched.
#[inline]
pub fn apex_renormalize(apex: f32, dropped_energy: f32) -> f32 {
    let s = sqrt_f32(apex * apex + dropped_energy);
    let signed = f32::from_bits(s.to_bits() | (apex.to_bits() & 0x8000_0000));
    let use_new = 0u32.wrapping_sub((dropped_energy > 0.0) as u32);
    f32::from_bits((signed.to_bits() & use_new) | (apex.to_bits() & !use_new))
}

/// Evaluates one tetrahedron in scalar branchless form (also the Scalar-4x
/// path): masks base branches, renormalises the apex (lane 3) and appends
/// active node indices using a branchless write-pointer bump.
#[inline]
unsafe fn rydberg_tetra_scalar(
    h: *mut f32,
    base: usize,
    threshold: f32,
    indices: *mut u32,
    wp: &mut usize,
) -> (u32, f32) {
    let mut bits = 0u32;
    let mut dropped = 0.0f32;
    for j in 0..3 {
        let orig = *h.add(base + j);
        let active = (orig.abs() > threshold) as u32;
        bits |= active << j;
        let keep_mask = 0u32.wrapping_sub(active);
        let kept = f32::from_bits(orig.to_bits() & keep_mask);
        *h.add(base + j) = kept;
        let drop = orig - kept;
        dropped += drop * drop;
        // Branchless compaction: inactive branches write the same slot that
        // the next active node/apex will overwrite.
        *indices.add(*wp) = (base + j) as u32;
        *wp += active as usize;
    }
    bits |= 1 << 3; // apex is never blocked
    let apex = *h.add(base + 3);
    *h.add(base + 3) = apex_renormalize(apex, dropped);
    *indices.add(*wp) = (base + 3) as u32;
    *wp += 1;
    (bits, dropped)
}

/// Branchless tally for one complete tetrahedron. `bits` has lane `j` set
/// when base node `j` survived; lane 3 is the apex and is not a candidate.
#[inline]
fn tally_tetra(
    base: usize,
    bits: u32,
    real_len: usize,
    dropped_energy: f32,
    stats: &mut RydbergPassStats,
) {
    let valid = if base + 4 <= real_len {
        0x7u32
    } else {
        let mut m = 0u32;
        let mut lane = 0usize;
        while lane < 3 {
            if base + lane < real_len {
                m |= 1 << lane;
            }
            lane += 1;
        }
        m
    };
    stats.candidates += valid.count_ones() as usize;
    stats.blocked += (valid & !bits).count_ones() as usize;
    stats.renorm_events += (dropped_energy != 0.0) as usize;
}

/// Applies Rydberg blocking to `h[..]` (length multiple of 8; full tetrahedra).
/// Returns the compacted active index list and statistics. The scalar/AVX2/
/// SSE4.2 implementations execute the same masking/renormalisation algebra.
pub fn rydberg_block(
    tier: ComputeTier,
    h: &mut [f32],
    real_len: usize,
    threshold_abs: f32,
    indices: &mut [u32],
) -> (usize, RydbergPassStats) {
    let len = h.len().min(indices.len()) & !7usize;
    let real_len = real_len.min(len);
    let threshold = if threshold_abs > 0.0 {
        threshold_abs
    } else {
        0.0
    };
    let mut stats = RydbergPassStats::default();
    let wp = unsafe {
        match tier {
            ComputeTier::Avx2Fma => rydberg_block_avx2(
                h.as_mut_ptr(),
                len,
                real_len,
                threshold,
                indices.as_mut_ptr(),
                &mut stats,
            ),
            ComputeTier::Sse42 => rydberg_block_sse(
                h.as_mut_ptr(),
                len,
                real_len,
                threshold,
                indices.as_mut_ptr(),
                &mut stats,
            ),
            ComputeTier::Scalar4x => rydberg_block_scalar(
                h.as_mut_ptr(),
                len,
                real_len,
                threshold,
                indices.as_mut_ptr(),
                &mut stats,
            ),
        }
    };
    stats.active_count = wp;
    (wp, stats)
}

#[inline]
unsafe fn rydberg_block_scalar(
    h: *mut f32,
    len: usize,
    real_len: usize,
    threshold: f32,
    indices: *mut u32,
    stats: &mut RydbergPassStats,
) -> usize {
    let mut wp = 0usize;
    let mut base = 0usize;
    while base < len {
        let (bits, dropped) = rydberg_tetra_scalar(h, base, threshold, indices, &mut wp);
        tally_tetra(base, bits, real_len, dropped, stats);
        base += 4;
    }
    wp
}

#[target_feature(enable = "sse4.2")]
unsafe fn rydberg_block_sse(
    h: *mut f32,
    len: usize,
    real_len: usize,
    threshold: f32,
    indices: *mut u32,
    stats: &mut RydbergPassStats,
) -> usize {
    use core::arch::x86_64::*;
    // Bit masks must be all-ones / all-zeros, not float -1.0 (0xBF800000).
    let lane_mask = _mm_castsi128_ps(_mm_setr_epi32(-1, -1, -1, 0));
    let apex_mask = _mm_castsi128_ps(_mm_setr_epi32(0, 0, 0, -1));
    let sign_mask = _mm_set1_ps(-0.0);
    let vthr = _mm_set1_ps(threshold);
    let mut wp = 0usize;
    let mut base = 0usize;
    while base + 4 <= len {
        let v = _mm_loadu_ps(h.add(base));
        let abs_v = _mm_andnot_ps(sign_mask, v);
        let gt = _mm_cmpgt_ps(abs_v, vthr);
        let mask = _mm_or_ps(_mm_and_ps(gt, lane_mask), apex_mask);
        let masked = _mm_and_ps(v, mask);
        let drop = _mm_andnot_ps(mask, v);
        let drop_sq = _mm_mul_ps(drop, drop);
        _mm_storeu_ps(h.add(base), masked);
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), drop_sq);
        let dropped = (tmp[0] + tmp[1]) + tmp[2];
        *h.add(base + 3) = apex_renormalize(*h.add(base + 3), dropped);
        let bits = _mm_movemask_ps(mask) as u32;
        for lane in 0..4usize {
            let active = (bits >> lane) & 1;
            *indices.add(wp) = (base + lane) as u32;
            wp += active as usize;
        }
        tally_tetra(base, bits, real_len, dropped, stats);
        base += 4;
    }
    wp
}

const fn make_compact_perm() -> [[u8; 8]; 256] {
    let mut table = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut out = 0usize;
        let mut lane = 0usize;
        while lane < 8 {
            if (mask >> lane) & 1 != 0 {
                table[mask][out] = lane as u8;
                out += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
}

/// Lane-order table for compacting the active lanes of an 8-lane mask.
static COMPACT_PERM: [[u8; 8]; 256] = make_compact_perm();

/// AVX2 compaction of active lane indices for two tetrahedra (8 lanes):
/// looks up the active lane permutation, permutes `[base..base+8]` and does
/// one masked store of exactly `popcount(mask)` indices.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn compact_active_avx2(mask: u32, base: usize, indices: *mut u32, wp: &mut usize) {
    use core::arch::x86_64::*;
    let count = mask.count_ones() as i32;
    let perm8 = _mm_loadl_epi64(COMPACT_PERM[mask as usize].as_ptr() as *const __m128i);
    let perm = _mm256_cvtepu8_epi32(perm8);
    let ids = _mm256_permutevar8x32_epi32(
        _mm256_add_epi32(
            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
            _mm256_set1_epi32(base as i32),
        ),
        perm,
    );
    let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let smask = _mm256_cmpgt_epi32(_mm256_set1_epi32(count), lanes);
    _mm256_maskstore_epi32(indices.add(*wp) as *mut i32, smask, ids);
    *wp += count as usize;
}

#[target_feature(enable = "avx2,fma")]
unsafe fn rydberg_block_avx2(
    h: *mut f32,
    len: usize,
    real_len: usize,
    threshold: f32,
    indices: *mut u32,
    stats: &mut RydbergPassStats,
) -> usize {
    use core::arch::x86_64::*;
    // Two tetrahedra per 8-lane vector: lanes 0-3 and 4-7; lane 3 and 7 are apex.
    // Bit masks must be all-ones / all-zeros, not float -1.0 (0xBF800000).
    let lane_mask = _mm256_castsi256_ps(_mm256_setr_epi32(-1, -1, -1, 0, -1, -1, -1, 0));
    let apex_mask = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, 0, -1, 0, 0, 0, -1));
    let sign_mask = _mm256_set1_ps(-0.0);
    let vthr = _mm256_set1_ps(threshold);
    let zero = _mm_setzero_ps();
    let sign128 = _mm_set1_ps(-0.0);
    let mut wp = 0usize;
    let mut base = 0usize;
    // Four tetrahedra (16 floats) per iteration: one vector sqrt for four
    // apex renormalisations and one popcount for four energy sums. This keeps
    // the adaptive Rydberg scan cheap enough that the blocked FFN columns win
    // real forward time on the CPUID-selected AVX2+FMA tier.
    while base + 16 <= len {
        let v0 = _mm256_loadu_ps(h.add(base));
        let v1 = _mm256_loadu_ps(h.add(base + 8));
        let m0 = _mm256_or_ps(
            _mm256_and_ps(
                _mm256_cmp_ps(_mm256_andnot_ps(sign_mask, v0), vthr, _CMP_GT_OQ),
                lane_mask,
            ),
            apex_mask,
        );
        let m1 = _mm256_or_ps(
            _mm256_and_ps(
                _mm256_cmp_ps(_mm256_andnot_ps(sign_mask, v1), vthr, _CMP_GT_OQ),
                lane_mask,
            ),
            apex_mask,
        );
        let drop0 = _mm256_andnot_ps(m0, v0);
        let drop1 = _mm256_andnot_ps(m1, v1);
        _mm256_storeu_ps(h.add(base), _mm256_and_ps(v0, m0));
        _mm256_storeu_ps(h.add(base + 8), _mm256_and_ps(v1, m1));

        let ds0 = _mm256_mul_ps(drop0, drop0);
        let ds1 = _mm256_mul_ps(drop1, drop1);
        let dlo0 = _mm256_castps256_ps128(ds0);
        let dhi0 = _mm256_extractf128_ps(ds0, 1);
        let dlo1 = _mm256_castps256_ps128(ds1);
        let dhi1 = _mm256_extractf128_ps(ds1, 1);
        let h10 = _mm_hadd_ps(dlo0, dhi0);
        let h11 = _mm_hadd_ps(dlo1, dhi1);
        let h20 = _mm_hadd_ps(h10, h10);
        let h21 = _mm_hadd_ps(h11, h11);
        let had = _mm_shuffle_ps(h20, h21, 0x44);

        let v0lo = _mm256_castps256_ps128(v0);
        let v0hi = _mm256_extractf128_ps(v0, 1);
        let v1lo = _mm256_castps256_ps128(v1);
        let v1hi = _mm256_extractf128_ps(v1, 1);
        let a0 = _mm_shuffle_ps(v0lo, v0lo, 0xFF);
        let a1 = _mm_shuffle_ps(v0hi, v0hi, 0xFF);
        let a2 = _mm_shuffle_ps(v1lo, v1lo, 0xFF);
        let a3 = _mm_shuffle_ps(v1hi, v1hi, 0xFF);
        let apex4 = _mm_movelh_ps(_mm_unpacklo_ps(a0, a1), _mm_unpacklo_ps(a2, a3));
        let energy = _mm_add_ps(_mm_mul_ps(apex4, apex4), had);
        let root = _mm_sqrt_ps(energy);
        let signed = _mm_or_ps(root, _mm_and_ps(apex4, sign128));
        let new_apex = _mm_blendv_ps(apex4, signed, _mm_cmpgt_ps(had, zero));
        *h.add(base + 3) = _mm_cvtss_f32(new_apex);
        *h.add(base + 7) = _mm_cvtss_f32(_mm_shuffle_ps(new_apex, new_apex, 0x55));
        *h.add(base + 11) = _mm_cvtss_f32(_mm_shuffle_ps(new_apex, new_apex, 0xAA));
        *h.add(base + 15) = _mm_cvtss_f32(_mm_shuffle_ps(new_apex, new_apex, 0xFF));

        let bits0 = _mm256_movemask_ps(m0) as u32;
        let bits1 = _mm256_movemask_ps(m1) as u32;
        compact_active_avx2(bits0, base, indices, &mut wp);
        compact_active_avx2(bits1, base + 8, indices, &mut wp);
        let bits16 = bits0 | (bits1 << 8);
        let valid_base = if base + 16 <= real_len {
            0x7777u32
        } else {
            let mut m = 0u32;
            let mut l = 0usize;
            while l < 16 {
                if (l & 3) != 3 && base + l < real_len {
                    m |= 1 << l;
                }
                l += 1;
            }
            m
        };
        stats.candidates += valid_base.count_ones() as usize;
        stats.blocked += (valid_base & !bits16).count_ones() as usize;
        stats.renorm_events +=
            ((_mm_movemask_ps(_mm_cmpgt_ps(had, zero)) as u32) & 0xF).count_ones() as usize;
        base += 16;
    }
    while base + 8 <= len {
        let v = _mm256_loadu_ps(h.add(base));
        let abs_v = _mm256_andnot_ps(sign_mask, v);
        let gt = _mm256_cmp_ps(abs_v, vthr, _CMP_GT_OQ);
        let mask = _mm256_or_ps(_mm256_and_ps(gt, lane_mask), apex_mask);
        let masked = _mm256_and_ps(v, mask);
        let drop = _mm256_andnot_ps(mask, v);
        let drop_sq = _mm256_mul_ps(drop, drop);
        _mm256_storeu_ps(h.add(base), masked);

        // Horizontal energy sums for the two tetrahedra without a stack
        // round-trip: lanes 0..2 and 4..6 carry the dropped base energy.
        let dlo = _mm256_castps256_ps128(drop_sq);
        let dhi = _mm256_extractf128_ps(drop_sq, 1);
        let h1 = _mm_hadd_ps(dlo, dhi);
        let had = _mm_hadd_ps(h1, h1);
        let dropped0 = _mm_cvtss_f32(had);
        let dropped1 = _mm_cvtss_f32(_mm_shuffle_ps(had, had, 0x55));

        // Renormalise both apexes with one vector sqrt; blend keeps the
        // untouched apex when no energy was dropped (same as apex_renormalize).
        let vlo = _mm256_castps256_ps128(v);
        let vhi = _mm256_extractf128_ps(v, 1);
        let a0 = _mm_shuffle_ps(vlo, vlo, 0xFF);
        let a1 = _mm_shuffle_ps(vhi, vhi, 0xFF);
        let apex_pair = _mm_unpacklo_ps(a0, a1);
        let energy = _mm_add_ps(_mm_mul_ps(apex_pair, apex_pair), had);
        let root = _mm_sqrt_ps(energy);
        let signed = _mm_or_ps(root, _mm_and_ps(apex_pair, sign128));
        let new_apex = _mm_blendv_ps(apex_pair, signed, _mm_cmpgt_ps(had, zero));
        *h.add(base + 3) = _mm_cvtss_f32(new_apex);
        *h.add(base + 7) = _mm_cvtss_f32(_mm_shuffle_ps(new_apex, new_apex, 0x55));

        let bits = _mm256_movemask_ps(mask) as u32;
        compact_active_avx2(bits, base, indices, &mut wp);
        // Vectorised statistics: six base candidates per two tetrahedra when
        // both are inside the real hidden width (fast path). Only the final
        // partial vector needs lane-granular masking.
        let valid_base = if base + 8 <= real_len {
            0x77u32
        } else {
            let mut m = 0u32;
            let mut lane = 0usize;
            while lane < 8 {
                if (lane & 3) != 3 && base + lane < real_len {
                    m |= 1 << lane;
                }
                lane += 1;
            }
            m
        };
        stats.candidates += valid_base.count_ones() as usize;
        stats.blocked += (valid_base & !bits).count_ones() as usize;
        stats.renorm_events +=
            (dropped0 != 0.0) as usize + (dropped1 != 0.0) as usize;
        base += 8;
    }
    wp
}
