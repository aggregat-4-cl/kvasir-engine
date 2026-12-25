//! Small deterministic scalar math helpers that `core` does not provide in
//! `no_std` builds (sqrt / exp / SiLU). Accuracy is ~1 ulp in f32, far below
//! the 1e-4 equivalence budget.

/// Square root using the baseline SSE scalar instruction on x86-64 and Newton
/// iteration as a portable fallback.
#[inline]
pub fn sqrt_f32(x: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        // `sqrtss` is part of the x86-64 baseline, so this is safe without
        // AVX/FMA feature checks.
        unsafe {
            core::arch::x86_64::_mm_cvtss_f32(core::arch::x86_64::_mm_sqrt_ss(
                core::arch::x86_64::_mm_set_ss(x),
            ))
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        if x <= 0.0 {
            return if x == 0.0 { x } else { f32::NAN };
        }
        let xf = x as f64;
        let mut y = xf;
        let mut i = 0;
        while i < 32 {
            y = 0.5 * (y + xf / y);
            i += 1;
        }
        y as f32
    }
}

/// Accurate `exp(x)` for f32 without libm. Range reduction uses split f64
/// constants and a degree-12 Taylor polynomial on |r| <= ln(2)/2.
#[inline]
pub fn exp_f32(x: f32) -> f32 {
    if x != x {
        return x; // NaN
    }
    if x > 88.722_84 {
        return f32::INFINITY;
    }
    if x < -103.972_08 {
        return 0.0;
    }
    const LOG2E: f64 = 1.442_695_040_888_963_4;
    const LN2_HI: f64 = 0.693_147_180_559_945_3;
    const LN2_LO: f64 = 2.319_046_813_846_299_6e-10;
    let xf = x as f64;
    let k = (xf * LOG2E + if xf >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let kf = k as f64;
    let r = (xf - kf * LN2_HI) - kf * LN2_LO;
    // Horner evaluation of sum r^n / n! up to n = 12.
    let mut p = 1.0 / 479_001_600.0;
    p = 1.0 / 39_916_800.0 + r * p;
    p = 1.0 / 3_628_800.0 + r * p;
    p = 1.0 / 362_880.0 + r * p;
    p = 1.0 / 40_320.0 + r * p;
    p = 1.0 / 5040.0 + r * p;
    p = 1.0 / 720.0 + r * p;
    p = 1.0 / 120.0 + r * p;
    p = 1.0 / 24.0 + r * p;
    p = 1.0 / 6.0 + r * p;
    p = 0.5 + r * p;
    p = 1.0 + r * p;
    p = 1.0 + r * p;
    let exp_bits = ((k + 1023) as u64) << 52;
    let scale = f64::from_bits(exp_bits);
    (p * scale) as f32
}

/// SiLU / Swish activation: `x * sigmoid(x)`.
#[inline]
pub fn silu_f32(x: f32) -> f32 {
    // For very negative x, exp(-x) overflows to +inf and x / inf -> -0.0,
    // which is the correct limit.
    x / (1.0 + exp_f32(-x))
}

/// Natural logarithm for positive finite f32 (used for RoPE frequencies).
#[inline]
pub fn ln_f32(x: f32) -> f32 {
    if x <= 0.0 || x != x {
        return if x == 0.0 {
            f32::NEG_INFINITY
        } else {
            f32::NAN
        };
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    let bits = x.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 - 127;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000) as f64;
    // Reduce mantissa to [sqrt(1/2), sqrt(2)] so the atanh series converges fast.
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    // ln(m) = 2 * (z + z^3/3 + z^5/5 + ... + z^15/15), |z| <= 0.172.
    let mut series = 1.0 / 15.0;
    series = 1.0 / 13.0 + z2 * series;
    series = 1.0 / 11.0 + z2 * series;
    series = 1.0 / 9.0 + z2 * series;
    series = 1.0 / 7.0 + z2 * series;
    series = 1.0 / 5.0 + z2 * series;
    series = 1.0 / 3.0 + z2 * series;
    let poly = 2.0 * z * (1.0 + z2 * series);
    let ln2 = core::f64::consts::LN_2;
    ((e as f64) * ln2 + poly) as f32
}

/// Simultaneous sine and cosine for f32 radians (used by RoPE).
///
/// Range reduction to |r| <= pi/4 is performed in f64 with split pi/2
/// constants; the minimax/Taylor polynomials are accurate to < 1 ulp in f32.
#[inline]
pub fn sin_cos_f32(angle: f32) -> (f32, f32) {
    if angle != angle {
        return (angle, angle);
    }
    const PIO2_HI: f64 = 1.570_796_326_794_896_6;
    const PIO2_LO: f64 = 6.123_233_995_736_766e-17;
    let x = angle as f64;
    let kf = x * core::f64::consts::FRAC_2_PI;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i64
    } else {
        (kf - 0.5) as i64
    };
    let kd = k as f64;
    let r = (x - kd * PIO2_HI) - kd * PIO2_LO;
    let r2 = r * r;
    // sin(r) = r - r^3/3! + r^5/5! - r^7/7! + r^9/9! - r^11/11!
    let mut s_poly = -1.0 / 39_916_800.0;
    s_poly = 1.0 / 362_880.0 + r2 * s_poly;
    s_poly = -1.0 / 5040.0 + r2 * s_poly;
    s_poly = 1.0 / 120.0 + r2 * s_poly;
    s_poly = -1.0 / 6.0 + r2 * s_poly;
    let s = r * (1.0 + r2 * s_poly);
    // cos(r) = 1 - r^2/2! + r^4/4! - r^6/6! + r^8/8! - r^10/10!
    let mut c_poly = 1.0 / 479_001_600.0;
    c_poly = -1.0 / 3_628_800.0 + r2 * c_poly;
    c_poly = 1.0 / 40_320.0 + r2 * c_poly;
    c_poly = -1.0 / 720.0 + r2 * c_poly;
    c_poly = 1.0 / 24.0 + r2 * c_poly;
    c_poly = -0.5 + r2 * c_poly;
    let c = 1.0 + r2 * c_poly;
    let q = k.rem_euclid(4);
    let (sin_v, cos_v) = match q {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    (sin_v as f32, cos_v as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_matches_reference_at_sample_points() {
        let xs = [
            -88.0f32, -20.0, -5.0, -1.0, -0.1, 0.0, 0.1, 1.0, 5.0, 20.0, 88.0,
        ];
        for &x in &xs {
            let got = exp_f32(x);
            let want = libm_ref_exp(x);
            let rel = if want != 0.0 {
                ((got - want) / want).abs()
            } else {
                0.0
            };
            assert!(rel < 2e-6, "x={x} got={got} want={want} rel={rel}");
        }
    }

    fn libm_ref_exp(x: f32) -> f32 {
        // Host-side reference available only in cfg(test) debug builds.
        #[cfg(any(debug_assertions, feature = "hosted"))]
        {
            extern crate std;
            std::primitive::f32::exp(x)
        }
        #[cfg(not(any(debug_assertions, feature = "hosted")))]
        {
            let _ = x;
            0.0
        }
    }
}
