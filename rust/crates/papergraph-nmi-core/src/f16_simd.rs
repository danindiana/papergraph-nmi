//! IEEE-754 half-precision (`f16`) ↔ `f32` conversion and runtime-dispatched
//! x86_64 AVX2 + F16C + FMA cosine dot-product kernels with NaN/Inf sanitization.
//!
//! Migrates the hot vector scan path from `scripts/pgis_nmi/nmi_store.py`.

/// Convert a single IEEE-754 binary16 bit pattern to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e: i32 = -14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Convert `f32` to IEEE-754 binary16 bit pattern (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let raw_exp = (bits >> 23) & 0xff;
    let frac = bits & 0x007f_ffff;
    if raw_exp == 0xff {
        return if frac != 0 {
            sign | 0x7e00 // quiet NaN
        } else {
            sign | 0x7c00 // Inf
        };
    }
    let mut exp = (raw_exp as i32) - 127 + 15;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let shifted = (frac | 0x0080_0000) >> (1 - exp);
        return sign | (((shifted + 0x1000) >> 13) as u16);
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let mut half_frac = (frac + 0x1000) >> 13;
    if half_frac == 0x0400 {
        half_frac = 0;
        exp += 1;
        if exp >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((exp as u16) << 10) | (half_frac as u16)
}

/// Portable scalar dot product between an `f16` slab row and an `f32` query.
#[inline]
pub fn dot_f16_f32_scalar(row_f16: &[u16], query: &[f32]) -> f32 {
    debug_assert_eq!(row_f16.len(), query.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut i = 0usize;
    let n = row_f16.len();
    while i + 2 <= n {
        acc0 += f16_to_f32(row_f16[i]) * query[i];
        acc1 += f16_to_f32(row_f16[i + 1]) * query[i + 1];
        i += 2;
    }
    let mut sum = acc0 + acc1;
    if i < n {
        sum += f16_to_f32(row_f16[i]) * query[i];
    }
    if sum.is_finite() {
        sum
    } else {
        f32::NEG_INFINITY
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "f16c", enable = "fma")]
unsafe fn dot_f16_f32_avx2_f16c(row_f16: &[u16], query: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let n = row_f16.len();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    let rp = row_f16.as_ptr();
    let qp = query.as_ptr();

    while i + 16 <= n {
        let h0 = _mm_loadu_si128(rp.add(i) as *const __m128i);
        let h1 = _mm_loadu_si128(rp.add(i + 8) as *const __m128i);
        let v0 = _mm256_cvtph_ps(h0);
        let v1 = _mm256_cvtph_ps(h1);
        let q0 = _mm256_loadu_ps(qp.add(i));
        let q1 = _mm256_loadu_ps(qp.add(i + 8));
        acc0 = _mm256_fmadd_ps(v0, q0, acc0);
        acc1 = _mm256_fmadd_ps(v1, q1, acc1);
        i += 16;
    }
    let mut sum8 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let h0 = _mm_loadu_si128(rp.add(i) as *const __m128i);
        let v0 = _mm256_cvtph_ps(h0);
        let q0 = _mm256_loadu_ps(qp.add(i));
        sum8 = _mm256_fmadd_ps(v0, q0, sum8);
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), sum8);
    let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
        + (lanes[4] + lanes[5])
        + (lanes[6] + lanes[7]);
    while i < n {
        total += f16_to_f32(*rp.add(i)) * *qp.add(i);
        i += 1;
    }
    if total.is_finite() {
        total
    } else {
        f32::NEG_INFINITY
    }
}

/// Returns whether the current CPU supports runtime-dispatched AVX2 + F16C + FMA kernels.
#[inline]
pub fn has_avx2_f16c_fma() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Runtime-dispatched cosine dot product between an `f16` slab row and an `f32` query.
/// Returns `f32::NEG_INFINITY` if the row contains NaN/Inf.
#[inline]
pub fn dot_f16_f32(row_f16: &[u16], query: &[f32]) -> f32 {
    assert_eq!(row_f16.len(), query.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if has_avx2_f16c_fma() {
            // SAFETY: CPU feature detection guarantees AVX2, F16C, and FMA availability,
            // and bounds are enforced by `assert_eq!(row_f16.len(), query.len())`.
            return unsafe { dot_f16_f32_avx2_f16c(row_f16, query) };
        }
    }
    dot_f16_f32_scalar(row_f16, query)
}

/// L2-normalize an `f32` vector in place; returns `false` if non-finite or near-zero norm.
pub fn l2_normalize(v: &mut [f32]) -> bool {
    let mut sq = 0.0f64;
    for &x in v.iter() {
        if !x.is_finite() {
            return false;
        }
        sq += (x as f64) * (x as f64);
    }
    if !sq.is_finite() || sq <= 1e-24 {
        return false;
    }
    let inv = (1.0 / sq.sqrt()) as f32;
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}
