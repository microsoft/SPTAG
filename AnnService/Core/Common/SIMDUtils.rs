use crate::Core::Common::instruction_utils::cpu_features;
use crate::Core::{VectorElement, VectorValueType};
use std::any::TypeId;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Function pointer type for in-place elementwise sum `x[i] += y[i]` (`SIMDUtils::SumCalcReturn<T>`).
pub type SumFn<T> = fn(&mut [T], &[T]);

pub mod scalar {
    use crate::Core::VectorElement;
    use std::any::TypeId;

    #[inline]
    pub fn sum_i8(x: &mut [i8], y: &[i8]) {
        let n = x.len().min(y.len());
        for i in 0..n {
            x[i] = x[i].wrapping_add(y[i]);
        }
    }

    #[inline]
    pub fn sum_u8(x: &mut [u8], y: &[u8]) {
        let n = x.len().min(y.len());
        for i in 0..n {
            x[i] = x[i].wrapping_add(y[i]);
        }
    }

    #[inline]
    pub fn sum_i16(x: &mut [i16], y: &[i16]) {
        let n = x.len().min(y.len());
        for i in 0..n {
            x[i] = x[i].wrapping_add(y[i]);
        }
    }

    #[inline]
    pub fn sum_f32(x: &mut [f32], y: &[f32]) {
        let n = x.len().min(y.len());
        for i in 0..n {
            x[i] += y[i];
        }
    }

    #[inline]
    pub fn compute_sum_scalar<T: VectorElement>(x: &mut [T], y: &[T]) {
        let n = x.len().min(y.len());
        if TypeId::of::<T>() == TypeId::of::<i8>() {
            // SAFETY: TypeId guarantees T is i8.
            let xs = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut i8, n) };
            let ys = unsafe { std::slice::from_raw_parts(y.as_ptr() as *const i8, n) };
            sum_i8(xs, ys);
        } else if TypeId::of::<T>() == TypeId::of::<u8>() {
            let xs = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u8, n) };
            let ys = unsafe { std::slice::from_raw_parts(y.as_ptr() as *const u8, n) };
            sum_u8(xs, ys);
        } else if TypeId::of::<T>() == TypeId::of::<i16>() {
            let xs = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut i16, n) };
            let ys = unsafe { std::slice::from_raw_parts(y.as_ptr() as *const i16, n) };
            sum_i16(xs, ys);
        } else if TypeId::of::<T>() == TypeId::of::<f32>() {
            let xs = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut f32, n) };
            let ys = unsafe { std::slice::from_raw_parts(y.as_ptr() as *const f32, n) };
            sum_f32(xs, ys);
        } else {
            for i in 0..n {
                x[i] = T::from_f32(x[i].to_f32() + y[i].to_f32());
            }
        }
    }

    pub fn normalize_slice_scalar<T: VectorElement>(arr: &mut [T], base: i32) {
        let col = arr.len();
        if col == 0 {
            return;
        }
        let mut vec_len_sq = 0.0_f64;
        for v in arr.iter() {
            let fv = v.to_f32() as f64;
            vec_len_sq += fv * fv;
        }
        let vec_len = vec_len_sq.sqrt();
        let base_f = base as f64;
        if vec_len < 1e-6 {
            let val = T::from_f32(((1.0 / (col as f64).sqrt()) * base_f) as f32);
            arr.fill(val);
        } else {
            for v in arr.iter_mut() {
                let scaled = ((v.to_f32() as f64) / vec_len * base_f) as f32;
                *v = T::from_f32(scaled);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub mod sse2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "sse2")]
    pub unsafe fn sum_i8(x: &mut [i8], y: &[i8]) {
        let n = x.len().min(y.len());
        let px = x.as_mut_ptr();
        let py = y.as_ptr();
        let mut i = 0usize;
        let end16 = n & !15;
        while i < end16 {
            let vx = _mm_loadu_si128(px.add(i) as *const __m128i);
            let vy = _mm_loadu_si128(py.add(i) as *const __m128i);
            let s = _mm_add_epi8(vx, vy);
            _mm_storeu_si128(px.add(i) as *mut __m128i, s);
            i += 16;
        }
        while i < n {
            *px.add(i) = (*px.add(i)).wrapping_add(*py.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn sum_u8(x: &mut [u8], y: &[u8]) {
        let n = x.len().min(y.len());
        let px = x.as_mut_ptr();
        let py = y.as_ptr();
        let mut i = 0usize;
        let end16 = n & !15;
        while i < end16 {
            let vx = _mm_loadu_si128(px.add(i) as *const __m128i);
            let vy = _mm_loadu_si128(py.add(i) as *const __m128i);
            let s = _mm_add_epi8(vx, vy);
            _mm_storeu_si128(px.add(i) as *mut __m128i, s);
            i += 16;
        }
        while i < n {
            *px.add(i) = (*px.add(i)).wrapping_add(*py.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn sum_i16(x: &mut [i16], y: &[i16]) {
        let n = x.len().min(y.len());
        let px = x.as_mut_ptr();
        let py = y.as_ptr();
        let mut i = 0usize;
        let end8 = n & !7;
        while i < end8 {
            let vx = _mm_loadu_si128(px.add(i) as *const __m128i);
            let vy = _mm_loadu_si128(py.add(i) as *const __m128i);
            let s = _mm_add_epi16(vx, vy);
            _mm_storeu_si128(px.add(i) as *mut __m128i, s);
            i += 8;
        }
        while i < n {
            *px.add(i) = (*px.add(i)).wrapping_add(*py.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn sum_f32(x: &mut [f32], y: &[f32]) {
        let n = x.len().min(y.len());
        let px = x.as_mut_ptr();
        let py = y.as_ptr();
        let mut i = 0usize;
        let end4 = n & !3;
        while i < end4 {
            let vx = _mm_loadu_ps(px.add(i));
            let vy = _mm_loadu_ps(py.add(i));
            let s = _mm_add_ps(vx, vy);
            _mm_storeu_ps(px.add(i), s);
            i += 4;
        }
        while i < n {
            *px.add(i) += *py.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn normalize_f32(arr: &mut [f32], base: i32) {
        let col = arr.len();
        if col == 0 {
            return;
        }
        let ptr = arr.as_mut_ptr();
        let mut acc0 = _mm_setzero_pd();
        let mut acc1 = _mm_setzero_pd();
        let mut i = 0usize;
        let end4 = col & !3;
        while i < end4 {
            let vf = _mm_loadu_ps(ptr.add(i));
            let lo = _mm_cvtps_pd(vf);
            let hi = _mm_cvtps_pd(_mm_movehl_ps(vf, vf));
            acc0 = _mm_add_pd(acc0, _mm_mul_pd(lo, lo));
            acc1 = _mm_add_pd(acc1, _mm_mul_pd(hi, hi));
            i += 4;
        }
        let sum2 = _mm_add_pd(acc0, acc1);
        let mut lanes = [0.0_f64; 2];
        _mm_storeu_pd(lanes.as_mut_ptr(), sum2);
        let mut vec_len_sq = lanes[0] + lanes[1];
        while i < col {
            let fv = *ptr.add(i) as f64;
            vec_len_sq += fv * fv;
            i += 1;
        }

        let vec_len = vec_len_sq.sqrt();
        let base_f = base as f64;
        if vec_len < 1e-6 {
            let val = ((1.0 / (col as f64).sqrt()) * base_f) as f32;
            arr.fill(val);
        } else {
            let v_len = _mm_set1_pd(vec_len);
            let v_base = _mm_set1_pd(base_f);
            let mut j = 0usize;
            while j < end4 {
                let vf = _mm_loadu_ps(ptr.add(j));
                let lo = _mm_mul_pd(_mm_div_pd(_mm_cvtps_pd(vf), v_len), v_base);
                let hi = _mm_mul_pd(
                    _mm_div_pd(_mm_cvtps_pd(_mm_movehl_ps(vf, vf)), v_len),
                    v_base,
                );
                let out_lo = _mm_cvtpd_ps(lo);
                let out_hi = _mm_cvtpd_ps(hi);
                let out = _mm_movelh_ps(out_lo, out_hi);
                _mm_storeu_ps(ptr.add(j), out);
                j += 4;
            }
            while j < col {
                *ptr.add(j) = ((*ptr.add(j) as f64) / vec_len * base_f) as f32;
                j += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sum_i8(x: &mut [i8], y: &[i8]) {
        let n = x.len().min(y.len());
        let px = x.as_mut_ptr();
        let py = y.as_ptr();
        let mut i = 0usize;
        let end32 = n & !31;
        while i < end32 {
            let vx = _mm256_loadu_si256(px.add(i) as *const __m256i);
            let vy = _mm256_loadu_si256(py.add(i) as *const __m256i);
            let s = _mm256_add_epi8(vx, vy);
            _mm256_storeu_si256(px.add(i) as *mut __m256i, s);
            i += 32;
        }
        let end16 = n & !15;
        while i < end16 {
            let vx = _mm_loadu_si128(px.add(i) as *const __m128i);
            let vy = _mm_loadu_si128(py.add(i) as *const __m128i);
            let s = _mm_add_epi8(vx, vy);
            _mm_storeu_si128(px.add(i) as *mut __m128i, s);
            i += 16;
        }
        while i < n {
            *px.add(i) = (*px.add(i)).wrapping_add(*py.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sum_u8(x: &mut [u8], y: &[u8]) {
        let n = x.len().min(y.len());
        let px = x.as_mut_ptr();
        let py = y.as_ptr();
        let mut i = 0usize;
        let end32 = n & !31;
        while i < end32 {
            let vx = _mm256_loadu_si256(px.add(i) as *const __m256i);
            let vy = _mm256_loadu_si256(py.add(i) as *const __m256i);
            let s = _mm256_add_epi8(vx, vy);
            _mm256_storeu_si256(px.add(i) as *mut __m256i, s);
            i += 32;
        }
        let end16 = n & !15;
        while i < end16 {
            let vx = _mm_loadu_si128(px.add(i) as *const __m128i);
            let vy = _mm_loadu_si128(py.add(i) as *const __m128i);
            let s = _mm_add_epi8(vx, vy);
            _mm_storeu_si128(px.add(i) as *mut __m128i, s);
            i += 16;
        }
        while i < n {
            *px.add(i) = (*px.add(i)).wrapping_add(*py.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sum_i16(x: &mut [i16], y: &[i16]) {
        let n = x.len().min(y.len());
        let px = x.as_mut_ptr();
        let py = y.as_ptr();
        let mut i = 0usize;
        let end16 = n & !15;
        while i < end16 {
            let vx = _mm256_loadu_si256(px.add(i) as *const __m256i);
            let vy = _mm256_loadu_si256(py.add(i) as *const __m256i);
            let s = _mm256_add_epi16(vx, vy);
            _mm256_storeu_si256(px.add(i) as *mut __m256i, s);
            i += 16;
        }
        let end8 = n & !7;
        while i < end8 {
            let vx = _mm_loadu_si128(px.add(i) as *const __m128i);
            let vy = _mm_loadu_si128(py.add(i) as *const __m128i);
            let s = _mm_add_epi16(vx, vy);
            _mm_storeu_si128(px.add(i) as *mut __m128i, s);
            i += 8;
        }
        while i < n {
            *px.add(i) = (*px.add(i)).wrapping_add(*py.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sum_f32(x: &mut [f32], y: &[f32]) {
        let n = x.len().min(y.len());
        let px = x.as_mut_ptr();
        let py = y.as_ptr();
        let mut i = 0usize;
        let end8 = n & !7;
        while i < end8 {
            let vx = _mm256_loadu_ps(px.add(i));
            let vy = _mm256_loadu_ps(py.add(i));
            let s = _mm256_add_ps(vx, vy);
            _mm256_storeu_ps(px.add(i), s);
            i += 8;
        }
        let end4 = n & !3;
        while i < end4 {
            let vx = _mm_loadu_ps(px.add(i));
            let vy = _mm_loadu_ps(py.add(i));
            let s = _mm_add_ps(vx, vy);
            _mm_storeu_ps(px.add(i), s);
            i += 4;
        }
        while i < n {
            *px.add(i) += *py.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn normalize_f32(arr: &mut [f32], base: i32) {
        let col = arr.len();
        if col == 0 {
            return;
        }
        let ptr = arr.as_mut_ptr();
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut i = 0usize;
        let end8 = col & !7;
        while i < end8 {
            let lo_f = _mm_loadu_ps(ptr.add(i));
            let hi_f = _mm_loadu_ps(ptr.add(i + 4));
            let lo_d = _mm256_cvtps_pd(lo_f);
            let hi_d = _mm256_cvtps_pd(hi_f);
            acc0 = _mm256_fmadd_pd(lo_d, lo_d, acc0);
            acc1 = _mm256_fmadd_pd(hi_d, hi_d, acc1);
            i += 8;
        }
        let sum4 = _mm256_add_pd(acc0, acc1);
        let mut lanes = [0.0_f64; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), sum4);
        let mut vec_len_sq = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        while i < col {
            let fv = *ptr.add(i) as f64;
            vec_len_sq += fv * fv;
            i += 1;
        }

        let vec_len = vec_len_sq.sqrt();
        let base_f = base as f64;
        if vec_len < 1e-6 {
            let val = ((1.0 / (col as f64).sqrt()) * base_f) as f32;
            arr.fill(val);
        } else {
            let v_len = _mm256_set1_pd(vec_len);
            let v_base = _mm256_set1_pd(base_f);
            let mut j = 0usize;
            while j < end8 {
                let lo_f = _mm_loadu_ps(ptr.add(j));
                let hi_f = _mm_loadu_ps(ptr.add(j + 4));
                let lo_d = _mm256_mul_pd(_mm256_div_pd(_mm256_cvtps_pd(lo_f), v_len), v_base);
                let hi_d = _mm256_mul_pd(_mm256_div_pd(_mm256_cvtps_pd(hi_f), v_len), v_base);
                _mm_storeu_ps(ptr.add(j), _mm256_cvtpd_ps(lo_d));
                _mm_storeu_ps(ptr.add(j + 4), _mm256_cvtpd_ps(hi_d));
                j += 8;
            }
            while j < col {
                *ptr.add(j) = ((*ptr.add(j) as f64) / vec_len * base_f) as f32;
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn accumulate_f32_to_f64(acc: &mut [f64], row: &[f32]) {
        let dim = acc.len().min(row.len());
        let pa = acc.as_mut_ptr();
        let pr = row.as_ptr();
        let mut j = 0usize;
        let end8 = dim & !7;
        while j < end8 {
            let r0 = _mm256_cvtps_pd(_mm_loadu_ps(pr.add(j)));
            let r1 = _mm256_cvtps_pd(_mm_loadu_ps(pr.add(j + 4)));
            let a0 = _mm256_loadu_pd(pa.add(j));
            let a1 = _mm256_loadu_pd(pa.add(j + 4));
            _mm256_storeu_pd(pa.add(j), _mm256_add_pd(a0, r0));
            _mm256_storeu_pd(pa.add(j + 4), _mm256_add_pd(a1, r1));
            j += 8;
        }
        while j < dim {
            *pa.add(j) += *pr.add(j) as f64;
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub mod avx512 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn sum_i8(x: &mut [i8], y: &[i8]) {
        let n = x.len().min(y.len());
        let px = x.as_mut_ptr();
        let py = y.as_ptr();
        let mut i = 0usize;
        let end64 = n & !63;
        while i < end64 {
            let vx = _mm512_loadu_si512(px.add(i) as *const __m512i);
            let vy = _mm512_loadu_si512(py.add(i) as *const __m512i);
            let s = _mm512_add_epi8(vx, vy);
            _mm512_storeu_si512(px.add(i) as *mut __m512i, s);
            i += 64;
        }
        super::avx2::sum_i8(&mut x[i..n], &y[i..n]);
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn sum_u8(x: &mut [u8], y: &[u8]) {
        let n = x.len().min(y.len());
        let px = x.as_mut_ptr();
        let py = y.as_ptr();
        let mut i = 0usize;
        let end64 = n & !63;
        while i < end64 {
            let vx = _mm512_loadu_si512(px.add(i) as *const __m512i);
            let vy = _mm512_loadu_si512(py.add(i) as *const __m512i);
            let s = _mm512_add_epi8(vx, vy);
            _mm512_storeu_si512(px.add(i) as *mut __m512i, s);
            i += 64;
        }
        super::avx2::sum_u8(&mut x[i..n], &y[i..n]);
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn sum_i16(x: &mut [i16], y: &[i16]) {
        let n = x.len().min(y.len());
        let px = x.as_mut_ptr();
        let py = y.as_ptr();
        let mut i = 0usize;
        let end32 = n & !31;
        while i < end32 {
            let vx = _mm512_loadu_si512(px.add(i) as *const __m512i);
            let vy = _mm512_loadu_si512(py.add(i) as *const __m512i);
            let s = _mm512_add_epi16(vx, vy);
            _mm512_storeu_si512(px.add(i) as *mut __m512i, s);
            i += 32;
        }
        super::avx2::sum_i16(&mut x[i..n], &y[i..n]);
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn sum_f32(x: &mut [f32], y: &[f32]) {
        let n = x.len().min(y.len());
        let px = x.as_mut_ptr();
        let py = y.as_ptr();
        let mut i = 0usize;
        let end16 = n & !15;
        while i < end16 {
            let vx = _mm512_loadu_ps(px.add(i));
            let vy = _mm512_loadu_ps(py.add(i));
            let s = _mm512_add_ps(vx, vy);
            _mm512_storeu_ps(px.add(i), s);
            i += 16;
        }
        super::avx2::sum_f32(&mut x[i..n], &y[i..n]);
    }
}

#[cfg(target_arch = "x86_64")]
fn dispatch_sum_sse2<T: VectorElement>(x: &mut [T], y: &[T]) {
    debug_assert!(cpu_features().has_sse2());
    let n = x.len().min(y.len());
    unsafe {
        if TypeId::of::<T>() == TypeId::of::<i8>() {
            sse2::sum_i8(
                std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut i8, n),
                std::slice::from_raw_parts(y.as_ptr() as *const i8, n),
            );
        } else if TypeId::of::<T>() == TypeId::of::<u8>() {
            sse2::sum_u8(
                std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u8, n),
                std::slice::from_raw_parts(y.as_ptr() as *const u8, n),
            );
        } else if TypeId::of::<T>() == TypeId::of::<i16>() {
            sse2::sum_i16(
                std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut i16, n),
                std::slice::from_raw_parts(y.as_ptr() as *const i16, n),
            );
        } else if TypeId::of::<T>() == TypeId::of::<f32>() {
            sse2::sum_f32(
                std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut f32, n),
                std::slice::from_raw_parts(y.as_ptr() as *const f32, n),
            );
        } else {
            scalar::compute_sum_scalar(x, y);
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn dispatch_sum_avx2<T: VectorElement>(x: &mut [T], y: &[T]) {
    debug_assert!(cpu_features().has_avx2_fma());
    let n = x.len().min(y.len());
    unsafe {
        if TypeId::of::<T>() == TypeId::of::<i8>() {
            avx2::sum_i8(
                std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut i8, n),
                std::slice::from_raw_parts(y.as_ptr() as *const i8, n),
            );
        } else if TypeId::of::<T>() == TypeId::of::<u8>() {
            avx2::sum_u8(
                std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u8, n),
                std::slice::from_raw_parts(y.as_ptr() as *const u8, n),
            );
        } else if TypeId::of::<T>() == TypeId::of::<i16>() {
            avx2::sum_i16(
                std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut i16, n),
                std::slice::from_raw_parts(y.as_ptr() as *const i16, n),
            );
        } else if TypeId::of::<T>() == TypeId::of::<f32>() {
            avx2::sum_f32(
                std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut f32, n),
                std::slice::from_raw_parts(y.as_ptr() as *const f32, n),
            );
        } else {
            scalar::compute_sum_scalar(x, y);
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn dispatch_sum_avx512<T: VectorElement>(x: &mut [T], y: &[T]) {
    debug_assert!(cpu_features().has_avx512());
    let n = x.len().min(y.len());
    unsafe {
        if TypeId::of::<T>() == TypeId::of::<i8>() {
            avx512::sum_i8(
                std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut i8, n),
                std::slice::from_raw_parts(y.as_ptr() as *const i8, n),
            );
        } else if TypeId::of::<T>() == TypeId::of::<u8>() {
            avx512::sum_u8(
                std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u8, n),
                std::slice::from_raw_parts(y.as_ptr() as *const u8, n),
            );
        } else if TypeId::of::<T>() == TypeId::of::<i16>() {
            avx512::sum_i16(
                std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut i16, n),
                std::slice::from_raw_parts(y.as_ptr() as *const i16, n),
            );
        } else if TypeId::of::<T>() == TypeId::of::<f32>() {
            avx512::sum_f32(
                std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut f32, n),
                std::slice::from_raw_parts(y.as_ptr() as *const f32, n),
            );
        } else {
            scalar::compute_sum_scalar(x, y);
        }
    }
}

/// Returns the best SIMD function pointer for `SIMDUtils::SumCalcSelector<T>()`.
#[inline]
pub fn select_sum_fn<T: VectorElement>() -> SumFn<T> {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if f.has_avx512() {
            return dispatch_sum_avx512::<T>;
        }
        if f.has_avx2_fma() {
            return dispatch_sum_avx2::<T>;
        }
        if f.has_sse2() {
            return dispatch_sum_sse2::<T>;
        }
    }
    scalar::compute_sum_scalar::<T>
}

/// In-place elementwise vector addition `x[i] += y[i]`, matching `SPTAG::COMMON::SIMDUtils::ComputeSum`.
#[inline]
pub fn compute_sum<T: VectorElement>(x: &mut [T], y: &[T]) {
    select_sum_fn::<T>()(x, y);
}

/// Computes the elementwise `f64` sum and `f32` mean across a flat row-major matrix `vectors` of dimension `dim`.
pub fn compute_sum_and_mean<T: VectorElement>(vectors: &[T], dim: usize) -> (Vec<f64>, Vec<f32>) {
    if dim == 0 {
        return (Vec::new(), Vec::new());
    }
    let count = vectors.len() / dim;
    if count == 0 {
        return (vec![0.0_f64; dim], vec![0.0_f32; dim]);
    }

    let mut sums = vec![0.0_f64; dim];

    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<f32>() && cpu_features().has_avx2_fma() {
        let vf = unsafe { std::slice::from_raw_parts(vectors.as_ptr() as *const f32, count * dim) };
        for row in vf.chunks_exact(dim) {
            unsafe { avx2::accumulate_f32_to_f64(&mut sums, row) };
        }
        let inv = 1.0_f64 / (count as f64);
        let means = sums.iter().map(|&s| (s * inv) as f32).collect();
        return (sums, means);
    }

    for row in vectors[..count * dim].chunks_exact(dim) {
        for (j, &v) in row.iter().enumerate() {
            sums[j] += v.to_f32() as f64;
        }
    }

    let inv = 1.0_f64 / (count as f64);
    let means = sums.iter().map(|&s| (s * inv) as f32).collect();
    (sums, means)
}

/// Computes the `f32` centroid (mean vector) across a flat row-major matrix `vectors` of dimension `dim`.
#[inline]
pub fn compute_mean<T: VectorElement>(vectors: &[T], dim: usize) -> Vec<f32> {
    compute_sum_and_mean(vectors, dim).1
}

/// Computes the typed centroid (`Vec<T>`) across a flat row-major matrix `vectors` of dimension `dim`.
pub fn compute_mean_typed<T: VectorElement>(vectors: &[T], dim: usize) -> Vec<T> {
    compute_mean(vectors, dim)
        .into_iter()
        .map(T::from_f32)
        .collect()
}

/// Normalizes `arr` in-place to length `base` (with `vec_len < 1e-6` uniform fallback),
/// matching `SPTAG::COMMON::Utils::Normalize`.
#[inline]
pub fn normalize_slice<T: VectorElement>(arr: &mut [T], base: i32) {
    #[cfg(target_arch = "x86_64")]
    if TypeId::of::<T>() == TypeId::of::<f32>() {
        let slice_f32 =
            unsafe { std::slice::from_raw_parts_mut(arr.as_mut_ptr() as *mut f32, arr.len()) };
        let f = cpu_features();
        if f.has_avx2_fma() {
            unsafe { avx2::normalize_f32(slice_f32, base) };
            return;
        }
        if f.has_sse2() {
            unsafe { sse2::normalize_f32(slice_f32, base) };
            return;
        }
    }
    scalar::normalize_slice_scalar(arr, base);
}

/// Normalizes all rows of a flat row-major matrix `data` (`rows = data.len() / col`) in parallel
/// using up to `threads` worker threads, matching `SPTAG::COMMON::Utils::BatchNormalize`.
pub fn batch_normalize<T: VectorElement>(data: &mut [T], col: usize, base: i32, threads: usize) {
    if col == 0 || data.len() < col {
        return;
    }
    let rows = data.len() / col;
    let valid = &mut data[..rows * col];
    let n_threads = threads.max(1).min(rows);
    if n_threads <= 1 {
        for row in valid.chunks_exact_mut(col) {
            normalize_slice(row, base);
        }
        return;
    }

    // Partition into fine-grained chunks or contiguous per-thread slices with work stealing.
    // Using contiguous chunks per thread via split_at_mut is 100% safe, lock-free, and cache-friendly;
    // for skewed workloads we split into up to `n_threads * 8` blocks and pull via AtomicUsize.
    let block_rows = (rows / (n_threads * 8)).max(1);
    let blocks: Vec<&mut [T]> = valid.chunks_mut(block_rows * col).collect();
    let num_blocks = blocks.len();
    let next_block = AtomicUsize::new(0);

    // Wrap each disjoint mutable block in an UnsafeCell-like Send wrapper indexed uniquely via fetch_add.
    struct DisjointBlocks<'a, U>(&'a [std::cell::UnsafeCell<&'a mut [U]>]);
    unsafe impl<U: Send> Sync for DisjointBlocks<'_, U> {}

    let cells: Vec<std::cell::UnsafeCell<&mut [T]>> =
        blocks.into_iter().map(std::cell::UnsafeCell::new).collect();
    let shared = DisjointBlocks(&cells);

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            let shared_ref = &shared;
            let counter_ref = &next_block;
            s.spawn(move || loop {
                let idx = counter_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= num_blocks {
                    break;
                }
                // SAFETY: `fetch_add` yields each `idx < num_blocks` to at most one thread.
                let block: &mut [T] = unsafe { &mut *shared_ref.0[idx].get() };
                for row in block.chunks_exact_mut(col) {
                    normalize_slice(row, base);
                }
            });
        }
    });
}

/// Raw byte-slice wrapper for `batch_normalize` supporting aligned or unaligned buffers.
pub fn batch_normalize_bytes(
    vt: VectorValueType,
    data: &mut [u8],
    col: usize,
    base: i32,
    threads: usize,
) {
    let elem_size = vt.element_size();
    if elem_size == 0 || col == 0 || data.len() < col * elem_size {
        return;
    }
    let rows = data.len() / (col * elem_size);
    let total_bytes = rows * col * elem_size;
    let slice = &mut data[..total_bytes];

    match vt {
        VectorValueType::Int8 => {
            let typed = bytemuck::cast_slice_mut::<u8, i8>(slice);
            batch_normalize(typed, col, base, threads);
        }
        VectorValueType::UInt8 => {
            batch_normalize(slice, col, base, threads);
        }
        VectorValueType::Int16 => {
            if let Ok(typed) = bytemuck::try_cast_slice_mut::<u8, i16>(slice) {
                batch_normalize(typed, col, base, threads);
            } else {
                let mut aligned = vec![0i16; rows * col];
                bytemuck::cast_slice_mut::<i16, u8>(&mut aligned).copy_from_slice(slice);
                batch_normalize(&mut aligned, col, base, threads);
                slice.copy_from_slice(bytemuck::cast_slice::<i16, u8>(&aligned));
            }
        }
        VectorValueType::Float => {
            if let Ok(typed) = bytemuck::try_cast_slice_mut::<u8, f32>(slice) {
                batch_normalize(typed, col, base, threads);
            } else {
                let mut aligned = vec![0.0f32; rows * col];
                bytemuck::cast_slice_mut::<f32, u8>(&mut aligned).copy_from_slice(slice);
                batch_normalize(&mut aligned, col, base, threads);
                slice.copy_from_slice(bytemuck::cast_slice::<f32, u8>(&aligned));
            }
        }
        VectorValueType::Undefined => {}
    }
}
