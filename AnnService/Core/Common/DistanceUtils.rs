use crate::Core::Common::instruction_utils::cpu_features;
use crate::Core::{DistCalcMethod, VectorElement, VectorValueType};
use std::any::TypeId;

/// Function pointer type matching `SPTAG::COMMON::DistanceCalcReturn<T>`.
pub type DistanceFn<T> = fn(&[T], &[T]) -> f32;

const BASE_SQ_I8: f32 = 16129.0; // 127 * 127
const BASE_SQ_U8: f32 = 65025.0; // 255 * 255
const BASE_SQ_I16: f32 = (32767_i32 * 32767_i32) as f32; // 1073676289 -> 1073676288.0_f32
const BASE_SQ_F32: f32 = 1.0;

// ============================================================================
// Raw unaligned pointer scalar helpers (safe for 1-byte-aligned byte slices)
// ============================================================================
pub(crate) mod raw_scalar {
    use super::*;

    #[inline]
    pub unsafe fn l2_i8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff = 0.0_f32;
        let mut i = 0usize;
        let end4 = len & !3;
        while i < end4 {
            let c0 = (*px.add(i) as i8 as f32) - (*py.add(i) as i8 as f32);
            diff += c0 * c0;
            let c1 = (*px.add(i + 1) as i8 as f32) - (*py.add(i + 1) as i8 as f32);
            diff += c1 * c1;
            let c2 = (*px.add(i + 2) as i8 as f32) - (*py.add(i + 2) as i8 as f32);
            diff += c2 * c2;
            let c3 = (*px.add(i + 3) as i8 as f32) - (*py.add(i + 3) as i8 as f32);
            diff += c3 * c3;
            i += 4;
        }
        while i < len {
            let c = (*px.add(i) as i8 as f32) - (*py.add(i) as i8 as f32);
            diff += c * c;
            i += 1;
        }
        diff
    }

    #[inline]
    pub unsafe fn l2_u8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff = 0.0_f32;
        let mut i = 0usize;
        let end4 = len & !3;
        while i < end4 {
            let c0 = (*px.add(i) as f32) - (*py.add(i) as f32);
            diff += c0 * c0;
            let c1 = (*px.add(i + 1) as f32) - (*py.add(i + 1) as f32);
            diff += c1 * c1;
            let c2 = (*px.add(i + 2) as f32) - (*py.add(i + 2) as f32);
            diff += c2 * c2;
            let c3 = (*px.add(i + 3) as f32) - (*py.add(i + 3) as f32);
            diff += c3 * c3;
            i += 4;
        }
        while i < len {
            let c = (*px.add(i) as f32) - (*py.add(i) as f32);
            diff += c * c;
            i += 1;
        }
        diff
    }

    #[inline]
    pub unsafe fn l2_i16_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let px16 = px as *const i16;
        let py16 = py as *const i16;
        let mut diff = 0.0_f32;
        let mut i = 0usize;
        let end4 = len & !3;
        while i < end4 {
            let c0 = (px16.add(i).read_unaligned() as f32) - (py16.add(i).read_unaligned() as f32);
            diff += c0 * c0;
            let c1 = (px16.add(i + 1).read_unaligned() as f32)
                - (py16.add(i + 1).read_unaligned() as f32);
            diff += c1 * c1;
            let c2 = (px16.add(i + 2).read_unaligned() as f32)
                - (py16.add(i + 2).read_unaligned() as f32);
            diff += c2 * c2;
            let c3 = (px16.add(i + 3).read_unaligned() as f32)
                - (py16.add(i + 3).read_unaligned() as f32);
            diff += c3 * c3;
            i += 4;
        }
        while i < len {
            let c = (px16.add(i).read_unaligned() as f32) - (py16.add(i).read_unaligned() as f32);
            diff += c * c;
            i += 1;
        }
        diff
    }

    #[inline]
    pub unsafe fn l2_f32_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let pxf = px as *const f32;
        let pyf = py as *const f32;
        let mut diff = 0.0_f32;
        let mut i = 0usize;
        let end4 = len & !3;
        while i < end4 {
            let c0 = pxf.add(i).read_unaligned() - pyf.add(i).read_unaligned();
            diff += c0 * c0;
            let c1 = pxf.add(i + 1).read_unaligned() - pyf.add(i + 1).read_unaligned();
            diff += c1 * c1;
            let c2 = pxf.add(i + 2).read_unaligned() - pyf.add(i + 2).read_unaligned();
            diff += c2 * c2;
            let c3 = pxf.add(i + 3).read_unaligned() - pyf.add(i + 3).read_unaligned();
            diff += c3 * c3;
            i += 4;
        }
        while i < len {
            let c = pxf.add(i).read_unaligned() - pyf.add(i).read_unaligned();
            diff += c * c;
            i += 1;
        }
        diff
    }

    #[inline]
    pub unsafe fn dot_i8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut dot = 0.0_f32;
        let mut i = 0usize;
        let end4 = len & !3;
        while i < end4 {
            dot += (*px.add(i) as i8 as f32) * (*py.add(i) as i8 as f32);
            dot += (*px.add(i + 1) as i8 as f32) * (*py.add(i + 1) as i8 as f32);
            dot += (*px.add(i + 2) as i8 as f32) * (*py.add(i + 2) as i8 as f32);
            dot += (*px.add(i + 3) as i8 as f32) * (*py.add(i + 3) as i8 as f32);
            i += 4;
        }
        while i < len {
            dot += (*px.add(i) as i8 as f32) * (*py.add(i) as i8 as f32);
            i += 1;
        }
        dot
    }

    #[inline]
    pub unsafe fn dot_u8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut dot = 0.0_f32;
        let mut i = 0usize;
        let end4 = len & !3;
        while i < end4 {
            dot += (*px.add(i) as f32) * (*py.add(i) as f32);
            dot += (*px.add(i + 1) as f32) * (*py.add(i + 1) as f32);
            dot += (*px.add(i + 2) as f32) * (*py.add(i + 2) as f32);
            dot += (*px.add(i + 3) as f32) * (*py.add(i + 3) as f32);
            i += 4;
        }
        while i < len {
            dot += (*px.add(i) as f32) * (*py.add(i) as f32);
            i += 1;
        }
        dot
    }

    #[inline]
    pub unsafe fn dot_i16_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let px16 = px as *const i16;
        let py16 = py as *const i16;
        let mut dot = 0.0_f32;
        let mut i = 0usize;
        let end4 = len & !3;
        while i < end4 {
            dot += (px16.add(i).read_unaligned() as f32) * (py16.add(i).read_unaligned() as f32);
            dot +=
                (px16.add(i + 1).read_unaligned() as f32) * (py16.add(i + 1).read_unaligned() as f32);
            dot +=
                (px16.add(i + 2).read_unaligned() as f32) * (py16.add(i + 2).read_unaligned() as f32);
            dot +=
                (px16.add(i + 3).read_unaligned() as f32) * (py16.add(i + 3).read_unaligned() as f32);
            i += 4;
        }
        while i < len {
            dot += (px16.add(i).read_unaligned() as f32) * (py16.add(i).read_unaligned() as f32);
            i += 1;
        }
        dot
    }

    #[inline]
    pub unsafe fn dot_f32_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let pxf = px as *const f32;
        let pyf = py as *const f32;
        let mut dot = 0.0_f32;
        let mut i = 0usize;
        let end4 = len & !3;
        while i < end4 {
            dot += pxf.add(i).read_unaligned() * pyf.add(i).read_unaligned();
            dot += pxf.add(i + 1).read_unaligned() * pyf.add(i + 1).read_unaligned();
            dot += pxf.add(i + 2).read_unaligned() * pyf.add(i + 2).read_unaligned();
            dot += pxf.add(i + 3).read_unaligned() * pyf.add(i + 3).read_unaligned();
            i += 4;
        }
        while i < len {
            dot += pxf.add(i).read_unaligned() * pyf.add(i).read_unaligned();
            i += 1;
        }
        dot
    }

    #[inline]
    pub unsafe fn cosine_i8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        BASE_SQ_I8 - dot_i8_ptr(px, py, len)
    }

    #[inline]
    pub unsafe fn cosine_u8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        BASE_SQ_U8 - dot_u8_ptr(px, py, len)
    }

    #[inline]
    pub unsafe fn cosine_i16_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        BASE_SQ_I16 - dot_i16_ptr(px, py, len)
    }

    #[inline]
    pub unsafe fn cosine_f32_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        BASE_SQ_F32 - dot_f32_ptr(px, py, len)
    }
}

/// Portable scalar reference implementations matching `SPTAG::COMMON::DistanceUtils`.
pub mod scalar {
    use super::*;

    #[inline]
    pub fn l2_i8(x: &[i8], y: &[i8]) -> f32 {
        let n = x.len().min(y.len());
        unsafe { raw_scalar::l2_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n) }
    }

    #[inline]
    pub fn l2_u8(x: &[u8], y: &[u8]) -> f32 {
        let n = x.len().min(y.len());
        unsafe { raw_scalar::l2_u8_ptr(x.as_ptr(), y.as_ptr(), n) }
    }

    #[inline]
    pub fn l2_i16(x: &[i16], y: &[i16]) -> f32 {
        let n = x.len().min(y.len());
        unsafe { raw_scalar::l2_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n) }
    }

    #[inline]
    pub fn l2_f32(x: &[f32], y: &[f32]) -> f32 {
        let n = x.len().min(y.len());
        unsafe { raw_scalar::l2_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n) }
    }

    #[inline]
    pub fn cosine_i8(x: &[i8], y: &[i8]) -> f32 {
        let n = x.len().min(y.len());
        unsafe { raw_scalar::cosine_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n) }
    }

    #[inline]
    pub fn cosine_u8(x: &[u8], y: &[u8]) -> f32 {
        let n = x.len().min(y.len());
        unsafe { raw_scalar::cosine_u8_ptr(x.as_ptr(), y.as_ptr(), n) }
    }

    #[inline]
    pub fn cosine_i16(x: &[i16], y: &[i16]) -> f32 {
        let n = x.len().min(y.len());
        unsafe { raw_scalar::cosine_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n) }
    }

    #[inline]
    pub fn cosine_f32(x: &[f32], y: &[f32]) -> f32 {
        let n = x.len().min(y.len());
        unsafe { raw_scalar::cosine_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n) }
    }

    #[inline]
    pub fn l2_scalar<T: VectorElement>(x: &[T], y: &[T]) -> f32 {
        let n = x.len().min(y.len());
        let mut diff = 0.0_f32;
        let mut i = 0usize;
        let end4 = n & !3;
        while i < end4 {
            let c0 = x[i].to_f32() - y[i].to_f32();
            diff += c0 * c0;
            let c1 = x[i + 1].to_f32() - y[i + 1].to_f32();
            diff += c1 * c1;
            let c2 = x[i + 2].to_f32() - y[i + 2].to_f32();
            diff += c2 * c2;
            let c3 = x[i + 3].to_f32() - y[i + 3].to_f32();
            diff += c3 * c3;
            i += 4;
        }
        while i < n {
            let d = x[i].to_f32() - y[i].to_f32();
            diff += d * d;
            i += 1;
        }
        diff
    }

    #[inline]
    pub fn cosine_scalar<T: VectorElement>(x: &[T], y: &[T]) -> f32 {
        let n = x.len().min(y.len());
        let mut dot = 0.0_f32;
        let mut i = 0usize;
        let end4 = n & !3;
        while i < end4 {
            dot += x[i].to_f32() * y[i].to_f32();
            dot += x[i + 1].to_f32() * y[i + 1].to_f32();
            dot += x[i + 2].to_f32() * y[i + 2].to_f32();
            dot += x[i + 3].to_f32() * y[i + 3].to_f32();
            i += 4;
        }
        while i < n {
            dot += x[i].to_f32() * y[i].to_f32();
            i += 1;
        }
        let base = T::base_value() as f32;
        base * base - dot
    }
}

// ============================================================================
// x86_64 SSE2 Kernels
// ============================================================================
#[cfg(target_arch = "x86_64")]
pub mod sse2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn hsum128_ps(v: __m128) -> f32 {
        let mut lanes = [0.0_f32; 4];
        _mm_storeu_ps(lanes.as_mut_ptr(), v);
        lanes[0] + lanes[1] + lanes[2] + lanes[3]
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn mm_mul_epi8(x: __m128i, y: __m128i) -> __m128 {
        let zero = _mm_setzero_si128();
        let sign_x = _mm_cmplt_epi8(x, zero);
        let sign_y = _mm_cmplt_epi8(y, zero);
        let xlo = _mm_unpacklo_epi8(x, sign_x);
        let xhi = _mm_unpackhi_epi8(x, sign_x);
        let ylo = _mm_unpacklo_epi8(y, sign_y);
        let yhi = _mm_unpackhi_epi8(y, sign_y);
        _mm_cvtepi32_ps(_mm_add_epi32(_mm_madd_epi16(xlo, ylo), _mm_madd_epi16(xhi, yhi)))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn mm_sqdf_epi8(x: __m128i, y: __m128i) -> __m128 {
        let zero = _mm_setzero_si128();
        let sign_x = _mm_cmplt_epi8(x, zero);
        let sign_y = _mm_cmplt_epi8(y, zero);
        let xlo = _mm_unpacklo_epi8(x, sign_x);
        let xhi = _mm_unpackhi_epi8(x, sign_x);
        let ylo = _mm_unpacklo_epi8(y, sign_y);
        let yhi = _mm_unpackhi_epi8(y, sign_y);
        let dlo = _mm_sub_epi16(xlo, ylo);
        let dhi = _mm_sub_epi16(xhi, yhi);
        _mm_cvtepi32_ps(_mm_add_epi32(_mm_madd_epi16(dlo, dlo), _mm_madd_epi16(dhi, dhi)))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn mm_mul_epu8(x: __m128i, y: __m128i) -> __m128 {
        let zero = _mm_setzero_si128();
        let xlo = _mm_unpacklo_epi8(x, zero);
        let xhi = _mm_unpackhi_epi8(x, zero);
        let ylo = _mm_unpacklo_epi8(y, zero);
        let yhi = _mm_unpackhi_epi8(y, zero);
        _mm_cvtepi32_ps(_mm_add_epi32(_mm_madd_epi16(xlo, ylo), _mm_madd_epi16(xhi, yhi)))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn mm_sqdf_epu8(x: __m128i, y: __m128i) -> __m128 {
        let zero = _mm_setzero_si128();
        let xlo = _mm_unpacklo_epi8(x, zero);
        let xhi = _mm_unpackhi_epi8(x, zero);
        let ylo = _mm_unpacklo_epi8(y, zero);
        let yhi = _mm_unpackhi_epi8(y, zero);
        let dlo = _mm_sub_epi16(xlo, ylo);
        let dhi = _mm_sub_epi16(xhi, yhi);
        _mm_cvtepi32_ps(_mm_add_epi32(_mm_madd_epi16(dlo, dlo), _mm_madd_epi16(dhi, dhi)))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn mm_mul_epi16(x: __m128i, y: __m128i) -> __m128 {
        _mm_cvtepi32_ps(_mm_madd_epi16(x, y))
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn mm_sqdf_epi16(x: __m128i, y: __m128i) -> __m128 {
        let zero = _mm_setzero_si128();
        let sign_x = _mm_cmplt_epi16(x, zero);
        let sign_y = _mm_cmplt_epi16(y, zero);
        let xlo = _mm_unpacklo_epi16(x, sign_x);
        let xhi = _mm_unpackhi_epi16(x, sign_x);
        let ylo = _mm_unpacklo_epi16(y, sign_y);
        let yhi = _mm_unpackhi_epi16(y, sign_y);
        let dlo = _mm_cvtepi32_ps(_mm_sub_epi32(xlo, ylo));
        let dhi = _mm_cvtepi32_ps(_mm_sub_epi32(xhi, yhi));
        _mm_add_ps(_mm_mul_ps(dlo, dlo), _mm_mul_ps(dhi, dhi))
    }

    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn l2_i8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff128 = _mm_setzero_ps();
        let mut i = 0usize;
        let end32 = len & !31;
        while i < end32 {
            let c1 = _mm_loadu_si128(px.add(i) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_sqdf_epi8(c1, c2));
            let c3 = _mm_loadu_si128(px.add(i + 16) as *const __m128i);
            let c4 = _mm_loadu_si128(py.add(i + 16) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_sqdf_epi8(c3, c4));
            i += 32;
        }
        let end16 = len & !15;
        while i < end16 {
            let c1 = _mm_loadu_si128(px.add(i) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_sqdf_epi8(c1, c2));
            i += 16;
        }
        hsum128_ps(diff128) + raw_scalar::l2_i8_ptr(px.add(i), py.add(i), len - i)
    }

    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn l2_u8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff128 = _mm_setzero_ps();
        let mut i = 0usize;
        let end32 = len & !31;
        while i < end32 {
            let c1 = _mm_loadu_si128(px.add(i) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_sqdf_epu8(c1, c2));
            let c3 = _mm_loadu_si128(px.add(i + 16) as *const __m128i);
            let c4 = _mm_loadu_si128(py.add(i + 16) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_sqdf_epu8(c3, c4));
            i += 32;
        }
        let end16 = len & !15;
        while i < end16 {
            let c1 = _mm_loadu_si128(px.add(i) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_sqdf_epu8(c1, c2));
            i += 16;
        }
        hsum128_ps(diff128) + raw_scalar::l2_u8_ptr(px.add(i), py.add(i), len - i)
    }

    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn l2_i16_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff128 = _mm_setzero_ps();
        let mut i = 0usize;
        let end16 = len & !15;
        while i < end16 {
            let c1 = _mm_loadu_si128(px.add(i * 2) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i * 2) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_sqdf_epi16(c1, c2));
            let c3 = _mm_loadu_si128(px.add((i + 8) * 2) as *const __m128i);
            let c4 = _mm_loadu_si128(py.add((i + 8) * 2) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_sqdf_epi16(c3, c4));
            i += 16;
        }
        let end8 = len & !7;
        while i < end8 {
            let c1 = _mm_loadu_si128(px.add(i * 2) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i * 2) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_sqdf_epi16(c1, c2));
            i += 8;
        }
        hsum128_ps(diff128) + raw_scalar::l2_i16_ptr(px.add(i * 2), py.add(i * 2), len - i)
    }

    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn l2_f32_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let pxf = px as *const f32;
        let pyf = py as *const f32;
        let mut diff128 = _mm_setzero_ps();
        let mut i = 0usize;
        let end16 = len & !15;
        while i < end16 {
            for k in (0..16).step_by(4) {
                let d = _mm_sub_ps(_mm_loadu_ps(pxf.add(i + k)), _mm_loadu_ps(pyf.add(i + k)));
                diff128 = _mm_add_ps(diff128, _mm_mul_ps(d, d));
            }
            i += 16;
        }
        let end4 = len & !3;
        while i < end4 {
            let d = _mm_sub_ps(_mm_loadu_ps(pxf.add(i)), _mm_loadu_ps(pyf.add(i)));
            diff128 = _mm_add_ps(diff128, _mm_mul_ps(d, d));
            i += 4;
        }
        let mut diff = hsum128_ps(diff128);
        while i < len {
            let c = pxf.add(i).read_unaligned() - pyf.add(i).read_unaligned();
            diff += c * c;
            i += 1;
        }
        diff
    }

    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn cosine_i8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff128 = _mm_setzero_ps();
        let mut i = 0usize;
        let end32 = len & !31;
        while i < end32 {
            let c1 = _mm_loadu_si128(px.add(i) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_mul_epi8(c1, c2));
            let c3 = _mm_loadu_si128(px.add(i + 16) as *const __m128i);
            let c4 = _mm_loadu_si128(py.add(i + 16) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_mul_epi8(c3, c4));
            i += 32;
        }
        let end16 = len & !15;
        while i < end16 {
            let c1 = _mm_loadu_si128(px.add(i) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_mul_epi8(c1, c2));
            i += 16;
        }
        let dot = hsum128_ps(diff128) + raw_scalar::dot_i8_ptr(px.add(i), py.add(i), len - i);
        BASE_SQ_I8 - dot
    }

    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn cosine_u8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff128 = _mm_setzero_ps();
        let mut i = 0usize;
        let end32 = len & !31;
        while i < end32 {
            let c1 = _mm_loadu_si128(px.add(i) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_mul_epu8(c1, c2));
            let c3 = _mm_loadu_si128(px.add(i + 16) as *const __m128i);
            let c4 = _mm_loadu_si128(py.add(i + 16) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_mul_epu8(c3, c4));
            i += 32;
        }
        let end16 = len & !15;
        while i < end16 {
            let c1 = _mm_loadu_si128(px.add(i) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_mul_epu8(c1, c2));
            i += 16;
        }
        let dot = hsum128_ps(diff128) + raw_scalar::dot_u8_ptr(px.add(i), py.add(i), len - i);
        BASE_SQ_U8 - dot
    }

    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn cosine_i16_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff128 = _mm_setzero_ps();
        let mut i = 0usize;
        let end16 = len & !15;
        while i < end16 {
            let c1 = _mm_loadu_si128(px.add(i * 2) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i * 2) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_mul_epi16(c1, c2));
            let c3 = _mm_loadu_si128(px.add((i + 8) * 2) as *const __m128i);
            let c4 = _mm_loadu_si128(py.add((i + 8) * 2) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_mul_epi16(c3, c4));
            i += 16;
        }
        let end8 = len & !7;
        while i < end8 {
            let c1 = _mm_loadu_si128(px.add(i * 2) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i * 2) as *const __m128i);
            diff128 = _mm_add_ps(diff128, mm_mul_epi16(c1, c2));
            i += 8;
        }
        let dot =
            hsum128_ps(diff128) + raw_scalar::dot_i16_ptr(px.add(i * 2), py.add(i * 2), len - i);
        BASE_SQ_I16 - dot
    }

    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn dot_f32_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let pxf = px as *const f32;
        let pyf = py as *const f32;
        let mut diff128 = _mm_setzero_ps();
        let mut i = 0usize;
        let end16 = len & !15;
        while i < end16 {
            for k in (0..16).step_by(4) {
                let p = _mm_mul_ps(_mm_loadu_ps(pxf.add(i + k)), _mm_loadu_ps(pyf.add(i + k)));
                diff128 = _mm_add_ps(diff128, p);
            }
            i += 16;
        }
        let end4 = len & !3;
        while i < end4 {
            let p = _mm_mul_ps(_mm_loadu_ps(pxf.add(i)), _mm_loadu_ps(pyf.add(i)));
            diff128 = _mm_add_ps(diff128, p);
            i += 4;
        }
        let mut dot = hsum128_ps(diff128);
        while i < len {
            dot += pxf.add(i).read_unaligned() * pyf.add(i).read_unaligned();
            i += 1;
        }
        dot
    }

    #[target_feature(enable = "sse2")]
    pub(crate) unsafe fn cosine_f32_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        BASE_SQ_F32 - dot_f32_ptr(px, py, len)
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn l2_i8(x: &[i8], y: &[i8]) -> f32 {
        l2_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn l2_u8(x: &[u8], y: &[u8]) -> f32 {
        l2_u8_ptr(x.as_ptr(), y.as_ptr(), x.len().min(y.len()))
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn l2_i16(x: &[i16], y: &[i16]) -> f32 {
        l2_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn l2_f32(x: &[f32], y: &[f32]) -> f32 {
        l2_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn cosine_i8(x: &[i8], y: &[i8]) -> f32 {
        cosine_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn cosine_u8(x: &[u8], y: &[u8]) -> f32 {
        cosine_u8_ptr(x.as_ptr(), y.as_ptr(), x.len().min(y.len()))
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn cosine_i16(x: &[i16], y: &[i16]) -> f32 {
        cosine_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn cosine_f32(x: &[f32], y: &[f32]) -> f32 {
        cosine_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }
}

// ============================================================================
// x86_64 AVX2 + FMA Kernels
// ============================================================================
#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn fold256_to_128_ps(v: __m256) -> __m128 {
        _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn mm256_mul_epi8(x: __m256i, y: __m256i) -> __m256 {
        let zero = _mm256_setzero_si256();
        let sign_x = _mm256_cmpgt_epi8(zero, x);
        let sign_y = _mm256_cmpgt_epi8(zero, y);
        let xlo = _mm256_unpacklo_epi8(x, sign_x);
        let xhi = _mm256_unpackhi_epi8(x, sign_x);
        let ylo = _mm256_unpacklo_epi8(y, sign_y);
        let yhi = _mm256_unpackhi_epi8(y, sign_y);
        _mm256_cvtepi32_ps(_mm256_add_epi32(
            _mm256_madd_epi16(xlo, ylo),
            _mm256_madd_epi16(xhi, yhi),
        ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn mm256_sqdf_epi8(x: __m256i, y: __m256i) -> __m256 {
        let zero = _mm256_setzero_si256();
        let sign_x = _mm256_cmpgt_epi8(zero, x);
        let sign_y = _mm256_cmpgt_epi8(zero, y);
        let xlo = _mm256_unpacklo_epi8(x, sign_x);
        let xhi = _mm256_unpackhi_epi8(x, sign_x);
        let ylo = _mm256_unpacklo_epi8(y, sign_y);
        let yhi = _mm256_unpackhi_epi8(y, sign_y);
        let dlo = _mm256_sub_epi16(xlo, ylo);
        let dhi = _mm256_sub_epi16(xhi, yhi);
        _mm256_cvtepi32_ps(_mm256_add_epi32(
            _mm256_madd_epi16(dlo, dlo),
            _mm256_madd_epi16(dhi, dhi),
        ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn mm256_mul_epu8(x: __m256i, y: __m256i) -> __m256 {
        let zero = _mm256_setzero_si256();
        let xlo = _mm256_unpacklo_epi8(x, zero);
        let xhi = _mm256_unpackhi_epi8(x, zero);
        let ylo = _mm256_unpacklo_epi8(y, zero);
        let yhi = _mm256_unpackhi_epi8(y, zero);
        _mm256_cvtepi32_ps(_mm256_add_epi32(
            _mm256_madd_epi16(xlo, ylo),
            _mm256_madd_epi16(xhi, yhi),
        ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn mm256_sqdf_epu8(x: __m256i, y: __m256i) -> __m256 {
        let zero = _mm256_setzero_si256();
        let xlo = _mm256_unpacklo_epi8(x, zero);
        let xhi = _mm256_unpackhi_epi8(x, zero);
        let ylo = _mm256_unpacklo_epi8(y, zero);
        let yhi = _mm256_unpackhi_epi8(y, zero);
        let dlo = _mm256_sub_epi16(xlo, ylo);
        let dhi = _mm256_sub_epi16(xhi, yhi);
        _mm256_cvtepi32_ps(_mm256_add_epi32(
            _mm256_madd_epi16(dlo, dlo),
            _mm256_madd_epi16(dhi, dhi),
        ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn mm256_mul_epi16(x: __m256i, y: __m256i) -> __m256 {
        _mm256_cvtepi32_ps(_mm256_madd_epi16(x, y))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn mm256_sqdf_epi16(x: __m256i, y: __m256i) -> __m256 {
        let zero = _mm256_setzero_si256();
        let sign_x = _mm256_cmpgt_epi16(zero, x);
        let sign_y = _mm256_cmpgt_epi16(zero, y);
        let xlo = _mm256_unpacklo_epi16(x, sign_x);
        let xhi = _mm256_unpackhi_epi16(x, sign_x);
        let ylo = _mm256_unpacklo_epi16(y, sign_y);
        let yhi = _mm256_unpackhi_epi16(y, sign_y);
        let dlo = _mm256_cvtepi32_ps(_mm256_sub_epi32(xlo, ylo));
        let dhi = _mm256_cvtepi32_ps(_mm256_sub_epi32(xhi, yhi));
        _mm256_fmadd_ps(dlo, dlo, _mm256_mul_ps(dhi, dhi))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn l2_i8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff256 = _mm256_setzero_ps();
        let mut i = 0usize;
        let end32 = len & !31;
        while i < end32 {
            let c1 = _mm256_loadu_si256(px.add(i) as *const __m256i);
            let c2 = _mm256_loadu_si256(py.add(i) as *const __m256i);
            diff256 = _mm256_add_ps(diff256, mm256_sqdf_epi8(c1, c2));
            i += 32;
        }
        let mut diff128 = fold256_to_128_ps(diff256);
        let end16 = len & !15;
        while i < end16 {
            let c1 = _mm_loadu_si128(px.add(i) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i) as *const __m128i);
            diff128 = _mm_add_ps(diff128, sse2::mm_sqdf_epi8(c1, c2));
            i += 16;
        }
        sse2::hsum128_ps(diff128) + raw_scalar::l2_i8_ptr(px.add(i), py.add(i), len - i)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn l2_u8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff256 = _mm256_setzero_ps();
        let mut i = 0usize;
        let end32 = len & !31;
        while i < end32 {
            let c1 = _mm256_loadu_si256(px.add(i) as *const __m256i);
            let c2 = _mm256_loadu_si256(py.add(i) as *const __m256i);
            diff256 = _mm256_add_ps(diff256, mm256_sqdf_epu8(c1, c2));
            i += 32;
        }
        let mut diff128 = fold256_to_128_ps(diff256);
        let end16 = len & !15;
        while i < end16 {
            let c1 = _mm_loadu_si128(px.add(i) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i) as *const __m128i);
            diff128 = _mm_add_ps(diff128, sse2::mm_sqdf_epu8(c1, c2));
            i += 16;
        }
        sse2::hsum128_ps(diff128) + raw_scalar::l2_u8_ptr(px.add(i), py.add(i), len - i)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn l2_i16_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff256 = _mm256_setzero_ps();
        let mut i = 0usize;
        let end16 = len & !15;
        while i < end16 {
            let c1 = _mm256_loadu_si256(px.add(i * 2) as *const __m256i);
            let c2 = _mm256_loadu_si256(py.add(i * 2) as *const __m256i);
            diff256 = _mm256_add_ps(diff256, mm256_sqdf_epi16(c1, c2));
            i += 16;
        }
        let mut diff128 = fold256_to_128_ps(diff256);
        let end8 = len & !7;
        while i < end8 {
            let c1 = _mm_loadu_si128(px.add(i * 2) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i * 2) as *const __m128i);
            diff128 = _mm_add_ps(diff128, sse2::mm_sqdf_epi16(c1, c2));
            i += 8;
        }
        sse2::hsum128_ps(diff128) + raw_scalar::l2_i16_ptr(px.add(i * 2), py.add(i * 2), len - i)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn l2_f32_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let pxf = px as *const f32;
        let pyf = py as *const f32;
        let mut diff256 = _mm256_setzero_ps();
        let mut i = 0usize;
        let end16 = len & !15;
        while i < end16 {
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(pxf.add(i)), _mm256_loadu_ps(pyf.add(i)));
            diff256 = _mm256_fmadd_ps(d0, d0, diff256);
            let d1 = _mm256_sub_ps(
                _mm256_loadu_ps(pxf.add(i + 8)),
                _mm256_loadu_ps(pyf.add(i + 8)),
            );
            diff256 = _mm256_fmadd_ps(d1, d1, diff256);
            i += 16;
        }
        let end8 = len & !7;
        while i < end8 {
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(pxf.add(i)), _mm256_loadu_ps(pyf.add(i)));
            diff256 = _mm256_fmadd_ps(d0, d0, diff256);
            i += 8;
        }
        let mut diff128 = fold256_to_128_ps(diff256);
        let end4 = len & !3;
        while i < end4 {
            let d = _mm_sub_ps(_mm_loadu_ps(pxf.add(i)), _mm_loadu_ps(pyf.add(i)));
            diff128 = _mm_fmadd_ps(d, d, diff128);
            i += 4;
        }
        let mut diff = sse2::hsum128_ps(diff128);
        while i < len {
            let c = pxf.add(i).read_unaligned() - pyf.add(i).read_unaligned();
            diff += c * c;
            i += 1;
        }
        diff
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn cosine_i8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff256 = _mm256_setzero_ps();
        let mut i = 0usize;
        let end32 = len & !31;
        while i < end32 {
            let c1 = _mm256_loadu_si256(px.add(i) as *const __m256i);
            let c2 = _mm256_loadu_si256(py.add(i) as *const __m256i);
            diff256 = _mm256_add_ps(diff256, mm256_mul_epi8(c1, c2));
            i += 32;
        }
        let mut diff128 = fold256_to_128_ps(diff256);
        let end16 = len & !15;
        while i < end16 {
            let c1 = _mm_loadu_si128(px.add(i) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i) as *const __m128i);
            diff128 = _mm_add_ps(diff128, sse2::mm_mul_epi8(c1, c2));
            i += 16;
        }
        let dot = sse2::hsum128_ps(diff128) + raw_scalar::dot_i8_ptr(px.add(i), py.add(i), len - i);
        BASE_SQ_I8 - dot
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn cosine_u8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff256 = _mm256_setzero_ps();
        let mut i = 0usize;
        let end32 = len & !31;
        while i < end32 {
            let c1 = _mm256_loadu_si256(px.add(i) as *const __m256i);
            let c2 = _mm256_loadu_si256(py.add(i) as *const __m256i);
            diff256 = _mm256_add_ps(diff256, mm256_mul_epu8(c1, c2));
            i += 32;
        }
        let mut diff128 = fold256_to_128_ps(diff256);
        let end16 = len & !15;
        while i < end16 {
            let c1 = _mm_loadu_si128(px.add(i) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i) as *const __m128i);
            diff128 = _mm_add_ps(diff128, sse2::mm_mul_epu8(c1, c2));
            i += 16;
        }
        let dot = sse2::hsum128_ps(diff128) + raw_scalar::dot_u8_ptr(px.add(i), py.add(i), len - i);
        BASE_SQ_U8 - dot
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn cosine_i16_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff256 = _mm256_setzero_ps();
        let mut i = 0usize;
        let end16 = len & !15;
        while i < end16 {
            let c1 = _mm256_loadu_si256(px.add(i * 2) as *const __m256i);
            let c2 = _mm256_loadu_si256(py.add(i * 2) as *const __m256i);
            diff256 = _mm256_add_ps(diff256, mm256_mul_epi16(c1, c2));
            i += 16;
        }
        let mut diff128 = fold256_to_128_ps(diff256);
        let end8 = len & !7;
        while i < end8 {
            let c1 = _mm_loadu_si128(px.add(i * 2) as *const __m128i);
            let c2 = _mm_loadu_si128(py.add(i * 2) as *const __m128i);
            diff128 = _mm_add_ps(diff128, sse2::mm_mul_epi16(c1, c2));
            i += 8;
        }
        let dot = sse2::hsum128_ps(diff128)
            + raw_scalar::dot_i16_ptr(px.add(i * 2), py.add(i * 2), len - i);
        BASE_SQ_I16 - dot
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn dot_f32_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let pxf = px as *const f32;
        let pyf = py as *const f32;
        let mut diff256 = _mm256_setzero_ps();
        let mut i = 0usize;
        let end16 = len & !15;
        while i < end16 {
            diff256 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pxf.add(i)),
                _mm256_loadu_ps(pyf.add(i)),
                diff256,
            );
            diff256 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pxf.add(i + 8)),
                _mm256_loadu_ps(pyf.add(i + 8)),
                diff256,
            );
            i += 16;
        }
        let end8 = len & !7;
        while i < end8 {
            diff256 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pxf.add(i)),
                _mm256_loadu_ps(pyf.add(i)),
                diff256,
            );
            i += 8;
        }
        let mut diff128 = fold256_to_128_ps(diff256);
        let end4 = len & !3;
        while i < end4 {
            diff128 = _mm_fmadd_ps(
                _mm_loadu_ps(pxf.add(i)),
                _mm_loadu_ps(pyf.add(i)),
                diff128,
            );
            i += 4;
        }
        let mut dot = sse2::hsum128_ps(diff128);
        while i < len {
            dot += pxf.add(i).read_unaligned() * pyf.add(i).read_unaligned();
            i += 1;
        }
        dot
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn cosine_f32_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        BASE_SQ_F32 - dot_f32_ptr(px, py, len)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn l2_i8(x: &[i8], y: &[i8]) -> f32 {
        l2_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn l2_u8(x: &[u8], y: &[u8]) -> f32 {
        l2_u8_ptr(x.as_ptr(), y.as_ptr(), x.len().min(y.len()))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn l2_i16(x: &[i16], y: &[i16]) -> f32 {
        l2_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn l2_f32(x: &[f32], y: &[f32]) -> f32 {
        l2_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cosine_i8(x: &[i8], y: &[i8]) -> f32 {
        cosine_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cosine_u8(x: &[u8], y: &[u8]) -> f32 {
        cosine_u8_ptr(x.as_ptr(), y.as_ptr(), x.len().min(y.len()))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cosine_i16(x: &[i16], y: &[i16]) -> f32 {
        cosine_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cosine_f32(x: &[f32], y: &[f32]) -> f32 {
        cosine_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }
}

// ============================================================================
// x86_64 AVX-512 (avx512f + avx512bw) Kernels
// ============================================================================
#[cfg(target_arch = "x86_64")]
pub mod avx512 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn fold512_to_256_ps(v: __m512) -> __m256 {
        let lo = _mm512_castps512_ps256(v);
        let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
        _mm256_add_ps(lo, hi)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(crate) unsafe fn l2_i8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        if len <= 16_384 {
            let mut acc32 = _mm512_setzero_si512();
            let mut i = 0usize;
            let end64 = len & !63;
            while i < end64 {
                let xlo = _mm512_cvtepi8_epi16(_mm256_loadu_si256(px.add(i) as *const __m256i));
                let ylo = _mm512_cvtepi8_epi16(_mm256_loadu_si256(py.add(i) as *const __m256i));
                let xhi =
                    _mm512_cvtepi8_epi16(_mm256_loadu_si256(px.add(i + 32) as *const __m256i));
                let yhi =
                    _mm512_cvtepi8_epi16(_mm256_loadu_si256(py.add(i + 32) as *const __m256i));
                let dlo = _mm512_sub_epi16(xlo, ylo);
                let dhi = _mm512_sub_epi16(xhi, yhi);
                acc32 = _mm512_add_epi32(acc32, _mm512_madd_epi16(dlo, dlo));
                acc32 = _mm512_add_epi32(acc32, _mm512_madd_epi16(dhi, dhi));
                i += 64;
            }
            return (_mm512_reduce_add_epi32(acc32) as f32)
                + avx2::l2_i8_ptr(px.add(i), py.add(i), len - i);
        }
        let mut diff512 = _mm512_setzero_ps();
        let mut i = 0usize;
        let end64 = len & !63;
        while i < end64 {
            let xlo = _mm512_cvtepi8_epi16(_mm256_loadu_si256(px.add(i) as *const __m256i));
            let ylo = _mm512_cvtepi8_epi16(_mm256_loadu_si256(py.add(i) as *const __m256i));
            let xhi = _mm512_cvtepi8_epi16(_mm256_loadu_si256(px.add(i + 32) as *const __m256i));
            let yhi = _mm512_cvtepi8_epi16(_mm256_loadu_si256(py.add(i + 32) as *const __m256i));
            let dlo = _mm512_sub_epi16(xlo, ylo);
            let dhi = _mm512_sub_epi16(xhi, yhi);
            let sq = _mm512_cvtepi32_ps(_mm512_add_epi32(
                _mm512_madd_epi16(dlo, dlo),
                _mm512_madd_epi16(dhi, dhi),
            ));
            diff512 = _mm512_add_ps(diff512, sq);
            i += 64;
        }
        let diff256 = fold512_to_256_ps(diff512);
        let diff128 = avx2::fold256_to_128_ps(diff256);
        sse2::hsum128_ps(diff128) + avx2::l2_i8_ptr(px.add(i), py.add(i), len - i)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(crate) unsafe fn l2_u8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        if len <= 16_384 {
            let mut acc32 = _mm512_setzero_si512();
            let mut i = 0usize;
            let end64 = len & !63;
            while i < end64 {
                let xlo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(px.add(i) as *const __m256i));
                let ylo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(py.add(i) as *const __m256i));
                let xhi =
                    _mm512_cvtepu8_epi16(_mm256_loadu_si256(px.add(i + 32) as *const __m256i));
                let yhi =
                    _mm512_cvtepu8_epi16(_mm256_loadu_si256(py.add(i + 32) as *const __m256i));
                let dlo = _mm512_sub_epi16(xlo, ylo);
                let dhi = _mm512_sub_epi16(xhi, yhi);
                acc32 = _mm512_add_epi32(acc32, _mm512_madd_epi16(dlo, dlo));
                acc32 = _mm512_add_epi32(acc32, _mm512_madd_epi16(dhi, dhi));
                i += 64;
            }
            return (_mm512_reduce_add_epi32(acc32) as f32)
                + avx2::l2_u8_ptr(px.add(i), py.add(i), len - i);
        }
        let mut diff512 = _mm512_setzero_ps();
        let mut i = 0usize;
        let end64 = len & !63;
        while i < end64 {
            let xlo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(px.add(i) as *const __m256i));
            let ylo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(py.add(i) as *const __m256i));
            let xhi = _mm512_cvtepu8_epi16(_mm256_loadu_si256(px.add(i + 32) as *const __m256i));
            let yhi = _mm512_cvtepu8_epi16(_mm256_loadu_si256(py.add(i + 32) as *const __m256i));
            let dlo = _mm512_sub_epi16(xlo, ylo);
            let dhi = _mm512_sub_epi16(xhi, yhi);
            let sq = _mm512_cvtepi32_ps(_mm512_add_epi32(
                _mm512_madd_epi16(dlo, dlo),
                _mm512_madd_epi16(dhi, dhi),
            ));
            diff512 = _mm512_add_ps(diff512, sq);
            i += 64;
        }
        let diff256 = fold512_to_256_ps(diff512);
        let diff128 = avx2::fold256_to_128_ps(diff256);
        sse2::hsum128_ps(diff128) + avx2::l2_u8_ptr(px.add(i), py.add(i), len - i)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(crate) unsafe fn l2_i16_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff512 = _mm512_setzero_ps();
        let mut i = 0usize;
        let end32 = len & !31;
        while i < end32 {
            let xlo = _mm512_cvtepi16_epi32(_mm256_loadu_si256(px.add(i * 2) as *const __m256i));
            let ylo = _mm512_cvtepi16_epi32(_mm256_loadu_si256(py.add(i * 2) as *const __m256i));
            let xhi =
                _mm512_cvtepi16_epi32(_mm256_loadu_si256(px.add((i + 16) * 2) as *const __m256i));
            let yhi =
                _mm512_cvtepi16_epi32(_mm256_loadu_si256(py.add((i + 16) * 2) as *const __m256i));
            let dlo = _mm512_cvtepi32_ps(_mm512_sub_epi32(xlo, ylo));
            let dhi = _mm512_cvtepi32_ps(_mm512_sub_epi32(xhi, yhi));
            diff512 = _mm512_fmadd_ps(dlo, dlo, diff512);
            diff512 = _mm512_fmadd_ps(dhi, dhi, diff512);
            i += 32;
        }
        let diff256 = fold512_to_256_ps(diff512);
        let diff128 = avx2::fold256_to_128_ps(diff256);
        sse2::hsum128_ps(diff128) + avx2::l2_i16_ptr(px.add(i * 2), py.add(i * 2), len - i)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(crate) unsafe fn l2_f32_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let pxf = px as *const f32;
        let pyf = py as *const f32;
        let mut diff512 = _mm512_setzero_ps();
        let mut i = 0usize;
        let end16 = len & !15;
        while i < end16 {
            let d = _mm512_sub_ps(_mm512_loadu_ps(pxf.add(i)), _mm512_loadu_ps(pyf.add(i)));
            diff512 = _mm512_fmadd_ps(d, d, diff512);
            i += 16;
        }
        let diff256 = fold512_to_256_ps(diff512);
        let diff128 = avx2::fold256_to_128_ps(diff256);
        sse2::hsum128_ps(diff128) + avx2::l2_f32_ptr(px.add(i * 4), py.add(i * 4), len - i)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(crate) unsafe fn cosine_i8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff512 = _mm512_setzero_ps();
        let mut i = 0usize;
        let end64 = len & !63;
        while i < end64 {
            let xlo = _mm512_cvtepi8_epi16(_mm256_loadu_si256(px.add(i) as *const __m256i));
            let ylo = _mm512_cvtepi8_epi16(_mm256_loadu_si256(py.add(i) as *const __m256i));
            let xhi = _mm512_cvtepi8_epi16(_mm256_loadu_si256(px.add(i + 32) as *const __m256i));
            let yhi = _mm512_cvtepi8_epi16(_mm256_loadu_si256(py.add(i + 32) as *const __m256i));
            let prod = _mm512_cvtepi32_ps(_mm512_add_epi32(
                _mm512_madd_epi16(xlo, ylo),
                _mm512_madd_epi16(xhi, yhi),
            ));
            diff512 = _mm512_add_ps(diff512, prod);
            i += 64;
        }
        let diff256 = fold512_to_256_ps(diff512);
        let diff128 = avx2::fold256_to_128_ps(diff256);
        let rem_dist = avx2::cosine_i8_ptr(px.add(i), py.add(i), len - i);
        // rem_dist = BASE_SQ_I8 - rem_dot => BASE_SQ_I8 - (dot512 + rem_dot) = rem_dist - dot512
        rem_dist - sse2::hsum128_ps(diff128)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(crate) unsafe fn cosine_u8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff512 = _mm512_setzero_ps();
        let mut i = 0usize;
        let end64 = len & !63;
        while i < end64 {
            let xlo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(px.add(i) as *const __m256i));
            let ylo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(py.add(i) as *const __m256i));
            let xhi = _mm512_cvtepu8_epi16(_mm256_loadu_si256(px.add(i + 32) as *const __m256i));
            let yhi = _mm512_cvtepu8_epi16(_mm256_loadu_si256(py.add(i + 32) as *const __m256i));
            let prod = _mm512_cvtepi32_ps(_mm512_add_epi32(
                _mm512_madd_epi16(xlo, ylo),
                _mm512_madd_epi16(xhi, yhi),
            ));
            diff512 = _mm512_add_ps(diff512, prod);
            i += 64;
        }
        let diff256 = fold512_to_256_ps(diff512);
        let diff128 = avx2::fold256_to_128_ps(diff256);
        let rem_dist = avx2::cosine_u8_ptr(px.add(i), py.add(i), len - i);
        rem_dist - sse2::hsum128_ps(diff128)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(crate) unsafe fn cosine_i16_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let mut diff512 = _mm512_setzero_ps();
        let mut i = 0usize;
        let end32 = len & !31;
        while i < end32 {
            let c1 = _mm512_loadu_si512(px.add(i * 2) as *const __m512i);
            let c2 = _mm512_loadu_si512(py.add(i * 2) as *const __m512i);
            let prod = _mm512_cvtepi32_ps(_mm512_madd_epi16(c1, c2));
            diff512 = _mm512_add_ps(diff512, prod);
            i += 32;
        }
        let diff256 = fold512_to_256_ps(diff512);
        let diff128 = avx2::fold256_to_128_ps(diff256);
        let dot512 = sse2::hsum128_ps(diff128);
        // Compute remaining dot directly in f32 before subtracting from BASE_SQ_I16 to avoid precision loss!
        let rem_dot = {
            let mut rem256 = _mm256_setzero_ps();
            let mut j = i;
            let end16 = len & !15;
            while j < end16 {
                let c1 = _mm256_loadu_si256(px.add(j * 2) as *const __m256i);
                let c2 = _mm256_loadu_si256(py.add(j * 2) as *const __m256i);
                rem256 = _mm256_add_ps(rem256, avx2::mm256_mul_epi16(c1, c2));
                j += 16;
            }
            let mut rem128 = avx2::fold256_to_128_ps(rem256);
            let end8 = len & !7;
            while j < end8 {
                let c1 = _mm_loadu_si128(px.add(j * 2) as *const __m128i);
                let c2 = _mm_loadu_si128(py.add(j * 2) as *const __m128i);
                rem128 = _mm_add_ps(rem128, sse2::mm_mul_epi16(c1, c2));
                j += 8;
            }
            sse2::hsum128_ps(rem128) + raw_scalar::dot_i16_ptr(px.add(j * 2), py.add(j * 2), len - j)
        };
        BASE_SQ_I16 - (dot512 + rem_dot)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(crate) unsafe fn dot_f32_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        let pxf = px as *const f32;
        let pyf = py as *const f32;
        let mut diff512 = _mm512_setzero_ps();
        let mut i = 0usize;
        let end16 = len & !15;
        while i < end16 {
            diff512 = _mm512_fmadd_ps(
                _mm512_loadu_ps(pxf.add(i)),
                _mm512_loadu_ps(pyf.add(i)),
                diff512,
            );
            i += 16;
        }
        let diff256 = fold512_to_256_ps(diff512);
        let diff128 = avx2::fold256_to_128_ps(diff256);
        sse2::hsum128_ps(diff128) + avx2::dot_f32_ptr(px.add(i * 4), py.add(i * 4), len - i)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(crate) unsafe fn cosine_f32_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        BASE_SQ_F32 - dot_f32_ptr(px, py, len)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn l2_i8(x: &[i8], y: &[i8]) -> f32 {
        l2_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn l2_u8(x: &[u8], y: &[u8]) -> f32 {
        l2_u8_ptr(x.as_ptr(), y.as_ptr(), x.len().min(y.len()))
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn l2_i16(x: &[i16], y: &[i16]) -> f32 {
        l2_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn l2_f32(x: &[f32], y: &[f32]) -> f32 {
        l2_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn cosine_i8(x: &[i8], y: &[i8]) -> f32 {
        cosine_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn cosine_u8(x: &[u8], y: &[u8]) -> f32 {
        cosine_u8_ptr(x.as_ptr(), y.as_ptr(), x.len().min(y.len()))
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn cosine_i16(x: &[i16], y: &[i16]) -> f32 {
        cosine_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn cosine_f32(x: &[f32], y: &[f32]) -> f32 {
        cosine_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, x.len().min(y.len()))
    }
}

// ============================================================================
// x86_64 AVX-512 VNNI (`avx512f + avx512bw + avx512vnni`) `VPDPBUSD` Kernels
// ============================================================================
#[cfg(target_arch = "x86_64")]
pub mod avx512_vnni {
    use super::*;
    use std::arch::x86_64::*;

    /// Exact `Int8` Cosine / InnerProduct distance (`16129.0 - dot(x, y)`) via `VPDPBUSD`:
    /// `(x_k ^ 0x80) = (x_k as i32) + 128` in `[0, 255]`, so `sum(x_k * y_k) = sum(u_k * y_k) - 128 * sum(y_k)`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(crate) unsafe fn cosine_i8_ptr(px: *const u8, py: *const u8, len: usize) -> f32 {
        if len > 32_768 {
            return avx512::cosine_i8_ptr(px, py, len);
        }
        let sign_bit = _mm512_set1_epi8(-128i8);
        let ones_u8 = _mm512_set1_epi8(1);
        let mut acc0 = _mm512_setzero_si512();
        let mut acc1 = _mm512_setzero_si512();
        let mut sum0 = _mm512_setzero_si512();
        let mut sum1 = _mm512_setzero_si512();

        let mut i = 0usize;
        let end128 = len & !127;
        while i < end128 {
            let ux0 = _mm512_xor_si512(_mm512_loadu_si512(px.add(i) as *const __m512i), sign_bit);
            let vy0 = _mm512_loadu_si512(py.add(i) as *const __m512i);
            let ux1 = _mm512_xor_si512(
                _mm512_loadu_si512(px.add(i + 64) as *const __m512i),
                sign_bit,
            );
            let vy1 = _mm512_loadu_si512(py.add(i + 64) as *const __m512i);
            acc0 = _mm512_dpbusd_epi32(acc0, ux0, vy0);
            sum0 = _mm512_dpbusd_epi32(sum0, ones_u8, vy0);
            acc1 = _mm512_dpbusd_epi32(acc1, ux1, vy1);
            sum1 = _mm512_dpbusd_epi32(sum1, ones_u8, vy1);
            i += 128;
        }
        let end64 = len & !63;
        while i < end64 {
            let ux0 = _mm512_xor_si512(_mm512_loadu_si512(px.add(i) as *const __m512i), sign_bit);
            let vy0 = _mm512_loadu_si512(py.add(i) as *const __m512i);
            acc0 = _mm512_dpbusd_epi32(acc0, ux0, vy0);
            sum0 = _mm512_dpbusd_epi32(sum0, ones_u8, vy0);
            i += 64;
        }
        let acc = _mm512_add_epi32(acc0, acc1);
        let sum_y = _mm512_add_epi32(sum0, sum1);
        let dot512 = _mm512_reduce_add_epi32(_mm512_sub_epi32(acc, _mm512_slli_epi32(sum_y, 7))) as f32;
        if i == len {
            BASE_SQ_I8 - dot512
        } else {
            avx2::cosine_i8_ptr(px.add(i), py.add(i), len - i) - dot512
        }
    }
}

/// Pre-prepared `256D Int8` query for single-pass `AVX-512 VNNI` (`VPDPBUSD`) graph traversal:
/// precomputes `128 * sum(q_k)` once per query so each candidate `y` executes only 4 loads + 4 XORs + 4 `VPDPBUSD`s.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct PreparedCosineI8Query256 {
    pub q_bytes: [u8; 256],
    pub bias_dot: i32,
}

impl PreparedCosineI8Query256 {
    #[inline]
    pub fn from_i8_bytes(q: &[u8]) -> Option<Self> {
        if q.len() != 256 {
            return None;
        }
        #[cfg(target_arch = "x86_64")]
        if !cpu_features().has_avx512_vnni() {
            return None;
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            return None;
        }
        let mut q_bytes = [0u8; 256];
        q_bytes.copy_from_slice(q);
        let sum_q: i32 = q.iter().map(|&b| (b as i8) as i32).sum();
        Some(Self {
            q_bytes,
            bias_dot: sum_q * 128,
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn score_row_ptr(&self, py: *const u8) -> f32 {
        use std::arch::x86_64::*;
        let qp = self.q_bytes.as_ptr();
        let sign_bit = _mm512_set1_epi8(-128i8);
        let q0 = _mm512_load_si512(qp as *const __m512i);
        let q1 = _mm512_load_si512(qp.add(64) as *const __m512i);
        let q2 = _mm512_load_si512(qp.add(128) as *const __m512i);
        let q3 = _mm512_load_si512(qp.add(192) as *const __m512i);

        let u0 = _mm512_xor_si512(_mm512_loadu_si512(py as *const __m512i), sign_bit);
        let u1 = _mm512_xor_si512(_mm512_loadu_si512(py.add(64) as *const __m512i), sign_bit);
        let u2 = _mm512_xor_si512(_mm512_loadu_si512(py.add(128) as *const __m512i), sign_bit);
        let u3 = _mm512_xor_si512(_mm512_loadu_si512(py.add(192) as *const __m512i), sign_bit);

        let a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u0, q0);
        let a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u1, q1);
        let a2 = _mm512_dpbusd_epi32(a0, u2, q2);
        let a3 = _mm512_dpbusd_epi32(a1, u3, q3);
        let dot = _mm512_reduce_add_epi32(_mm512_add_epi32(a2, a3)) - self.bias_dot;
        BASE_SQ_I8 - (dot as f32)
    }
}

// ============================================================================
// Generic & Raw-Bytes Runtime Dispatchers
// ============================================================================
fn undefined_distance<T: VectorElement>(_x: &[T], _y: &[T]) -> f32 {
    0.0
}

#[cfg(target_arch = "x86_64")]
fn dispatch_l2_sse2<T: VectorElement>(x: &[T], y: &[T]) -> f32 {
    debug_assert!(cpu_features().has_sse2());
    let n = x.len().min(y.len());
    unsafe {
        if TypeId::of::<T>() == TypeId::of::<i8>() {
            sse2::l2_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<u8>() {
            sse2::l2_u8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<i16>() {
            sse2::l2_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<f32>() {
            sse2::l2_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else {
            scalar::l2_scalar(x, y)
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn dispatch_l2_avx2<T: VectorElement>(x: &[T], y: &[T]) -> f32 {
    debug_assert!(cpu_features().has_avx2_fma());
    let n = x.len().min(y.len());
    unsafe {
        if TypeId::of::<T>() == TypeId::of::<i8>() {
            avx2::l2_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<u8>() {
            avx2::l2_u8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<i16>() {
            avx2::l2_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<f32>() {
            avx2::l2_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else {
            scalar::l2_scalar(x, y)
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn dispatch_l2_avx512<T: VectorElement>(x: &[T], y: &[T]) -> f32 {
    debug_assert!(cpu_features().has_avx512());
    let n = x.len().min(y.len());
    unsafe {
        if TypeId::of::<T>() == TypeId::of::<i8>() {
            avx512::l2_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<u8>() {
            avx512::l2_u8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<i16>() {
            avx512::l2_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<f32>() {
            avx512::l2_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else {
            scalar::l2_scalar(x, y)
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn dispatch_cosine_sse2<T: VectorElement>(x: &[T], y: &[T]) -> f32 {
    debug_assert!(cpu_features().has_sse2());
    let n = x.len().min(y.len());
    unsafe {
        if TypeId::of::<T>() == TypeId::of::<i8>() {
            sse2::cosine_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<u8>() {
            sse2::cosine_u8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<i16>() {
            sse2::cosine_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<f32>() {
            sse2::cosine_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else {
            scalar::cosine_scalar(x, y)
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn dispatch_cosine_avx2<T: VectorElement>(x: &[T], y: &[T]) -> f32 {
    debug_assert!(cpu_features().has_avx2_fma());
    let n = x.len().min(y.len());
    unsafe {
        if TypeId::of::<T>() == TypeId::of::<i8>() {
            avx2::cosine_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<u8>() {
            avx2::cosine_u8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<i16>() {
            avx2::cosine_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<f32>() {
            avx2::cosine_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else {
            scalar::cosine_scalar(x, y)
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn dispatch_cosine_avx512_vnni<T: VectorElement>(x: &[T], y: &[T]) -> f32 {
    debug_assert!(cpu_features().has_avx512_vnni());
    let n = x.len().min(y.len());
    unsafe {
        if TypeId::of::<T>() == TypeId::of::<i8>() {
            avx512_vnni::cosine_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else {
            dispatch_cosine_avx512(x, y)
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn dispatch_cosine_avx512<T: VectorElement>(x: &[T], y: &[T]) -> f32 {
    debug_assert!(cpu_features().has_avx512());
    let n = x.len().min(y.len());
    unsafe {
        if TypeId::of::<T>() == TypeId::of::<i8>() {
            avx512::cosine_i8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<u8>() {
            avx512::cosine_u8_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<i16>() {
            avx512::cosine_i16_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else if TypeId::of::<T>() == TypeId::of::<f32>() {
            avx512::cosine_f32_ptr(x.as_ptr() as *const u8, y.as_ptr() as *const u8, n)
        } else {
            scalar::cosine_scalar(x, y)
        }
    }
}

/// Selects the optimal runtime SIMD distance function pointer for element type `T` and `method`,
/// mirroring `SPTAG::COMMON::DistanceCalcSelector<T>(method)`.
#[inline]
pub fn select_distance_fn<T: VectorElement>(method: DistCalcMethod) -> fn(&[T], &[T]) -> f32 {
    match method {
        DistCalcMethod::L2 => {
            #[cfg(target_arch = "x86_64")]
            {
                let f = cpu_features();
                if f.has_avx512() {
                    return dispatch_l2_avx512::<T>;
                }
                if f.has_avx2_fma() {
                    return dispatch_l2_avx2::<T>;
                }
                if f.has_sse2() {
                    return dispatch_l2_sse2::<T>;
                }
            }
            scalar::l2_scalar::<T>
        }
        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct => {
            #[cfg(target_arch = "x86_64")]
            {
                let f = cpu_features();
                if TypeId::of::<T>() == TypeId::of::<i8>() && f.has_avx512_vnni() {
                    return dispatch_cosine_avx512_vnni::<T>;
                }
                if f.has_avx512() {
                    return dispatch_cosine_avx512::<T>;
                }
                if f.has_avx2_fma() {
                    return dispatch_cosine_avx2::<T>;
                }
                if f.has_sse2() {
                    return dispatch_cosine_sse2::<T>;
                }
            }
            scalar::cosine_scalar::<T>
        }
        DistCalcMethod::Undefined => undefined_distance::<T>,
    }
}

/// Computes squared L2 distance $\sum (x_i - y_i)^2$ (without `sqrt`) using runtime SIMD dispatch.
#[inline]
pub fn compute_l2_distance<T: VectorElement>(x: &[T], y: &[T]) -> f32 {
    select_distance_fn::<T>(DistCalcMethod::L2)(x, y)
}

/// Computes SPTAG Cosine / InnerProduct distance `base * base - dot(x, y)` using runtime SIMD dispatch.
#[inline]
pub fn compute_cosine_distance<T: VectorElement>(x: &[T], y: &[T]) -> f32 {
    select_distance_fn::<T>(DistCalcMethod::Cosine)(x, y)
}

/// Computes vector distance for `method` (`L2`, `Cosine`, `InnerProduct`) using runtime SIMD dispatch.
#[inline]
pub fn compute_distance<T: VectorElement>(x: &[T], y: &[T], method: DistCalcMethod) -> f32 {
    select_distance_fn::<T>(method)(x, y)
}

/// Computes distance directly on raw byte slices (even when 1-byte-aligned) for `vt`, `method`, and `dim`.
#[inline]
pub fn compute_distance_bytes(
    vt: VectorValueType,
    method: DistCalcMethod,
    x: &[u8],
    y: &[u8],
    dim: usize,
) -> f32 {
    let elem_size = vt.element_size();
    if elem_size == 0 || method == DistCalcMethod::Undefined {
        return 0.0;
    }
    let n = dim.min(x.len() / elem_size).min(y.len() / elem_size);
    let px = x.as_ptr();
    let py = y.as_ptr();

    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if vt == VectorValueType::Int8
            && matches!(method, DistCalcMethod::Cosine | DistCalcMethod::InnerProduct)
            && f.has_avx512_vnni()
        {
            return unsafe { avx512_vnni::cosine_i8_ptr(px, py, n) };
        }
        if f.has_avx512() {
            unsafe {
                return match (vt, method) {
                    (VectorValueType::Int8, DistCalcMethod::L2) => avx512::l2_i8_ptr(px, py, n),
                    (VectorValueType::UInt8, DistCalcMethod::L2) => avx512::l2_u8_ptr(px, py, n),
                    (VectorValueType::Int16, DistCalcMethod::L2) => avx512::l2_i16_ptr(px, py, n),
                    (VectorValueType::Float, DistCalcMethod::L2) => avx512::l2_f32_ptr(px, py, n),
                    (
                        VectorValueType::Int8,
                        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                    ) => avx512::cosine_i8_ptr(px, py, n),
                    (
                        VectorValueType::UInt8,
                        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                    ) => avx512::cosine_u8_ptr(px, py, n),
                    (
                        VectorValueType::Int16,
                        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                    ) => avx512::cosine_i16_ptr(px, py, n),
                    (
                        VectorValueType::Float,
                        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                    ) => avx512::cosine_f32_ptr(px, py, n),
                    _ => 0.0,
                };
            }
        }
        if f.has_avx2_fma() {
            unsafe {
                return match (vt, method) {
                    (VectorValueType::Int8, DistCalcMethod::L2) => avx2::l2_i8_ptr(px, py, n),
                    (VectorValueType::UInt8, DistCalcMethod::L2) => avx2::l2_u8_ptr(px, py, n),
                    (VectorValueType::Int16, DistCalcMethod::L2) => avx2::l2_i16_ptr(px, py, n),
                    (VectorValueType::Float, DistCalcMethod::L2) => avx2::l2_f32_ptr(px, py, n),
                    (
                        VectorValueType::Int8,
                        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                    ) => avx2::cosine_i8_ptr(px, py, n),
                    (
                        VectorValueType::UInt8,
                        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                    ) => avx2::cosine_u8_ptr(px, py, n),
                    (
                        VectorValueType::Int16,
                        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                    ) => avx2::cosine_i16_ptr(px, py, n),
                    (
                        VectorValueType::Float,
                        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                    ) => avx2::cosine_f32_ptr(px, py, n),
                    _ => 0.0,
                };
            }
        }
        if f.has_sse2() {
            unsafe {
                return match (vt, method) {
                    (VectorValueType::Int8, DistCalcMethod::L2) => sse2::l2_i8_ptr(px, py, n),
                    (VectorValueType::UInt8, DistCalcMethod::L2) => sse2::l2_u8_ptr(px, py, n),
                    (VectorValueType::Int16, DistCalcMethod::L2) => sse2::l2_i16_ptr(px, py, n),
                    (VectorValueType::Float, DistCalcMethod::L2) => sse2::l2_f32_ptr(px, py, n),
                    (
                        VectorValueType::Int8,
                        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                    ) => sse2::cosine_i8_ptr(px, py, n),
                    (
                        VectorValueType::UInt8,
                        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                    ) => sse2::cosine_u8_ptr(px, py, n),
                    (
                        VectorValueType::Int16,
                        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                    ) => sse2::cosine_i16_ptr(px, py, n),
                    (
                        VectorValueType::Float,
                        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                    ) => sse2::cosine_f32_ptr(px, py, n),
                    _ => 0.0,
                };
            }
        }
    }

    unsafe {
        match (vt, method) {
            (VectorValueType::Int8, DistCalcMethod::L2) => raw_scalar::l2_i8_ptr(px, py, n),
            (VectorValueType::UInt8, DistCalcMethod::L2) => raw_scalar::l2_u8_ptr(px, py, n),
            (VectorValueType::Int16, DistCalcMethod::L2) => raw_scalar::l2_i16_ptr(px, py, n),
            (VectorValueType::Float, DistCalcMethod::L2) => raw_scalar::l2_f32_ptr(px, py, n),
            (VectorValueType::Int8, DistCalcMethod::Cosine | DistCalcMethod::InnerProduct) => {
                raw_scalar::cosine_i8_ptr(px, py, n)
            }
            (VectorValueType::UInt8, DistCalcMethod::Cosine | DistCalcMethod::InnerProduct) => {
                raw_scalar::cosine_u8_ptr(px, py, n)
            }
            (VectorValueType::Int16, DistCalcMethod::Cosine | DistCalcMethod::InnerProduct) => {
                raw_scalar::cosine_i16_ptr(px, py, n)
            }
            (VectorValueType::Float, DistCalcMethod::Cosine | DistCalcMethod::InnerProduct) => {
                raw_scalar::cosine_f32_ptr(px, py, n)
            }
            _ => 0.0,
        }
    }
}

pub type RawBytesDistanceFn = unsafe fn(*const u8, *const u8, usize) -> f32;

unsafe fn zero_bytes_dist(_px: *const u8, _py: *const u8, _len: usize) -> f32 {
    0.0
}

/// Pre-selects a branch-free raw byte-pointer SIMD distance function (`AVX-512` / `AVX2` / `SSE2` / scalar)
/// once outside hot loops, eliminating per-vector ISA and `(ValueType, DistCalcMethod)` dispatch.
#[inline]
pub fn select_distance_bytes_fn(vt: VectorValueType, method: DistCalcMethod) -> RawBytesDistanceFn {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if vt == VectorValueType::Int8
            && matches!(method, DistCalcMethod::Cosine | DistCalcMethod::InnerProduct)
            && f.has_avx512_vnni()
        {
            return avx512_vnni::cosine_i8_ptr;
        }
        if f.has_avx512() {
            return match (vt, method) {
                (VectorValueType::Int8, DistCalcMethod::L2) => avx512::l2_i8_ptr,
                (VectorValueType::UInt8, DistCalcMethod::L2) => avx512::l2_u8_ptr,
                (VectorValueType::Int16, DistCalcMethod::L2) => avx512::l2_i16_ptr,
                (VectorValueType::Float, DistCalcMethod::L2) => avx512::l2_f32_ptr,
                (
                    VectorValueType::Int8,
                    DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                ) => avx512::cosine_i8_ptr,
                (
                    VectorValueType::UInt8,
                    DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                ) => avx512::cosine_u8_ptr,
                (
                    VectorValueType::Int16,
                    DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                ) => avx512::cosine_i16_ptr,
                (
                    VectorValueType::Float,
                    DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                ) => avx512::cosine_f32_ptr,
                _ => zero_bytes_dist,
            };
        }
        if f.has_avx2_fma() {
            return match (vt, method) {
                (VectorValueType::Int8, DistCalcMethod::L2) => avx2::l2_i8_ptr,
                (VectorValueType::UInt8, DistCalcMethod::L2) => avx2::l2_u8_ptr,
                (VectorValueType::Int16, DistCalcMethod::L2) => avx2::l2_i16_ptr,
                (VectorValueType::Float, DistCalcMethod::L2) => avx2::l2_f32_ptr,
                (
                    VectorValueType::Int8,
                    DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                ) => avx2::cosine_i8_ptr,
                (
                    VectorValueType::UInt8,
                    DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                ) => avx2::cosine_u8_ptr,
                (
                    VectorValueType::Int16,
                    DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                ) => avx2::cosine_i16_ptr,
                (
                    VectorValueType::Float,
                    DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                ) => avx2::cosine_f32_ptr,
                _ => zero_bytes_dist,
            };
        }
        if f.has_sse2() {
            return match (vt, method) {
                (VectorValueType::Int8, DistCalcMethod::L2) => sse2::l2_i8_ptr,
                (VectorValueType::UInt8, DistCalcMethod::L2) => sse2::l2_u8_ptr,
                (VectorValueType::Int16, DistCalcMethod::L2) => sse2::l2_i16_ptr,
                (VectorValueType::Float, DistCalcMethod::L2) => sse2::l2_f32_ptr,
                (
                    VectorValueType::Int8,
                    DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                ) => sse2::cosine_i8_ptr,
                (
                    VectorValueType::UInt8,
                    DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                ) => sse2::cosine_u8_ptr,
                (
                    VectorValueType::Int16,
                    DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                ) => sse2::cosine_i16_ptr,
                (
                    VectorValueType::Float,
                    DistCalcMethod::Cosine | DistCalcMethod::InnerProduct,
                ) => sse2::cosine_f32_ptr,
                _ => zero_bytes_dist,
            };
        }
    }

    match (vt, method) {
        (VectorValueType::Int8, DistCalcMethod::L2) => raw_scalar::l2_i8_ptr,
        (VectorValueType::UInt8, DistCalcMethod::L2) => raw_scalar::l2_u8_ptr,
        (VectorValueType::Int16, DistCalcMethod::L2) => raw_scalar::l2_i16_ptr,
        (VectorValueType::Float, DistCalcMethod::L2) => raw_scalar::l2_f32_ptr,
        (VectorValueType::Int8, DistCalcMethod::Cosine | DistCalcMethod::InnerProduct) => {
            raw_scalar::cosine_i8_ptr
        }
        (VectorValueType::UInt8, DistCalcMethod::Cosine | DistCalcMethod::InnerProduct) => {
            raw_scalar::cosine_u8_ptr
        }
        (VectorValueType::Int16, DistCalcMethod::Cosine | DistCalcMethod::InnerProduct) => {
            raw_scalar::cosine_i16_ptr
        }
        (VectorValueType::Float, DistCalcMethod::Cosine | DistCalcMethod::InnerProduct) => {
            raw_scalar::cosine_f32_ptr
        }
        _ => zero_bytes_dist,
    }
}

/// Converts cosine similarity in `[-1, 1]` to SPTAG distance, matching `DistanceUtils::ConvertCosineSimilarityToDistance`.
#[inline]
pub fn convert_cosine_similarity_to_distance<T: VectorElement>(cs: f32) -> f32 {
    let base = T::base_value() as f32;
    (1.0 - cs) * (base * base)
}

/// Converts SPTAG cosine distance back to cosine similarity, matching `DistanceUtils::ConvertDistanceBackToCosineSimilarity`.
#[inline]
pub fn convert_distance_back_to_cosine_similarity<T: VectorElement>(d: f32) -> f32 {
    let base = T::base_value() as f32;
    1.0 - d / (base * base)
}
