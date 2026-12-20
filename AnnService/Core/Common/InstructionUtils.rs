use std::sync::OnceLock;

/// SIMD instruction set level ordered by capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimdLevel {
    Scalar = 0,
    Sse2 = 1,
    Avx2 = 2,
    Avx512 = 3,
}

/// Cached runtime CPU SIMD feature flags, mirroring `SPTAG::COMMON::InstructionSet`
/// and `rabitqlib::cpu::Features`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuFeatures {
    pub sse: bool,
    pub sse2: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512dq: bool,
    pub avx512vnni: bool,
    pub avx512vpopcntdq: bool,
}

impl CpuFeatures {
    /// Detects supported CPU SIMD features on the current host.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                sse: std::arch::is_x86_feature_detected!("sse"),
                sse2: std::arch::is_x86_feature_detected!("sse2"),
                avx: std::arch::is_x86_feature_detected!("avx"),
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
                avx512dq: std::arch::is_x86_feature_detected!("avx512dq"),
                avx512vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
                avx512vpopcntdq: std::arch::is_x86_feature_detected!("avx512vpopcntdq"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                sse: false,
                sse2: false,
                avx: false,
                avx2: false,
                fma: false,
                avx512f: false,
                avx512bw: false,
                avx512dq: false,
                avx512vnni: false,
                avx512vpopcntdq: false,
            }
        }
    }

    #[inline]
    pub const fn has_sse2(&self) -> bool {
        self.sse2
    }

    #[inline]
    pub const fn has_avx2_fma(&self) -> bool {
        self.avx2 && self.fma
    }

    /// Checks `avx512f` + `avx512bw` required by SPTAG's 512-bit integer/float distance kernels.
    #[inline]
    pub const fn has_avx512(&self) -> bool {
        self.avx512f && self.avx512bw
    }

    /// Checks `avx512f` + `avx512bw` + `avx512vnni` for 512-bit `VPDPBUSD` `Int8` inner-product kernels.
    #[inline]
    pub const fn has_avx512_vnni(&self) -> bool {
        self.avx512f && self.avx512bw && self.avx512vnni
    }

    /// Checks `avx512f` + `avx512bw` + `avx512dq` matching `rabitqlib::cpu::has_avx512_core`.
    #[inline]
    pub const fn has_avx512_core(&self) -> bool {
        self.avx512f && self.avx512bw && self.avx512dq
    }

    /// Checks `avx512_core` + `avx512vpopcntdq` for 512-bit binary popcount kernels.
    #[inline]
    pub const fn has_avx512_popcnt(&self) -> bool {
        self.has_avx512_core() && self.avx512vpopcntdq
    }

    #[inline]
    pub const fn best_level(&self) -> SimdLevel {
        if self.has_avx512() {
            SimdLevel::Avx512
        } else if self.has_avx2_fma() {
            SimdLevel::Avx2
        } else if self.has_sse2() {
            SimdLevel::Sse2
        } else {
            SimdLevel::Scalar
        }
    }

    #[inline]
    pub const fn active_isa_name(&self) -> &'static str {
        if self.has_avx512() {
            "AVX512"
        } else if self.has_avx2_fma() {
            "AVX2"
        } else if self.avx {
            "AVX"
        } else if self.sse2 {
            "SSE2"
        } else if self.sse {
            "SSE"
        } else {
            "NONE"
        }
    }
}

static CPU_FEATURES: OnceLock<CpuFeatures> = OnceLock::new();

/// Returns the cached runtime CPU feature set.
#[inline]
pub fn cpu_features() -> &'static CpuFeatures {
    CPU_FEATURES.get_or_init(CpuFeatures::detect)
}

/// Static query wrapper mirroring `SPTAG::COMMON::InstructionSet`.
pub struct InstructionSet;

impl InstructionSet {
    #[inline]
    pub fn sse() -> bool {
        cpu_features().sse
    }

    #[inline]
    pub fn sse2() -> bool {
        cpu_features().sse2
    }

    #[inline]
    pub fn avx() -> bool {
        cpu_features().avx
    }

    #[inline]
    pub fn avx2() -> bool {
        cpu_features().avx2
    }

    #[inline]
    pub fn fma() -> bool {
        cpu_features().fma
    }

    #[inline]
    pub fn avx512() -> bool {
        cpu_features().has_avx512()
    }

    #[inline]
    pub fn avx512_core() -> bool {
        cpu_features().has_avx512_core()
    }

    #[inline]
    pub fn avx512_vpopcntdq() -> bool {
        cpu_features().has_avx512_popcnt()
    }

    #[inline]
    pub fn best_level() -> SimdLevel {
        cpu_features().best_level()
    }

    #[inline]
    pub fn instruction_set_name() -> &'static str {
        cpu_features().active_isa_name()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_feature_detection_cached() {
        let f1 = cpu_features();
        let f2 = cpu_features();
        assert!(std::ptr::eq(f1, f2));
        assert_eq!(f1.avx2, InstructionSet::avx2());
        assert_eq!(f1.sse2, InstructionSet::sse2());
        assert_eq!(f1.has_avx512(), InstructionSet::avx512());
        #[cfg(target_arch = "x86_64")]
        {
            // SSE2 is baseline on all x86_64 targets.
            assert!(f1.sse2);
            assert!(InstructionSet::best_level() >= SimdLevel::Sse2);
        }
    }
}
