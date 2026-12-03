use crc32fast::Hasher;

/// Exact counterpart to `SPTAG::ChecksumType` (`uint8_t` in `Checksum.h`).
pub type ChecksumType = u8;

/// Checksum calculator matching `SPTAG::COMMON::Checksum` (`Checksum.h`).
///
/// Mode `checksum_type == 0` (C++ default) computes the bytewise XOR checksum seeded with `seed`
/// used by `ExtraFileController` in SPANN posting headers.
/// Mode `checksum_type == 1` folds IEEE CRC32 (seeded with `seed as u32`) to `u8`.
#[derive(Debug, Clone, Copy)]
pub struct Checksum {
    checksum_type: u8,
    seed: i32,
    skip: bool,
}

impl Default for Checksum {
    fn default() -> Self {
        Self::new()
    }
}

impl Checksum {
    pub const fn new() -> Self {
        Self {
            checksum_type: 0,
            seed: 0,
            skip: false,
        }
    }

    pub fn initialize(&mut self, skip: bool, checksum_type: u8, seed: i32) {
        self.skip = skip;
        self.checksum_type = checksum_type;
        self.seed = seed;
    }

    #[inline]
    pub fn is_skipped(&self) -> bool {
        self.skip
    }

    #[inline]
    pub fn calc_checksum(&self, data: &[u8]) -> ChecksumType {
        match self.checksum_type {
            0 => {
                let mut cs = self.seed as u8;
                for &b in data {
                    cs ^= b;
                }
                cs
            }
            _ => (crc32_checksum_with_seed(self.seed as u32, data) & 0xff) as u8,
        }
    }

    #[inline]
    pub fn append_checksum(&self, mut checksum: ChecksumType, data: &[u8]) -> ChecksumType {
        match self.checksum_type {
            0 => {
                for &b in data {
                    checksum ^= b;
                }
                checksum
            }
            _ => (crc32_checksum_with_seed(checksum as u32, data) & 0xff) as u8,
        }
    }

    #[inline]
    pub fn validate_checksum(&self, data: &[u8], expected: ChecksumType) -> bool {
        if self.skip {
            return true;
        }
        self.calc_checksum(data) == expected
    }
}

/// Computes standard IEEE CRC32 checksum over `data`.
#[inline]
pub fn crc32_checksum(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

/// Computes IEEE CRC32 checksum starting from `initial_crc` (for incremental/appended chunks).
#[inline]
pub fn crc32_checksum_with_seed(initial_crc: u32, data: &[u8]) -> u32 {
    let mut hasher = Hasher::new_with_initial(initial_crc);
    hasher.update(data);
    hasher.finalize()
}

/// Verifies that `crc32_checksum(data) == expected`.
#[inline]
pub fn verify_crc32(data: &[u8], expected: u32) -> bool {
    crc32_checksum(data) == expected
}

/// Stateful 32-bit CRC32 checksum helper with optional `skip` bypass mirroring `Checksum`.
#[derive(Debug, Clone, Copy)]
pub struct Crc32Checksum {
    seed: u32,
    skip: bool,
}

impl Default for Crc32Checksum {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32Checksum {
    pub const fn new() -> Self {
        Self {
            seed: 0,
            skip: false,
        }
    }

    pub fn initialize(&mut self, skip: bool, seed: u32) {
        self.skip = skip;
        self.seed = seed;
    }

    #[inline]
    pub fn calc_checksum(&self, data: &[u8]) -> u32 {
        crc32_checksum_with_seed(self.seed, data)
    }

    #[inline]
    pub fn append_checksum(&self, current_crc: u32, data: &[u8]) -> u32 {
        crc32_checksum_with_seed(current_crc, data)
    }

    #[inline]
    pub fn validate_checksum(&self, data: &[u8], expected: u32) -> bool {
        if self.skip {
            return true;
        }
        self.calc_checksum(data) == expected
    }
}
