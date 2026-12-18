use crate::Core::Common::instruction_utils::cpu_features;

/// Function pointer type for RaBitQ compact excode inner product, matching `rabitqlib::ex_ipfunc`.
pub type ExcodeIpFn = fn(&[f32], &[u8], usize) -> f32;

/// Batch size used by RaBitQ FastScan (`rabitqlib::fastscan::kBatchSize`).
pub const FASTSCAN_BATCH_SIZE: usize = 32;

const FASTSCAN_POS: [usize; 16] = [3, 3, 2, 3, 1, 3, 2, 3, 0, 3, 2, 3, 1, 3, 2, 3];
const FASTSCAN_PERM0: [usize; 16] = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];

/// Rounds `dim` up to a multiple of 64 as required by SPTAG `RaBitQQuantizer` & `FhtKacRotator`.
#[inline]
pub const fn rabitq_padded_dim(dim: usize) -> usize {
    (dim + 63) & !63
}

/// Returns the byte length of a packed `bits`-width RaBitQ code of `padded_dim` dimensions.
#[inline]
pub const fn rabitq_compact_code_bytes(padded_dim: usize, bits: usize) -> usize {
    (padded_dim * bits) / 8
}

/// Reverses the bits of a 32-bit unsigned integer (`rabitqlib::reverse_bits`).
#[inline]
pub const fn reverse_bits_u32(n: u32) -> u32 {
    n.reverse_bits()
}

/// Reverses the bits of a 64-bit unsigned integer (`rabitqlib::reverse_bits_u64`).
#[inline]
pub const fn reverse_bits_u64(n: u64) -> u64 {
    n.reverse_bits()
}

// ============================================================================
// Portable Scalar Reference Implementations
// ============================================================================
pub mod scalar {
    use super::*;

    /// Packs 0/1 `u8` flags into big-endian bit order within `u64` words (`rabitqlib::pack_binary<uint64_t>`).
    /// Requires `padded_dim % 64 == 0`.
    pub fn pack_binary_u64(binary_code: &[u8], compact_code: &mut [u64], padded_dim: usize) {
        assert_eq!(padded_dim % 64, 0, "padded_dim must be a multiple of 64");
        let words = padded_dim / 64;
        assert!(binary_code.len() >= padded_dim);
        assert!(compact_code.len() >= words);

        for (w, out) in compact_code.iter_mut().take(words).enumerate() {
            let base = w * 64;
            let mut cur = 0u64;
            for b in 0..64 {
                cur |= ((binary_code[base + b] & 1) as u64) << (63 - b);
            }
            *out = cur;
        }
    }

    /// Packs 0/1 `i32` flags into big-endian bit order within `u64` words (`rabitqlib::pack_binary<uint64_t>`).
    pub fn pack_binary_i32_to_u64(binary_code: &[i32], compact_code: &mut [u64], padded_dim: usize) {
        assert_eq!(padded_dim % 64, 0, "padded_dim must be a multiple of 64");
        let words = padded_dim / 64;
        assert!(binary_code.len() >= padded_dim);
        assert!(compact_code.len() >= words);

        for (w, out) in compact_code.iter_mut().take(words).enumerate() {
            let base = w * 64;
            let mut cur = 0u64;
            for b in 0..64 {
                cur |= (((binary_code[base + b] != 0) as u64) & 1) << (63 - b);
            }
            *out = cur;
        }
    }

    /// Unpacks big-endian `u64` binary code words back into 0/1 `u8` flags.
    pub fn unpack_binary_u64(compact_code: &[u64], binary_code: &mut [u8], padded_dim: usize) {
        assert_eq!(padded_dim % 64, 0, "padded_dim must be a multiple of 64");
        let words = padded_dim / 64;
        assert!(compact_code.len() >= words);
        assert!(binary_code.len() >= padded_dim);

        for (w, &word) in compact_code.iter().take(words).enumerate() {
            let base = w * 64;
            for b in 0..64 {
                binary_code[base + b] = ((word >> (63 - b)) & 1) as u8;
            }
        }
    }

    /// Packs 0/1 `u8` flags into MSB-first `u8` bytes (`rabitqlib::pack_binary<uint8_t>`).
    pub fn pack_binary_u8_msb(binary_code: &[u8], compact_code: &mut [u8], padded_dim: usize) {
        assert_eq!(padded_dim % 8, 0, "padded_dim must be a multiple of 8");
        let bytes = padded_dim / 8;
        assert!(binary_code.len() >= padded_dim);
        assert!(compact_code.len() >= bytes);

        for (idx, out) in compact_code.iter_mut().take(bytes).enumerate() {
            let base = idx * 8;
            let mut cur = 0u8;
            for b in 0..8 {
                cur |= (binary_code[base + b] & 1) << (7 - b);
            }
            *out = cur;
        }
    }

    /// Unpacks MSB-first `u8` bytes into 0/1 `u8` flags.
    pub fn unpack_binary_u8_msb(compact_code: &[u8], binary_code: &mut [u8], padded_dim: usize) {
        assert_eq!(padded_dim % 8, 0, "padded_dim must be a multiple of 8");
        let bytes = padded_dim / 8;
        assert!(compact_code.len() >= bytes);
        assert!(binary_code.len() >= padded_dim);

        for (idx, &byte) in compact_code.iter().take(bytes).enumerate() {
            let base = idx * 8;
            for b in 0..8 {
                binary_code[base + b] = (byte >> (7 - b)) & 1;
            }
        }
    }

    /// Popcount over `padded_dim / 64` binary words (`rabitqlib::popcount`).
    #[inline]
    pub fn popcount_bin(data: &[u64], padded_dim: usize) -> u32 {
        let words = padded_dim / 64;
        assert!(data.len() >= words);
        data[..words].iter().map(|w| w.count_ones()).sum()
    }

    /// Binary-vs-binary dot product (`rabitqlib::ip_bin_bin`).
    #[inline]
    pub fn ip_bin_bin(q: &[u64], d: &[u64], padded_dim: usize) -> u32 {
        let words = padded_dim / 64;
        assert!(q.len() >= words && d.len() >= words);
        q[..words]
            .iter()
            .zip(&d[..words])
            .map(|(&qw, &dw)| (qw & dw).count_ones())
            .sum()
    }

    /// Multi-plane binary dot product (`rabitqlib::ip_byte_bin`).
    #[inline]
    pub fn ip_byte_bin(q: &[u64], d: &[u64], padded_dim: usize, b_query: usize) -> u32 {
        let offset = padded_dim / 64;
        assert!(q.len() >= offset * b_query && d.len() >= offset);
        let mut ret = 0u32;
        for b in 0..b_query {
            ret = ret.wrapping_add(ip_bin_bin(&q[b * offset..(b + 1) * offset], d, padded_dim) << b);
        }
        ret
    }

    /// 1-bit binary `u64` code (MSB-first per `u64`) vs `f32` query inner product (`rabitqlib::mask_ip_x0_q`).
    pub fn mask_ip_x0_q(query: &[f32], data: &[u64], padded_dim: usize) -> f32 {
        assert_eq!(padded_dim % 64, 0, "padded_dim must be a multiple of 64");
        let num_blk = padded_dim / 64;
        assert!(query.len() >= padded_dim && data.len() >= num_blk);

        let mut sum = 0.0_f32;
        for (blk, &word) in data.iter().take(num_blk).enumerate() {
            let base = blk * 64;
            for b in 0..64 {
                if ((word >> (63 - b)) & 1) != 0 {
                    sum += query[base + b];
                }
            }
        }
        sum
    }

    /// Per-64-dim transposed multi-bit query vs 1-bit data inner product (`rabitqlib::ip_x0_q`).
    pub fn ip_x0_q(
        data: &[u64],
        query: &[u64],
        delta: f32,
        vl: f32,
        padded_dim: usize,
        b_query: usize,
    ) -> f32 {
        let num_blk = padded_dim / 64;
        assert!(data.len() >= num_blk && query.len() >= num_blk * b_query);
        let mut ip = 0usize;
        let mut ppc = 0usize;
        let mut q_idx = 0usize;

        for &x in data.iter().take(num_blk) {
            ppc += x.count_ones() as usize;
            for j in 0..b_query {
                let y = query[q_idx];
                q_idx += 1;
                ip += ((x & y).count_ones() as usize) << j;
            }
        }
        (delta * (ip as f32)) + (vl * (ppc as f32))
    }

    /// 512-bit block transposed multi-bit query vs 1-bit data inner product (`rabitqlib::warmup_ip_x0_q_512`).
    pub fn warmup_ip_x0_q_512(
        data: &[u64],
        query: &[u64],
        delta: f32,
        vl: f32,
        padded_dim: usize,
        b_query: usize,
    ) -> f32 {
        assert_eq!(padded_dim % 64, 0, "padded_dim must be a multiple of 64");
        let total_words = padded_dim / 64;
        assert!(data.len() >= total_words && query.len() >= total_words * b_query);

        let mut ip = 0u64;
        let mut ppc = 0u64;
        let mut d_offset = 0usize;
        let mut q_offset = 0usize;
        let mut dim_i = 0usize;

        while dim_i < padded_dim {
            let block_dim = (padded_dim - dim_i).min(512);
            let num_chunks = block_dim / 64;
            for k in 0..num_chunks {
                ppc += data[d_offset + k].count_ones() as u64;
            }
            for j in 0..b_query {
                let mut bit_pop = 0u64;
                for k in 0..num_chunks {
                    let x = data[d_offset + k];
                    let y = query[q_offset + j * num_chunks + k];
                    bit_pop += (x & y).count_ones() as u64;
                }
                ip += bit_pop << j;
            }
            d_offset += num_chunks;
            q_offset += num_chunks * b_query;
            dim_i += block_dim;
        }
        (delta * (ip as f32)) + (vl * (ppc as f32))
    }

    /// Transposes `b_query`-bit `u16` quantized query into 64-dim bitplanes (`rabitqlib::new_transpose_bin`).
    pub fn new_transpose_bin(q: &[u16], tq: &mut [u64], padded_dim: usize, b_query: usize) {
        assert_eq!(padded_dim % 64, 0, "padded_dim must be a multiple of 64");
        let num_blk = padded_dim / 64;
        assert!(q.len() >= padded_dim && tq.len() >= num_blk * b_query);

        for blk in 0..num_blk {
            let q_blk = &q[blk * 64..(blk + 1) * 64];
            let tq_blk = &mut tq[blk * b_query..(blk + 1) * b_query];
            for bit in 0..b_query {
                let mut word = 0u64;
                for d in 0..64 {
                    let b_val = ((q_blk[d] >> bit) & 1) as u64;
                    word |= b_val << (63 - d);
                }
                tq_blk[bit] = word;
            }
        }
    }

    /// Transposes `b_query`-bit `u8` quantized query into 512-dim macro-block bitplanes (`rabitqlib::new_transpose_bin_512`).
    pub fn new_transpose_bin_512(q: &[u8], tq: &mut [u64], padded_dim: usize, b_query: usize) {
        assert_eq!(padded_dim % 64, 0, "padded_dim must be a multiple of 64");
        let total_words = padded_dim / 64;
        assert!(q.len() >= padded_dim && tq.len() >= total_words * b_query);

        let mut i = 0usize;
        let mut tq_offset = 0usize;
        while i < padded_dim {
            let block_size = (padded_dim - i).min(512);
            let num_chunks = block_size / 64;
            for k in 0..num_chunks {
                let base = i + k * 64;
                for bit in 0..b_query {
                    let mut word = 0u64;
                    for d in 0..64 {
                        let b_val = ((q[base + d] >> bit) & 1) as u64;
                        word |= b_val << (63 - d);
                    }
                    tq[tq_offset + bit * num_chunks + k] = word;
                }
            }
            i += block_size;
            tq_offset += num_chunks * b_query;
        }
    }

    /// Scalar quantize `f32` vector into `u8` (`rabitqlib::scalar_quantize_uint8`).
    pub fn scalar_quantize_u8(result: &mut [u8], vec0: &[f32], dim: usize, lo: f32, delta: f32) {
        assert!(result.len() >= dim && vec0.len() >= dim);
        let one_over_delta = 1.0_f32 / delta;
        for i in 0..dim {
            let v = ((vec0[i] - lo) * one_over_delta).round_ties_even();
            result[i] = v.clamp(0.0, 255.0) as u8;
        }
    }

    /// Scalar quantize `f32` vector into `u16` (`rabitqlib::scalar_quantize_uint16`).
    pub fn scalar_quantize_u16(result: &mut [u16], vec0: &[f32], dim: usize, lo: f32, delta: f32) {
        assert!(result.len() >= dim && vec0.len() >= dim);
        let one_over_delta = 1.0_f32 / delta;
        for i in 0..dim {
            let v = ((vec0[i] - lo) * one_over_delta).round_ties_even();
            result[i] = v.clamp(0.0, 65535.0) as u16;
        }
    }

    // ------------------------------------------------------------------------
    // RaBitQ+ / Excode Bit-Packing & Unpacking (1..=8 bits)
    // ------------------------------------------------------------------------

    /// Packs 1-bit codes (`dim % 16 == 0`) LSB-first per byte (`packing_1bit_excode`).
    pub fn packing_1bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for 1-bit excode");
        assert!(o_raw.len() >= dim && o_compact.len() >= dim / 8);

        for j in (0..dim).step_by(16) {
            let mut code = 0u16;
            for i in 0..16 {
                code |= ((o_raw[j + i] & 1) as u16) << i;
            }
            let bytes = code.to_le_bytes();
            let out_idx = j / 8;
            o_compact[out_idx] = bytes[0];
            o_compact[out_idx + 1] = bytes[1];
        }
    }

    /// Packs 2-bit codes (`dim % 64 == 0`) (`packing_2bit_excode`).
    pub fn packing_2bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 2-bit excode");
        assert!(o_raw.len() >= dim && o_compact.len() >= dim / 4);

        for blk in (0..dim).step_by(64) {
            let raw = &o_raw[blk..blk + 64];
            let out = &mut o_compact[blk / 4..blk / 4 + 16];
            for lane in 0..16 {
                out[lane] = (raw[lane] & 0x3)
                    | ((raw[lane + 16] & 0x3) << 2)
                    | ((raw[lane + 32] & 0x3) << 4)
                    | ((raw[lane + 48] & 0x3) << 6);
            }
        }
    }

    /// Packs 3-bit codes (`dim % 64 == 0`) (`packing_3bit_excode`).
    pub fn packing_3bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 3-bit excode");
        assert!(o_raw.len() >= dim && o_compact.len() >= (dim * 3) / 8);

        const MASK1: u64 = 0x0101_0101_0101_0101;
        for blk in (0..dim).step_by(64) {
            let raw = &o_raw[blk..blk + 64];
            let out = &mut o_compact[(blk * 3) / 8..(blk * 3) / 8 + 24];
            for lane in 0..16 {
                out[lane] = (raw[lane] & 0x3)
                    | ((raw[lane + 16] & 0x3) << 2)
                    | ((raw[lane + 32] & 0x3) << 4)
                    | ((raw[lane + 48] & 0x3) << 6);
            }
            let mut top_bit = 0u64;
            for i in (0..64).step_by(8) {
                let mut buf = [0u8; 8];
                buf.copy_from_slice(&raw[i..i + 8]);
                let cur_codes = u64::from_le_bytes(buf);
                top_bit |= ((cur_codes >> 2) & MASK1) << (i / 8);
            }
            out[16..24].copy_from_slice(&top_bit.to_le_bytes());
        }
    }

    /// Packs 4-bit codes (`dim % 16 == 0`) (`packing_4bit_excode`).
    pub fn packing_4bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for 4-bit excode");
        assert!(o_raw.len() >= dim && o_compact.len() >= dim / 2);

        const MASK4: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        for j in (0..dim).step_by(16) {
            let mut b0 = [0u8; 8];
            let mut b1 = [0u8; 8];
            b0.copy_from_slice(&o_raw[j..j + 8]);
            b1.copy_from_slice(&o_raw[j + 8..j + 16]);
            let code0 = u64::from_le_bytes(b0) & MASK4;
            let code1 = u64::from_le_bytes(b1) & MASK4;
            let compact = (code1 << 4) | code0;
            o_compact[j / 2..j / 2 + 8].copy_from_slice(&compact.to_le_bytes());
        }
    }

    /// Packs 5-bit codes (`dim % 64 == 0`) (`packing_5bit_excode`).
    pub fn packing_5bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 5-bit excode");
        assert!(o_raw.len() >= dim && o_compact.len() >= (dim * 5) / 8);

        const MASK1: u64 = 0x0101_0101_0101_0101;
        for blk in (0..dim).step_by(64) {
            let raw = &o_raw[blk..blk + 64];
            let out = &mut o_compact[(blk * 5) / 8..(blk * 5) / 8 + 40];
            for lane in 0..16 {
                out[lane] = (raw[lane] & 0x0F) | ((raw[lane + 16] & 0x0F) << 4);
                out[16 + lane] = (raw[32 + lane] & 0x0F) | ((raw[48 + lane] & 0x0F) << 4);
            }
            let mut top_bit = 0u64;
            for i in (0..64).step_by(8) {
                let mut buf = [0u8; 8];
                buf.copy_from_slice(&raw[i..i + 8]);
                let cur_codes = u64::from_le_bytes(buf);
                top_bit |= ((cur_codes >> 4) & MASK1) << (i / 8);
            }
            out[32..40].copy_from_slice(&top_bit.to_le_bytes());
        }
    }

    /// Packs 6-bit codes (`dim % 64 == 0`) (`packing_6bit_excode`).
    pub fn packing_6bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 6-bit excode");
        assert!(o_raw.len() >= dim && o_compact.len() >= (dim * 6) / 8);

        for blk in (0..dim).step_by(64) {
            let raw = &o_raw[blk..blk + 64];
            let out = &mut o_compact[(blk * 6) / 8..(blk * 6) / 8 + 48];
            for lane in 0..16 {
                let v48 = raw[48 + lane];
                out[lane] = (raw[lane] & 0x3F) | ((v48 << 6) & 0xC0);
                out[16 + lane] = (raw[16 + lane] & 0x3F) | ((v48 << 4) & 0xC0);
                out[32 + lane] = (raw[32 + lane] & 0x3F) | ((v48 << 2) & 0xC0);
            }
        }
    }

    /// Packs 7-bit codes (`dim % 64 == 0`) (`packing_7bit_excode`).
    pub fn packing_7bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 7-bit excode");
        assert!(o_raw.len() >= dim && o_compact.len() >= (dim * 7) / 8);

        const MASK1: u64 = 0x0101_0101_0101_0101;
        for blk in (0..dim).step_by(64) {
            let raw = &o_raw[blk..blk + 64];
            let out = &mut o_compact[(blk * 7) / 8..(blk * 7) / 8 + 56];
            for lane in 0..16 {
                let v48 = raw[48 + lane];
                out[lane] = (raw[lane] & 0x3F) | ((v48 << 6) & 0xC0);
                out[16 + lane] = (raw[16 + lane] & 0x3F) | ((v48 << 4) & 0xC0);
                out[32 + lane] = (raw[32 + lane] & 0x3F) | ((v48 << 2) & 0xC0);
            }
            let mut top_bit = 0u64;
            for i in (0..64).step_by(8) {
                let mut buf = [0u8; 8];
                buf.copy_from_slice(&raw[i..i + 8]);
                let cur_codes = u64::from_le_bytes(buf);
                top_bit |= ((cur_codes >> 6) & MASK1) << (i / 8);
            }
            out[48..56].copy_from_slice(&top_bit.to_le_bytes());
        }
    }

    /// Packs 8-bit codes (`packing_8bit_excode`).
    #[inline]
    pub fn packing_8bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert!(o_raw.len() >= dim && o_compact.len() >= dim);
        o_compact[..dim].copy_from_slice(&o_raw[..dim]);
    }

    /// Packs `ex_bits` (1..=8) codes using the exact `RaBitQOfficial` bit layout.
    pub fn packing_rabitqplus_code(o_raw: &[u8], o_compact: &mut [u8], dim: usize, ex_bits: usize) {
        match ex_bits {
            1 => packing_1bit_excode(o_raw, o_compact, dim),
            2 => packing_2bit_excode(o_raw, o_compact, dim),
            3 => packing_3bit_excode(o_raw, o_compact, dim),
            4 => packing_4bit_excode(o_raw, o_compact, dim),
            5 => packing_5bit_excode(o_raw, o_compact, dim),
            6 => packing_6bit_excode(o_raw, o_compact, dim),
            7 => packing_7bit_excode(o_raw, o_compact, dim),
            8 => packing_8bit_excode(o_raw, o_compact, dim),
            _ => panic!("Invalid ex_bits {ex_bits} in packing_rabitqplus_code (expected 1..=8)"),
        }
    }

    /// Unpacks 1-bit excode (`dim % 16 == 0`).
    pub fn unpacking_1bit_excode(o_compact: &[u8], o_raw: &mut [u8], dim: usize) {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for 1-bit excode");
        assert!(o_compact.len() >= dim / 8 && o_raw.len() >= dim);
        for i in 0..dim {
            o_raw[i] = (o_compact[i / 8] >> (i % 8)) & 1;
        }
    }

    /// Unpacks 2-bit excode (`dim % 64 == 0`).
    pub fn unpacking_2bit_excode(o_compact: &[u8], o_raw: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 2-bit excode");
        assert!(o_compact.len() >= dim / 4 && o_raw.len() >= dim);
        for blk in (0..dim).step_by(64) {
            let packed = &o_compact[blk / 4..blk / 4 + 16];
            let out = &mut o_raw[blk..blk + 64];
            for i in 0..64 {
                out[i] = (packed[i % 16] >> (2 * (i / 16))) & 0x3;
            }
        }
    }

    /// Unpacks 3-bit excode (`dim % 64 == 0`).
    pub fn unpacking_3bit_excode(o_compact: &[u8], o_raw: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 3-bit excode");
        assert!(o_compact.len() >= (dim * 3) / 8 && o_raw.len() >= dim);
        for blk in (0..dim).step_by(64) {
            let packed = &o_compact[(blk * 3) / 8..(blk * 3) / 8 + 24];
            let out = &mut o_raw[blk..blk + 64];
            for i in 0..64 {
                out[i] = ((packed[i % 16] >> (2 * (i / 16))) & 0x3)
                    | (((packed[16 + (i % 8)] >> (i / 8)) & 1) << 2);
            }
        }
    }

    /// Unpacks 4-bit excode (`dim % 16 == 0`).
    pub fn unpacking_4bit_excode(o_compact: &[u8], o_raw: &mut [u8], dim: usize) {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for 4-bit excode");
        assert!(o_compact.len() >= dim / 2 && o_raw.len() >= dim);
        for j in (0..dim).step_by(16) {
            let packed = &o_compact[j / 2..j / 2 + 8];
            let out = &mut o_raw[j..j + 16];
            for b in 0..8 {
                out[b] = packed[b] & 0x0F;
                out[b + 8] = (packed[b] >> 4) & 0x0F;
            }
        }
    }

    /// Unpacks 5-bit excode (`dim % 64 == 0`).
    pub fn unpacking_5bit_excode(o_compact: &[u8], o_raw: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 5-bit excode");
        assert!(o_compact.len() >= (dim * 5) / 8 && o_raw.len() >= dim);
        for blk in (0..dim).step_by(64) {
            let packed = &o_compact[(blk * 5) / 8..(blk * 5) / 8 + 40];
            let out = &mut o_raw[blk..blk + 64];
            for i in 0..64 {
                let half = i / 32;
                let within_half = i % 32;
                out[i] = ((packed[half * 16 + (within_half % 16)] >> (4 * (within_half / 16)))
                    & 0x0F)
                    | (((packed[32 + (i % 8)] >> (i / 8)) & 1) << 4);
            }
        }
    }

    /// Unpacks 6-bit excode (`dim % 64 == 0`).
    pub fn unpacking_6bit_excode(o_compact: &[u8], o_raw: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 6-bit excode");
        assert!(o_compact.len() >= (dim * 6) / 8 && o_raw.len() >= dim);
        for blk in (0..dim).step_by(64) {
            let packed = &o_compact[(blk * 6) / 8..(blk * 6) / 8 + 48];
            let out = &mut o_raw[blk..blk + 64];
            for i in 0..48 {
                out[i] = packed[i] & 0x3F;
            }
            for lane in 0..16 {
                out[48 + lane] = ((packed[lane] >> 6) & 0x3)
                    | (((packed[16 + lane] >> 6) & 0x3) << 2)
                    | (((packed[32 + lane] >> 6) & 0x3) << 4);
            }
        }
    }

    /// Unpacks 7-bit excode (`dim % 64 == 0`).
    pub fn unpacking_7bit_excode(o_compact: &[u8], o_raw: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 7-bit excode");
        assert!(o_compact.len() >= (dim * 7) / 8 && o_raw.len() >= dim);
        for blk in (0..dim).step_by(64) {
            let packed = &o_compact[(blk * 7) / 8..(blk * 7) / 8 + 56];
            let out = &mut o_raw[blk..blk + 64];
            for i in 0..48 {
                out[i] = packed[i] & 0x3F;
            }
            for lane in 0..16 {
                out[48 + lane] = ((packed[lane] >> 6) & 0x3)
                    | (((packed[16 + lane] >> 6) & 0x3) << 2)
                    | (((packed[32 + lane] >> 6) & 0x3) << 4);
            }
            for i in 0..64 {
                out[i] |= ((packed[48 + (i % 8)] >> (i / 8)) & 1) << 6;
            }
        }
    }

    /// Unpacks 8-bit excode.
    #[inline]
    pub fn unpacking_8bit_excode(o_compact: &[u8], o_raw: &mut [u8], dim: usize) {
        assert!(o_compact.len() >= dim && o_raw.len() >= dim);
        o_raw[..dim].copy_from_slice(&o_compact[..dim]);
    }

    /// Unpacks `ex_bits` (1..=8) compact codes into `u8` per dimension, matching `SPTAG::COMMON::RaBitQQuantizer::UnpackCode`.
    pub fn unpacking_rabitqplus_code(
        o_compact: &[u8],
        o_raw: &mut [u8],
        dim: usize,
        ex_bits: usize,
    ) {
        match ex_bits {
            1 => unpacking_1bit_excode(o_compact, o_raw, dim),
            2 => unpacking_2bit_excode(o_compact, o_raw, dim),
            3 => unpacking_3bit_excode(o_compact, o_raw, dim),
            4 => unpacking_4bit_excode(o_compact, o_raw, dim),
            5 => unpacking_5bit_excode(o_compact, o_raw, dim),
            6 => unpacking_6bit_excode(o_compact, o_raw, dim),
            7 => unpacking_7bit_excode(o_compact, o_raw, dim),
            8 => unpacking_8bit_excode(o_compact, o_raw, dim),
            _ => panic!("Invalid ex_bits {ex_bits} in unpacking_rabitqplus_code (expected 1..=8)"),
        }
    }

    // ------------------------------------------------------------------------
    // Scalar Compact Excode Inner Products (ip_fx_u1 .. ip_fx_u8)
    // ------------------------------------------------------------------------

    pub fn ip_fx_u1(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for ip_fx_u1");
        assert!(query.len() >= dim && compact_code.len() >= dim / 8);
        let mut sum = 0.0_f32;
        for (byte_idx, &b) in compact_code.iter().take(dim / 8).enumerate() {
            let base = byte_idx * 8;
            for bit in 0..8 {
                if ((b >> bit) & 1) != 0 {
                    sum += query[base + bit];
                }
            }
        }
        sum
    }

    pub fn ip_fx_u2(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u2");
        assert!(query.len() >= dim && compact_code.len() >= dim / 4);
        let mut sum = 0.0_f32;
        for blk in (0..dim).step_by(64) {
            let packed = &compact_code[blk / 4..blk / 4 + 16];
            let q = &query[blk..blk + 64];
            for lane in 0..16 {
                let p = packed[lane];
                sum += q[lane] * ((p & 0x3) as f32);
                sum += q[lane + 16] * (((p >> 2) & 0x3) as f32);
                sum += q[lane + 32] * (((p >> 4) & 0x3) as f32);
                sum += q[lane + 48] * (((p >> 6) & 0x3) as f32);
            }
        }
        sum
    }

    pub fn ip_fx_u3(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u3");
        assert!(query.len() >= dim && compact_code.len() >= (dim * 3) / 8);
        let mut sum = 0.0_f32;
        for blk in (0..dim).step_by(64) {
            let packed = &compact_code[(blk * 3) / 8..(blk * 3) / 8 + 24];
            let q = &query[blk..blk + 64];
            for i in 0..64 {
                let c = ((packed[i % 16] >> (2 * (i / 16))) & 0x3)
                    | (((packed[16 + (i % 8)] >> (i / 8)) & 1) << 2);
                sum += q[i] * (c as f32);
            }
        }
        sum
    }

    pub fn ip_fx_u4(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for ip_fx_u4");
        assert!(query.len() >= dim && compact_code.len() >= dim / 2);
        let mut sum = 0.0_f32;
        for j in (0..dim).step_by(16) {
            let packed = &compact_code[j / 2..j / 2 + 8];
            let q = &query[j..j + 16];
            for b in 0..8 {
                sum += q[b] * ((packed[b] & 0x0F) as f32);
                sum += q[b + 8] * (((packed[b] >> 4) & 0x0F) as f32);
            }
        }
        sum
    }

    pub fn ip_fx_u5(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u5");
        assert!(query.len() >= dim && compact_code.len() >= (dim * 5) / 8);
        let mut sum = 0.0_f32;
        for blk in (0..dim).step_by(64) {
            let packed = &compact_code[(blk * 5) / 8..(blk * 5) / 8 + 40];
            let q = &query[blk..blk + 64];
            for i in 0..64 {
                let half = i / 32;
                let within_half = i % 32;
                let c = ((packed[half * 16 + (within_half % 16)] >> (4 * (within_half / 16)))
                    & 0x0F)
                    | (((packed[32 + (i % 8)] >> (i / 8)) & 1) << 4);
                sum += q[i] * (c as f32);
            }
        }
        sum
    }

    pub fn ip_fx_u6(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u6");
        assert!(query.len() >= dim && compact_code.len() >= (dim * 6) / 8);
        let mut sum = 0.0_f32;
        for blk in (0..dim).step_by(64) {
            let packed = &compact_code[(blk * 6) / 8..(blk * 6) / 8 + 48];
            let q = &query[blk..blk + 64];
            for i in 0..48 {
                sum += q[i] * ((packed[i] & 0x3F) as f32);
            }
            for lane in 0..16 {
                let c = ((packed[lane] >> 6) & 0x3)
                    | (((packed[16 + lane] >> 6) & 0x3) << 2)
                    | (((packed[32 + lane] >> 6) & 0x3) << 4);
                sum += q[48 + lane] * (c as f32);
            }
        }
        sum
    }

    pub fn ip_fx_u7(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u7");
        assert!(query.len() >= dim && compact_code.len() >= (dim * 7) / 8);
        let mut sum = 0.0_f32;
        for blk in (0..dim).step_by(64) {
            let packed = &compact_code[(blk * 7) / 8..(blk * 7) / 8 + 56];
            let q = &query[blk..blk + 64];
            for i in 0..48 {
                let c = (packed[i] & 0x3F) | (((packed[48 + (i % 8)] >> (i / 8)) & 1) << 6);
                sum += q[i] * (c as f32);
            }
            for lane in 0..16 {
                let i = 48 + lane;
                let c = ((packed[lane] >> 6) & 0x3)
                    | (((packed[16 + lane] >> 6) & 0x3) << 2)
                    | (((packed[32 + lane] >> 6) & 0x3) << 4)
                    | (((packed[48 + (i % 8)] >> (i / 8)) & 1) << 6);
                sum += q[i] * (c as f32);
            }
        }
        sum
    }

    pub fn ip_fx_u8(query: &[f32], code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for ip_fx_u8");
        assert!(query.len() >= dim && code.len() >= dim);
        let mut sum = 0.0_f32;
        for i in 0..dim {
            sum += query[i] * (code[i] as f32);
        }
        sum
    }

    // ------------------------------------------------------------------------
    // Scalar FastScan & Rotation Helpers
    // ------------------------------------------------------------------------

    pub fn fastscan_accumulate(codes: &[u8], lp_table: &[u8], result: &mut [u16], dim: usize) {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for fastscan_accumulate");
        let num_codebook = dim / 4;
        assert!(codes.len() >= dim * 4 && lp_table.len() >= dim * 4 && result.len() >= 32);
        result[..32].fill(0);
        for cb in 0..num_codebook {
            let c_blk = &codes[cb * 16..(cb + 1) * 16];
            let l_blk = &lp_table[cb * 16..(cb + 1) * 16];
            for j in 0..16 {
                let b = c_blk[j];
                let v_lo = FASTSCAN_PERM0[j];
                let v_hi = v_lo + 16;
                result[v_lo] = result[v_lo].wrapping_add(l_blk[(b & 0x0F) as usize] as u16);
                result[v_hi] = result[v_hi].wrapping_add(l_blk[(b >> 4) as usize] as u16);
            }
        }
    }

    pub fn fastscan_accumulate_hacc(
        codes: &[u8],
        hc_lut: &[u8],
        accu_res: &mut [i32],
        dim: usize,
    ) {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for fastscan_accumulate_hacc");
        let num_codebook = dim / 4;
        assert!(codes.len() >= dim * 4 && hc_lut.len() >= dim * 8 && accu_res.len() >= 32);
        accu_res[..32].fill(0);

        for m in (0..num_codebook).step_by(2) {
            let c_pair = &codes[m * 16..(m + 2) * 16];
            let lut_lo = &hc_lut[(m / 2) * 64..(m / 2) * 64 + 32];
            let lut_hi = &hc_lut[(m / 2) * 64 + 32..(m / 2) * 64 + 64];
            for sub in 0..2 {
                let c_blk = &c_pair[sub * 16..(sub + 1) * 16];
                let l_lo = &lut_lo[sub * 16..(sub + 1) * 16];
                let l_hi = &lut_hi[sub * 16..(sub + 1) * 16];
                for j in 0..16 {
                    let b = c_blk[j];
                    let idx_lo = (b & 0x0F) as usize;
                    let idx_hi = (b >> 4) as usize;
                    let val_lo = (l_lo[idx_lo] as i32) | ((l_hi[idx_lo] as i32) << 8);
                    let val_hi = (l_lo[idx_hi] as i32) | ((l_hi[idx_hi] as i32) << 8);
                    let v0 = FASTSCAN_PERM0[j];
                    accu_res[v0] += val_lo;
                    accu_res[v0 + 16] += val_hi;
                }
            }
        }
    }

    pub fn flip_sign(flip: &[u8], data: &mut [f32]) {
        let dim = data.len();
        assert!(flip.len() >= (dim + 7) / 8);
        for (i, val) in data.iter_mut().enumerate() {
            if ((flip[i / 8] >> (i % 8)) & 1) != 0 {
                *val = f32::from_bits(val.to_bits() ^ 0x8000_0000);
            }
        }
    }

    pub fn kacs_walk(data: &mut [f32]) {
        let len = data.len();
        assert_eq!(len % 2, 0, "kacs_walk requires even slice length");
        let half = len / 2;
        let (lo, hi) = data.split_at_mut(half);
        for i in 0..half {
            let x = lo[i];
            let y = hi[i];
            lo[i] = x + y;
            hi[i] = x - y;
        }
    }

    pub fn vec_rescale(data: &mut [f32], factor: f32) {
        for v in data.iter_mut() {
            *v *= factor;
        }
    }

    pub fn fht_inplace(data: &mut [f32]) {
        let count = data.len();
        if count <= 1 {
            return;
        }
        assert!(count.is_power_of_two(), "fht_inplace requires power-of-two length");
        let mut stride = 1usize;
        while stride < count {
            let step = stride << 1;
            for base in (0..count).step_by(step) {
                for offset in 0..stride {
                    let lhs = data[base + offset];
                    let rhs = data[base + stride + offset];
                    data[base + offset] = lhs + rhs;
                    data[base + stride + offset] = lhs - rhs;
                }
            }
            stride = step;
        }
    }

    /// Row-vector times row-major matrix `out = vec * rot_mat` (`vec` is `1 x dim`, `rot_mat` is `dim x padded_dim`).
    pub fn rotate_vec(
        vec: &[f32],
        rot_mat: &[f32],
        dim: usize,
        padded_dim: usize,
        out: &mut [f32],
    ) {
        assert!(vec.len() >= dim);
        assert!(rot_mat.len() >= dim * padded_dim);
        assert!(out.len() >= padded_dim);
        out[..padded_dim].fill(0.0);
        for i in 0..dim {
            let vi = vec[i];
            let row = &rot_mat[i * padded_dim..(i + 1) * padded_dim];
            for j in 0..padded_dim {
                out[j] += vi * row[j];
            }
        }
    }

    /// Inverse rotation `out = rotated_vec * rot_mat^T` (`rotated_vec` is `1 x padded_dim`, `rot_mat` is `dim x padded_dim`).
    pub fn rotate_vec_transpose(
        rotated_vec: &[f32],
        rot_mat: &[f32],
        dim: usize,
        padded_dim: usize,
        out: &mut [f32],
    ) {
        assert!(rotated_vec.len() >= padded_dim);
        assert!(rot_mat.len() >= dim * padded_dim);
        assert!(out.len() >= dim);
        for i in 0..dim {
            let row = &rot_mat[i * padded_dim..(i + 1) * padded_dim];
            let mut sum = 0.0_f32;
            for j in 0..padded_dim {
                sum += rotated_vec[j] * row[j];
            }
            out[i] = sum;
        }
    }
}

// ============================================================================
// x86_64 AVX2 + FMA Kernels (matching RaBitQOfficial src/simd/*_avx2.cpp)
// ============================================================================
#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn mm256_reduce_add_ps(v: __m256) -> f32 {
        let mut acc = [0.0_f32; 8];
        _mm256_storeu_ps(acc.as_mut_ptr(), v);
        acc.iter().sum()
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn contribute_ip(vec: __m128i, query: *const f32, sum: &mut __m256) {
        let q0 = _mm256_loadu_ps(query);
        let cf0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(vec));
        *sum = _mm256_fmadd_ps(q0, cf0, *sum);

        let q1 = _mm256_loadu_ps(query.add(8));
        let cf1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(vec, 8)));
        *sum = _mm256_fmadd_ps(q1, cf1, *sum);
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn contribute_ip_signed(vec: __m128i, query: *const f32, sum: &mut __m256) {
        let q0 = _mm256_loadu_ps(query);
        let cf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vec));
        *sum = _mm256_fmadd_ps(cf0, q0, *sum);

        let q1 = _mm256_loadu_ps(query.add(8));
        let cf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vec, 8)));
        *sum = _mm256_fmadd_ps(cf1, q1, *sum);
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn packing_2bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 2-bit excode");
        assert!(o_raw.len() >= dim && o_compact.len() >= dim / 4);

        let mask = _mm_set1_epi8(0b11);
        let mut raw_ptr = o_raw.as_ptr();
        let mut out_ptr = o_compact.as_mut_ptr();
        for _ in (0..dim).step_by(64) {
            let v0 = _mm_and_si128(_mm_loadu_si128(raw_ptr as *const __m128i), mask);
            let v1 = _mm_slli_epi16(_mm_and_si128(_mm_loadu_si128(raw_ptr.add(16) as *const __m128i), mask), 2);
            let v2 = _mm_slli_epi16(_mm_and_si128(_mm_loadu_si128(raw_ptr.add(32) as *const __m128i), mask), 4);
            let v3 = _mm_slli_epi16(_mm_and_si128(_mm_loadu_si128(raw_ptr.add(48) as *const __m128i), mask), 6);
            let compact = _mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3));
            _mm_storeu_si128(out_ptr as *mut __m128i, compact);
            raw_ptr = raw_ptr.add(64);
            out_ptr = out_ptr.add(16);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn packing_3bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 3-bit excode");
        assert!(o_raw.len() >= dim && o_compact.len() >= (dim * 3) / 8);

        const MASK1: u64 = 0x0101_0101_0101_0101;
        let mask = _mm_set1_epi8(0b11);
        let mut raw_ptr = o_raw.as_ptr();
        let mut out_ptr = o_compact.as_mut_ptr();

        for _ in (0..dim).step_by(64) {
            let v0 = _mm_and_si128(_mm_loadu_si128(raw_ptr as *const __m128i), mask);
            let v1 = _mm_slli_epi16(_mm_and_si128(_mm_loadu_si128(raw_ptr.add(16) as *const __m128i), mask), 2);
            let v2 = _mm_slli_epi16(_mm_and_si128(_mm_loadu_si128(raw_ptr.add(32) as *const __m128i), mask), 4);
            let v3 = _mm_slli_epi16(_mm_and_si128(_mm_loadu_si128(raw_ptr.add(48) as *const __m128i), mask), 6);
            let compact2 = _mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3));
            _mm_storeu_si128(out_ptr as *mut __m128i, compact2);
            out_ptr = out_ptr.add(16);

            let mut top_bit = 0u64;
            for i in (0..64).step_by(8) {
                let cur = (raw_ptr.add(i) as *const u64).read_unaligned().to_le();
                top_bit |= ((cur >> 2) & MASK1) << (i / 8);
            }
            (out_ptr as *mut u64).write_unaligned(top_bit.to_le());
            out_ptr = out_ptr.add(8);
            raw_ptr = raw_ptr.add(64);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn packing_4bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        scalar::packing_4bit_excode(o_raw, o_compact, dim);
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn packing_5bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 5-bit excode");
        assert!(o_raw.len() >= dim && o_compact.len() >= (dim * 5) / 8);

        const MASK1: u64 = 0x0101_0101_0101_0101;
        let mask = _mm_set1_epi8(0b1111);
        let mut raw_ptr = o_raw.as_ptr();
        let mut out_ptr = o_compact.as_mut_ptr();

        for _ in (0..dim).step_by(64) {
            let v0 = _mm_and_si128(_mm_loadu_si128(raw_ptr as *const __m128i), mask);
            let v1 = _mm_slli_epi16(_mm_and_si128(_mm_loadu_si128(raw_ptr.add(16) as *const __m128i), mask), 4);
            let v2 = _mm_and_si128(_mm_loadu_si128(raw_ptr.add(32) as *const __m128i), mask);
            let v3 = _mm_slli_epi16(_mm_and_si128(_mm_loadu_si128(raw_ptr.add(48) as *const __m128i), mask), 4);
            _mm_storeu_si128(out_ptr as *mut __m128i, _mm_or_si128(v0, v1));
            _mm_storeu_si128(out_ptr.add(16) as *mut __m128i, _mm_or_si128(v2, v3));
            out_ptr = out_ptr.add(32);

            let mut top_bit = 0u64;
            for i in (0..64).step_by(8) {
                let cur = (raw_ptr.add(i) as *const u64).read_unaligned().to_le();
                top_bit |= ((cur >> 4) & MASK1) << (i / 8);
            }
            (out_ptr as *mut u64).write_unaligned(top_bit.to_le());
            out_ptr = out_ptr.add(8);
            raw_ptr = raw_ptr.add(64);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn packing_6bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 6-bit excode");
        assert!(o_raw.len() >= dim && o_compact.len() >= (dim * 6) / 8);

        let mask2 = _mm_set1_epi8(0b1100_0000u8 as i8);
        let mask6 = _mm_set1_epi8(0b0011_1111);
        let mut raw_ptr = o_raw.as_ptr();
        let mut out_ptr = o_compact.as_mut_ptr();

        for _ in (0..dim).step_by(64) {
            let v0 = _mm_loadu_si128(raw_ptr as *const __m128i);
            let v1 = _mm_loadu_si128(raw_ptr.add(16) as *const __m128i);
            let v2 = _mm_loadu_si128(raw_ptr.add(32) as *const __m128i);
            let v3 = _mm_loadu_si128(raw_ptr.add(48) as *const __m128i);

            let c0 = _mm_or_si128(_mm_and_si128(v0, mask6), _mm_and_si128(_mm_slli_epi16(v3, 6), mask2));
            let c1 = _mm_or_si128(_mm_and_si128(v1, mask6), _mm_and_si128(_mm_slli_epi16(v3, 4), mask2));
            let c2 = _mm_or_si128(_mm_and_si128(v2, mask6), _mm_and_si128(_mm_slli_epi16(v3, 2), mask2));

            _mm_storeu_si128(out_ptr as *mut __m128i, c0);
            _mm_storeu_si128(out_ptr.add(16) as *mut __m128i, c1);
            _mm_storeu_si128(out_ptr.add(32) as *mut __m128i, c2);

            out_ptr = out_ptr.add(48);
            raw_ptr = raw_ptr.add(64);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn packing_7bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for 7-bit excode");
        assert!(o_raw.len() >= dim && o_compact.len() >= (dim * 7) / 8);

        const MASK1: u64 = 0x0101_0101_0101_0101;
        let mask2 = _mm_set1_epi8(0b1100_0000u8 as i8);
        let mask6 = _mm_set1_epi8(0b0011_1111);
        let mut raw_ptr = o_raw.as_ptr();
        let mut out_ptr = o_compact.as_mut_ptr();

        for _ in (0..dim).step_by(64) {
            let v0 = _mm_loadu_si128(raw_ptr as *const __m128i);
            let v1 = _mm_loadu_si128(raw_ptr.add(16) as *const __m128i);
            let v2 = _mm_loadu_si128(raw_ptr.add(32) as *const __m128i);
            let v3 = _mm_loadu_si128(raw_ptr.add(48) as *const __m128i);

            let c0 = _mm_or_si128(_mm_and_si128(v0, mask6), _mm_and_si128(_mm_slli_epi16(v3, 6), mask2));
            let c1 = _mm_or_si128(_mm_and_si128(v1, mask6), _mm_and_si128(_mm_slli_epi16(v3, 4), mask2));
            let c2 = _mm_or_si128(_mm_and_si128(v2, mask6), _mm_and_si128(_mm_slli_epi16(v3, 2), mask2));

            _mm_storeu_si128(out_ptr as *mut __m128i, c0);
            _mm_storeu_si128(out_ptr.add(16) as *mut __m128i, c1);
            _mm_storeu_si128(out_ptr.add(32) as *mut __m128i, c2);
            out_ptr = out_ptr.add(48);

            let mut top_bit = 0u64;
            for i in (0..64).step_by(8) {
                let cur = (raw_ptr.add(i) as *const u64).read_unaligned().to_le();
                top_bit |= ((cur >> 6) & MASK1) << (i / 8);
            }
            (out_ptr as *mut u64).write_unaligned(top_bit.to_le());
            out_ptr = out_ptr.add(8);
            raw_ptr = raw_ptr.add(64);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn ip_fx_u1(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for ip_fx_u1");
        assert!(query.len() >= dim && compact_code.len() >= dim / 8);

        let mut sum = _mm256_setzero_ps();
        let bitmask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let q_ptr = query.as_ptr();
        let c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(8) {
            let q = _mm256_loadu_ps(q_ptr.add(i));
            let byte_v = _mm256_set1_epi32(*c_ptr.add(i / 8) as i32);
            let isolated = _mm256_and_si256(byte_v, bitmask);
            let mask = _mm256_cmpeq_epi32(isolated, bitmask);
            let masked = _mm256_and_ps(q, _mm256_castsi256_ps(mask));
            sum = _mm256_add_ps(sum, masked);
        }
        mm256_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn ip_fx_u2(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u2");
        assert!(query.len() >= dim && compact_code.len() >= dim / 4);

        let mut sum = _mm256_setzero_ps();
        let mask = _mm_set1_epi8(0b0000_0011);
        let q_ptr = query.as_ptr();
        let mut c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(64) {
            let compact = _mm_loadu_si128(c_ptr as *const __m128i);
            let v0 = _mm_and_si128(compact, mask);
            let v1 = _mm_and_si128(_mm_srli_epi16(compact, 2), mask);
            let v2 = _mm_and_si128(_mm_srli_epi16(compact, 4), mask);
            let v3 = _mm_and_si128(_mm_srli_epi16(compact, 6), mask);

            contribute_ip(v0, q_ptr.add(i), &mut sum);
            contribute_ip(v1, q_ptr.add(i + 16), &mut sum);
            contribute_ip(v2, q_ptr.add(i + 32), &mut sum);
            contribute_ip(v3, q_ptr.add(i + 48), &mut sum);
            c_ptr = c_ptr.add(16);
        }
        mm256_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn ip_fx_u3(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u3");
        assert!(query.len() >= dim && compact_code.len() >= (dim * 3) / 8);

        let mut sum = _mm256_setzero_ps();
        let mask = _mm_set1_epi8(0b11);
        let top_mask = _mm_set1_epi8(0b100);
        let q_ptr = query.as_ptr();
        let mut c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(64) {
            let compact2 = _mm_loadu_si128(c_ptr as *const __m128i);
            c_ptr = c_ptr.add(16);
            let top_bit = (c_ptr as *const u64).read_unaligned().to_le();
            c_ptr = c_ptr.add(8);

            let mut v0 = _mm_and_si128(compact2, mask);
            let mut v1 = _mm_and_si128(_mm_srli_epi16(compact2, 2), mask);
            let mut v2 = _mm_and_si128(_mm_srli_epi16(compact2, 4), mask);
            let mut v3 = _mm_and_si128(_mm_srli_epi16(compact2, 6), mask);

            let t0 = _mm_and_si128(_mm_set_epi64x((top_bit << 1) as i64, (top_bit << 2) as i64), top_mask);
            let t1 = _mm_and_si128(_mm_set_epi64x((top_bit >> 1) as i64, top_bit as i64), top_mask);
            let t2 = _mm_and_si128(_mm_set_epi64x((top_bit >> 3) as i64, (top_bit >> 2) as i64), top_mask);
            let t3 = _mm_and_si128(_mm_set_epi64x((top_bit >> 5) as i64, (top_bit >> 4) as i64), top_mask);

            v0 = _mm_or_si128(t0, v0);
            v1 = _mm_or_si128(t1, v1);
            v2 = _mm_or_si128(t2, v2);
            v3 = _mm_or_si128(t3, v3);

            contribute_ip(v0, q_ptr.add(i), &mut sum);
            contribute_ip(v1, q_ptr.add(i + 16), &mut sum);
            contribute_ip(v2, q_ptr.add(i + 32), &mut sum);
            contribute_ip(v3, q_ptr.add(i + 48), &mut sum);
        }
        mm256_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn ip_fx_u4(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for ip_fx_u4");
        assert!(query.len() >= dim && compact_code.len() >= dim / 2);

        const MASK4: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        let mut sum = _mm256_setzero_ps();
        let q_ptr = query.as_ptr();
        let mut c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(16) {
            let compact = (c_ptr as *const u64).read_unaligned().to_le();
            let code0 = (compact & MASK4) as i64;
            let code1 = ((compact >> 4) & MASK4) as i64;
            let c8 = _mm_set_epi64x(code1, code0);
            contribute_ip_signed(c8, q_ptr.add(i), &mut sum);
            c_ptr = c_ptr.add(8);
        }
        mm256_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn ip_fx_u5(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u5");
        assert!(query.len() >= dim && compact_code.len() >= (dim * 5) / 8);

        let mut sum = _mm256_setzero_ps();
        let mask = _mm_set1_epi8(0b1111);
        let top_mask = _mm_set1_epi8(0b1_0000);
        let q_ptr = query.as_ptr();
        let mut c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(64) {
            let c4_1 = _mm_loadu_si128(c_ptr as *const __m128i);
            let c4_2 = _mm_loadu_si128(c_ptr.add(16) as *const __m128i);
            c_ptr = c_ptr.add(32);
            let top_bit = (c_ptr as *const u64).read_unaligned().to_le();
            c_ptr = c_ptr.add(8);

            let mut v0 = _mm_and_si128(c4_1, mask);
            let mut v1 = _mm_and_si128(_mm_srli_epi16(c4_1, 4), mask);
            let mut v2 = _mm_and_si128(c4_2, mask);
            let mut v3 = _mm_and_si128(_mm_srli_epi16(c4_2, 4), mask);

            let t0 = _mm_and_si128(_mm_set_epi64x((top_bit << 3) as i64, (top_bit << 4) as i64), top_mask);
            let t1 = _mm_and_si128(_mm_set_epi64x((top_bit << 1) as i64, (top_bit << 2) as i64), top_mask);
            let t2 = _mm_and_si128(_mm_set_epi64x((top_bit >> 1) as i64, top_bit as i64), top_mask);
            let t3 = _mm_and_si128(_mm_set_epi64x((top_bit >> 3) as i64, (top_bit >> 2) as i64), top_mask);

            v0 = _mm_or_si128(t0, v0);
            v1 = _mm_or_si128(t1, v1);
            v2 = _mm_or_si128(t2, v2);
            v3 = _mm_or_si128(t3, v3);

            contribute_ip(v0, q_ptr.add(i), &mut sum);
            contribute_ip(v1, q_ptr.add(i + 16), &mut sum);
            contribute_ip(v2, q_ptr.add(i + 32), &mut sum);
            contribute_ip(v3, q_ptr.add(i + 48), &mut sum);
        }
        mm256_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn ip_fx_u6(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u6");
        assert!(query.len() >= dim && compact_code.len() >= (dim * 6) / 8);

        let mut sum = _mm256_setzero_ps();
        let mask6 = _mm_set1_epi8(0b0011_1111);
        let mask2 = _mm_set1_epi8(0b1100_0000u8 as i8);
        let q_ptr = query.as_ptr();
        let mut c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(64) {
            let cpt1 = _mm_loadu_si128(c_ptr as *const __m128i);
            let cpt2 = _mm_loadu_si128(c_ptr.add(16) as *const __m128i);
            let cpt3 = _mm_loadu_si128(c_ptr.add(32) as *const __m128i);
            c_ptr = c_ptr.add(48);

            let v0 = _mm_and_si128(cpt1, mask6);
            let v1 = _mm_and_si128(cpt2, mask6);
            let v2 = _mm_and_si128(cpt3, mask6);
            let v3 = _mm_or_si128(
                _mm_or_si128(
                    _mm_srli_epi16(_mm_and_si128(cpt1, mask2), 6),
                    _mm_srli_epi16(_mm_and_si128(cpt2, mask2), 4),
                ),
                _mm_srli_epi16(_mm_and_si128(cpt3, mask2), 2),
            );

            contribute_ip(v0, q_ptr.add(i), &mut sum);
            contribute_ip(v1, q_ptr.add(i + 16), &mut sum);
            contribute_ip(v2, q_ptr.add(i + 32), &mut sum);
            contribute_ip(v3, q_ptr.add(i + 48), &mut sum);
        }
        mm256_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn ip_fx_u7(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u7");
        assert!(query.len() >= dim && compact_code.len() >= (dim * 7) / 8);

        let mut sum = _mm256_setzero_ps();
        let mask6 = _mm_set1_epi8(0b0011_1111);
        let mask2 = _mm_set1_epi8(0b1100_0000u8 as i8);
        let top_mask = _mm_set1_epi8(0b0100_0000);
        let q_ptr = query.as_ptr();
        let mut c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(64) {
            let cpt1 = _mm_loadu_si128(c_ptr as *const __m128i);
            let cpt2 = _mm_loadu_si128(c_ptr.add(16) as *const __m128i);
            let cpt3 = _mm_loadu_si128(c_ptr.add(32) as *const __m128i);
            c_ptr = c_ptr.add(48);
            let top_bit = (c_ptr as *const u64).read_unaligned().to_le();
            c_ptr = c_ptr.add(8);

            let mut v0 = _mm_and_si128(cpt1, mask6);
            let mut v1 = _mm_and_si128(cpt2, mask6);
            let mut v2 = _mm_and_si128(cpt3, mask6);
            let mut v3 = _mm_or_si128(
                _mm_or_si128(
                    _mm_srli_epi16(_mm_and_si128(cpt1, mask2), 6),
                    _mm_srli_epi16(_mm_and_si128(cpt2, mask2), 4),
                ),
                _mm_srli_epi16(_mm_and_si128(cpt3, mask2), 2),
            );

            let t0 = _mm_and_si128(_mm_set_epi64x((top_bit << 5) as i64, (top_bit << 6) as i64), top_mask);
            let t1 = _mm_and_si128(_mm_set_epi64x((top_bit << 3) as i64, (top_bit << 4) as i64), top_mask);
            let t2 = _mm_and_si128(_mm_set_epi64x((top_bit << 1) as i64, (top_bit << 2) as i64), top_mask);
            let t3 = _mm_and_si128(_mm_set_epi64x((top_bit >> 1) as i64, top_bit as i64), top_mask);

            v0 = _mm_or_si128(t0, v0);
            v1 = _mm_or_si128(t1, v1);
            v2 = _mm_or_si128(t2, v2);
            v3 = _mm_or_si128(t3, v3);

            contribute_ip(v0, q_ptr.add(i), &mut sum);
            contribute_ip(v1, q_ptr.add(i + 16), &mut sum);
            contribute_ip(v2, q_ptr.add(i + 32), &mut sum);
            contribute_ip(v3, q_ptr.add(i + 48), &mut sum);
        }
        mm256_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn ip_fx_u8(query: &[f32], code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for ip_fx_u8");
        assert!(query.len() >= dim && code.len() >= dim);

        let mut sum = _mm256_setzero_ps();
        let q_ptr = query.as_ptr();
        let mut c_ptr = code.as_ptr();
        for i in (0..dim).step_by(16) {
            let c8 = _mm_loadu_si128(c_ptr as *const __m128i);
            contribute_ip(c8, q_ptr.add(i), &mut sum);
            c_ptr = c_ptr.add(16);
        }
        mm256_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn mask_ip_x0_q(query: &[f32], data: &[u64], padded_dim: usize) -> f32 {
        assert_eq!(padded_dim % 64, 0, "padded_dim must be a multiple of 64");
        let num_blk = padded_dim / 64;
        assert!(query.len() >= padded_dim && data.len() >= num_blk);

        let mut sum = _mm256_setzero_ps();
        let bit_checker = _mm256_setr_epi32(0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80);
        let zero = _mm256_setzero_si256();
        let mut q_ptr = query.as_ptr();

        for &word in data.iter().take(num_blk) {
            let bits = word.reverse_bits();
            for j in 0..8 {
                let current_byte = ((bits >> (j * 8)) & 0xFF) as i32;
                let v_byte = _mm256_set1_epi32(current_byte);
                let masked_bits = _mm256_and_si256(v_byte, bit_checker);
                let mask = _mm256_cmpgt_epi32(masked_bits, zero);
                let q_vals = _mm256_loadu_ps(q_ptr);
                let masked = _mm256_and_ps(q_vals, _mm256_castsi256_ps(mask));
                sum = _mm256_add_ps(sum, masked);
                q_ptr = q_ptr.add(8);
            }
        }
        mm256_reduce_add_ps(sum)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn popcount_avx2(v: __m256i) -> __m256i {
        let lookup = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3,
            2, 3, 3, 4,
        );
        let low_mask = _mm256_set1_epi8(0x0f);
        let lo = _mm256_and_si256(v, low_mask);
        let cnt_lo = _mm256_shuffle_epi8(lookup, lo);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        let cnt_hi = _mm256_shuffle_epi8(lookup, hi);
        let cnt_bytes = _mm256_add_epi8(cnt_lo, cnt_hi);
        _mm256_sad_epu8(cnt_bytes, _mm256_setzero_si256())
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn warmup_ip_x0_q_512(
        data: &[u64],
        query: &[u64],
        delta: f32,
        vl: f32,
        padded_dim: usize,
        b_query: usize,
    ) -> f32 {
        assert_eq!(padded_dim % 64, 0, "padded_dim must be a multiple of 64");
        let total_words = padded_dim / 64;
        assert!(data.len() >= total_words && query.len() >= total_words * b_query);
        if b_query > 16 {
            return scalar::warmup_ip_x0_q_512(data, query, delta, vl, padded_dim, b_query);
        }

        let mut acc_ip = _mm256_setzero_si256();
        let mut acc_ppc = _mm256_setzero_si256();
        let mut acc_bits = [_mm256_setzero_si256(); 16];

        let mut d_ptr = data.as_ptr();
        let mut q_ptr = query.as_ptr();
        let mut i = 0usize;
        let dim_end_512 = (padded_dim / 512) * 512;

        while i < dim_end_512 {
            let d_lo = _mm256_loadu_si256(d_ptr as *const __m256i);
            let d_hi = _mm256_loadu_si256(d_ptr.add(4) as *const __m256i);
            d_ptr = d_ptr.add(8);

            acc_ppc = _mm256_add_epi64(acc_ppc, popcount_avx2(d_lo));
            acc_ppc = _mm256_add_epi64(acc_ppc, popcount_avx2(d_hi));

            for acc_b in acc_bits.iter_mut().take(b_query) {
                let q_lo = _mm256_loadu_si256(q_ptr as *const __m256i);
                let q_hi = _mm256_loadu_si256(q_ptr.add(4) as *const __m256i);
                q_ptr = q_ptr.add(8);

                let pop_lo = popcount_avx2(_mm256_and_si256(d_lo, q_lo));
                let pop_hi = popcount_avx2(_mm256_and_si256(d_hi, q_hi));
                *acc_b = _mm256_add_epi64(*acc_b, _mm256_add_epi64(pop_lo, pop_hi));
            }
            i += 512;
        }

        let remaining_dim = padded_dim - i;
        if remaining_dim > 0 {
            let num_chunks_64 = remaining_dim / 64;
            let num_chunks_32 = remaining_dim / 32;
            let chunks_lo = num_chunks_32.min(8);
            let chunks_hi = num_chunks_32.saturating_sub(8);
            let seq = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let mask_lo = _mm256_cmpgt_epi32(_mm256_set1_epi32(chunks_lo as i32), seq);
            let mask_hi = _mm256_cmpgt_epi32(_mm256_set1_epi32(chunks_hi as i32), seq);

            // Note: only read `d_hi` when `chunks_hi > 0` so we never touch past buffer end!
            let d_lo = _mm256_maskload_epi32(d_ptr as *const i32, mask_lo);
            let d_hi = if chunks_hi > 0 {
                _mm256_maskload_epi32(d_ptr.add(4) as *const i32, mask_hi)
            } else {
                _mm256_setzero_si256()
            };

            acc_ppc = _mm256_add_epi64(acc_ppc, popcount_avx2(d_lo));
            acc_ppc = _mm256_add_epi64(acc_ppc, popcount_avx2(d_hi));

            for acc_b in acc_bits.iter_mut().take(b_query) {
                let q_lo = _mm256_maskload_epi32(q_ptr as *const i32, mask_lo);
                let q_hi = if chunks_hi > 0 {
                    _mm256_maskload_epi32(q_ptr.add(4) as *const i32, mask_hi)
                } else {
                    _mm256_setzero_si256()
                };
                q_ptr = q_ptr.add(num_chunks_64);

                let pop_lo = popcount_avx2(_mm256_and_si256(d_lo, q_lo));
                let pop_hi = popcount_avx2(_mm256_and_si256(d_hi, q_hi));
                *acc_b = _mm256_add_epi64(*acc_b, _mm256_add_epi64(pop_lo, pop_hi));
            }
        }

        for (j, &acc_b) in acc_bits.iter().enumerate().take(b_query) {
            let shift = _mm_cvtsi32_si128(j as i32);
            acc_ip = _mm256_add_epi64(acc_ip, _mm256_sll_epi64(acc_b, shift));
        }

        let reduce_u64 = |v: __m256i| -> u64 {
            let lo = _mm256_castsi256_si128(v);
            let hi = _mm256_extracti128_si256(v, 1);
            let s = _mm_add_epi64(lo, hi);
            (_mm_extract_epi64(s, 0) as u64).wrapping_add(_mm_extract_epi64(s, 1) as u64)
        };

        let ip_scalar = reduce_u64(acc_ip);
        let ppc_scalar = reduce_u64(acc_ppc);
        (delta * (ip_scalar as f32)) + (vl * (ppc_scalar as f32))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn new_transpose_bin(q: &[u16], tq: &mut [u64], padded_dim: usize, b_query: usize) {
        assert_eq!(padded_dim % 64, 0, "padded_dim must be a multiple of 64");
        let num_blk = padded_dim / 64;
        assert!(q.len() >= padded_dim && tq.len() >= num_blk * b_query);
        if b_query == 0 || b_query > 16 {
            scalar::new_transpose_bin(q, tq, padded_dim, b_query);
            return;
        }

        let shift_init = _mm_cvtsi32_si128((16 - b_query) as i32);
        let mut q_ptr = q.as_ptr();
        let mut tq_ptr = tq.as_mut_ptr();

        let fix_avx2_mask = |m: u32| -> u32 {
            (m & 0xFF00_00FF) | ((m & 0x00FF_0000) >> 8) | ((m & 0x0000_FF00) << 8)
        };

        for _ in (0..padded_dim).step_by(64) {
            let mut v0 = _mm256_sll_epi16(_mm256_loadu_si256(q_ptr as *const __m256i), shift_init);
            let mut v1 =
                _mm256_sll_epi16(_mm256_loadu_si256(q_ptr.add(16) as *const __m256i), shift_init);
            let mut v2 =
                _mm256_sll_epi16(_mm256_loadu_si256(q_ptr.add(32) as *const __m256i), shift_init);
            let mut v3 =
                _mm256_sll_epi16(_mm256_loadu_si256(q_ptr.add(48) as *const __m256i), shift_init);

            for j in 0..b_query {
                // Note: _mm256_packs_epi16 saturates signed i16 to [-128, 127], preserving bit 15 -> bit 7 sign bit!
                let p0 = _mm256_packs_epi16(v0, v1);
                let p1 = _mm256_packs_epi16(v2, v3);
                let m0 = fix_avx2_mask(_mm256_movemask_epi8(p0) as u32).reverse_bits();
                let m1 = fix_avx2_mask(_mm256_movemask_epi8(p1) as u32).reverse_bits();
                let v = ((m0 as u64) << 32) | (m1 as u64);
                *tq_ptr.add(b_query - j - 1) = v;

                v0 = _mm256_slli_epi16(v0, 1);
                v1 = _mm256_slli_epi16(v1, 1);
                v2 = _mm256_slli_epi16(v2, 1);
                v3 = _mm256_slli_epi16(v3, 1);
            }
            tq_ptr = tq_ptr.add(b_query);
            q_ptr = q_ptr.add(64);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn new_transpose_bin_512(
        q: &[u8],
        tq: &mut [u64],
        padded_dim: usize,
        b_query: usize,
    ) {
        assert_eq!(padded_dim % 64, 0, "padded_dim must be a multiple of 64");
        let total_words = padded_dim / 64;
        assert!(q.len() >= padded_dim && tq.len() >= total_words * b_query);
        if b_query == 0 || b_query > 8 {
            scalar::new_transpose_bin_512(q, tq, padded_dim, b_query);
            return;
        }

        let zero = _mm256_setzero_si256();
        let q_ptr = q.as_ptr();
        let mut tq_ptr = tq.as_mut_ptr();
        let mut i = 0usize;

        while i < padded_dim {
            let block_size = (padded_dim - i).min(512);
            let num_chunks = block_size / 64;

            for k in 0..num_chunks {
                let vec_lo = _mm256_loadu_si256(q_ptr.add(i + k * 64) as *const __m256i);
                let vec_hi = _mm256_loadu_si256(q_ptr.add(i + k * 64 + 32) as *const __m256i);

                for j in 0..b_query {
                    let bit_idx = b_query - 1 - j;
                    let mask_vec = _mm256_set1_epi8((1u8 << bit_idx) as i8);

                    let eq_lo = _mm256_cmpeq_epi8(_mm256_and_si256(vec_lo, mask_vec), zero);
                    let m_lo = !(_mm256_movemask_epi8(eq_lo) as u32);

                    let eq_hi = _mm256_cmpeq_epi8(_mm256_and_si256(vec_hi, mask_vec), zero);
                    let m_hi = !(_mm256_movemask_epi8(eq_hi) as u32);

                    let m = ((m_hi as u64) << 32) | (m_lo as u64);
                    *tq_ptr.add(bit_idx * num_chunks + k) = m.reverse_bits();
                }
            }
            i += block_size;
            tq_ptr = tq_ptr.add(num_chunks * b_query);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scalar_quantize_u8(
        result: &mut [u8],
        vec0: &[f32],
        dim: usize,
        lo: f32,
        delta: f32,
    ) {
        assert!(result.len() >= dim && vec0.len() >= dim);
        let mul8 = dim & !7;
        let one_over_delta = 1.0_f32 / delta;
        let lo256 = _mm256_set1_ps(lo);
        let od256 = _mm256_set1_ps(one_over_delta);
        let zero = _mm_setzero_si128();
        let v_ptr = vec0.as_ptr();
        let r_ptr = result.as_mut_ptr();

        let mut i = 0usize;
        while i < mul8 {
            let cur = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v_ptr.add(i)), lo256), od256);
            let i32v = _mm256_cvtps_epi32(cur);
            let lo32 = _mm256_castsi256_si128(i32v);
            let hi32 = _mm256_extracti128_si256(i32v, 1);
            let i16v = _mm_packus_epi32(lo32, hi32);
            let i8v = _mm_packus_epi16(i16v, zero);
            _mm_storel_epi64(r_ptr.add(i) as *mut __m128i, i8v);
            i += 8;
        }
        while i < dim {
            let v = ((vec0[i] - lo) * one_over_delta).round_ties_even();
            result[i] = v.clamp(0.0, 255.0) as u8;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scalar_quantize_u16(
        result: &mut [u16],
        vec0: &[f32],
        dim: usize,
        lo: f32,
        delta: f32,
    ) {
        assert!(result.len() >= dim && vec0.len() >= dim);
        let mul8 = dim & !7;
        let one_over_delta = 1.0_f32 / delta;
        let lo256 = _mm256_set1_ps(lo);
        let od256 = _mm256_set1_ps(one_over_delta);
        let v_ptr = vec0.as_ptr();
        let r_ptr = result.as_mut_ptr();

        let mut i = 0usize;
        while i < mul8 {
            let cur = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v_ptr.add(i)), lo256), od256);
            let i32v = _mm256_cvtps_epi32(cur);
            let lo32 = _mm256_castsi256_si128(i32v);
            let hi32 = _mm256_extracti128_si256(i32v, 1);
            let i16v = _mm_packus_epi32(lo32, hi32);
            _mm_storeu_si128(r_ptr.add(i) as *mut __m128i, i16v);
            i += 8;
        }
        while i < dim {
            let v = ((vec0[i] - lo) * one_over_delta).round_ties_even();
            result[i] = v.clamp(0.0, 65535.0) as u16;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fastscan_accumulate(
        codes: &[u8],
        lp_table: &[u8],
        result: &mut [u16],
        dim: usize,
    ) {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for fastscan_accumulate");
        let code_length = dim << 2;
        assert!(codes.len() >= code_length && lp_table.len() >= code_length && result.len() >= 32);

        let low_mask = _mm256_set1_epi8(0x0f);
        let mut accu0 = _mm256_setzero_si256();
        let mut accu1 = _mm256_setzero_si256();
        let mut accu2 = _mm256_setzero_si256();
        let mut accu3 = _mm256_setzero_si256();
        let c_ptr = codes.as_ptr();
        let l_ptr = lp_table.as_ptr();

        for i in (0..code_length).step_by(64) {
            for off in [0usize, 32usize] {
                let c = _mm256_loadu_si256(c_ptr.add(i + off) as *const __m256i);
                let lut = _mm256_loadu_si256(l_ptr.add(i + off) as *const __m256i);
                let lo = _mm256_and_si256(c, low_mask);
                let hi = _mm256_and_si256(_mm256_srli_epi16(c, 4), low_mask);
                let res_lo = _mm256_shuffle_epi8(lut, lo);
                let res_hi = _mm256_shuffle_epi8(lut, hi);

                accu0 = _mm256_add_epi16(accu0, res_lo);
                accu1 = _mm256_add_epi16(accu1, _mm256_srli_epi16(res_lo, 8));
                accu2 = _mm256_add_epi16(accu2, res_hi);
                accu3 = _mm256_add_epi16(accu3, _mm256_srli_epi16(res_hi, 8));
            }
        }

        accu0 = _mm256_sub_epi16(accu0, _mm256_slli_epi16(accu1, 8));
        let dis0 = _mm256_add_epi16(
            _mm256_permute2f128_si256(accu0, accu1, 0x21),
            _mm256_blend_epi32(accu0, accu1, 0xF0),
        );
        _mm256_storeu_si256(result.as_mut_ptr() as *mut __m256i, dis0);

        accu2 = _mm256_sub_epi16(accu2, _mm256_slli_epi16(accu3, 8));
        let dis1 = _mm256_add_epi16(
            _mm256_permute2f128_si256(accu2, accu3, 0x21),
            _mm256_blend_epi32(accu2, accu3, 0xF0),
        );
        _mm256_storeu_si256(result.as_mut_ptr().add(16) as *mut __m256i, dis1);
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fastscan_accumulate_hacc(
        codes: &[u8],
        hc_lut: &[u8],
        accu_res: &mut [i32],
        dim: usize,
    ) {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for fastscan_accumulate_hacc");
        let num_codebook = dim >> 2;
        assert!(codes.len() >= dim * 4 && hc_lut.len() >= dim * 8 && accu_res.len() >= 32);

        let low_mask = _mm256_set1_epi8(0x0f);
        let mut accu = [[_mm256_setzero_si256(); 4]; 2];
        let mut c_ptr = codes.as_ptr();
        let mut l_ptr = hc_lut.as_ptr();

        for _ in (0..num_codebook).step_by(2) {
            let c = _mm256_loadu_si256(c_ptr as *const __m256i);
            c_ptr = c_ptr.add(32);
            let lo = _mm256_and_si256(c, low_mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16(c, 4), low_mask);

            for q in 0..2 {
                let lut = _mm256_loadu_si256(l_ptr as *const __m256i);
                l_ptr = l_ptr.add(32);
                let res_lo = _mm256_shuffle_epi8(lut, lo);
                let res_hi = _mm256_shuffle_epi8(lut, hi);
                accu[q][0] = _mm256_add_epi16(accu[q][0], res_lo);
                accu[q][1] = _mm256_add_epi16(accu[q][1], _mm256_srli_epi16(res_lo, 8));
                accu[q][2] = _mm256_add_epi16(accu[q][2], res_hi);
                accu[q][3] = _mm256_add_epi16(accu[q][3], _mm256_srli_epi16(res_hi, 8));
            }
        }

        let combine2x2 = |a: __m256i, b: __m256i| -> __m256i {
            let a1b0 = _mm256_permute2f128_si256(a, b, 0x21);
            let a0b1 = _mm256_blend_epi32(a, b, 0xF0);
            _mm256_add_epi16(a1b0, a0b1)
        };

        let mut dis0 = [_mm256_setzero_si256(); 2];
        let mut dis1 = [_mm256_setzero_si256(); 2];
        for i in 0..2 {
            accu[i][0] = _mm256_sub_epi16(accu[i][0], _mm256_slli_epi16(accu[i][1], 8));
            dis0[i] = combine2x2(accu[i][0], accu[i][1]);
            accu[i][2] = _mm256_sub_epi16(accu[i][2], _mm256_slli_epi16(accu[i][3], 8));
            dis1[i] = combine2x2(accu[i][2], accu[i][3]);
        }

        let add_shiftl8 = |a: __m256i, b: __m256i| -> (__m256i, __m256i) {
            let a0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(a));
            let a1 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(a, 1));
            let b0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(b));
            let b1 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(b, 1));
            (
                _mm256_add_epi32(a0, _mm256_slli_epi32(b0, 8)),
                _mm256_add_epi32(a1, _mm256_slli_epi32(b1, 8)),
            )
        };

        let (r0, r1) = add_shiftl8(dis0[0], dis0[1]);
        let (r2, r3) = add_shiftl8(dis1[0], dis1[1]);
        let out_ptr = accu_res.as_mut_ptr();
        _mm256_storeu_si256(out_ptr as *mut __m256i, r0);
        _mm256_storeu_si256(out_ptr.add(8) as *mut __m256i, r1);
        _mm256_storeu_si256(out_ptr.add(16) as *mut __m256i, r2);
        _mm256_storeu_si256(out_ptr.add(24) as *mut __m256i, r3);
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn flip_sign(flip: &[u8], data: &mut [f32]) {
        let dim = data.len();
        assert!(flip.len() >= (dim + 7) / 8);

        let bit_select = _mm256_setr_epi32(0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80);
        let sign_flip = _mm256_castsi256_ps(_mm256_set1_epi32(0x8000_0000u32 as i32));
        let ptr = data.as_mut_ptr();

        let end8 = dim & !7;
        let mut i = 0usize;
        while i < end8 {
            let byte_mask = flip[i / 8] as i32;
            let mask_bits = _mm256_set1_epi32(byte_mask);
            let test = _mm256_and_si256(mask_bits, bit_select);
            let cmp = _mm256_cmpeq_epi32(test, bit_select);
            let xor_mask = _mm256_and_ps(_mm256_castsi256_ps(cmp), sign_flip);
            let vec = _mm256_loadu_ps(ptr.add(i));
            _mm256_storeu_ps(ptr.add(i), _mm256_xor_ps(vec, xor_mask));
            i += 8;
        }
        while i < dim {
            if ((flip[i / 8] >> (i % 8)) & 1) != 0 {
                data[i] = f32::from_bits(data[i].to_bits() ^ 0x8000_0000);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn kacs_walk(data: &mut [f32]) {
        let len = data.len();
        assert_eq!(len % 2, 0, "kacs_walk requires even slice length");
        let half = len / 2;
        let ptr = data.as_mut_ptr();
        let end8 = half & !7;
        let mut i = 0usize;
        while i < end8 {
            let x = _mm256_loadu_ps(ptr.add(i));
            let y = _mm256_loadu_ps(ptr.add(half + i));
            _mm256_storeu_ps(ptr.add(i), _mm256_add_ps(x, y));
            _mm256_storeu_ps(ptr.add(half + i), _mm256_sub_ps(x, y));
            i += 8;
        }
        while i < half {
            let x = *ptr.add(i);
            let y = *ptr.add(half + i);
            *ptr.add(i) = x + y;
            *ptr.add(half + i) = x - y;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn vec_rescale(data: &mut [f32], factor: f32) {
        let len = data.len();
        let ptr = data.as_mut_ptr();
        let vf = _mm256_set1_ps(factor);
        let end8 = len & !7;
        let mut i = 0usize;
        while i < end8 {
            let v = _mm256_loadu_ps(ptr.add(i));
            _mm256_storeu_ps(ptr.add(i), _mm256_mul_ps(v, vf));
            i += 8;
        }
        while i < len {
            *ptr.add(i) *= factor;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fht_inplace(data: &mut [f32]) {
        let count = data.len();
        if count < 8 {
            scalar::fht_inplace(data);
            return;
        }
        assert!(count.is_power_of_two(), "fht_inplace requires power-of-two length");
        let ptr = data.as_mut_ptr();
        let neg_odd = _mm256_setr_ps(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
        let neg_pair = _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0);
        let neg_quad = _mm256_setr_ps(1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0);

        // Stages stride = 1, 2, 4 fused inside each 8-float AVX2 register!
        for base in (0..count).step_by(8) {
            let v0 = _mm256_loadu_ps(ptr.add(base));
            // stride = 1: [a0+a1, a0-a1, a2+a3, a2-a3, ...]
            let s1_a = _mm256_mul_ps(v0, neg_odd);
            let s1_b = _mm256_permute_ps(v0, 0b10_11_00_01);
            let v1 = _mm256_add_ps(s1_a, s1_b);
            // stride = 2: [b0+b2, b1+b3, b0-b2, b1-b3, ...]
            let s2_a = _mm256_mul_ps(v1, neg_pair);
            let s2_b = _mm256_permute_ps(v1, 0b01_00_11_10);
            let v2 = _mm256_add_ps(s2_a, s2_b);
            // stride = 4: cross 128-bit lanes [c0..c3 + c4..c7, c0..c3 - c4..c7]
            let s4_a = _mm256_mul_ps(v2, neg_quad);
            let s4_b = _mm256_permute2f128_ps(v2, v2, 0x01);
            let v3 = _mm256_add_ps(s4_a, s4_b);
            _mm256_storeu_ps(ptr.add(base), v3);
        }

        // Stages stride = 8, 16, ...
        let mut stride = 8usize;
        while stride < count {
            let step = stride << 1;
            for base in (0..count).step_by(step) {
                for offset in (0..stride).step_by(8) {
                    let lhs = _mm256_loadu_ps(ptr.add(base + offset));
                    let rhs = _mm256_loadu_ps(ptr.add(base + stride + offset));
                    _mm256_storeu_ps(ptr.add(base + offset), _mm256_add_ps(lhs, rhs));
                    _mm256_storeu_ps(ptr.add(base + stride + offset), _mm256_sub_ps(lhs, rhs));
                }
            }
            stride = step;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rotate_vec(
        vec: &[f32],
        rot_mat: &[f32],
        dim: usize,
        padded_dim: usize,
        out: &mut [f32],
    ) {
        assert!(vec.len() >= dim);
        assert!(rot_mat.len() >= dim * padded_dim);
        assert!(out.len() >= padded_dim);

        out[..padded_dim].fill(0.0);
        let out_ptr = out.as_mut_ptr();
        let end16 = padded_dim & !15;
        let end8 = padded_dim & !7;

        for (i, &vi) in vec.iter().enumerate().take(dim) {
            if vi == 0.0 {
                continue;
            }
            let v_bcast = _mm256_set1_ps(vi);
            let row_ptr = rot_mat.as_ptr().add(i * padded_dim);
            let mut j = 0usize;
            while j < end16 {
                let o0 = _mm256_loadu_ps(out_ptr.add(j));
                let r0 = _mm256_loadu_ps(row_ptr.add(j));
                _mm256_storeu_ps(out_ptr.add(j), _mm256_fmadd_ps(v_bcast, r0, o0));

                let o1 = _mm256_loadu_ps(out_ptr.add(j + 8));
                let r1 = _mm256_loadu_ps(row_ptr.add(j + 8));
                _mm256_storeu_ps(out_ptr.add(j + 8), _mm256_fmadd_ps(v_bcast, r1, o1));
                j += 16;
            }
            while j < end8 {
                let o0 = _mm256_loadu_ps(out_ptr.add(j));
                let r0 = _mm256_loadu_ps(row_ptr.add(j));
                _mm256_storeu_ps(out_ptr.add(j), _mm256_fmadd_ps(v_bcast, r0, o0));
                j += 8;
            }
            while j < padded_dim {
                *out_ptr.add(j) = vi.mul_add(*row_ptr.add(j), *out_ptr.add(j));
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rotate_vec_transpose(
        rotated_vec: &[f32],
        rot_mat: &[f32],
        dim: usize,
        padded_dim: usize,
        out: &mut [f32],
    ) {
        assert!(rotated_vec.len() >= padded_dim);
        assert!(rot_mat.len() >= dim * padded_dim);
        assert!(out.len() >= dim);

        let rv_ptr = rotated_vec.as_ptr() as *const u8;
        for (i, out_slot) in out.iter_mut().enumerate().take(dim) {
            let row_ptr = rot_mat.as_ptr().add(i * padded_dim) as *const u8;
            *out_slot = crate::Core::Common::distance_utils::avx2::dot_f32_ptr(rv_ptr, row_ptr, padded_dim);
        }
    }
}

// ============================================================================
// x86_64 AVX-512 Kernels (matching RaBitQOfficial src/simd/space_excode_avx512.cpp)
// ============================================================================
#[cfg(target_arch = "x86_64")]
pub mod avx512 {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn contribute_ip512(vec: __m128i, query: *const f32, sum: &mut __m512) {
        let q = _mm512_loadu_ps(query);
        let cf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(vec));
        *sum = _mm512_fmadd_ps(q, cf, *sum);
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn ip_fx_u1(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for ip_fx_u1");
        assert!(query.len() >= dim && compact_code.len() >= dim / 8);

        let mut sum = _mm512_setzero_ps();
        let q_ptr = query.as_ptr();
        let c_ptr = compact_code.as_ptr();
        for i in (0..dim).step_by(16) {
            let mask: __mmask16 = (c_ptr.add(i / 8) as *const u16).read_unaligned().to_le();
            let q = _mm512_loadu_ps(q_ptr.add(i));
            sum = _mm512_add_ps(_mm512_maskz_mov_ps(mask, q), sum);
        }
        _mm512_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn ip_fx_u2(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u2");
        assert!(query.len() >= dim && compact_code.len() >= dim / 4);

        let mut sum = _mm512_setzero_ps();
        let mask = _mm_set1_epi8(0b0000_0011);
        let q_ptr = query.as_ptr();
        let mut c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(64) {
            let compact = _mm_loadu_si128(c_ptr as *const __m128i);
            contribute_ip512(_mm_and_si128(compact, mask), q_ptr.add(i), &mut sum);
            contribute_ip512(
                _mm_and_si128(_mm_srli_epi16(compact, 2), mask),
                q_ptr.add(i + 16),
                &mut sum,
            );
            contribute_ip512(
                _mm_and_si128(_mm_srli_epi16(compact, 4), mask),
                q_ptr.add(i + 32),
                &mut sum,
            );
            contribute_ip512(
                _mm_and_si128(_mm_srli_epi16(compact, 6), mask),
                q_ptr.add(i + 48),
                &mut sum,
            );
            c_ptr = c_ptr.add(16);
        }
        _mm512_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn ip_fx_u3(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u3");
        assert!(query.len() >= dim && compact_code.len() >= (dim * 3) / 8);

        let mut sum = _mm512_setzero_ps();
        let mask = _mm_set1_epi8(0b11);
        let top_mask = _mm_set1_epi8(0b100);
        let q_ptr = query.as_ptr();
        let mut c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(64) {
            let compact2 = _mm_loadu_si128(c_ptr as *const __m128i);
            c_ptr = c_ptr.add(16);
            let top_bit = (c_ptr as *const u64).read_unaligned().to_le();
            c_ptr = c_ptr.add(8);

            let t0 = _mm_and_si128(_mm_set_epi64x((top_bit << 1) as i64, (top_bit << 2) as i64), top_mask);
            let t1 = _mm_and_si128(_mm_set_epi64x((top_bit >> 1) as i64, top_bit as i64), top_mask);
            let t2 = _mm_and_si128(_mm_set_epi64x((top_bit >> 3) as i64, (top_bit >> 2) as i64), top_mask);
            let t3 = _mm_and_si128(_mm_set_epi64x((top_bit >> 5) as i64, (top_bit >> 4) as i64), top_mask);

            contribute_ip512(_mm_or_si128(t0, _mm_and_si128(compact2, mask)), q_ptr.add(i), &mut sum);
            contribute_ip512(
                _mm_or_si128(t1, _mm_and_si128(_mm_srli_epi16(compact2, 2), mask)),
                q_ptr.add(i + 16),
                &mut sum,
            );
            contribute_ip512(
                _mm_or_si128(t2, _mm_and_si128(_mm_srli_epi16(compact2, 4), mask)),
                q_ptr.add(i + 32),
                &mut sum,
            );
            contribute_ip512(
                _mm_or_si128(t3, _mm_and_si128(_mm_srli_epi16(compact2, 6), mask)),
                q_ptr.add(i + 48),
                &mut sum,
            );
        }
        _mm512_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn ip_fx_u4(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for ip_fx_u4");
        assert!(query.len() >= dim && compact_code.len() >= dim / 2);

        const MASK4: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        let mut sum = _mm512_setzero_ps();
        let q_ptr = query.as_ptr();
        let mut c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(16) {
            let compact = (c_ptr as *const u64).read_unaligned().to_le();
            let code0 = (compact & MASK4) as i64;
            let code1 = ((compact >> 4) & MASK4) as i64;
            let c8 = _mm_set_epi64x(code1, code0);
            contribute_ip512(c8, q_ptr.add(i), &mut sum);
            c_ptr = c_ptr.add(8);
        }
        _mm512_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn ip_fx_u5(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u5");
        assert!(query.len() >= dim && compact_code.len() >= (dim * 5) / 8);

        let mut sum = _mm512_setzero_ps();
        let mask = _mm_set1_epi8(0b1111);
        let top_mask = _mm_set1_epi8(0b1_0000);
        let q_ptr = query.as_ptr();
        let mut c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(64) {
            let c4_1 = _mm_loadu_si128(c_ptr as *const __m128i);
            let c4_2 = _mm_loadu_si128(c_ptr.add(16) as *const __m128i);
            c_ptr = c_ptr.add(32);
            let top_bit = (c_ptr as *const u64).read_unaligned().to_le();
            c_ptr = c_ptr.add(8);

            let t0 = _mm_and_si128(_mm_set_epi64x((top_bit << 3) as i64, (top_bit << 4) as i64), top_mask);
            let t1 = _mm_and_si128(_mm_set_epi64x((top_bit << 1) as i64, (top_bit << 2) as i64), top_mask);
            let t2 = _mm_and_si128(_mm_set_epi64x((top_bit >> 1) as i64, top_bit as i64), top_mask);
            let t3 = _mm_and_si128(_mm_set_epi64x((top_bit >> 3) as i64, (top_bit >> 2) as i64), top_mask);

            contribute_ip512(_mm_or_si128(t0, _mm_and_si128(c4_1, mask)), q_ptr.add(i), &mut sum);
            contribute_ip512(
                _mm_or_si128(t1, _mm_and_si128(_mm_srli_epi16(c4_1, 4), mask)),
                q_ptr.add(i + 16),
                &mut sum,
            );
            contribute_ip512(_mm_or_si128(t2, _mm_and_si128(c4_2, mask)), q_ptr.add(i + 32), &mut sum);
            contribute_ip512(
                _mm_or_si128(t3, _mm_and_si128(_mm_srli_epi16(c4_2, 4), mask)),
                q_ptr.add(i + 48),
                &mut sum,
            );
        }
        _mm512_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn ip_fx_u6(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u6");
        assert!(query.len() >= dim && compact_code.len() >= (dim * 6) / 8);

        let mut sum = _mm512_setzero_ps();
        let mask6 = _mm_set1_epi8(0b0011_1111);
        let mask2 = _mm_set1_epi8(0b1100_0000u8 as i8);
        let q_ptr = query.as_ptr();
        let mut c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(64) {
            let cpt1 = _mm_loadu_si128(c_ptr as *const __m128i);
            let cpt2 = _mm_loadu_si128(c_ptr.add(16) as *const __m128i);
            let cpt3 = _mm_loadu_si128(c_ptr.add(32) as *const __m128i);
            c_ptr = c_ptr.add(48);

            let v3 = _mm_or_si128(
                _mm_or_si128(
                    _mm_srli_epi16(_mm_and_si128(cpt1, mask2), 6),
                    _mm_srli_epi16(_mm_and_si128(cpt2, mask2), 4),
                ),
                _mm_srli_epi16(_mm_and_si128(cpt3, mask2), 2),
            );

            contribute_ip512(_mm_and_si128(cpt1, mask6), q_ptr.add(i), &mut sum);
            contribute_ip512(_mm_and_si128(cpt2, mask6), q_ptr.add(i + 16), &mut sum);
            contribute_ip512(_mm_and_si128(cpt3, mask6), q_ptr.add(i + 32), &mut sum);
            contribute_ip512(v3, q_ptr.add(i + 48), &mut sum);
        }
        _mm512_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn ip_fx_u7(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 64, 0, "dim must be a multiple of 64 for ip_fx_u7");
        assert!(query.len() >= dim && compact_code.len() >= (dim * 7) / 8);

        let mut sum = _mm512_setzero_ps();
        let mask6 = _mm_set1_epi8(0b0011_1111);
        let mask2 = _mm_set1_epi8(0b1100_0000u8 as i8);
        let top_mask = _mm_set1_epi8(0b0100_0000);
        let q_ptr = query.as_ptr();
        let mut c_ptr = compact_code.as_ptr();

        for i in (0..dim).step_by(64) {
            let cpt1 = _mm_loadu_si128(c_ptr as *const __m128i);
            let cpt2 = _mm_loadu_si128(c_ptr.add(16) as *const __m128i);
            let cpt3 = _mm_loadu_si128(c_ptr.add(32) as *const __m128i);
            c_ptr = c_ptr.add(48);
            let top_bit = (c_ptr as *const u64).read_unaligned().to_le();
            c_ptr = c_ptr.add(8);

            let v3 = _mm_or_si128(
                _mm_or_si128(
                    _mm_srli_epi16(_mm_and_si128(cpt1, mask2), 6),
                    _mm_srli_epi16(_mm_and_si128(cpt2, mask2), 4),
                ),
                _mm_srli_epi16(_mm_and_si128(cpt3, mask2), 2),
            );

            let t0 = _mm_and_si128(_mm_set_epi64x((top_bit << 5) as i64, (top_bit << 6) as i64), top_mask);
            let t1 = _mm_and_si128(_mm_set_epi64x((top_bit << 3) as i64, (top_bit << 4) as i64), top_mask);
            let t2 = _mm_and_si128(_mm_set_epi64x((top_bit << 1) as i64, (top_bit << 2) as i64), top_mask);
            let t3 = _mm_and_si128(_mm_set_epi64x((top_bit >> 1) as i64, top_bit as i64), top_mask);

            contribute_ip512(_mm_or_si128(t0, _mm_and_si128(cpt1, mask6)), q_ptr.add(i), &mut sum);
            contribute_ip512(_mm_or_si128(t1, _mm_and_si128(cpt2, mask6)), q_ptr.add(i + 16), &mut sum);
            contribute_ip512(_mm_or_si128(t2, _mm_and_si128(cpt3, mask6)), q_ptr.add(i + 32), &mut sum);
            contribute_ip512(_mm_or_si128(t3, v3), q_ptr.add(i + 48), &mut sum);
        }
        _mm512_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn ip_fx_u8(query: &[f32], code: &[u8], dim: usize) -> f32 {
        assert_eq!(dim % 16, 0, "dim must be a multiple of 16 for ip_fx_u8");
        assert!(query.len() >= dim && code.len() >= dim);

        let mut sum = _mm512_setzero_ps();
        let q_ptr = query.as_ptr();
        let c_ptr = code.as_ptr();
        for i in (0..dim).step_by(16) {
            let c8 = _mm_loadu_si128(c_ptr.add(i) as *const __m128i);
            contribute_ip512(c8, q_ptr.add(i), &mut sum);
        }
        _mm512_reduce_add_ps(sum)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn rotate_vec(
        vec: &[f32],
        rot_mat: &[f32],
        dim: usize,
        padded_dim: usize,
        out: &mut [f32],
    ) {
        assert!(vec.len() >= dim);
        assert!(rot_mat.len() >= dim * padded_dim);
        assert!(out.len() >= padded_dim);

        if padded_dim == 256 {
            let mut acc = [_mm512_setzero_ps(); 16];
            let rot_ptr = rot_mat.as_ptr();
            for (i, &vi) in vec.iter().enumerate().take(dim) {
                if vi == 0.0 {
                    continue;
                }
                let vb = _mm512_set1_ps(vi);
                let rp = rot_ptr.add(i * 256);
                acc[0] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp), acc[0]);
                acc[1] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(16)), acc[1]);
                acc[2] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(32)), acc[2]);
                acc[3] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(48)), acc[3]);
                acc[4] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(64)), acc[4]);
                acc[5] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(80)), acc[5]);
                acc[6] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(96)), acc[6]);
                acc[7] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(112)), acc[7]);
                acc[8] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(128)), acc[8]);
                acc[9] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(144)), acc[9]);
                acc[10] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(160)), acc[10]);
                acc[11] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(176)), acc[11]);
                acc[12] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(192)), acc[12]);
                acc[13] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(208)), acc[13]);
                acc[14] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(224)), acc[14]);
                acc[15] = _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(240)), acc[15]);
            }
            let op = out.as_mut_ptr();
            for (k, &v) in acc.iter().enumerate() {
                _mm512_storeu_ps(op.add(k * 16), v);
            }
            return;
        }

        out[..padded_dim].fill(0.0);
        let out_ptr = out.as_mut_ptr();
        let end32 = padded_dim & !31;
        let end16 = padded_dim & !15;
        for (i, &vi) in vec.iter().enumerate().take(dim) {
            if vi == 0.0 {
                continue;
            }
            let vb = _mm512_set1_ps(vi);
            let rp = rot_mat.as_ptr().add(i * padded_dim);
            let mut j = 0usize;
            while j < end32 {
                let o0 = _mm512_loadu_ps(out_ptr.add(j));
                let o1 = _mm512_loadu_ps(out_ptr.add(j + 16));
                _mm512_storeu_ps(out_ptr.add(j), _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(j)), o0));
                _mm512_storeu_ps(
                    out_ptr.add(j + 16),
                    _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(j + 16)), o1),
                );
                j += 32;
            }
            while j < end16 {
                let o0 = _mm512_loadu_ps(out_ptr.add(j));
                _mm512_storeu_ps(out_ptr.add(j), _mm512_fmadd_ps(vb, _mm512_loadu_ps(rp.add(j)), o0));
                j += 16;
            }
            while j < padded_dim {
                *out_ptr.add(j) = vi.mul_add(*rp.add(j), *out_ptr.add(j));
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn rotate_vec_transpose(
        rotated_vec: &[f32],
        rot_mat: &[f32],
        dim: usize,
        padded_dim: usize,
        out: &mut [f32],
    ) {
        assert!(rotated_vec.len() >= padded_dim);
        assert!(rot_mat.len() >= dim * padded_dim);
        assert!(out.len() >= dim);

        let rv_ptr = rotated_vec.as_ptr() as *const u8;
        for (i, out_slot) in out.iter_mut().enumerate().take(dim) {
            let row_ptr = rot_mat.as_ptr().add(i * padded_dim) as *const u8;
            *out_slot = crate::Core::Common::distance_utils::avx512::dot_f32_ptr(
                rv_ptr,
                row_ptr,
                padded_dim,
            );
        }
    }
}

// ============================================================================
// Public Dispatched Entry Points
// ============================================================================

/// Packs 0/1 `u8` flags into MSB-first `u64` words (`rabitqlib::pack_binary<uint64_t>`).
#[inline]
pub fn pack_binary_u64(binary_code: &[u8], compact_code: &mut [u64], padded_dim: usize) {
    scalar::pack_binary_u64(binary_code, compact_code, padded_dim);
}

/// Packs 0/1 `i32` flags into MSB-first `u64` words (`rabitqlib::pack_binary<uint64_t>`).
#[inline]
pub fn pack_binary_i32_to_u64(binary_code: &[i32], compact_code: &mut [u64], padded_dim: usize) {
    scalar::pack_binary_i32_to_u64(binary_code, compact_code, padded_dim);
}

/// Unpacks MSB-first `u64` binary words into 0/1 `u8` flags.
#[inline]
pub fn unpack_binary_u64(compact_code: &[u64], binary_code: &mut [u8], padded_dim: usize) {
    scalar::unpack_binary_u64(compact_code, binary_code, padded_dim);
}

/// Packs 0/1 `u8` flags into MSB-first `u8` bytes (`rabitqlib::pack_binary<uint8_t>`).
#[inline]
pub fn pack_binary_u8_msb(binary_code: &[u8], compact_code: &mut [u8], padded_dim: usize) {
    scalar::pack_binary_u8_msb(binary_code, compact_code, padded_dim);
}

/// Unpacks MSB-first `u8` bytes into 0/1 `u8` flags.
#[inline]
pub fn unpack_binary_u8_msb(compact_code: &[u8], binary_code: &mut [u8], padded_dim: usize) {
    scalar::unpack_binary_u8_msb(compact_code, binary_code, padded_dim);
}

/// Popcount of 1-bit `u64` code words (`rabitqlib::popcount`).
#[inline]
pub fn popcount_bin(data: &[u64], padded_dim: usize) -> u32 {
    scalar::popcount_bin(data, padded_dim)
}

/// Binary-vs-binary dot product (`rabitqlib::ip_bin_bin`).
#[inline]
pub fn ip_bin_bin(q: &[u64], d: &[u64], padded_dim: usize) -> u32 {
    scalar::ip_bin_bin(q, d, padded_dim)
}

/// Multi-bitplane binary dot product (`rabitqlib::ip_byte_bin`).
#[inline]
pub fn ip_byte_bin(q: &[u64], d: &[u64], padded_dim: usize, b_query: usize) -> u32 {
    scalar::ip_byte_bin(q, d, padded_dim, b_query)
}

/// 1-bit binary `u64` code vs `f32` query inner product (`rabitqlib::mask_ip_x0_q`).
#[inline]
pub fn mask_ip_x0_q(query: &[f32], data: &[u64], padded_dim: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        return unsafe { avx2::mask_ip_x0_q(query, data, padded_dim) };
    }
    scalar::mask_ip_x0_q(query, data, padded_dim)
}

/// Alias for `mask_ip_x0_q`: 1-bit `u64`-packed binary code vs `f32` query inner product.
#[inline]
pub fn ip_bin_f32(query: &[f32], data: &[u64], padded_dim: usize) -> f32 {
    mask_ip_x0_q(query, data, padded_dim)
}

/// Per-64-dim transposed multi-bit query vs 1-bit data inner product (`rabitqlib::ip_x0_q`).
#[inline]
pub fn ip_x0_q(
    data: &[u64],
    query: &[u64],
    delta: f32,
    vl: f32,
    padded_dim: usize,
    b_query: usize,
) -> f32 {
    scalar::ip_x0_q(data, query, delta, vl, padded_dim, b_query)
}

/// 512-bit block transposed multi-bit query vs 1-bit data inner product (`rabitqlib::warmup_ip_x0_q_512`).
#[inline]
pub fn warmup_ip_x0_q_512(
    data: &[u64],
    query: &[u64],
    delta: f32,
    vl: f32,
    padded_dim: usize,
    b_query: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        return unsafe { avx2::warmup_ip_x0_q_512(data, query, delta, vl, padded_dim, b_query) };
    }
    scalar::warmup_ip_x0_q_512(data, query, delta, vl, padded_dim, b_query)
}

/// Transposes `b_query`-bit `u16` quantized query into 64-dim bitplanes (`rabitqlib::new_transpose_bin`).
#[inline]
pub fn new_transpose_bin(q: &[u16], tq: &mut [u64], padded_dim: usize, b_query: usize) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::new_transpose_bin(q, tq, padded_dim, b_query) };
        return;
    }
    scalar::new_transpose_bin(q, tq, padded_dim, b_query);
}

/// Transposes `b_query`-bit `u8` quantized query into 512-dim macro-block bitplanes (`rabitqlib::new_transpose_bin_512`).
#[inline]
pub fn new_transpose_bin_512(q: &[u8], tq: &mut [u64], padded_dim: usize, b_query: usize) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::new_transpose_bin_512(q, tq, padded_dim, b_query) };
        return;
    }
    scalar::new_transpose_bin_512(q, tq, padded_dim, b_query);
}

/// Quantizes `f32` vector into `u8` (`rabitqlib::scalar_quantize_uint8`).
#[inline]
pub fn scalar_quantize_u8(result: &mut [u8], vec0: &[f32], dim: usize, lo: f32, delta: f32) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::scalar_quantize_u8(result, vec0, dim, lo, delta) };
        return;
    }
    scalar::scalar_quantize_u8(result, vec0, dim, lo, delta);
}

/// Quantizes `f32` vector into `u16` (`rabitqlib::scalar_quantize_uint16`).
#[inline]
pub fn scalar_quantize_u16(result: &mut [u16], vec0: &[f32], dim: usize, lo: f32, delta: f32) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::scalar_quantize_u16(result, vec0, dim, lo, delta) };
        return;
    }
    scalar::scalar_quantize_u16(result, vec0, dim, lo, delta);
}

// ----------------------------------------------------------------------------
// Dispatched Excode Packing & Unpacking (1..=8 bits)
// ----------------------------------------------------------------------------

#[inline]
pub fn packing_1bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
    scalar::packing_1bit_excode(o_raw, o_compact, dim);
}

#[inline]
pub fn packing_2bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::packing_2bit_excode(o_raw, o_compact, dim) };
        return;
    }
    scalar::packing_2bit_excode(o_raw, o_compact, dim);
}

#[inline]
pub fn packing_3bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::packing_3bit_excode(o_raw, o_compact, dim) };
        return;
    }
    scalar::packing_3bit_excode(o_raw, o_compact, dim);
}

#[inline]
pub fn packing_4bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
    scalar::packing_4bit_excode(o_raw, o_compact, dim);
}

#[inline]
pub fn packing_5bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::packing_5bit_excode(o_raw, o_compact, dim) };
        return;
    }
    scalar::packing_5bit_excode(o_raw, o_compact, dim);
}

#[inline]
pub fn packing_6bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::packing_6bit_excode(o_raw, o_compact, dim) };
        return;
    }
    scalar::packing_6bit_excode(o_raw, o_compact, dim);
}

#[inline]
pub fn packing_7bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::packing_7bit_excode(o_raw, o_compact, dim) };
        return;
    }
    scalar::packing_7bit_excode(o_raw, o_compact, dim);
}

#[inline]
pub fn packing_8bit_excode(o_raw: &[u8], o_compact: &mut [u8], dim: usize) {
    scalar::packing_8bit_excode(o_raw, o_compact, dim);
}

/// Packs `ex_bits` (1..=8) codes byte-for-byte identically to `rabitqlib::quant::rabitq_impl::ex_bits::packing_rabitqplus_code`.
#[inline]
pub fn packing_rabitqplus_code(o_raw: &[u8], o_compact: &mut [u8], dim: usize, ex_bits: usize) {
    match ex_bits {
        1 => packing_1bit_excode(o_raw, o_compact, dim),
        2 => packing_2bit_excode(o_raw, o_compact, dim),
        3 => packing_3bit_excode(o_raw, o_compact, dim),
        4 => packing_4bit_excode(o_raw, o_compact, dim),
        5 => packing_5bit_excode(o_raw, o_compact, dim),
        6 => packing_6bit_excode(o_raw, o_compact, dim),
        7 => packing_7bit_excode(o_raw, o_compact, dim),
        8 => packing_8bit_excode(o_raw, o_compact, dim),
        _ => panic!("Invalid ex_bits {ex_bits} in packing_rabitqplus_code (expected 1..=8)"),
    }
}

/// Unpacks `ex_bits` (1..=8) compact codes back to 1 byte per dimension (`SPTAG::COMMON::RaBitQQuantizer::UnpackCode`).
#[inline]
pub fn unpacking_rabitqplus_code(o_compact: &[u8], o_raw: &mut [u8], dim: usize, ex_bits: usize) {
    scalar::unpacking_rabitqplus_code(o_compact, o_raw, dim, ex_bits);
}

// ----------------------------------------------------------------------------
// Dispatched Compact Excode Inner Products (ip_fx_u1 .. ip_fx_u8)
// ----------------------------------------------------------------------------

#[inline]
pub fn ip_fx_u1(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if f.has_avx512() {
            return unsafe { avx512::ip_fx_u1(query, compact_code, dim) };
        }
        if f.has_avx2_fma() {
            return unsafe { avx2::ip_fx_u1(query, compact_code, dim) };
        }
    }
    scalar::ip_fx_u1(query, compact_code, dim)
}

#[inline]
pub fn ip_fx_u2(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if f.has_avx512() {
            return unsafe { avx512::ip_fx_u2(query, compact_code, dim) };
        }
        if f.has_avx2_fma() {
            return unsafe { avx2::ip_fx_u2(query, compact_code, dim) };
        }
    }
    scalar::ip_fx_u2(query, compact_code, dim)
}

#[inline]
pub fn ip_fx_u3(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if f.has_avx512() {
            return unsafe { avx512::ip_fx_u3(query, compact_code, dim) };
        }
        if f.has_avx2_fma() {
            return unsafe { avx2::ip_fx_u3(query, compact_code, dim) };
        }
    }
    scalar::ip_fx_u3(query, compact_code, dim)
}

#[inline]
pub fn ip_fx_u4(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if f.has_avx512() {
            return unsafe { avx512::ip_fx_u4(query, compact_code, dim) };
        }
        if f.has_avx2_fma() {
            return unsafe { avx2::ip_fx_u4(query, compact_code, dim) };
        }
    }
    scalar::ip_fx_u4(query, compact_code, dim)
}

#[inline]
pub fn ip_fx_u5(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if f.has_avx512() {
            return unsafe { avx512::ip_fx_u5(query, compact_code, dim) };
        }
        if f.has_avx2_fma() {
            return unsafe { avx2::ip_fx_u5(query, compact_code, dim) };
        }
    }
    scalar::ip_fx_u5(query, compact_code, dim)
}

#[inline]
pub fn ip_fx_u6(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if f.has_avx512() {
            return unsafe { avx512::ip_fx_u6(query, compact_code, dim) };
        }
        if f.has_avx2_fma() {
            return unsafe { avx2::ip_fx_u6(query, compact_code, dim) };
        }
    }
    scalar::ip_fx_u6(query, compact_code, dim)
}

#[inline]
pub fn ip_fx_u7(query: &[f32], compact_code: &[u8], dim: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if f.has_avx512() {
            return unsafe { avx512::ip_fx_u7(query, compact_code, dim) };
        }
        if f.has_avx2_fma() {
            return unsafe { avx2::ip_fx_u7(query, compact_code, dim) };
        }
    }
    scalar::ip_fx_u7(query, compact_code, dim)
}

#[inline]
pub fn ip_fx_u8(query: &[f32], code: &[u8], dim: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if f.has_avx512() {
            return unsafe { avx512::ip_fx_u8(query, code, dim) };
        }
        if f.has_avx2_fma() {
            return unsafe { avx2::ip_fx_u8(query, code, dim) };
        }
    }
    scalar::ip_fx_u8(query, code, dim)
}

/// Selects the compact inner-product kernel for `ex_bits` (`1..=8`, with `0` mapping to `ip_fx_u1` like `resolve_excode_ip_table`).
#[inline]
pub fn select_excode_ip_fn(ex_bits: usize) -> ExcodeIpFn {
    match ex_bits {
        0 | 1 => ip_fx_u1,
        2 => ip_fx_u2,
        3 => ip_fx_u3,
        4 => ip_fx_u4,
        5 => ip_fx_u5,
        6 => ip_fx_u6,
        7 => ip_fx_u7,
        8 => ip_fx_u8,
        _ => panic!("Invalid ex_bits {ex_bits} in select_excode_ip_fn (expected 0..=8)"),
    }
}

/// Estimates full-code L2 distance matching `rabitqlib::quant::full_est_dist`.
#[inline]
pub fn full_est_dist(
    quantized_vec: &[u8],
    query: &[f32],
    padded_dim: usize,
    bits: usize,
    f_add: f32,
    f_rescale: f32,
    g_add: f32,
    k1xsumq: f32,
) -> f32 {
    let ip_fn = select_excode_ip_fn(bits);
    let ip = ip_fn(query, quantized_vec, padded_dim);
    f_add + g_add + f_rescale * (ip + k1xsumq * (((1usize << bits) - 1) as f32))
}

// ----------------------------------------------------------------------------
// FastScan 32-Batch Helpers
// ----------------------------------------------------------------------------

/// Packs 1-bit MSB-first `u8` codes of `num` vectors into 32-vector FastScan blocks (`rabitqlib::fastscan::pack_codes`).
pub fn fastscan_pack_codes(
    padded_dim: usize,
    quantization_code: &[u8],
    num: usize,
    blocks: &mut [u8],
) {
    assert_eq!(padded_dim % 8, 0, "padded_dim must be a multiple of 8");
    let num_rd = (num + 31) & !31;
    let cols = padded_dim / 8;
    assert!(quantization_code.len() >= num * cols);
    assert!(blocks.len() >= (num_rd / FASTSCAN_BATCH_SIZE) * cols * 32);

    let mut col = [0u8; 32];
    let mut col_0 = [0u8; 32];
    let mut col_1 = [0u8; 32];
    let mut out_offset = 0usize;

    for row in (0..num_rd).step_by(FASTSCAN_BATCH_SIZE) {
        let max_k = (num - row).min(32);
        for i in 0..cols {
            col.fill(0);
            for k in 0..max_k {
                col[k] = quantization_code[(row + k) * cols + i];
            }
            for j in 0..32 {
                col_0[j] = col[j] >> 4;
                col_1[j] = col[j] & 0x0F;
            }
            let out_blk = &mut blocks[out_offset..out_offset + 32];
            for j in 0..16 {
                let p = FASTSCAN_PERM0[j];
                out_blk[j] = col_0[p] | (col_0[p + 16] << 4);
                out_blk[j + 16] = col_1[p] | (col_1[p + 16] << 4);
            }
            out_offset += 32;
        }
    }
}

/// Builds 4-dim FastScan lookup tables for `f32` queries (`rabitqlib::fastscan::pack_lut<float>`).
pub fn fastscan_pack_lut_f32(dim: usize, query: &[f32], lut: &mut [f32]) {
    assert_eq!(dim % 4, 0, "dim must be a multiple of 4");
    let num_codebook = dim >> 2;
    assert!(query.len() >= dim && lut.len() >= num_codebook * 16);

    for i in 0..num_codebook {
        let q = &query[i * 4..i * 4 + 4];
        let l = &mut lut[i * 16..i * 16 + 16];
        l[0] = 0.0;
        for j in 1usize..16 {
            let lowbit = j & j.wrapping_neg();
            l[j] = l[j - lowbit] + q[FASTSCAN_POS[j]];
        }
    }
}

/// Transfers `u16` LUT into split low/high-byte high-accuracy LUT (`rabitqlib::fastscan::transfer_lut_hacc`).
pub fn fastscan_transfer_lut_hacc(lut: &[u16], dim: usize, hc_lut: &mut [u8]) {
    assert_eq!(dim % 8, 0, "dim must be a multiple of 8");
    let num_codebook = dim >> 2;
    assert!(lut.len() >= num_codebook * 16 && hc_lut.len() >= num_codebook * 32);

    for i in 0..num_codebook {
        let base_lo = (i / 2) * 64 + (i % 2) * 16;
        let base_hi = base_lo + 32;
        let src = &lut[i * 16..(i + 1) * 16];
        for j in 0..16 {
            hc_lut[base_lo + j] = (src[j] & 0xFF) as u8;
            hc_lut[base_hi + j] = (src[j] >> 8) as u8;
        }
    }
}

/// Accumulates 32-vector FastScan LUT sums (`rabitqlib::fastscan::accumulate`).
#[inline]
pub fn fastscan_accumulate(codes: &[u8], lp_table: &[u8], result: &mut [u16], dim: usize) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::fastscan_accumulate(codes, lp_table, result, dim) };
        return;
    }
    scalar::fastscan_accumulate(codes, lp_table, result, dim);
}

/// Accumulates 32-vector high-accuracy FastScan LUT sums (`rabitqlib::fastscan::accumulate_hacc`).
#[inline]
pub fn fastscan_accumulate_hacc(codes: &[u8], hc_lut: &[u8], accu_res: &mut [i32], dim: usize) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::fastscan_accumulate_hacc(codes, hc_lut, accu_res, dim) };
        return;
    }
    scalar::fastscan_accumulate_hacc(codes, hc_lut, accu_res, dim);
}

/// Pre-permuted 15-bit (`128 * hi + lo`) query representation for register-pinned AVX-512
/// `VPMADDUBSW` batch scoring of 256D `2-bit` and `4-bit` RaBitQ global IP codewords without disk repacking.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct FastIpQuery256 {
    pub hi_planes: [[i8; 64]; 4],
    pub lo_planes: [[i8; 64]; 4],
    pub inv_scale: f32,
    pub k1_scaled: f32,
    pub neg_centroid_dot: f32,
    pub q_norm: f32,
    pub packed_bytes: usize,
    pub bits: u8,
}

impl FastIpQuery256 {
    pub fn from_adc_buffer(adc_buf: &[u8], padded_dim: usize, bits: u8) -> Option<Self> {
        if padded_dim != 256 || !matches!(bits, 2 | 4) {
            return None;
        }
        // Global IP ADC buffer layout: 256 f32s (1024B) + 2 query factors (8B) + 1 IP factor (4B) = 1036B
        if adc_buf.len() < 1036 {
            return None;
        }
        #[cfg(target_arch = "x86_64")]
        if !cpu_features().has_avx512() {
            return None;
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            return None;
        }

        let mut q_f32 = [0.0_f32; 256];
        for i in 0..256 {
            let off = i * 4;
            q_f32[i] = f32::from_le_bytes([
                adc_buf[off],
                adc_buf[off + 1],
                adc_buf[off + 2],
                adc_buf[off + 3],
            ]);
        }
        let k1xsumq = f32::from_le_bytes([
            adc_buf[1028],
            adc_buf[1029],
            adc_buf[1030],
            adc_buf[1031],
        ]);
        let centroid_dot = f32::from_le_bytes([
            adc_buf[1032],
            adc_buf[1033],
            adc_buf[1034],
            adc_buf[1035],
        ]);

        let max_abs = q_f32.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let mut hi_raw = [0i8; 256];
        let mut lo_raw = [0i8; 256];
        let inv_scale = if max_abs > 1e-30 {
            let scale = 16256.0_f32 / max_abs;
            for d in 0..256 {
                let qi = (q_f32[d] * scale).round().clamp(-16256.0, 16256.0) as i32;
                hi_raw[d] = qi.div_euclid(128) as i8;
                lo_raw[d] = qi.rem_euclid(128) as i8;
            }
            1.0_f32 / scale
        } else {
            0.0_f32
        };

        let mut hi_planes = [[0i8; 64]; 4];
        let mut lo_planes = [[0i8; 64]; 4];
        if bits == 2 {
            for sub in 0..4 {
                let blk = sub * 64;
                for lane in 0..16 {
                    hi_planes[0][sub * 16 + lane] = hi_raw[blk + lane];
                    hi_planes[1][sub * 16 + lane] = hi_raw[blk + 16 + lane];
                    hi_planes[2][sub * 16 + lane] = hi_raw[blk + 32 + lane];
                    hi_planes[3][sub * 16 + lane] = hi_raw[blk + 48 + lane];

                    lo_planes[0][sub * 16 + lane] = lo_raw[blk + lane];
                    lo_planes[1][sub * 16 + lane] = lo_raw[blk + 16 + lane];
                    lo_planes[2][sub * 16 + lane] = lo_raw[blk + 32 + lane];
                    lo_planes[3][sub * 16 + lane] = lo_raw[blk + 48 + lane];
                }
            }
        } else {
            for sub8 in 0..8 {
                let j0 = sub8 * 16;
                let j1 = 128 + sub8 * 16;
                for k in 0..8 {
                    hi_planes[0][sub8 * 8 + k] = hi_raw[j0 + k];
                    hi_planes[1][sub8 * 8 + k] = hi_raw[j0 + 8 + k];
                    hi_planes[2][sub8 * 8 + k] = hi_raw[j1 + k];
                    hi_planes[3][sub8 * 8 + k] = hi_raw[j1 + 8 + k];

                    lo_planes[0][sub8 * 8 + k] = lo_raw[j0 + k];
                    lo_planes[1][sub8 * 8 + k] = lo_raw[j0 + 8 + k];
                    lo_planes[2][sub8 * 8 + k] = lo_raw[j1 + k];
                    lo_planes[3][sub8 * 8 + k] = lo_raw[j1 + 8 + k];
                }
            }
        }

        let bit_scale = ((1u32 << bits) - 1) as f32;
        let q_norm = q_f32.iter().map(|&v| v * v).sum::<f32>().sqrt();
        Some(Self {
            hi_planes,
            lo_planes,
            inv_scale,
            k1_scaled: k1xsumq * bit_scale,
            neg_centroid_dot: -centroid_dot,
            q_norm,
            packed_bytes: (256 * (bits as usize)) / 8,
            bits,
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn score_code_avx512(&self, stored_code: &[u8]) -> f32 {
        use std::arch::x86_64::*;
        let c_ptr = stored_code.as_ptr();
        let zhi0 = _mm512_loadu_si512(self.hi_planes[0].as_ptr() as *const __m512i);
        let zhi1 = _mm512_loadu_si512(self.hi_planes[1].as_ptr() as *const __m512i);
        let zhi2 = _mm512_loadu_si512(self.hi_planes[2].as_ptr() as *const __m512i);
        let zhi3 = _mm512_loadu_si512(self.hi_planes[3].as_ptr() as *const __m512i);
        let zlo0 = _mm512_loadu_si512(self.lo_planes[0].as_ptr() as *const __m512i);
        let zlo1 = _mm512_loadu_si512(self.lo_planes[1].as_ptr() as *const __m512i);
        let zlo2 = _mm512_loadu_si512(self.lo_planes[2].as_ptr() as *const __m512i);
        let zlo3 = _mm512_loadu_si512(self.lo_planes[3].as_ptr() as *const __m512i);
        let ones16 = _mm512_set1_epi16(1);

        let (c0, c1, c2, c3) = if self.bits == 2 {
            let m03 = _mm512_set1_epi8(0x03);
            let zc = _mm512_loadu_si512(c_ptr as *const __m512i);
            (
                _mm512_and_si512(zc, m03),
                _mm512_and_si512(_mm512_srli_epi16(zc, 2), m03),
                _mm512_and_si512(_mm512_srli_epi16(zc, 4), m03),
                _mm512_and_si512(_mm512_srli_epi16(zc, 6), m03),
            )
        } else {
            let m0f = _mm512_set1_epi8(0x0F);
            let zc0 = _mm512_loadu_si512(c_ptr as *const __m512i);
            let zc1 = _mm512_loadu_si512(c_ptr.add(64) as *const __m512i);
            (
                _mm512_and_si512(zc0, m0f),
                _mm512_and_si512(_mm512_srli_epi16(zc0, 4), m0f),
                _mm512_and_si512(zc1, m0f),
                _mm512_and_si512(_mm512_srli_epi16(zc1, 4), m0f),
            )
        };

        let hi16 = _mm512_add_epi16(
            _mm512_add_epi16(
                _mm512_maddubs_epi16(c0, zhi0),
                _mm512_maddubs_epi16(c1, zhi1),
            ),
            _mm512_add_epi16(
                _mm512_maddubs_epi16(c2, zhi2),
                _mm512_maddubs_epi16(c3, zhi3),
            ),
        );
        let lo16 = _mm512_add_epi16(
            _mm512_add_epi16(
                _mm512_maddubs_epi16(c0, zlo0),
                _mm512_maddubs_epi16(c1, zlo1),
            ),
            _mm512_add_epi16(
                _mm512_maddubs_epi16(c2, zlo2),
                _mm512_maddubs_epi16(c3, zlo3),
            ),
        );
        let hi32 = _mm512_madd_epi16(hi16, ones16);
        let lo32 = _mm512_madd_epi16(lo16, ones16);
        let tot32 = _mm512_add_epi32(_mm512_slli_epi32(hi32, 7), lo32);
        let ip = (_mm512_reduce_add_epi32(tot32) as f32) * self.inv_scale;

        let pb = self.packed_bytes;
        let f_rescale = f32::from_bits((c_ptr.add(pb + 4) as *const u32).read_unaligned().to_le());
        let ip_add = f32::from_bits((c_ptr.add(pb + 20) as *const u32).read_unaligned().to_le());
        ip_add + self.neg_centroid_dot + (0.5_f32 * f_rescale) * (ip + self.k1_scaled)
    }
}

// ----------------------------------------------------------------------------
// Dispatched Orthogonal / FHT / Kac's Walk / Matrix Rotation Helpers
// ----------------------------------------------------------------------------

/// Flips IEEE-754 sign bits of `data` according to packed bitmask `flip` (`rabitqlib::simd::flip_sign`).
#[inline]
pub fn flip_sign(flip: &[u8], data: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::flip_sign(flip, data) };
        return;
    }
    scalar::flip_sign(flip, data);
}

/// Applies one Kac's walk butterfly `(x + y, x - y)` in-place (`rabitqlib::simd::kacs_walk`).
#[inline]
pub fn kacs_walk(data: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::kacs_walk(data) };
        return;
    }
    scalar::kacs_walk(data);
}

/// Scales `data` in-place by `factor` (`rabitqlib::vec_rescale`).
#[inline]
pub fn vec_rescale(data: &mut [f32], factor: f32) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::vec_rescale(data, factor) };
        return;
    }
    scalar::vec_rescale(data, factor);
}

/// In-place unnormalized Fast Walsh-Hadamard Transform for power-of-two `data.len()`.
#[inline]
pub fn fht_inplace(data: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if cpu_features().has_avx2_fma() {
        unsafe { avx2::fht_inplace(data) };
        return;
    }
    scalar::fht_inplace(data);
}

/// Matrix-vector orthogonal rotation `out = vec * rot_mat` (`vec` is `1 x dim`, `rot_mat` is row-major `dim x padded_dim`),
/// matching `rabitqlib::rotator_impl::MatrixRotator::rotate` and `SPTAG::COMMON::RaBitQQuantizer::PrepareInput`.
#[inline]
pub fn rotate_vec(vec: &[f32], rot_mat: &[f32], dim: usize, padded_dim: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if f.has_avx512() {
            unsafe { avx512::rotate_vec(vec, rot_mat, dim, padded_dim, out) };
            return;
        }
        if f.has_avx2_fma() {
            unsafe { avx2::rotate_vec(vec, rot_mat, dim, padded_dim, out) };
            return;
        }
    }
    scalar::rotate_vec(vec, rot_mat, dim, padded_dim, out);
}

/// Inverse matrix-vector orthogonal rotation `out = rotated_vec * rot_mat^T` (`rotated_vec` is `1 x padded_dim`),
/// matching `SPTAG::COMMON::RaBitQQuantizer::ReconstructVector`.
#[inline]
pub fn rotate_vec_transpose(
    rotated_vec: &[f32],
    rot_mat: &[f32],
    dim: usize,
    padded_dim: usize,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        let f = cpu_features();
        if f.has_avx512() {
            unsafe { avx512::rotate_vec_transpose(rotated_vec, rot_mat, dim, padded_dim, out) };
            return;
        }
        if f.has_avx2_fma() {
            unsafe { avx2::rotate_vec_transpose(rotated_vec, rot_mat, dim, padded_dim, out) };
            return;
        }
    }
    scalar::rotate_vec_transpose(rotated_vec, rot_mat, dim, padded_dim, out);
}

/// 4-round FHT + Kac's Walk fast orthogonal rotation (`rabitqlib::rotator_impl::FhtKacRotator::rotate`).
/// `flip_masks` must contain at least `4 * (padded_dim / 8)` bytes, `padded_dim % 64 == 0`, and `dim >= 1`.
pub fn fht_kac_rotate(
    src: &[f32],
    flip_masks: &[u8],
    dim: usize,
    padded_dim: usize,
    dst: &mut [f32],
) {
    assert!(dim > 0 && padded_dim >= dim && padded_dim % 64 == 0);
    let round_bytes = padded_dim / 8;
    assert!(src.len() >= dim && dst.len() >= padded_dim && flip_masks.len() >= 4 * round_bytes);

    let out = &mut dst[..padded_dim];
    out[..dim].copy_from_slice(&src[..dim]);
    out[dim..padded_dim].fill(0.0);

    let trunc_dim = 1usize << (usize::BITS - 1 - dim.leading_zeros());
    let fac = 1.0_f32 / (trunc_dim as f32).sqrt();

    if trunc_dim == padded_dim {
        for r in 0..4 {
            flip_sign(&flip_masks[r * round_bytes..(r + 1) * round_bytes], out);
            fht_inplace(&mut out[..trunc_dim]);
            vec_rescale(&mut out[..trunc_dim], fac);
        }
        return;
    }

    let start = padded_dim - trunc_dim;
    for r in 0..4 {
        flip_sign(&flip_masks[r * round_bytes..(r + 1) * round_bytes], out);
        if r % 2 == 0 {
            fht_inplace(&mut out[..trunc_dim]);
            vec_rescale(&mut out[..trunc_dim], fac);
        } else {
            fht_inplace(&mut out[start..start + trunc_dim]);
            vec_rescale(&mut out[start..start + trunc_dim], fac);
        }
        kacs_walk(out);
    }
    vec_rescale(out, 0.25_f32);
}
