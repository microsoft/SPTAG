use crate::Core::Common::pq_quantizer::{slice_as_elements, write_elements_to_bytes};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use crate::Core::{
    DimensionType, ErrorCode, IQuantizer, QuantizerType, SptagResult, VectorElement,
    VectorValueType,
};
use std::cmp::Ordering as CmpOrdering;
use std::collections::BinaryHeap;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};

pub const MODEL_MAGIC: u32 = 0x3246_4252; // "RBF2"
pub const LEGACY_MODEL_VERSION: u32 = 2;
pub const MODEL_VERSION: u32 = 3;
pub const LOCAL_MODEL_VERSION: u32 = 4;
pub const IP_MODEL_VERSION: u32 = 5;
pub const IP_LOCAL_MODEL_VERSION: u32 = 6;
pub const IP_COMPACT_MODEL_VERSION: u32 = 7;
pub const COMPACT_IP_FACTOR_BYTES: usize = 4; // 2 x f16: (f_rescale, ip_add)
pub const MAX_LOCAL_CENTROIDS: usize = 65536;
pub const CODE_FACTOR_COUNT: usize = 5;
pub const IP_CODE_FACTOR_COUNT: usize = 6;
pub const IP_ADD_FACTOR_INDEX: usize = 5;
pub const QUERY_FACTOR_COUNT: usize = 2;
pub const IP_QUERY_FACTOR_COUNT: usize = 1;
pub const DEFAULT_ROTATION_SEED: u64 = 0x5242_4632_5350_5447; // deterministic default seed

const MODEL_HEADER_BYTES: usize = 24;
const CONST_EPSILON: f32 = 1.9;
const TIGHT_START: [f64; 9] = [0.0, 0.15, 0.20, 0.52, 0.59, 0.71, 0.75, 0.77, 0.81];

#[derive(Debug, Clone, Copy)]
struct ModelHeader {
    magic: u32,
    version: u32,
    dimension: i32,
    padded_dimension: i32,
    bits: i32,
    normalize: u32,
}

impl ModelHeader {
    fn from_bytes(bytes: &[u8]) -> SptagResult<Self> {
        if bytes.len() < MODEL_HEADER_BYTES {
            return Err(ErrorCode::FailedParseValue);
        }
        Ok(Self {
            magic: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            version: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            dimension: i32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            padded_dimension: i32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            bits: i32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            normalize: u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
        })
    }

    fn read_from(reader: &mut dyn Read) -> SptagResult<Self> {
        let mut buf = [0u8; MODEL_HEADER_BYTES];
        reader
            .read_exact(&mut buf)
            .map_err(|_| ErrorCode::FailedParseValue)?;
        Self::from_bytes(&buf)
    }

    fn write_to(&self, writer: &mut dyn Write) -> SptagResult<()> {
        writer.write_u32::<LittleEndian>(self.magic)?;
        writer.write_u32::<LittleEndian>(self.version)?;
        writer.write_i32::<LittleEndian>(self.dimension)?;
        writer.write_i32::<LittleEndian>(self.padded_dimension)?;
        writer.write_i32::<LittleEndian>(self.bits)?;
        writer.write_u32::<LittleEndian>(self.normalize)?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct MinCandidate {
    t: f64,
    idx: usize,
}

impl PartialEq for MinCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.t.to_bits() == other.t.to_bits() && self.idx == other.idx
    }
}

impl Eq for MinCandidate {}

impl PartialOrd for MinCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinCandidate {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // Reverse ordering so BinaryHeap acts as a min-heap (matching C++ std::greater<pair<double, size_t>>).
        other
            .t
            .total_cmp(&self.t)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

#[inline]
fn sample_standard_normal_pair(rng: &mut ChaCha8Rng) -> (f64, f64) {
    // Box-Muller transform avoiding 0.0
    let u1 = loop {
        let v: f64 = rng.gen();
        if v > 1e-300 {
            break v;
        }
    };
    let u2: f64 = rng.gen();
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = std::f64::consts::TAU * u2;
    (r * theta.cos(), r * theta.sin())
}

/// Generates a deterministic Haar-distributed `n x n` row-major orthogonal matrix ($Q Q^T = I_n$)
/// via Householder QR decomposition on a seeded standard-normal matrix.
pub(crate) fn generate_orthogonal_matrix_f64(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let total = n * n;
    let mut a = vec![0.0_f64; total];
    let mut idx = 0usize;
    while idx + 1 < total {
        let (g0, g1) = sample_standard_normal_pair(&mut rng);
        a[idx] = g0;
        a[idx + 1] = g1;
        idx += 2;
    }
    if idx < total {
        let (g0, _) = sample_standard_normal_pair(&mut rng);
        a[idx] = g0;
    }

    let mut q = vec![0.0_f64; total];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }

    let mut u = vec![0.0_f64; n];
    for k in 0..n {
        let m = n - k;
        let mut norm_sq = 0.0_f64;
        for r in 0..m {
            let val = a[(k + r) * n + k];
            u[r] = val;
            norm_sq += val * val;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-15 {
            let akk = u[0];
            let sign = if akk >= 0.0 { 1.0 } else { -1.0 };
            let alpha = -sign * norm;
            u[0] -= alpha;

            let mut u_norm_sq = u[0] * u[0];
            for &ur in &u[1..m] {
                u_norm_sq += ur * ur;
            }
            let u_norm = u_norm_sq.sqrt();
            if u_norm > 1e-15 {
                let inv_u = 1.0 / u_norm;
                for ur in &mut u[..m] {
                    *ur *= inv_u;
                }

                // Apply H_k = I - 2 u u^T to trailing columns of A
                for c in (k + 1)..n {
                    let mut dot = 0.0_f64;
                    for r in 0..m {
                        dot += u[r] * a[(k + r) * n + c];
                    }
                    let two_dot = 2.0 * dot;
                    for r in 0..m {
                        a[(k + r) * n + c] -= two_dot * u[r];
                    }
                }

                // Accumulate Q <- H_k * Q (equivalent to qr.householderQ().transpose())
                for c in 0..n {
                    let mut dot = 0.0_f64;
                    for r in 0..m {
                        dot += u[r] * q[(k + r) * n + c];
                    }
                    let two_dot = 2.0 * dot;
                    for r in 0..m {
                        q[(k + r) * n + c] -= two_dot * u[r];
                    }
                }
            }

            // Canonicalize R_{k,k} > 0 for uniform Haar measure on O(n)
            if alpha < 0.0 {
                for c in 0..n {
                    q[k * n + c] = -q[k * n + c];
                }
            }
        }
    }

    q
}

fn generate_matrix_rotator(dim: usize, padded_dim: usize, seed: u64) -> Vec<f32> {
    let q_full = generate_orthogonal_matrix_f64(padded_dim, seed);
    q_full[..dim * padded_dim]
        .iter()
        .map(|&v| v as f32)
        .collect()
}

fn best_rescale_factor_f64(o_abs: &[f64], dim: usize, ex_bits: usize) -> f64 {
    const EPS: f64 = 1e-5;
    const N_ENUM: usize = 10;

    let max_o = o_abs.iter().copied().fold(0.0_f64, f64::max);
    if max_o <= 0.0 {
        return 0.0;
    }

    let max_code = (1usize << ex_bits) - 1;
    let t_end = ((max_code + N_ENUM) as f64) / max_o;
    let t_start = t_end * TIGHT_START[ex_bits];

    let mut cur_o_bar = vec![0i32; dim];
    let mut sqr_denominator = (dim as f64) * 0.25;
    let mut numerator = 0.0_f64;

    let mut next_t = BinaryHeap::with_capacity(dim);
    for i in 0..dim {
        let oa = o_abs[i];
        let cur = ((t_start * oa) + EPS) as i32;
        cur_o_bar[i] = cur;
        sqr_denominator += ((cur * cur) + cur) as f64;
        numerator += (cur as f64 + 0.5) * oa;
        if oa > 0.0 {
            next_t.push(MinCandidate {
                t: ((cur + 1) as f64) / oa,
                idx: i,
            });
        }
    }

    let mut max_ip = 0.0_f64;
    let mut best_t = 0.0_f64;

    while let Some(MinCandidate {
        t: cur_t,
        idx: update_id,
    }) = next_t.pop()
    {
        cur_o_bar[update_id] += 1;
        let update_o_bar = cur_o_bar[update_id];
        sqr_denominator += (2 * update_o_bar) as f64;
        let oa = o_abs[update_id];
        numerator += oa;

        let cur_ip = numerator / sqr_denominator.sqrt();
        if cur_ip > max_ip {
            max_ip = cur_ip;
            best_t = cur_t;
        }

        if (update_o_bar as usize) < max_code {
            let t_next = ((update_o_bar + 1) as f64) / oa;
            if t_next < t_end {
                next_t.push(MinCandidate {
                    t: t_next,
                    idx: update_id,
                });
            }
        }
    }

    best_t
}

fn faster_config_t_const(dim: usize, total_bits: usize) -> f64 {
    if total_bits <= 1 {
        return -1.0;
    }
    let ex_bits = total_bits - 1;
    const CONST_NUM: usize = 100;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut row = vec![0.0_f64; dim];
    let mut sum = 0.0_f64;

    for _ in 0..CONST_NUM {
        let mut idx = 0usize;
        let mut norm_sq = 0.0_f64;
        while idx + 1 < dim {
            let (g0, g1) = sample_standard_normal_pair(&mut rng);
            row[idx] = g0;
            row[idx + 1] = g1;
            norm_sq += g0 * g0 + g1 * g1;
            idx += 2;
        }
        if idx < dim {
            let (g0, _) = sample_standard_normal_pair(&mut rng);
            row[idx] = g0;
            norm_sq += g0 * g0;
        }
        let inv_norm = if norm_sq > 0.0 {
            1.0 / norm_sq.sqrt()
        } else {
            0.0
        };
        for v in &mut row {
            *v = (*v * inv_norm).abs();
        }
        sum += best_rescale_factor_f64(&row, dim, ex_bits);
    }

    sum / (CONST_NUM as f64)
}

#[inline]
fn euclidean_sqr_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    crate::Core::Common::compute_l2_distance(&a[..n], &b[..n])
}

#[inline]
fn l2norm_sqr_f32(a: &[f32]) -> f32 {
    let n = a.len();
    let mut lanes = [0.0_f32; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        let base = c * 8;
        for l in 0..8 {
            lanes[l] += a[base + l] * a[base + l];
        }
    }
    let mut acc = (lanes[0] + lanes[1])
        + (lanes[2] + lanes[3])
        + (lanes[4] + lanes[5])
        + (lanes[6] + lanes[7]);
    for &v in &a[(chunks * 8)..] {
        acc += v * v;
    }
    acc
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut lanes = [0.0_f32; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        let base = c * 8;
        for l in 0..8 {
            lanes[l] += a[base + l] * b[base + l];
        }
    }
    let mut acc = (lanes[0] + lanes[1])
        + (lanes[2] + lanes[3])
        + (lanes[4] + lanes[5])
        + (lanes[6] + lanes[7]);
    for i in (chunks * 8)..n {
        acc += a[i] * b[i];
    }
    acc
}

fn ex_bits_code(
    residual: &[f32],
    dim: usize,
    ex_bits: usize,
    ex_code: &mut [u8],
    t_const: f64,
) -> f32 {
    const EPS: f64 = 1e-5;
    let norm = l2norm_sqr_f32(residual).sqrt();
    let inv_norm = if norm > 0.0 { 1.0 / norm } else { 0.0 };

    let mut abs_res_f64 = vec![0.0_f64; dim];
    for i in 0..dim {
        // Match float normalized abs residual in rabitq_impl.hpp
        abs_res_f64[i] = (residual[i] * inv_norm).abs() as f64;
    }

    let t = if t_const > 0.0 {
        t_const
    } else {
        best_rescale_factor_f64(&abs_res_f64, dim, ex_bits)
    };

    let max_val = (1i32 << ex_bits) - 1;
    let mut ipnorm = 0.0_f64;
    for i in 0..dim {
        let mut c = ((t * abs_res_f64[i]) + EPS) as i32;
        if c > max_val {
            c = max_val;
        }
        ex_code[i] = c as u8;
        ipnorm += (c as f64 + 0.5) * abs_res_f64[i];
    }

    let mut ipnorm_inv = (1.0 / ipnorm) as f32;
    if !ipnorm_inv.is_normal() {
        ipnorm_inv = 1.0;
    }

    let mask = max_val as u8;
    for j in 0..dim {
        if residual[j] < 0.0 {
            ex_code[j] = (!ex_code[j]) & mask;
        }
    }

    ipnorm_inv
}

/// Packs `dim` codes (`dim % 64 == 0`) into the exact `rabitqlib::packing_rabitqplus_code` layout.
#[inline]
pub fn pack_rabitqplus_code(raw: &[u8], compact: &mut [u8], dim: usize, bits: usize) {
    debug_assert_eq!(dim % 64, 0);
    crate::Core::Common::rabitq_simd::packing_rabitqplus_code(raw, compact, dim, bits);
}

#[inline]
fn unpack_block_64(packed: &[u8], bits: usize, out: &mut [u8; 64]) {
    match bits {
        1 => {
            for (b, &byte) in packed.iter().enumerate().take(8) {
                let base = b * 8;
                for bit in 0..8 {
                    out[base + bit] = (byte >> bit) & 1;
                }
            }
        }
        2 => {
            let w = u128::from_le_bytes(packed[..16].try_into().unwrap());
            let m: u128 = 0x0303_0303_0303_0303_0303_0303_0303_0303;
            out[0..16].copy_from_slice(&(w & m).to_le_bytes());
            out[16..32].copy_from_slice(&((w >> 2) & m).to_le_bytes());
            out[32..48].copy_from_slice(&((w >> 4) & m).to_le_bytes());
            out[48..64].copy_from_slice(&((w >> 6) & m).to_le_bytes());
        }
        3 => {
            let w = u128::from_le_bytes(packed[..16].try_into().unwrap());
            let m: u128 = 0x0303_0303_0303_0303_0303_0303_0303_0303;
            out[0..16].copy_from_slice(&(w & m).to_le_bytes());
            out[16..32].copy_from_slice(&((w >> 2) & m).to_le_bytes());
            out[32..48].copy_from_slice(&((w >> 4) & m).to_le_bytes());
            out[48..64].copy_from_slice(&((w >> 6) & m).to_le_bytes());
            for b in 0..8 {
                let top = packed[16 + b];
                for g in 0..8 {
                    out[g * 8 + b] |= ((top >> g) & 1) << 2;
                }
            }
        }
        4 => {
            const MASK4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
            for group in 0..4 {
                let p_base = group * 8;
                let o_base = group * 16;
                let w = u64::from_le_bytes(packed[p_base..p_base + 8].try_into().unwrap());
                out[o_base..o_base + 8].copy_from_slice(&(w & MASK4).to_le_bytes());
                out[o_base + 8..o_base + 16].copy_from_slice(&((w >> 4) & MASK4).to_le_bytes());
            }
        }
        5 => {
            for lane in 0..16 {
                let p0 = packed[lane];
                let p1 = packed[16 + lane];
                out[lane] = p0 & 0xF;
                out[16 + lane] = (p0 >> 4) & 0xF;
                out[32 + lane] = p1 & 0xF;
                out[48 + lane] = (p1 >> 4) & 0xF;
            }
            for b in 0..8 {
                let top = packed[32 + b];
                for g in 0..8 {
                    out[g * 8 + b] |= ((top >> g) & 1) << 4;
                }
            }
        }
        6 => {
            for lane in 0..16 {
                let p0 = packed[lane];
                let p1 = packed[16 + lane];
                let p2 = packed[32 + lane];
                out[lane] = p0 & 0x3F;
                out[16 + lane] = p1 & 0x3F;
                out[32 + lane] = p2 & 0x3F;
                out[48 + lane] = ((p0 >> 6) & 0x3)
                    | (((p1 >> 6) & 0x3) << 2)
                    | (((p2 >> 6) & 0x3) << 4);
            }
        }
        7 => {
            for lane in 0..16 {
                let p0 = packed[lane];
                let p1 = packed[16 + lane];
                let p2 = packed[32 + lane];
                out[lane] = p0 & 0x3F;
                out[16 + lane] = p1 & 0x3F;
                out[32 + lane] = p2 & 0x3F;
                out[48 + lane] = ((p0 >> 6) & 0x3)
                    | (((p1 >> 6) & 0x3) << 2)
                    | (((p2 >> 6) & 0x3) << 4);
            }
            for b in 0..8 {
                let top = packed[48 + b];
                for g in 0..8 {
                    out[g * 8 + b] |= ((top >> g) & 1) << 6;
                }
            }
        }
        8 => {
            out.copy_from_slice(&packed[..64]);
        }
        _ => unreachable!("bits validated in 1..=8"),
    }
}

/// Unpacks `dim` (`dim % 64 == 0`) codes from `packed` into `output`.
pub fn unpack_rabitqplus_code(packed: &[u8], output: &mut [u8], dim: usize, bits: usize) {
    debug_assert_eq!(dim % 64, 0);
    if bits == 8 {
        output[..dim].copy_from_slice(&packed[..dim]);
        return;
    }
    let bytes_per_block = 8 * bits; // 64 * bits / 8
    let mut blk = [0u8; 64];
    for (block_idx, out_chunk) in output[..dim].as_chunks_mut::<64>().0.iter_mut().enumerate() {
        let p_slice = &packed[block_idx * bytes_per_block..(block_idx + 1) * bytes_per_block];
        unpack_block_64(p_slice, bits, &mut blk);
        *out_chunk = blk;
    }
}

/// Computes `<query, unpacked(compact_code)>` matching `rabitqlib::select_excode_ipfunc(bits)`
/// via runtime-dispatched AVX-512 / AVX2+FMA / scalar kernels.
#[inline]
pub fn excode_ip(query: &[f32], compact_code: &[u8], dim: usize, bits: usize) -> f32 {
    debug_assert_eq!(dim % 64, 0);
    let ip_fn = crate::Core::Common::select_excode_ip_fn(bits);
    ip_fn(query, compact_code, dim)
}

/// Global and Local-Residual RaBitQ Quantizer matching `SPTAG::COMMON::RaBitQQuantizer` (v2–v6).
pub struct RaBitQQuantizer {
    code_factor_count: usize,
    dimension: DimensionType,
    padded_dimension: DimensionType,
    bits: u8,
    normalize: bool,
    compact_ip: bool,
    compact_rescale_unit: f32,
    compact_ip_add_unit: f32,
    enable_adc: AtomicBool,
    t_const: f64,
    centroid: Vec<f32>,
    rotation: Vec<f32>,
    local_centroids: Vec<f32>,
    trained: bool,
}

impl Default for RaBitQQuantizer {
    fn default() -> Self {
        Self {
            code_factor_count: IP_CODE_FACTOR_COUNT,
            dimension: 0,
            padded_dimension: 0,
            bits: 0,
            normalize: false,
            compact_ip: false,
            compact_rescale_unit: 1.0,
            compact_ip_add_unit: 1.0,
            enable_adc: AtomicBool::new(false),
            t_const: -1.0,
            centroid: Vec::new(),
            rotation: Vec::new(),
            local_centroids: Vec::new(),
            trained: false,
        }
    }
}

impl RaBitQQuantizer {
    pub fn new(dimension: DimensionType, bits: u8, normalize: bool) -> SptagResult<Self> {
        let mut q = Self::default();
        q.initialize(dimension, bits, normalize)?;
        Ok(q)
    }

    fn initialize(&mut self, dimension: DimensionType, bits: u8, normalize: bool) -> SptagResult<()> {
        if dimension <= 0 || !(1..=8).contains(&bits) {
            return Err(ErrorCode::FailedParseValue);
        }
        let padded = (dimension as usize).div_ceil(64) * 64;
        if padded > i32::MAX as usize {
            return Err(ErrorCode::MemoryOverFlow);
        }

        self.dimension = dimension;
        self.padded_dimension = padded as DimensionType;
        self.bits = bits;
        self.normalize = normalize;
        self.compact_ip = false;
        self.compact_rescale_unit = 1.0;
        self.compact_ip_add_unit = 1.0;
        self.enable_adc.store(false, Ordering::Release);
        self.code_factor_count = IP_CODE_FACTOR_COUNT;
        self.centroid = vec![0.0_f32; padded];
        self.rotation.clear();
        self.local_centroids.clear();
        self.t_const = faster_config_t_const(padded, bits as usize);
        self.trained = false;
        Ok(())
    }

    #[inline]
    pub fn has_ip_factor(&self) -> bool {
        self.code_factor_count == IP_CODE_FACTOR_COUNT
    }

    #[inline]
    pub fn dimension(&self) -> DimensionType {
        self.dimension
    }

    #[inline]
    pub fn padded_dimension(&self) -> DimensionType {
        self.padded_dimension
    }

    #[inline]
    pub fn bits(&self) -> u8 {
        self.bits
    }

    #[inline]
    pub fn normalize(&self) -> bool {
        self.normalize
    }

    #[inline]
    pub fn local_centroid_count(&self) -> usize {
        let p = self.padded_dimension as usize;
        self.local_centroids.len().checked_div(p).unwrap_or(0)
    }

    #[inline]
    pub fn set_compact_ip(&mut self, compact: bool) {
        self.compact_ip = compact;
    }

    #[inline]
    fn is_active_compact_ip(&self) -> bool {
        self.compact_ip
            && self.has_ip_factor()
            && !self.rotation.is_empty()
            && self.local_centroids.is_empty()
    }

    #[inline]
    pub fn is_compact_ip(&self) -> bool {
        self.is_active_compact_ip()
    }

    #[inline]
    pub fn model_version(&self) -> u32 {
        if !self.local_centroids.is_empty() {
            if self.has_ip_factor() {
                IP_LOCAL_MODEL_VERSION
            } else {
                LOCAL_MODEL_VERSION
            }
        } else if self.rotation.is_empty() {
            LEGACY_MODEL_VERSION
        } else if self.has_ip_factor() {
            if self.is_active_compact_ip() {
                IP_COMPACT_MODEL_VERSION
            } else {
                IP_MODEL_VERSION
            }
        } else {
            MODEL_VERSION
        }
    }

    #[inline]
    pub fn centroid(&self) -> &[f32] {
        &self.centroid
    }

    #[inline]
    pub fn rotation(&self) -> &[f32] {
        &self.rotation
    }

    #[inline]
    pub fn local_centroids(&self) -> &[f32] {
        &self.local_centroids
    }

    #[inline]
    pub fn ready(&self) -> bool {
        let d = self.dimension as usize;
        let p = self.padded_dimension as usize;
        self.dimension > 0
            && (1..=8).contains(&self.bits)
            && self.padded_dimension >= self.dimension
            && p.is_multiple_of(64)
            && self.centroid.len() == p
            && (self.rotation.is_empty() || self.rotation.len() == d * p)
            && (self.local_centroids.is_empty()
                || (!self.rotation.is_empty()
                    && self.local_centroids.len().is_multiple_of(p)
                    && self.local_centroid_count() <= MAX_LOCAL_CENTROIDS))
    }

    #[inline]
    pub fn packed_code_bytes(&self) -> usize {
        (self.padded_dimension as usize) * (self.bits as usize) / 8
    }

    #[inline]
    pub fn code_bytes(&self) -> usize {
        if self.is_active_compact_ip() {
            self.packed_code_bytes() + COMPACT_IP_FACTOR_BYTES
        } else {
            self.packed_code_bytes()
                + self.code_factor_count * std::mem::size_of::<f32>()
                + if self.local_centroids.is_empty() {
                    0
                } else {
                    std::mem::size_of::<u32>()
                }
        }
    }

    /// Trains an IP-capable v5 rotated global RaBitQ model using the default deterministic seed.
    pub fn train(&mut self, vectors: &[f32], num_vectors: usize) -> SptagResult<()> {
        self.train_with_seed(vectors, num_vectors, DEFAULT_ROTATION_SEED)
    }

    /// Trains an IP-capable v5 rotated global RaBitQ model with a caller-specified RNG seed.
    pub fn train_with_seed(
        &mut self,
        vectors: &[f32],
        num_vectors: usize,
        seed: u64,
    ) -> SptagResult<()> {
        let d = self.dimension as usize;
        let p = self.padded_dimension as usize;
        if !self.ready() || num_vectors == 0 || vectors.len() != num_vectors * d {
            return Err(ErrorCode::FailedParseValue);
        }

        self.code_factor_count = IP_CODE_FACTOR_COUNT;
        self.local_centroids.clear();
        self.t_const = faster_config_t_const(p, self.bits as usize);
        self.rotation = generate_matrix_rotator(d, p, seed);

        let mut accumulator = vec![0.0_f64; p];
        let mut prepared = vec![0.0_f32; p];
        for i in 0..num_vectors {
            let vec_slice = &vectors[i * d..(i + 1) * d];
            self.prepare_input(vec_slice, &mut prepared);
            for j in 0..p {
                accumulator[j] += prepared[j] as f64;
            }
        }

        let inv_count = 1.0 / (num_vectors as f64);
        for (dst, &acc) in self.centroid.iter_mut().zip(accumulator.iter()) {
            *dst = (acc * inv_count) as f32;
        }

        // Compute adaptive scale units so compact v7 `2×f16` factors remain O(1) across arbitrary FP32 magnitudes.
        let mut sum_res_sqr = 0.0_f64;
        for i in 0..num_vectors {
            let vec_slice = &vectors[i * d..(i + 1) * d];
            self.prepare_input(vec_slice, &mut prepared);
            for j in 0..p {
                let diff = (prepared[j] as f64) - (self.centroid[j] as f64);
                sum_res_sqr += diff * diff;
            }
        }
        let rms_res = (sum_res_sqr * inv_count).sqrt();
        let p_sqrt = (p as f64).sqrt().max(1.0);
        let c_norm = self
            .centroid
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let res_u = rms_res / p_sqrt;
        self.compact_rescale_unit = if res_u.is_finite() && res_u > 0.0 {
            (res_u as f32).clamp(1e-30_f32, 1e30_f32)
        } else {
            1.0
        };
        let add_u = c_norm * res_u;
        self.compact_ip_add_unit = if add_u.is_finite() && add_u > 0.0 {
            (add_u as f32).clamp(1e-30_f32, 1e30_f32)
        } else {
            1.0
        };

        self.trained = true;
        Ok(())
    }

    /// Trains a legacy v2 identity-transform global centroid model (no rotation matrix, 5-factor code).
    pub fn train_v2_identity(&mut self, vectors: &[f32], num_vectors: usize) -> SptagResult<()> {
        let d = self.dimension as usize;
        let p = self.padded_dimension as usize;
        if !self.ready() || num_vectors == 0 || vectors.len() != num_vectors * d {
            return Err(ErrorCode::FailedParseValue);
        }

        self.code_factor_count = CODE_FACTOR_COUNT;
        self.compact_ip = false;
        self.local_centroids.clear();
        self.rotation.clear();
        self.t_const = faster_config_t_const(p, self.bits as usize);

        let mut accumulator = vec![0.0_f64; p];
        let mut prepared = vec![0.0_f32; p];
        for i in 0..num_vectors {
            let vec_slice = &vectors[i * d..(i + 1) * d];
            self.prepare_input(vec_slice, &mut prepared);
            for j in 0..p {
                accumulator[j] += prepared[j] as f64;
            }
        }

        let inv_count = 1.0 / (num_vectors as f64);
        for (dst, &acc) in self.centroid.iter_mut().zip(accumulator.iter()) {
            *dst = (acc * inv_count) as f32;
        }
        self.trained = true;
        Ok(())
    }

    /// Configures v4/v6 local residual quantization centers (`1..=65536` `f32` centroids of matching dimension).
    /// Requires an already-trained rotated model (`version >= 3`) and enables per-vector optimal scaling.
    pub fn set_local_centroids(
        &mut self,
        centroids: &[f32],
        num_centroids: usize,
    ) -> SptagResult<()> {
        let d = self.dimension as usize;
        let p = self.padded_dimension as usize;
        let ip_extra = if self.has_ip_factor() {
            (IP_QUERY_FACTOR_COUNT as u64) + (num_centroids as u64)
        } else {
            0
        };
        let query_floats =
            (p as u64) + (QUERY_FACTOR_COUNT as u64) + (num_centroids as u64) + ip_extra;
        let max_query_floats = (i32::MAX as u64) / (std::mem::size_of::<f32>() as u64);

        if !self.ready()
            || !self.trained
            || self.rotation.is_empty()
            || num_centroids == 0
            || num_centroids > MAX_LOCAL_CENTROIDS
            || query_floats > max_query_floats
            || centroids.len() != num_centroids * d
        {
            return Err(ErrorCode::FailedParseValue);
        }

        let mut rotated_centers = Vec::with_capacity(num_centroids * p);
        let mut prepared = vec![0.0_f32; p];
        for i in 0..num_centroids {
            let src = &centroids[i * d..(i + 1) * d];
            if !src.iter().all(|v| v.is_finite()) {
                return Err(ErrorCode::FailedParseValue);
            }
            self.prepare_input(src, &mut prepared);
            if !prepared.iter().all(|v| v.is_finite()) {
                return Err(ErrorCode::FailedParseValue);
            }
            rotated_centers.extend_from_slice(&prepared);
        }

        self.local_centroids = rotated_centers;
        self.compact_ip = false;
        self.t_const = -1.0; // Enable per-vector optimal residual scaling
        Ok(())
    }

    /// Clones this trained model (retaining centroid, rotation, and local centroids) at a new bit width `1..=8`.
    pub fn clone_with_bits(&self, bits: u8) -> SptagResult<Self> {
        if !self.ready() || !self.trained || !(1..=8).contains(&bits) {
            return Err(ErrorCode::FailedParseValue);
        }
        let mut cloned = Self::new(self.dimension, bits, self.normalize)?;
        cloned.code_factor_count = self.code_factor_count;
        cloned.centroid = self.centroid.clone();
        cloned.rotation = self.rotation.clone();
        cloned.local_centroids = self.local_centroids.clone();
        cloned.compact_ip = self.compact_ip;
        cloned.compact_rescale_unit = self.compact_rescale_unit;
        cloned.compact_ip_add_unit = self.compact_ip_add_unit;
        if !cloned.local_centroids.is_empty() {
            cloned.t_const = -1.0;
        }
        cloned.trained = true;
        Ok(cloned)
    }

    fn load_header(&mut self, header: &ModelHeader) -> SptagResult<()> {
        if header.magic != MODEL_MAGIC
            || !(LEGACY_MODEL_VERSION..=IP_COMPACT_MODEL_VERSION).contains(&header.version)
            || header.dimension <= 0
            || header.padded_dimension < header.dimension
            || header.padded_dimension % 64 != 0
            || !(1..=8).contains(&header.bits)
        {
            return Err(ErrorCode::FailedParseValue);
        }

        self.initialize(header.dimension, header.bits as u8, header.normalize != 0)?;
        self.code_factor_count = if header.version >= IP_MODEL_VERSION {
            IP_CODE_FACTOR_COUNT
        } else {
            CODE_FACTOR_COUNT
        };
        self.compact_ip = header.version == IP_COMPACT_MODEL_VERSION;
        if self.padded_dimension != header.padded_dimension {
            return Err(ErrorCode::FailedParseValue);
        }
        if header.version != LEGACY_MODEL_VERSION {
            let rot_len = (self.dimension as usize)
                .checked_mul(self.padded_dimension as usize)
                .ok_or(ErrorCode::MemoryOverFlow)?;
            self.rotation = vec![0.0_f32; rot_len];
        }
        Ok(())
    }

    fn init_local_centroids_storage(&mut self, count: u32) -> SptagResult<()> {
        let c = count as usize;
        let p = self.padded_dimension as usize;
        let ip_extra = if self.has_ip_factor() {
            (IP_QUERY_FACTOR_COUNT as u64) + (c as u64)
        } else {
            0
        };
        let query_floats = (p as u64) + (QUERY_FACTOR_COUNT as u64) + (c as u64) + ip_extra;
        let max_query_floats = (i32::MAX as u64) / (std::mem::size_of::<f32>() as u64);
        if c == 0 || c > MAX_LOCAL_CENTROIDS || query_floats > max_query_floats {
            return Err(ErrorCode::FailedParseValue);
        }
        let total = c.checked_mul(p).ok_or(ErrorCode::MemoryOverFlow)?;
        self.local_centroids = vec![0.0_f32; total];
        self.t_const = -1.0;
        Ok(())
    }

    /// Loads the RaBitQ model body after the 2-byte `QuantizerType` + `VectorValueType` prefix.
    pub fn load_body_from_reader(reader: &mut dyn Read) -> SptagResult<Self> {
        let mut q = Self::default();
        let header = ModelHeader::read_from(reader)?;
        q.load_header(&header)?;

        reader
            .read_exact(bytemuck::cast_slice_mut(&mut q.centroid))
            .map_err(|_| ErrorCode::FailedParseValue)?;
        if !q.centroid.iter().all(|v| v.is_finite()) {
            return Err(ErrorCode::FailedParseValue);
        }

        if !q.rotation.is_empty() {
            reader
                .read_exact(bytemuck::cast_slice_mut(&mut q.rotation))
                .map_err(|_| ErrorCode::FailedParseValue)?;
            if !q.rotation.iter().all(|v| v.is_finite()) {
                return Err(ErrorCode::FailedParseValue);
            }
        }

        if header.version == LOCAL_MODEL_VERSION || header.version == IP_LOCAL_MODEL_VERSION {
            let count = reader
                .read_u32::<LittleEndian>()
                .map_err(|_| ErrorCode::FailedParseValue)?;
            q.init_local_centroids_storage(count)?;
            reader
                .read_exact(bytemuck::cast_slice_mut(&mut q.local_centroids))
                .map_err(|_| ErrorCode::FailedParseValue)?;
            if !q.local_centroids.iter().all(|v| v.is_finite()) {
                return Err(ErrorCode::FailedParseValue);
            }
        } else if header.version == IP_COMPACT_MODEL_VERSION {
            let res_u = reader
                .read_f32::<LittleEndian>()
                .map_err(|_| ErrorCode::FailedParseValue)?;
            let add_u = reader
                .read_f32::<LittleEndian>()
                .map_err(|_| ErrorCode::FailedParseValue)?;
            if !res_u.is_finite() || res_u <= 0.0 || !add_u.is_finite() || add_u <= 0.0 {
                return Err(ErrorCode::FailedParseValue);
            }
            q.compact_rescale_unit = res_u;
            q.compact_ip_add_unit = add_u;
        }

        q.trained = true;
        Ok(q)
    }

    /// Loads the RaBitQ model body from a byte slice (after the 2-byte prefix), returning `(Self, bytes_read)`.
    pub fn load_body_from_bytes(bytes: &[u8]) -> SptagResult<(Self, usize)> {
        let mut q = Self::default();
        let header = ModelHeader::from_bytes(bytes)?;
        q.load_header(&header)?;

        let mut cursor = MODEL_HEADER_BYTES;
        let centroid_bytes = q.centroid.len() * std::mem::size_of::<f32>();
        if bytes.len() < cursor + centroid_bytes {
            return Err(ErrorCode::FailedParseValue);
        }
        bytemuck::cast_slice_mut::<f32, u8>(&mut q.centroid)
            .copy_from_slice(&bytes[cursor..cursor + centroid_bytes]);
        if !q.centroid.iter().all(|v| v.is_finite()) {
            return Err(ErrorCode::FailedParseValue);
        }
        cursor += centroid_bytes;

        if !q.rotation.is_empty() {
            let rot_bytes = q.rotation.len() * std::mem::size_of::<f32>();
            if bytes.len() < cursor + rot_bytes {
                return Err(ErrorCode::FailedParseValue);
            }
            bytemuck::cast_slice_mut::<f32, u8>(&mut q.rotation)
                .copy_from_slice(&bytes[cursor..cursor + rot_bytes]);
            if !q.rotation.iter().all(|v| v.is_finite()) {
                return Err(ErrorCode::FailedParseValue);
            }
            cursor += rot_bytes;
        }

        if header.version == LOCAL_MODEL_VERSION || header.version == IP_LOCAL_MODEL_VERSION {
            if bytes.len() < cursor + 4 {
                return Err(ErrorCode::FailedParseValue);
            }
            let count = u32::from_le_bytes([
                bytes[cursor],
                bytes[cursor + 1],
                bytes[cursor + 2],
                bytes[cursor + 3],
            ]);
            cursor += 4;
            q.init_local_centroids_storage(count)?;
            let lc_bytes = q.local_centroids.len() * std::mem::size_of::<f32>();
            if bytes.len() < cursor + lc_bytes {
                return Err(ErrorCode::FailedParseValue);
            }
            bytemuck::cast_slice_mut::<f32, u8>(&mut q.local_centroids)
                .copy_from_slice(&bytes[cursor..cursor + lc_bytes]);
            if !q.local_centroids.iter().all(|v| v.is_finite()) {
                return Err(ErrorCode::FailedParseValue);
            }
            cursor += lc_bytes;
        } else if header.version == IP_COMPACT_MODEL_VERSION {
            if bytes.len() < cursor + 8 {
                return Err(ErrorCode::FailedParseValue);
            }
            let res_u = f32::from_le_bytes([
                bytes[cursor],
                bytes[cursor + 1],
                bytes[cursor + 2],
                bytes[cursor + 3],
            ]);
            let add_u = f32::from_le_bytes([
                bytes[cursor + 4],
                bytes[cursor + 5],
                bytes[cursor + 6],
                bytes[cursor + 7],
            ]);
            if !res_u.is_finite() || res_u <= 0.0 || !add_u.is_finite() || add_u <= 0.0 {
                return Err(ErrorCode::FailedParseValue);
            }
            q.compact_rescale_unit = res_u;
            q.compact_ip_add_unit = add_u;
            cursor += 8;
        }

        q.trained = true;
        Ok((q, cursor))
    }

    #[inline]
    fn centroid_id(&self, code: &[u8]) -> usize {
        if self.local_centroids.is_empty() {
            return 0;
        }
        let off = self.packed_code_bytes() + self.code_factor_count * std::mem::size_of::<f32>();
        let id = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]])
            as usize;
        let count = self.local_centroid_count();
        assert!(
            id < count,
            "Invalid local RaBitQ centroid ID: {id} >= {count}"
        );
        id
    }

    #[inline]
    fn centroid_for_id(&self, id: usize) -> &[f32] {
        if self.local_centroids.is_empty() {
            &self.centroid
        } else {
            let p = self.padded_dimension as usize;
            &self.local_centroids[id * p..(id + 1) * p]
        }
    }

    fn prepare_input(&self, input: &[f32], output: &mut [f32]) {
        let d = self.dimension as usize;
        let p = self.padded_dimension as usize;
        output[..p].fill(0.0);

        if self.normalize {
            let mut norm_sq = 0.0_f64;
            for &v in &input[..d] {
                let fv = v as f64;
                norm_sq += fv * fv;
            }
            if norm_sq > 0.0 {
                let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
                for i in 0..d {
                    output[i] = input[i] * inv_norm;
                }
            } else {
                output[..d].copy_from_slice(&input[..d]);
            }
        } else {
            output[..d].copy_from_slice(&input[..d]);
        }

        if !self.rotation.is_empty() {
            let mut rotated = [0.0_f32; 1024];
            if p <= rotated.len() {
                crate::Core::Common::rotate_vec(&output[..d], &self.rotation, d, p, &mut rotated[..p]);
                output[..p].copy_from_slice(&rotated[..p]);
            } else {
                let mut rot_heap = vec![0.0_f32; p];
                crate::Core::Common::rotate_vec(&output[..d], &self.rotation, d, p, &mut rot_heap);
                output[..p].copy_from_slice(&rot_heap);
            }
        }
    }

    #[inline]
    fn read_code_factors(&self, code: &[u8]) -> (f32, f32, f32, f32, f32) {
        let base = self.packed_code_bytes();
        if self.is_active_compact_ip() {
            let f_rescale = self.compact_rescale_unit
                * crate::Core::Common::f16_to_f32(u16::from_le_bytes([code[base], code[base + 1]]));
            let ex_bits = (self.bits as usize).saturating_sub(1);
            let cb = -(((1usize << ex_bits) as f32) - 0.5_f32);
            let delta = -0.5_f32 * f_rescale;
            let lower_value = delta * cb;
            return (0.0, f_rescale, 0.0, delta, lower_value);
        }
        let f_add = f32::from_le_bytes([code[base], code[base + 1], code[base + 2], code[base + 3]]);
        let f_rescale = f32::from_le_bytes([
            code[base + 4],
            code[base + 5],
            code[base + 6],
            code[base + 7],
        ]);
        let f_error = f32::from_le_bytes([
            code[base + 8],
            code[base + 9],
            code[base + 10],
            code[base + 11],
        ]);
        let delta = f32::from_le_bytes([
            code[base + 12],
            code[base + 13],
            code[base + 14],
            code[base + 15],
        ]);
        let lower_value = f32::from_le_bytes([
            code[base + 16],
            code[base + 17],
            code[base + 18],
            code[base + 19],
        ]);
        (f_add, f_rescale, f_error, delta, lower_value)
    }

    #[inline]
    fn read_distance_factors(&self, code: &[u8]) -> (f32, f32) {
        let base = self.packed_code_bytes();
        let f_add = f32::from_le_bytes([code[base], code[base + 1], code[base + 2], code[base + 3]]);
        let f_rescale = f32::from_le_bytes([
            code[base + 4],
            code[base + 5],
            code[base + 6],
            code[base + 7],
        ]);
        (f_add, f_rescale)
    }

    /// Reconstructs `p_code` in the internal (rotated if v3/v4/v5/v6, identity-padded if v2) `padded_dim` space.
    fn decode_padded_with_scratch(&self, code: &[u8], unpacked: &mut [u8], out: &mut [f32]) {
        let d = self.dimension as usize;
        let p = self.padded_dimension as usize;
        let (_, _, _, delta, lower_value) = self.read_code_factors(code);
        let center = self.centroid_for_id(self.centroid_id(code));

        unpack_rabitqplus_code(code, &mut unpacked[..p], p, self.bits as usize);

        for ((dst, &u), &c) in out[..p]
            .iter_mut()
            .zip(unpacked[..p].iter())
            .zip(center[..p].iter())
        {
            *dst = (u as f32) * delta + lower_value + c;
        }
        if self.rotation.is_empty() && d < p {
            out[d..p].fill(0.0);
        }
    }

    #[inline]
    pub fn adc_buffer_bytes(&self) -> usize {
        let p = self.padded_dimension as usize;
        let local_count = self.local_centroid_count();
        let ip_extra = if self.has_ip_factor() {
            IP_QUERY_FACTOR_COUNT + local_count
        } else {
            0
        };
        std::mem::size_of::<f32>() * (p + QUERY_FACTOR_COUNT + local_count + ip_extra)
    }

    fn write_adc_buffer_from_prepared(&self, prepared: &[f32], vec_out: &mut [u8]) {
        let p = self.padded_dimension as usize;
        let local_count = self.local_centroid_count();
        let expected_bytes = self.adc_buffer_bytes();
        assert!(
            vec_out.len() >= expected_bytes,
            "RaBitQ ADC vec_out buffer too small"
        );
        let query_bytes = p * std::mem::size_of::<f32>();
        write_elements_to_bytes(&prepared[..p], &mut vec_out[..query_bytes]);

        let g_add = euclidean_sqr_f32(&prepared[..p], &self.centroid);
        let sum_q: f32 = prepared[..p].iter().sum();
        let k1xsumq = -0.5_f32 * sum_q;

        vec_out[query_bytes..query_bytes + 4].copy_from_slice(&g_add.to_le_bytes());
        vec_out[query_bytes + 4..query_bytes + 8].copy_from_slice(&k1xsumq.to_le_bytes());

        let dot_base = query_bytes + (QUERY_FACTOR_COUNT + local_count) * 4;
        if self.has_ip_factor() {
            let centroid_dot = dot_f32(&prepared[..p], &self.centroid);
            vec_out[dot_base..dot_base + 4].copy_from_slice(&centroid_dot.to_le_bytes());
        }

        for id in 0..local_count {
            let c_vec = self.centroid_for_id(id);
            let local_norm = euclidean_sqr_f32(&prepared[..p], c_vec);
            let off = query_bytes + (QUERY_FACTOR_COUNT + id) * 4;
            vec_out[off..off + 4].copy_from_slice(&local_norm.to_le_bytes());
            if self.has_ip_factor() {
                let local_dot = dot_f32(&prepared[..p], c_vec);
                let d_off = dot_base + (IP_QUERY_FACTOR_COUNT + id) * 4;
                vec_out[d_off..d_off + 4].copy_from_slice(&local_dot.to_le_bytes());
            }
        }
    }

    fn decode_padded(&self, code: &[u8], out: &mut [f32]) {
        let p = self.padded_dimension as usize;
        if p <= 1024 {
            let mut unpacked = [0u8; 1024];
            self.decode_padded_with_scratch(code, &mut unpacked[..p], out);
        } else {
            let mut unpacked = vec![0u8; p];
            self.decode_padded_with_scratch(code, &mut unpacked, out);
        }
    }

    fn compute_l2_distance(&self, p_x: &[u8], p_y: &[u8], adc: bool) -> f32 {
        assert!(
            !self.is_active_compact_ip(),
            "Compact IP RaBitQ v7 models omit f_add and do not support L2 distance"
        );
        let p = self.padded_dimension as usize;
        let bits = self.bits as usize;
        let code_len = self.code_bytes();
        assert!(p_y.len() >= code_len, "RaBitQ candidate code too short");

        let y_centroid_id = self.centroid_id(p_y);
        let (f_add, f_rescale) = self.read_distance_factors(p_y);
        let packed_y = &p_y[..self.packed_code_bytes()];
        let bit_scale = ((1u32 << bits) - 1) as f32;

        if !adc {
            assert!(p_x.len() >= code_len, "RaBitQ SDC query code too short");
            if p <= 1024 {
                let mut unpacked = [0u8; 1024];
                let mut reconstructed_query = [0.0_f32; 1024];
                let rq = &mut reconstructed_query[..p];
                self.decode_padded_with_scratch(p_x, &mut unpacked[..p], rq);
                let g_add = euclidean_sqr_f32(rq, self.centroid_for_id(y_centroid_id));
                let sum_q: f32 = rq.iter().sum();
                let k1xsumq = -0.5_f32 * sum_q;
                let ip = excode_ip(rq, packed_y, p, bits);
                f_add + g_add + f_rescale * (ip + k1xsumq * bit_scale)
            } else {
                let mut reconstructed_query = vec![0.0_f32; p];
                self.decode_padded(p_x, &mut reconstructed_query);
                let g_add =
                    euclidean_sqr_f32(&reconstructed_query, self.centroid_for_id(y_centroid_id));
                let sum_q: f32 = reconstructed_query.iter().sum();
                let k1xsumq = -0.5_f32 * sum_q;
                let ip = excode_ip(&reconstructed_query, packed_y, p, bits);
                f_add + g_add + f_rescale * (ip + k1xsumq * bit_scale)
            }
        } else {
            let expected_adc_bytes =
                (p + QUERY_FACTOR_COUNT + self.local_centroid_count()) * std::mem::size_of::<f32>();
            assert!(
                p_x.len() >= expected_adc_bytes,
                "RaBitQ ADC query buffer too short"
            );
            let query_floats = slice_as_elements::<f32>(p_x, p);
            let factors_off = p * std::mem::size_of::<f32>();
            let k1xsumq = f32::from_le_bytes([
                p_x[factors_off + 4],
                p_x[factors_off + 5],
                p_x[factors_off + 6],
                p_x[factors_off + 7],
            ]);
            let g_add_off = if self.local_centroids.is_empty() {
                factors_off
            } else {
                factors_off + (QUERY_FACTOR_COUNT + y_centroid_id) * std::mem::size_of::<f32>()
            };
            let g_add = f32::from_le_bytes([
                p_x[g_add_off],
                p_x[g_add_off + 1],
                p_x[g_add_off + 2],
                p_x[g_add_off + 3],
            ]);
            let ip = excode_ip(&query_floats, packed_y, p, bits);
            f_add + g_add + f_rescale * (ip + k1xsumq * bit_scale)
        }
    }

    fn compute_inner_product_distance(&self, p_x: &[u8], p_y: &[u8], adc: bool) -> f32 {
        assert!(
            self.has_ip_factor(),
            "Legacy RaBitQ models have five-factor codes and do not support InnerProduct distance"
        );
        let p = self.padded_dimension as usize;
        let bits = self.bits as usize;
        let code_len = self.code_bytes();
        assert!(p_y.len() >= code_len, "RaBitQ candidate code too short");

        let y_centroid_id = self.centroid_id(p_y);
        let pb = self.packed_code_bytes();
        let is_compact = self.is_active_compact_ip();
        let (f_rescale, ip_add_delta_or_full) = if is_compact {
            (
                self.compact_rescale_unit
                    * crate::Core::Common::f16_to_f32(u16::from_le_bytes([p_y[pb], p_y[pb + 1]])),
                self.compact_ip_add_unit
                    * crate::Core::Common::f16_to_f32(u16::from_le_bytes([
                        p_y[pb + 2],
                        p_y[pb + 3],
                    ])),
            )
        } else {
            let (_, fr) = self.read_distance_factors(p_y);
            let ip_add_off = pb + IP_ADD_FACTOR_INDEX * std::mem::size_of::<f32>();
            let ia = f32::from_le_bytes([
                p_y[ip_add_off],
                p_y[ip_add_off + 1],
                p_y[ip_add_off + 2],
                p_y[ip_add_off + 3],
            ]);
            (fr, ia)
        };
        let packed_y = &p_y[..pb];
        let bit_scale = ((1u32 << bits) - 1) as f32;

        if !adc {
            assert!(p_x.len() >= code_len, "RaBitQ SDC query code too short");
            if p <= 1024 {
                let mut unpacked = [0u8; 1024];
                let mut reconstructed_query = [0.0_f32; 1024];
                let rq = &mut reconstructed_query[..p];
                self.decode_padded_with_scratch(p_x, &mut unpacked[..p], rq);
                let centroid_dot = dot_f32(rq, self.centroid_for_id(y_centroid_id));
                let sum_q: f32 = rq.iter().sum();
                let k1xsumq = -0.5_f32 * sum_q;
                let ip = excode_ip(rq, packed_y, p, bits);
                let core = (ip_add_delta_or_full - centroid_dot)
                    + (0.5_f32 * f_rescale) * (ip + k1xsumq * bit_scale);
                if is_compact { 1.0_f32 + core } else { core }
            } else {
                let mut reconstructed_query = vec![0.0_f32; p];
                self.decode_padded(p_x, &mut reconstructed_query);
                let centroid_dot =
                    dot_f32(&reconstructed_query, self.centroid_for_id(y_centroid_id));
                let sum_q: f32 = reconstructed_query.iter().sum();
                let k1xsumq = -0.5_f32 * sum_q;
                let ip = excode_ip(&reconstructed_query, packed_y, p, bits);
                let core = (ip_add_delta_or_full - centroid_dot)
                    + (0.5_f32 * f_rescale) * (ip + k1xsumq * bit_scale);
                if is_compact { 1.0_f32 + core } else { core }
            }
        } else {
            let local_count = self.local_centroid_count();
            let expected_adc_bytes = (p
                + QUERY_FACTOR_COUNT
                + local_count
                + IP_QUERY_FACTOR_COUNT
                + local_count)
                * std::mem::size_of::<f32>();
            assert!(
                p_x.len() >= expected_adc_bytes,
                "RaBitQ ADC query buffer too short"
            );
            let query_floats = slice_as_elements::<f32>(p_x, p);
            let factors_off = p * std::mem::size_of::<f32>();
            let k1xsumq = f32::from_le_bytes([
                p_x[factors_off + 4],
                p_x[factors_off + 5],
                p_x[factors_off + 6],
                p_x[factors_off + 7],
            ]);
            let dot_factor_idx = QUERY_FACTOR_COUNT
                + local_count
                + if local_count == 0 {
                    0
                } else {
                    IP_QUERY_FACTOR_COUNT + y_centroid_id
                };
            let dot_off = factors_off + dot_factor_idx * std::mem::size_of::<f32>();
            let centroid_dot = f32::from_le_bytes([
                p_x[dot_off],
                p_x[dot_off + 1],
                p_x[dot_off + 2],
                p_x[dot_off + 3],
            ]);
            let ip = excode_ip(&query_floats, packed_y, p, bits);
            let core = (ip_add_delta_or_full - centroid_dot)
                + (0.5_f32 * f_rescale) * (ip + k1xsumq * bit_scale);
            if is_compact { 1.0_f32 + core } else { core }
        }
    }
}

impl IQuantizer for RaBitQQuantizer {
    #[inline]
    fn l2_distance_sdc(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        self.compute_l2_distance(p_x, p_y, false)
    }

    #[inline]
    fn l2_distance(&self, p_query_or_code: &[u8], p_stored_code: &[u8]) -> f32 {
        let use_adc =
            self.get_enable_adc() || p_query_or_code.len() == self.adc_buffer_bytes();
        self.compute_l2_distance(p_query_or_code, p_stored_code, use_adc)
    }

    #[inline]
    fn cosine_distance_sdc(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        self.compute_inner_product_distance(p_x, p_y, false)
    }

    #[inline]
    fn cosine_distance(&self, p_query_or_code: &[u8], p_stored_code: &[u8]) -> f32 {
        let use_adc =
            self.get_enable_adc() || p_query_or_code.len() == self.adc_buffer_bytes();
        self.compute_inner_product_distance(p_query_or_code, p_stored_code, use_adc)
    }

    fn quantize_vector(&self, raw_vec: &[u8], vec_out: &mut [u8], adc: bool) {
        let d = self.dimension as usize;
        let p = self.padded_dimension as usize;
        let bits = self.bits as usize;
        assert!(
            raw_vec.len() >= d * std::mem::size_of::<f32>(),
            "RaBitQ raw_vec buffer too small"
        );
        let raw_floats = slice_as_elements::<f32>(raw_vec, d);

        let mut prepared_stack = [0.0_f32; 1024];
        let mut prepared_heap: Vec<f32>;
        let prepared: &mut [f32] = if p <= 1024 {
            &mut prepared_stack[..p]
        } else {
            prepared_heap = vec![0.0_f32; p];
            &mut prepared_heap[..p]
        };
        self.prepare_input(&raw_floats, prepared);

        if adc && self.get_enable_adc() {
            self.write_adc_buffer_from_prepared(prepared, vec_out);
            return;
        }

        let code_len = self.code_bytes();
        assert!(
            vec_out.len() >= code_len,
            "RaBitQ code vec_out buffer too small"
        );
        vec_out[..code_len].fill(0);

        let mut centroid_id = 0u32;
        let local_count = self.local_centroid_count();
        if local_count > 0 {
            let mut best_dist = f32::INFINITY;
            for id in 0..local_count {
                let current = euclidean_sqr_f32(&prepared, self.centroid_for_id(id));
                if current < best_dist {
                    best_dist = current;
                    centroid_id = id as u32;
                }
            }
        }

        let centroid = self.centroid_for_id(centroid_id as usize);
        let zero_residual = prepared.iter().zip(centroid.iter()).all(|(&a, &b)| a == b);

        let mut f_add = 0.0_f32;
        let mut f_rescale = 0.0_f32;
        let mut f_error = 0.0_f32;
        let mut delta = 0.0_f32;
        let mut lower_value = 0.0_f32;
        let mut compact_delta_ip_add_f64 = 0.0_f64;

        if !zero_residual {
            let ex_bits = bits - 1;
            let mut residual = vec![0.0_f32; p];
            let mut binary_code = vec![0u8; p];
            for i in 0..p {
                let r = prepared[i] - centroid[i];
                residual[i] = r;
                binary_code[i] = u8::from(r > 0.0);
            }

            let mut total_code = vec![0u8; p];
            let ipnorm_inv = if ex_bits > 0 {
                ex_bits_code(&residual, p, ex_bits, &mut total_code, self.t_const)
            } else {
                1.0_f32
            };

            let mut ex_code_only = Vec::new();
            if ex_bits > 0 {
                ex_code_only = total_code.clone();
            }

            for i in 0..p {
                total_code[i] += binary_code[i] << ex_bits;
            }

            // Scalar reconstruction factors (RECONSTRUCTION mode in rabitq_scalar_impl)
            let cb = -(((1usize << ex_bits) as f32) - 0.5_f32);
            let mut u_cb = vec![0.0_f32; p];
            for i in 0..p {
                u_cb[i] = (total_code[i] as f32) + cb;
            }

            let l2_sqr = l2norm_sqr_f32(&residual);
            let norm_data = l2_sqr.sqrt();
            let norm_quan = l2norm_sqr_f32(&u_cb).sqrt();
            let cos_sim = if norm_data * norm_quan > 0.0 {
                dot_f32(&residual, &u_cb) / (norm_data * norm_quan)
            } else {
                0.0
            };
            delta = if norm_quan > 0.0 {
                (norm_data / norm_quan) * cos_sim
            } else {
                0.0
            };
            lower_value = delta * cb;

            // Distance estimator factors (one_bit_code_with_factor for 1-bit; ex_bits_code_with_factor for >= 2-bit)
            let mut xu_cb = vec![0.0_f32; p];
            if bits == 1 {
                for i in 0..p {
                    xu_cb[i] = (binary_code[i] as f32) - 0.5_f32;
                }
            } else {
                for i in 0..p {
                    let sign_ge = i32::from(residual[i] >= 0.0) << ex_bits;
                    let tc = (ex_code_only[i] as i32) + sign_ge;
                    xu_cb[i] = (tc as f32) + cb;
                }
            }

            let mut ip_resi_xucb = dot_f32(&residual, &xu_cb);
            let ip_cent_xucb = dot_f32(centroid, &xu_cb);
            if ip_resi_xucb == 0.0 {
                ip_resi_xucb = f32::INFINITY;
            }

            let err_inner = (((l2_sqr * l2norm_sqr_f32(&xu_cb)) / (ip_resi_xucb * ip_resi_xucb))
                - 1.0)
                .max(0.0)
                / ((p - 1) as f32);
            let tmp_error = norm_data * CONST_EPSILON * err_inner.sqrt();

            f_add = l2_sqr + (2.0 * l2_sqr * ip_cent_xucb / ip_resi_xucb);
            f_rescale = if bits == 1 {
                -2.0 * l2_sqr / ip_resi_xucb
            } else {
                ipnorm_inv * -2.0 * norm_data
            };
            f_error = 2.0 * tmp_error;

            if self.is_active_compact_ip() {
                let l2_sqr_f64: f64 = residual.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let ip_resi_f64: f64 = residual
                    .iter()
                    .zip(xu_cb.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let ip_cent_f64: f64 = centroid
                    .iter()
                    .zip(xu_cb.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let dot_rc_f64: f64 = residual
                    .iter()
                    .zip(centroid.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                if ip_resi_f64 != 0.0 && l2_sqr_f64 > 0.0 {
                    let norm_r_f64 = l2_sqr_f64.sqrt();
                    f_rescale = if bits == 1 {
                        (-2.0_f64 * l2_sqr_f64 / ip_resi_f64) as f32
                    } else {
                        ((ipnorm_inv as f64) * -2.0_f64 * norm_r_f64) as f32
                    };
                    compact_delta_ip_add_f64 =
                        l2_sqr_f64 * (ip_cent_f64 / ip_resi_f64) - dot_rc_f64;
                }
            }

            let packed_bytes = self.packed_code_bytes();
            pack_rabitqplus_code(&total_code, &mut vec_out[..packed_bytes], p, bits);
        }

        let factors_off = self.packed_code_bytes();
        if self.is_active_compact_ip() {
            let norm_res = ((f_rescale as f64) / (self.compact_rescale_unit as f64))
                .clamp(-65504.0, 65504.0) as f32;
            let norm_add = (compact_delta_ip_add_f64 / (self.compact_ip_add_unit as f64))
                .clamp(-65504.0, 65504.0) as f32;
            let h_res = crate::Core::Common::f32_to_f16(norm_res);
            let h_add = crate::Core::Common::f32_to_f16(norm_add);
            vec_out[factors_off..factors_off + 2].copy_from_slice(&h_res.to_le_bytes());
            vec_out[factors_off + 2..factors_off + 4].copy_from_slice(&h_add.to_le_bytes());
            return;
        }

        vec_out[factors_off..factors_off + 4].copy_from_slice(&f_add.to_le_bytes());
        vec_out[factors_off + 4..factors_off + 8].copy_from_slice(&f_rescale.to_le_bytes());
        vec_out[factors_off + 8..factors_off + 12].copy_from_slice(&f_error.to_le_bytes());
        vec_out[factors_off + 12..factors_off + 16].copy_from_slice(&delta.to_le_bytes());
        vec_out[factors_off + 16..factors_off + 20].copy_from_slice(&lower_value.to_le_bytes());

        if self.has_ip_factor() {
            let mut residual = vec![0.0_f32; p];
            for i in 0..p {
                residual[i] = prepared[i] - centroid[i];
            }
            let ip_add = 1.0_f32 - dot_f32(&residual, centroid)
                + 0.5_f32 * (f_add - l2norm_sqr_f32(&residual));
            let ip_off = factors_off + IP_ADD_FACTOR_INDEX * 4;
            vec_out[ip_off..ip_off + 4].copy_from_slice(&ip_add.to_le_bytes());
        }

        if local_count > 0 {
            let cid_off = factors_off + self.code_factor_count * std::mem::size_of::<f32>();
            vec_out[cid_off..cid_off + 4].copy_from_slice(&centroid_id.to_le_bytes());
        }
    }

    #[inline]
    fn quantize_size(&self) -> usize {
        if self.get_enable_adc() {
            self.adc_buffer_bytes()
        } else {
            self.code_bytes()
        }
    }

    #[inline]
    fn is_valid_query_target_len(&self, len: usize) -> bool {
        len == self.quantize_size() || len == self.adc_buffer_bytes()
    }

    fn prepare_stored_code_query(&self, stored_code: &[u8]) -> Option<Vec<u8>> {
        if stored_code.len() < self.code_bytes() {
            return None;
        }
        let d = self.dimension as usize;
        let p = self.padded_dimension as usize;
        let mut adc_out = vec![0u8; self.adc_buffer_bytes()];

        if d == p && !self.normalize {
            // Exact orthogonal rotation (`R^T * R = I_d`) without re-normalization:
            // `decode_padded(stored_code)` already produces the exact rotated query vector!
            if p <= 1024 {
                let mut rq = [0.0_f32; 1024];
                self.decode_padded(stored_code, &mut rq[..p]);
                self.write_adc_buffer_from_prepared(&rq[..p], &mut adc_out);
            } else {
                let mut rq = vec![0.0_f32; p];
                self.decode_padded(stored_code, &mut rq);
                self.write_adc_buffer_from_prepared(&rq, &mut adc_out);
            }
        } else {
            // General fallback for non-64-multiple `d < p` or `normalize == true`:
            // execute `reconstruct_vector` + `prepare_input` / `quantize_vector` ONCE per search
            // instead of re-decoding on all 8,192 graph candidates!
            let mut rec_bytes = vec![0u8; self.reconstruct_size()];
            self.reconstruct_vector(stored_code, &mut rec_bytes);
            if self.get_enable_adc() {
                let rec_floats = slice_as_elements::<f32>(&rec_bytes, d);
                let mut prepared = vec![0.0_f32; p];
                self.prepare_input(&rec_floats, &mut prepared);
                self.write_adc_buffer_from_prepared(&prepared, &mut adc_out);
            } else {
                let mut re_code = vec![0u8; self.code_bytes()];
                self.quantize_vector(&rec_bytes, &mut re_code, false);
                let mut rq = vec![0.0_f32; p];
                self.decode_padded(&re_code, &mut rq);
                self.write_adc_buffer_from_prepared(&rq, &mut adc_out);
            }
        }
        Some(adc_out)
    }

    fn reconstruct_vector(&self, qvec: &[u8], vec_out: &mut [u8]) {
        let d = self.dimension as usize;
        let p = self.padded_dimension as usize;
        assert!(
            qvec.len() >= self.code_bytes()
                && vec_out.len() >= d * std::mem::size_of::<f32>(),
            "RaBitQ reconstruct_vector buffer too small"
        );

        let mut decoded_stack = [0.0_f32; 1024];
        let mut decoded_heap: Vec<f32>;
        let decoded: &mut [f32] = if p <= 1024 {
            &mut decoded_stack[..p]
        } else {
            decoded_heap = vec![0.0_f32; p];
            &mut decoded_heap[..p]
        };
        self.decode_padded(qvec, decoded);

        if self.rotation.is_empty() {
            write_elements_to_bytes(&decoded[..d], vec_out);
        } else if d <= 1024 {
            let mut out_stack = [0.0_f32; 1024];
            crate::Core::Common::rotate_vec_transpose(
                decoded,
                &self.rotation,
                d,
                p,
                &mut out_stack[..d],
            );
            write_elements_to_bytes(&out_stack[..d], vec_out);
        } else {
            let mut out_f32 = vec![0.0_f32; d];
            crate::Core::Common::rotate_vec_transpose(decoded, &self.rotation, d, p, &mut out_f32);
            write_elements_to_bytes(&out_f32, vec_out);
        }
    }

    #[inline]
    fn reconstruct_size(&self) -> usize {
        std::mem::size_of::<f32>() * (self.dimension as usize)
    }

    #[inline]
    fn reconstruct_dim(&self) -> DimensionType {
        self.dimension
    }

    #[inline]
    fn num_subvectors(&self) -> DimensionType {
        self.code_bytes() as DimensionType
    }

    #[inline]
    fn buffer_size(&self) -> u64 {
        let prefix = std::mem::size_of::<QuantizerType>()
            + std::mem::size_of::<VectorValueType>()
            + MODEL_HEADER_BYTES;
        let floats_bytes = (self.centroid.len() + self.rotation.len() + self.local_centroids.len())
            * std::mem::size_of::<f32>();
        let count_bytes = if !self.local_centroids.is_empty() {
            std::mem::size_of::<u32>()
        } else if self.is_active_compact_ip() {
            2 * std::mem::size_of::<f32>()
        } else {
            0
        };
        (prefix + floats_bytes + count_bytes) as u64
    }

    fn save_quantizer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        if !self.ready() || !self.trained {
            return Err(ErrorCode::Fail);
        }

        writer.write_u8(QuantizerType::RaBitQQuantizer as u8)?;
        writer.write_u8(VectorValueType::Float as u8)?;

        let header = ModelHeader {
            magic: MODEL_MAGIC,
            version: self.model_version(),
            dimension: self.dimension,
            padded_dimension: self.padded_dimension,
            bits: self.bits as i32,
            normalize: u32::from(self.normalize),
        };
        header.write_to(writer)?;
        writer.write_all(bytemuck::cast_slice(&self.centroid))?;

        if !self.rotation.is_empty() {
            writer.write_all(bytemuck::cast_slice(&self.rotation))?;
        }

        if !self.local_centroids.is_empty() {
            let count = self.local_centroid_count() as u32;
            writer.write_u32::<LittleEndian>(count)?;
            writer.write_all(bytemuck::cast_slice(&self.local_centroids))?;
        } else if self.is_active_compact_ip() {
            writer.write_f32::<LittleEndian>(self.compact_rescale_unit)?;
            writer.write_f32::<LittleEndian>(self.compact_ip_add_unit)?;
        }

        Ok(())
    }

    #[inline]
    fn get_enable_adc(&self) -> bool {
        self.enable_adc.load(Ordering::Acquire)
    }

    #[inline]
    fn set_enable_adc(&self, enable_adc: bool) {
        self.enable_adc.store(enable_adc, Ordering::Release);
    }

    #[inline]
    fn quantizer_type(&self) -> QuantizerType {
        QuantizerType::RaBitQQuantizer
    }

    #[inline]
    fn reconstruct_type(&self) -> VectorValueType {
        VectorValueType::Float
    }

    #[inline]
    fn get_base(&self) -> i32 {
        f32::base_value()
    }

    #[inline]
    fn trained(&self) -> bool {
        self.trained
    }

    #[inline]
    fn rabitq_global_ip_adc_params(&self) -> Option<(usize, u8, Option<(f32, f32)>)> {
        if self.has_ip_factor() && self.local_centroid_count() == 0 && self.get_enable_adc() {
            let compact = if self.is_active_compact_ip() {
                Some((self.compact_rescale_unit, self.compact_ip_add_unit))
            } else {
                None
            };
            Some((self.padded_dimension as usize, self.bits, compact))
        } else {
            None
        }
    }

    #[inline]
    fn is_compact_ip(&self) -> bool {
        self.is_active_compact_ip()
    }
}
