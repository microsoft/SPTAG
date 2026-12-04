use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use crate::Core::{
    DimensionType, DistCalcMethod, ErrorCode, IQuantizer, QuantizerType, SptagResult,
    VectorElement, VectorValueType,
};
use crate::Core::Common::{compute_distance, compute_l2_distance};
use std::borrow::Cow;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};

#[inline]
fn decode_dist_calc_method(raw: u8) -> SptagResult<DistCalcMethod> {
    match raw {
        0 => Ok(DistCalcMethod::L2),
        1 => Ok(DistCalcMethod::Cosine),
        2 => Ok(DistCalcMethod::InnerProduct),
        _ => Err(ErrorCode::FailedParseValue),
    }
}

#[inline]
pub(crate) fn slice_as_elements<T: VectorElement>(bytes: &[u8], count: usize) -> Cow<'_, [T]> {
    let byte_len = count * std::mem::size_of::<T>();
    let sub = &bytes[..byte_len];
    if let Ok(aligned) = bytemuck::try_cast_slice::<u8, T>(sub) {
        Cow::Borrowed(aligned)
    } else {
        let elem_size = std::mem::size_of::<T>();
        let mut owned = Vec::with_capacity(count);
        for chunk in sub.chunks_exact(elem_size) {
            owned.push(bytemuck::pod_read_unaligned::<T>(chunk));
        }
        Cow::Owned(owned)
    }
}

#[inline]
pub(crate) fn write_elements_to_bytes<T: VectorElement>(elems: &[T], out: &mut [u8]) {
    let raw = bytemuck::cast_slice::<T, u8>(elems);
    out[..raw.len()].copy_from_slice(raw);
}

#[inline(always)]
fn read_f32_le_at(bytes: &[u8], float_idx: usize) -> f32 {
    let off = float_idx * 4;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline(always)]
fn write_f32_le_at(bytes: &mut [u8], float_idx: usize, val: f32) {
    let off = float_idx * 4;
    bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

/// Product Quantizer matching `SPTAG::COMMON::PQQuantizer<T>`.
pub struct PQQuantizer<T: VectorElement> {
    num_subvectors: DimensionType,
    ks_per_subvector: usize,
    dim_per_subvector: DimensionType,
    block_size: usize,
    enable_adc: AtomicBool,
    dist_calc_method: DistCalcMethod,
    codebooks: Vec<T>,
    distance_tables: Vec<f32>,
}

impl<T: VectorElement> PQQuantizer<T> {
    pub fn new(
        num_subvectors: DimensionType,
        ks_per_subvector: usize,
        dim_per_subvector: DimensionType,
        enable_adc: bool,
        codebooks: Vec<T>,
    ) -> SptagResult<Self> {
        Self::new_with_dist(
            num_subvectors,
            ks_per_subvector,
            dim_per_subvector,
            enable_adc,
            codebooks,
            DistCalcMethod::L2,
        )
    }

    pub fn new_with_dist(
        num_subvectors: DimensionType,
        ks_per_subvector: usize,
        dim_per_subvector: DimensionType,
        enable_adc: bool,
        codebooks: Vec<T>,
        dist_calc_method: DistCalcMethod,
    ) -> SptagResult<Self> {
        if num_subvectors <= 0
            || ks_per_subvector == 0
            || ks_per_subvector > 256
            || dim_per_subvector <= 0
        {
            return Err(ErrorCode::FailedParseValue);
        }

        let m = num_subvectors as usize;
        let d_sub = dim_per_subvector as usize;
        let expected_cb_len = m
            .checked_mul(ks_per_subvector)
            .and_then(|v| v.checked_mul(d_sub))
            .ok_or(ErrorCode::MemoryOverFlow)?;

        if codebooks.len() != expected_cb_len {
            return Err(ErrorCode::DimensionSizeMismatch);
        }

        let block_size = ks_per_subvector
            .checked_mul(ks_per_subvector)
            .ok_or(ErrorCode::MemoryOverFlow)?;
        let table_len = m
            .checked_mul(block_size)
            .ok_or(ErrorCode::MemoryOverFlow)?;

        let mut quantizer = Self {
            num_subvectors,
            ks_per_subvector,
            dim_per_subvector,
            block_size,
            enable_adc: AtomicBool::new(enable_adc),
            dist_calc_method,
            codebooks,
            distance_tables: vec![0.0_f32; table_len],
        };
        quantizer.initialize_distance_tables();
        Ok(quantizer)
    }

    fn initialize_distance_tables(&mut self) {
        let m = self.num_subvectors as usize;
        let ks = self.ks_per_subvector;
        let d_sub = self.dim_per_subvector as usize;
        let blk = self.block_size;
        let base_sq = (T::base_value() as f32) * (T::base_value() as f32);

        for i in 0..m {
            let cb_base = i * ks * d_sub;
            let tbl_base = i * blk;
            if self.dist_calc_method == DistCalcMethod::L2 {
                for j in 0..ks {
                    let row_j = &self.codebooks[cb_base + j * d_sub..cb_base + (j + 1) * d_sub];
                    self.distance_tables[tbl_base + j * ks + j] = 0.0;
                    for k in (j + 1)..ks {
                        let row_k =
                            &self.codebooks[cb_base + k * d_sub..cb_base + (k + 1) * d_sub];
                        let dist = compute_l2_distance(row_j, row_k);
                        self.distance_tables[tbl_base + j * ks + k] = dist;
                        self.distance_tables[tbl_base + k * ks + j] = dist;
                    }
                }
            } else {
                for j in 0..ks {
                    let row_j = &self.codebooks[cb_base + j * d_sub..cb_base + (j + 1) * d_sub];
                    for k in j..ks {
                        let row_k =
                            &self.codebooks[cb_base + k * d_sub..cb_base + (k + 1) * d_sub];
                        let val =
                            base_sq - compute_distance(row_j, row_k, self.dist_calc_method);
                        self.distance_tables[tbl_base + j * ks + k] = val;
                        self.distance_tables[tbl_base + k * ks + j] = val;
                    }
                }
            }
        }
    }

    #[inline]
    fn dist_index_calc(&self, i: usize, j: usize, k: usize) -> usize {
        self.block_size * i + j * self.ks_per_subvector + k
    }

    #[inline]
    pub fn ks_per_subvector(&self) -> usize {
        self.ks_per_subvector
    }

    #[inline]
    pub fn dim_per_subvector(&self) -> DimensionType {
        self.dim_per_subvector
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn codebooks(&self) -> &[T] {
        &self.codebooks
    }

    #[inline]
    pub fn l2_distance_tables(&self) -> &[f32] {
        &self.distance_tables
    }

    #[inline]
    pub fn dist_calc_method(&self) -> DistCalcMethod {
        self.dist_calc_method
    }

    /// Writes the inner PQ body (without the 2-byte `QuantizerType` + `VectorValueType` prefix).
    pub(crate) fn save_body(&self, writer: &mut dyn Write) -> SptagResult<()> {
        writer.write_i32::<LittleEndian>(self.num_subvectors)?;
        writer.write_i32::<LittleEndian>(self.ks_per_subvector as i32)?;
        writer.write_i32::<LittleEndian>(self.dim_per_subvector)?;
        writer.write_all(bytemuck::cast_slice(&self.codebooks))?;
        writer.write_u8(self.dist_calc_method as u8)?;
        Ok(())
    }

    /// Loads the PQ body after the 2-byte `QuantizerType` + `VectorValueType` prefix has been read.
    pub fn load_body_from_reader(reader: &mut dyn Read) -> SptagResult<Self> {
        let num_subvectors = reader.read_i32::<LittleEndian>()?;
        let ks_raw = reader.read_i32::<LittleEndian>()?;
        let dim_per_subvector = reader.read_i32::<LittleEndian>()?;

        if num_subvectors <= 0 || ks_raw <= 0 || ks_raw > 256 || dim_per_subvector <= 0 {
            return Err(ErrorCode::FailedParseValue);
        }

        let ks = ks_raw as usize;
        let total_elems = (num_subvectors as usize)
            .checked_mul(ks)
            .and_then(|v| v.checked_mul(dim_per_subvector as usize))
            .ok_or(ErrorCode::MemoryOverFlow)?;

        let mut codebooks = vec![T::zeroed(); total_elems];
        reader.read_exact(bytemuck::cast_slice_mut(&mut codebooks))?;
        let dist_raw = reader.read_u8()?;
        let dist_calc_method = decode_dist_calc_method(dist_raw)?;

        Self::new_with_dist(
            num_subvectors,
            ks,
            dim_per_subvector,
            false,
            codebooks,
            dist_calc_method,
        )
    }

    /// Loads the PQ body from a byte slice (after the 2-byte header) and returns `(Self, bytes_read)`.
    pub fn load_body_from_bytes(bytes: &[u8]) -> SptagResult<(Self, usize)> {
        const HEADER_BYTES: usize = 12; // i32 + i32 + i32
        if bytes.len() < HEADER_BYTES {
            return Err(ErrorCode::FailedParseValue);
        }

        let num_subvectors = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let ks_raw = i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let dim_per_subvector = i32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);

        if num_subvectors <= 0 || ks_raw <= 0 || ks_raw > 256 || dim_per_subvector <= 0 {
            return Err(ErrorCode::FailedParseValue);
        }

        let ks = ks_raw as usize;
        let total_elems = (num_subvectors as usize)
            .checked_mul(ks)
            .and_then(|v| v.checked_mul(dim_per_subvector as usize))
            .ok_or(ErrorCode::MemoryOverFlow)?;
        let cb_bytes = total_elems
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(ErrorCode::MemoryOverFlow)?;
        let cb_end = HEADER_BYTES
            .checked_add(cb_bytes)
            .ok_or(ErrorCode::MemoryOverFlow)?;
        let total_bytes = cb_end
            .checked_add(std::mem::size_of::<DistCalcMethod>())
            .ok_or(ErrorCode::MemoryOverFlow)?;

        if bytes.len() < total_bytes {
            return Err(ErrorCode::FailedParseValue);
        }

        let mut codebooks = vec![T::zeroed(); total_elems];
        bytemuck::cast_slice_mut::<T, u8>(&mut codebooks)
            .copy_from_slice(&bytes[HEADER_BYTES..cb_end]);
        let dist_calc_method = decode_dist_calc_method(bytes[cb_end])?;

        let quantizer = Self::new_with_dist(
            num_subvectors,
            ks,
            dim_per_subvector,
            false,
            codebooks,
            dist_calc_method,
        )?;
        Ok((quantizer, total_bytes))
    }
}

impl<T: VectorElement> IQuantizer for PQQuantizer<T> {
    #[inline]
    fn l2_distance_sdc(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let m = self.num_subvectors as usize;
        assert!(
            p_x.len() >= m && p_y.len() >= m,
            "PQ SDC code buffer shorter than num_subvectors"
        );
        let mut out = 0.0_f32;
        for i in 0..m {
            let j = p_x[i] as usize;
            let k = p_y[i] as usize;
            debug_assert!(j < self.ks_per_subvector && k < self.ks_per_subvector);
            out += self.distance_tables[self.dist_index_calc(i, j, k)];
        }
        out
    }

    #[inline]
    fn l2_distance(&self, p_query_or_code: &[u8], p_stored_code: &[u8]) -> f32 {
        if self.get_enable_adc() {
            let m = self.num_subvectors as usize;
            let ks = self.ks_per_subvector;
            assert!(
                p_query_or_code.len() >= m * ks * std::mem::size_of::<f32>()
                    && p_stored_code.len() >= m,
                "PQ ADC buffer size mismatch"
            );
            let mut out = 0.0_f32;
            for (i, &code_byte) in p_stored_code.iter().take(m).enumerate() {
                let code = code_byte as usize;
                debug_assert!(code < ks);
                out += read_f32_le_at(p_query_or_code, i * ks + code);
            }
            out
        } else {
            self.l2_distance_sdc(p_query_or_code, p_stored_code)
        }
    }

    #[inline]
    fn cosine_distance_sdc(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        let m = self.num_subvectors as usize;
        assert!(
            p_x.len() >= m && p_y.len() >= m,
            "PQ SDC code buffer shorter than num_subvectors"
        );
        let mut out = 0.0_f32;
        for i in 0..m {
            let j = p_x[i] as usize;
            let k = p_y[i] as usize;
            debug_assert!(j < self.ks_per_subvector && k < self.ks_per_subvector);
            out += self.distance_tables[self.dist_index_calc(i, j, k)];
        }
        let base_sq = (T::base_value() as f32) * (T::base_value() as f32);
        base_sq - out
    }

    #[inline]
    fn cosine_distance(&self, p_query_or_code: &[u8], p_stored_code: &[u8]) -> f32 {
        if self.get_enable_adc() {
            let m = self.num_subvectors as usize;
            let ks = self.ks_per_subvector;
            assert!(
                p_query_or_code.len() >= m * ks * std::mem::size_of::<f32>()
                    && p_stored_code.len() >= m,
                "PQ ADC buffer size mismatch"
            );
            let mut out = 0.0_f32;
            for (i, &code_byte) in p_stored_code.iter().take(m).enumerate() {
                let code = code_byte as usize;
                debug_assert!(code < ks);
                out += read_f32_le_at(p_query_or_code, i * ks + code);
            }
            let base_sq = (T::base_value() as f32) * (T::base_value() as f32);
            base_sq - out
        } else {
            self.cosine_distance_sdc(p_query_or_code, p_stored_code)
        }
    }

    fn quantize_vector(&self, raw_vec: &[u8], vec_out: &mut [u8], adc: bool) {
        let m = self.num_subvectors as usize;
        let ks = self.ks_per_subvector;
        let d_sub = self.dim_per_subvector as usize;
        let dim = m * d_sub;
        assert!(
            raw_vec.len() >= dim * std::mem::size_of::<T>(),
            "PQ raw_vec buffer too small"
        );
        let vec_elems = slice_as_elements::<T>(raw_vec, dim);

        if adc && self.get_enable_adc() {
            assert!(
                vec_out.len() >= m * ks * std::mem::size_of::<f32>(),
                "PQ ADC vec_out buffer too small"
            );
            let base_sq = (T::base_value() as f32) * (T::base_value() as f32);
            let mut tbl_idx = 0usize;
            for i in 0..m {
                let subvec = &vec_elems[i * d_sub..(i + 1) * d_sub];
                let cb_sub_base = i * ks * d_sub;
                for j in 0..ks {
                    let cb = &self.codebooks[cb_sub_base + j * d_sub..cb_sub_base + (j + 1) * d_sub];
                    let val = if self.dist_calc_method == DistCalcMethod::L2 {
                        compute_l2_distance(subvec, cb)
                    } else {
                        base_sq - compute_distance(subvec, cb, self.dist_calc_method)
                    };
                    write_f32_le_at(vec_out, tbl_idx, val);
                    tbl_idx += 1;
                }
            }
        } else {
            assert!(vec_out.len() >= m, "PQ code vec_out buffer too small");
            for (i, out_code) in vec_out.iter_mut().take(m).enumerate() {
                let subvec = &vec_elems[i * d_sub..(i + 1) * d_sub];
                let cb_sub_base = i * ks * d_sub;
                let mut best_idx = 0usize;
                let mut min_dist = f32::INFINITY;
                for j in 0..ks {
                    let cb = &self.codebooks[cb_sub_base + j * d_sub..cb_sub_base + (j + 1) * d_sub];
                    let dist = compute_l2_distance(subvec, cb);
                    if dist < min_dist {
                        min_dist = dist;
                        best_idx = j;
                    }
                }
                *out_code = best_idx as u8;
            }
        }
    }

    #[inline]
    fn quantize_size(&self) -> usize {
        if self.get_enable_adc() {
            std::mem::size_of::<f32>() * (self.num_subvectors as usize) * self.ks_per_subvector
        } else {
            self.num_subvectors as usize
        }
    }

    fn reconstruct_vector(&self, qvec: &[u8], vec_out: &mut [u8]) {
        let m = self.num_subvectors as usize;
        let ks = self.ks_per_subvector;
        let d_sub = self.dim_per_subvector as usize;
        let sub_bytes = d_sub * std::mem::size_of::<T>();
        assert!(
            qvec.len() >= m && vec_out.len() >= m * sub_bytes,
            "PQ reconstruct_vector buffer too small"
        );
        for (i, &code_byte) in qvec.iter().take(m).enumerate() {
            let code = code_byte as usize;
            assert!(code < ks, "PQ code index out of range");
            let cb_start = (i * ks + code) * d_sub;
            let src = &self.codebooks[cb_start..cb_start + d_sub];
            write_elements_to_bytes(src, &mut vec_out[i * sub_bytes..(i + 1) * sub_bytes]);
        }
    }

    #[inline]
    fn reconstruct_size(&self) -> usize {
        std::mem::size_of::<T>() * (self.reconstruct_dim() as usize)
    }

    #[inline]
    fn reconstruct_dim(&self) -> DimensionType {
        self.dim_per_subvector * self.num_subvectors
    }

    #[inline]
    fn num_subvectors(&self) -> DimensionType {
        self.num_subvectors
    }

    #[inline]
    fn buffer_size(&self) -> u64 {
        let cb_bytes = std::mem::size_of::<T>()
            * (self.num_subvectors as usize)
            * self.ks_per_subvector
            * (self.dim_per_subvector as usize);
        let header_bytes = std::mem::size_of::<QuantizerType>()
            + std::mem::size_of::<VectorValueType>()
            + std::mem::size_of::<DimensionType>()
            + std::mem::size_of::<i32>()
            + std::mem::size_of::<DimensionType>()
            + std::mem::size_of::<DistCalcMethod>();
        (header_bytes + cb_bytes) as u64
    }

    fn save_quantizer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        writer.write_u8(QuantizerType::PQQuantizer as u8)?;
        writer.write_u8(T::VALUE_TYPE as u8)?;
        self.save_body(writer)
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
        QuantizerType::PQQuantizer
    }

    #[inline]
    fn reconstruct_type(&self) -> VectorValueType {
        T::VALUE_TYPE
    }

    #[inline]
    fn get_base(&self) -> i32 {
        T::base_value()
    }
}
