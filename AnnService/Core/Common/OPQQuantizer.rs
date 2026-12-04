use crate::Core::Common::pq_quantizer::{slice_as_elements, write_elements_to_bytes, PQQuantizer};
use byteorder::WriteBytesExt;
use crate::Core::{
    DimensionType, DistCalcMethod, ErrorCode, IQuantizer, QuantizerType, SptagResult,
    VectorElement, VectorValueType,
};
use std::io::{Read, Write};
use std::marker::PhantomData;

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
    let mut acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
        + (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]);
    for i in (chunks * 8)..n {
        acc += a[i] * b[i];
    }
    acc
}

fn transpose_square(mat: &[f32], dim: usize) -> Vec<f32> {
    let mut mat_t = vec![0.0_f32; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            mat_t[i * dim + j] = mat[j * dim + i];
        }
    }
    mat_t
}

/// Optimized Product Quantizer matching `SPTAG::COMMON::OPQQuantizer<T>`.
///
/// Wraps `PQQuantizer<f32>` in rotated `f32` space while accepting and reconstructing vectors of `T`.
/// Forward transform: `y = R^T * x` (row-vector `x^T * R` where `R` is row-major `opq_matrix`).
/// Inverse transform (reconstruction): `x_hat = R * y_hat`, converted cleanly to `T`.
pub struct OPQQuantizer<T: VectorElement> {
    pq: PQQuantizer<f32>,
    matrix_dim: usize,
    opq_matrix: Vec<f32>,
    opq_matrix_t: Vec<f32>,
    _marker: PhantomData<T>,
}

impl<T: VectorElement> OPQQuantizer<T> {
    pub fn new(
        num_subvectors: DimensionType,
        ks_per_subvector: usize,
        dim_per_subvector: DimensionType,
        enable_adc: bool,
        codebooks: Vec<f32>,
        opq_matrix: Vec<f32>,
    ) -> SptagResult<Self> {
        Self::new_with_dist(
            num_subvectors,
            ks_per_subvector,
            dim_per_subvector,
            enable_adc,
            codebooks,
            opq_matrix,
            DistCalcMethod::L2,
        )
    }

    pub fn new_with_dist(
        num_subvectors: DimensionType,
        ks_per_subvector: usize,
        dim_per_subvector: DimensionType,
        enable_adc: bool,
        codebooks: Vec<f32>,
        opq_matrix: Vec<f32>,
        dist_calc_method: DistCalcMethod,
    ) -> SptagResult<Self> {
        let pq = PQQuantizer::<f32>::new_with_dist(
            num_subvectors,
            ks_per_subvector,
            dim_per_subvector,
            enable_adc,
            codebooks,
            dist_calc_method,
        )?;
        let matrix_dim = pq.reconstruct_dim() as usize;
        let expected_mat_len = matrix_dim
            .checked_mul(matrix_dim)
            .ok_or(ErrorCode::MemoryOverFlow)?;
        if opq_matrix.len() != expected_mat_len {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        if !opq_matrix.iter().all(|v| v.is_finite()) {
            return Err(ErrorCode::FailedParseValue);
        }
        let opq_matrix_t = transpose_square(&opq_matrix, matrix_dim);
        Ok(Self {
            pq,
            matrix_dim,
            opq_matrix,
            opq_matrix_t,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub fn inner_pq(&self) -> &PQQuantizer<f32> {
        &self.pq
    }

    #[inline]
    pub fn opq_matrix(&self) -> &[f32] {
        &self.opq_matrix
    }

    #[inline]
    pub fn opq_matrix_transpose(&self) -> &[f32] {
        &self.opq_matrix_t
    }

    #[inline]
    pub fn matrix_dim(&self) -> usize {
        self.matrix_dim
    }

    /// Loads the OPQ body after the 2-byte `QuantizerType` + `VectorValueType` prefix has been read.
    pub fn load_body_from_reader(reader: &mut dyn Read) -> SptagResult<Self> {
        let pq = PQQuantizer::<f32>::load_body_from_reader(reader)?;
        let matrix_dim = pq.reconstruct_dim() as usize;
        let mat_len = matrix_dim
            .checked_mul(matrix_dim)
            .ok_or(ErrorCode::MemoryOverFlow)?;
        let mut opq_matrix = vec![0.0_f32; mat_len];
        reader.read_exact(bytemuck::cast_slice_mut(&mut opq_matrix))?;
        if !opq_matrix.iter().all(|v| v.is_finite()) {
            return Err(ErrorCode::FailedParseValue);
        }
        let opq_matrix_t = transpose_square(&opq_matrix, matrix_dim);
        Ok(Self {
            pq,
            matrix_dim,
            opq_matrix,
            opq_matrix_t,
            _marker: PhantomData,
        })
    }

    /// Loads the OPQ body from a byte slice (after the 2-byte header) and returns `(Self, bytes_read)`.
    pub fn load_body_from_bytes(bytes: &[u8]) -> SptagResult<(Self, usize)> {
        let (pq, pq_consumed) = PQQuantizer::<f32>::load_body_from_bytes(bytes)?;
        let matrix_dim = pq.reconstruct_dim() as usize;
        let mat_len = matrix_dim
            .checked_mul(matrix_dim)
            .ok_or(ErrorCode::MemoryOverFlow)?;
        let mat_bytes = mat_len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or(ErrorCode::MemoryOverFlow)?;
        let total_bytes = pq_consumed
            .checked_add(mat_bytes)
            .ok_or(ErrorCode::MemoryOverFlow)?;

        if bytes.len() < total_bytes {
            return Err(ErrorCode::FailedParseValue);
        }

        let mut opq_matrix = vec![0.0_f32; mat_len];
        bytemuck::cast_slice_mut::<f32, u8>(&mut opq_matrix)
            .copy_from_slice(&bytes[pq_consumed..total_bytes]);
        if !opq_matrix.iter().all(|v| v.is_finite()) {
            return Err(ErrorCode::FailedParseValue);
        }
        let opq_matrix_t = transpose_square(&opq_matrix, matrix_dim);
        Ok((
            Self {
                pq,
                matrix_dim,
                opq_matrix,
                opq_matrix_t,
                _marker: PhantomData,
            },
            total_bytes,
        ))
    }
}

impl<T: VectorElement> IQuantizer for OPQQuantizer<T> {
    #[inline]
    fn l2_distance_sdc(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        self.pq.l2_distance_sdc(p_x, p_y)
    }

    #[inline]
    fn l2_distance(&self, p_query_or_code: &[u8], p_stored_code: &[u8]) -> f32 {
        self.pq.l2_distance(p_query_or_code, p_stored_code)
    }

    #[inline]
    fn cosine_distance_sdc(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        self.pq.cosine_distance_sdc(p_x, p_y)
    }

    #[inline]
    fn cosine_distance(&self, p_query_or_code: &[u8], p_stored_code: &[u8]) -> f32 {
        self.pq.cosine_distance(p_query_or_code, p_stored_code)
    }

    fn quantize_vector(&self, raw_vec: &[u8], vec_out: &mut [u8], adc: bool) {
        let d = self.matrix_dim;
        assert!(
            raw_vec.len() >= d * std::mem::size_of::<T>(),
            "OPQ raw_vec buffer too small"
        );

        let typed_f32: Vec<f32> = if T::VALUE_TYPE == VectorValueType::Float {
            slice_as_elements::<f32>(raw_vec, d).into_owned()
        } else {
            let elems = slice_as_elements::<T>(raw_vec, d);
            elems.iter().map(|v| v.to_f32()).collect()
        };

        let mut rotated = vec![0.0_f32; d];
        for (i, out) in rotated.iter_mut().enumerate() {
            let row = &self.opq_matrix_t[i * d..(i + 1) * d];
            *out = dot_f32(row, &typed_f32);
        }

        self.pq
            .quantize_vector(bytemuck::cast_slice(&rotated), vec_out, adc);
    }

    #[inline]
    fn quantize_size(&self) -> usize {
        self.pq.quantize_size()
    }

    fn reconstruct_vector(&self, qvec: &[u8], vec_out: &mut [u8]) {
        let d = self.matrix_dim;
        assert!(
            vec_out.len() >= d * std::mem::size_of::<T>(),
            "OPQ reconstruct_vector vec_out buffer too small"
        );

        let mut pre_mat_vec = vec![0.0_f32; d];
        self.pq
            .reconstruct_vector(qvec, bytemuck::cast_slice_mut(&mut pre_mat_vec));

        if T::VALUE_TYPE == VectorValueType::Float {
            let mut out_f32 = vec![0.0_f32; d];
            for (i, dst) in out_f32.iter_mut().enumerate() {
                let row = &self.opq_matrix[i * d..(i + 1) * d];
                *dst = dot_f32(row, &pre_mat_vec);
            }
            write_elements_to_bytes(&out_f32, vec_out);
        } else {
            let mut out_typed = vec![T::zeroed(); d];
            for (i, dst) in out_typed.iter_mut().enumerate() {
                let row = &self.opq_matrix[i * d..(i + 1) * d];
                *dst = T::from_f32(dot_f32(row, &pre_mat_vec));
            }
            write_elements_to_bytes(&out_typed, vec_out);
        }
    }

    #[inline]
    fn reconstruct_size(&self) -> usize {
        std::mem::size_of::<T>() * self.matrix_dim
    }

    #[inline]
    fn reconstruct_dim(&self) -> DimensionType {
        self.pq.reconstruct_dim()
    }

    #[inline]
    fn num_subvectors(&self) -> DimensionType {
        self.pq.num_subvectors()
    }

    #[inline]
    fn buffer_size(&self) -> u64 {
        self.pq.buffer_size()
            + (std::mem::size_of::<f32>() * self.matrix_dim * self.matrix_dim) as u64
    }

    fn save_quantizer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        writer.write_u8(QuantizerType::OPQQuantizer as u8)?;
        writer.write_u8(T::VALUE_TYPE as u8)?;
        self.pq.save_body(writer)?;
        writer.write_all(bytemuck::cast_slice(&self.opq_matrix))?;
        Ok(())
    }

    #[inline]
    fn get_enable_adc(&self) -> bool {
        self.pq.get_enable_adc()
    }

    #[inline]
    fn set_enable_adc(&self, enable_adc: bool) {
        self.pq.set_enable_adc(enable_adc);
    }

    #[inline]
    fn quantizer_type(&self) -> QuantizerType {
        QuantizerType::OPQQuantizer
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
