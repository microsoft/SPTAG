use crate::Core::definition_list::{ErrorCode, SptagResult};
use crate::Core::common_data_structure::{DimensionType, SizeType, VectorElement, VectorValueType};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

#[inline]
fn write_size_type(writer: &mut dyn Write, val: SizeType) -> SptagResult<()> {
    #[cfg(not(feature = "large-vid"))]
    writer.write_i32::<LittleEndian>(val)?;
    #[cfg(feature = "large-vid")]
    writer.write_i64::<LittleEndian>(val)?;
    Ok(())
}

#[inline]
fn read_size_type(reader: &mut dyn Read) -> SptagResult<SizeType> {
    #[cfg(not(feature = "large-vid"))]
    let v = reader.read_i32::<LittleEndian>()?;
    #[cfg(feature = "large-vid")]
    let v = reader.read_i64::<LittleEndian>()?;
    Ok(v)
}

trait CppCastFromF64: VectorElement {
    fn from_scaled_f64(v: f64) -> Self;
    fn into_f64(self) -> f64;
}

impl CppCastFromF64 for i8 {
    #[inline]
    fn from_scaled_f64(v: f64) -> Self {
        (v as i32).clamp(i8::MIN as i32, i8::MAX as i32) as i8
    }
    #[inline]
    fn into_f64(self) -> f64 {
        self as f64
    }
}

impl CppCastFromF64 for u8 {
    #[inline]
    fn from_scaled_f64(v: f64) -> Self {
        (v as i32).clamp(0, u8::MAX as i32) as u8
    }
    #[inline]
    fn into_f64(self) -> f64 {
        self as f64
    }
}

impl CppCastFromF64 for i16 {
    #[inline]
    fn from_scaled_f64(v: f64) -> Self {
        (v as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16
    }
    #[inline]
    fn into_f64(self) -> f64 {
        self as f64
    }
}

impl CppCastFromF64 for f32 {
    #[inline]
    fn from_scaled_f64(v: f64) -> Self {
        v as f32
    }
    #[inline]
    fn into_f64(self) -> f64 {
        self as f64
    }
}

/// Normalizes a single vector in-place matching `SPTAG::COMMON::Utils::Normalize<T>`.
pub fn normalize_vector_slice<T: VectorElement>(arr: &mut [T]) {
    fn inner<E: CppCastFromF64>(arr: &mut [E]) {
        if arr.is_empty() {
            return;
        }
        let base = E::base_value() as f64;
        let mut norm_sq = 0.0f64;
        for &x in arr.iter() {
            let v = x.into_f64();
            norm_sq += v * v;
        }
        let vec_len = norm_sq.sqrt();
        if vec_len < 1e-6 {
            let val = E::from_scaled_f64((1.0 / (arr.len() as f64).sqrt()) * base);
            arr.fill(val);
        } else {
            for x in arr.iter_mut() {
                *x = E::from_scaled_f64((x.into_f64() / vec_len) * base);
            }
        }
    }

    match T::VALUE_TYPE {
        VectorValueType::Int8 => {
            let s: &mut [i8] = bytemuck::cast_slice_mut(arr);
            inner(s);
        }
        VectorValueType::UInt8 => {
            let s: &mut [u8] = bytemuck::cast_slice_mut(arr);
            inner(s);
        }
        VectorValueType::Int16 => {
            let s: &mut [i16] = bytemuck::cast_slice_mut(arr);
            inner(s);
        }
        VectorValueType::Float => {
            let s: &mut [f32] = bytemuck::cast_slice_mut(arr);
            inner(s);
        }
        VectorValueType::Undefined => {}
    }
}

fn batch_normalize_typed<E: CppCastFromF64>(data: &mut [u8], count: usize, dim: usize, threads: usize) {
    if count == 0 || dim == 0 {
        return;
    }
    let slice: &mut [E] = bytemuck::cast_slice_mut(data);
    let num_threads = threads.max(1).min(count);
    if num_threads <= 1 {
        for row in slice.chunks_exact_mut(dim) {
            normalize_vector_slice(row);
        }
        return;
    }

    let chunks: Vec<&mut [E]> = slice.chunks_exact_mut(dim).collect();
    let total = chunks.len();
    let chunk_per_worker = (total + num_threads - 1) / num_threads;
    let next_group = AtomicUsize::new(0);
    let groups: Vec<&mut [&mut [E]]> = {
        let mut rem = chunks;
        // Partition directly via chunks_mut in std::thread::scope below.
        std::thread::scope(|s| {
            for group in rem.chunks_mut(chunk_per_worker) {
                s.spawn(|| {
                    for row in group.iter_mut() {
                        normalize_vector_slice(*row);
                    }
                });
            }
        });
        let _ = next_group.load(Ordering::Relaxed);
        Vec::new()
    };
    let _ = groups;
}

/// Contiguous vector buffer matching `SPTAG::BasicVectorSet` (`VectorSet.h/.cpp`).
///
/// Binary layout matches C++:
/// `[count: SizeType (LE)][dim: DimensionType (LE)][count * dim * elem_size bytes]`.
#[derive(Debug, Clone)]
pub struct BasicVectorSet {
    data: Vec<u8>,
    value_type: VectorValueType,
    dimension: DimensionType,
    vector_count: SizeType,
    per_vector_data_size: usize,
}

impl BasicVectorSet {
    pub fn new(value_type: VectorValueType, dimension: DimensionType) -> Self {
        let per_vec = (dimension.max(0) as usize) * value_type.element_size();
        Self {
            data: Vec::new(),
            value_type,
            dimension,
            vector_count: 0,
            per_vector_data_size: per_vec,
        }
    }

    pub fn from_bytes(
        data: Vec<u8>,
        value_type: VectorValueType,
        dimension: DimensionType,
        vector_count: SizeType,
    ) -> SptagResult<Self> {
        if dimension < 0 || vector_count < 0 || value_type == VectorValueType::Undefined {
            return Err(ErrorCode::FailedParseValue);
        }
        let per_vec = (dimension as usize) * value_type.element_size();
        let expected_len = (vector_count as usize)
            .checked_mul(per_vec)
            .ok_or(ErrorCode::MemoryOverFlow)?;
        if data.len() < expected_len {
            return Err(ErrorCode::LackOfInputs);
        }
        let mut owned = data;
        owned.truncate(expected_len);
        Ok(Self {
            data: owned,
            value_type,
            dimension,
            vector_count,
            per_vector_data_size: per_vec,
        })
    }

    pub fn from_slice<T: VectorElement>(
        elements: &[T],
        dimension: DimensionType,
    ) -> SptagResult<Self> {
        if dimension <= 0 {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let dim_usize = dimension as usize;
        if elements.len() % dim_usize != 0 {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let count = (elements.len() / dim_usize) as SizeType;
        let raw = bytemuck::cast_slice::<T, u8>(elements).to_vec();
        Self::from_bytes(raw, T::VALUE_TYPE, dimension, count)
    }

    #[inline]
    pub fn value_type(&self) -> VectorValueType {
        self.value_type
    }

    #[inline]
    pub fn dimension(&self) -> DimensionType {
        self.dimension
    }

    #[inline]
    pub fn count(&self) -> SizeType {
        self.vector_count
    }

    #[inline]
    pub fn available(&self) -> bool {
        self.value_type != VectorValueType::Undefined
    }

    #[inline]
    pub fn per_vector_data_size(&self) -> usize {
        self.per_vector_data_size
    }

    #[inline]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    #[inline]
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    pub fn as_slice<T: VectorElement>(&self) -> Option<&[T]> {
        if self.value_type != T::VALUE_TYPE {
            return None;
        }
        bytemuck::try_cast_slice(&self.data).ok()
    }

    pub fn get_vector(&self, vector_id: SizeType) -> Option<&[u8]> {
        if vector_id < 0 || vector_id >= self.vector_count {
            return None;
        }
        let start = (vector_id as usize) * self.per_vector_data_size;
        Some(&self.data[start..start + self.per_vector_data_size])
    }

    pub fn get_vector_mut(&mut self, vector_id: SizeType) -> Option<&mut [u8]> {
        if vector_id < 0 || vector_id >= self.vector_count {
            return None;
        }
        let start = (vector_id as usize) * self.per_vector_data_size;
        let end = start + self.per_vector_data_size;
        Some(&mut self.data[start..end])
    }

    pub fn get_vector_typed<T: VectorElement>(&self, vector_id: SizeType) -> Option<&[T]> {
        if self.value_type != T::VALUE_TYPE {
            return None;
        }
        let bytes = self.get_vector(vector_id)?;
        bytemuck::try_cast_slice(bytes).ok()
    }

    /// Appends a single vector's raw bytes (`per_vector_data_size` bytes).
    pub fn append_vector(&mut self, vec_bytes: &[u8]) -> SptagResult<()> {
        if vec_bytes.len() != self.per_vector_data_size {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        self.data.extend_from_slice(vec_bytes);
        self.vector_count += 1;
        Ok(())
    }

    /// Appends `count` contiguous vectors from `bytes`.
    pub fn append(&mut self, bytes: &[u8], count: SizeType) -> SptagResult<()> {
        if count < 0 {
            return Err(ErrorCode::FailedParseValue);
        }
        let expected = (count as usize)
            .checked_mul(self.per_vector_data_size)
            .ok_or(ErrorCode::MemoryOverFlow)?;
        if bytes.len() != expected {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        self.data.extend_from_slice(bytes);
        self.vector_count += count;
        Ok(())
    }

    /// Appends typed slice of `count * dimension` elements.
    pub fn append_typed<T: VectorElement>(&mut self, elements: &[T]) -> SptagResult<()> {
        if T::VALUE_TYPE != self.value_type {
            return Err(ErrorCode::FailedParseValue);
        }
        let dim = self.dimension as usize;
        if dim == 0 || elements.len() % dim != 0 {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let count = (elements.len() / dim) as SizeType;
        self.append(bytemuck::cast_slice(elements), count)
    }

    /// Returns a sub-range `[start, end)` as a new `BasicVectorSet` (`end < 0` means up to `count()`).
    pub fn slice_range(&self, start: SizeType, end: SizeType) -> Self {
        let s = start.clamp(0, self.vector_count);
        let e = if end < 0 || end > self.vector_count {
            self.vector_count
        } else {
            end.max(s)
        };
        let byte_start = (s as usize) * self.per_vector_data_size;
        let byte_end = (e as usize) * self.per_vector_data_size;
        Self {
            data: self.data[byte_start..byte_end].to_vec(),
            value_type: self.value_type,
            dimension: self.dimension,
            vector_count: e - s,
            per_vector_data_size: self.per_vector_data_size,
        }
    }

    /// Saves `[count: SizeType][dim: DimensionType][payload]` to `writer`.
    pub fn save_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        write_size_type(writer, self.vector_count)?;
        writer.write_i32::<LittleEndian>(self.dimension)?;
        writer.write_all(&self.data)?;
        Ok(())
    }

    /// Saves `[count: SizeType][dim: DimensionType][payload]` to `path`.
    pub fn save(&self, path: &Path) -> SptagResult<()> {
        let file = File::create(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut writer = BufWriter::new(file);
        self.save_to_writer(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    /// Appends vectors to an existing binary vector file (or creates a new one if absent),
    /// matching `BasicVectorSet::AppendSave`.
    pub fn append_save(&self, path: &Path) -> SptagResult<()> {
        if !path.exists() {
            return self.save(path);
        }

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|_| ErrorCode::FailedOpenFile)?;

        let old_count = read_size_type(&mut file)?;
        let old_dim = file.read_i32::<LittleEndian>()?;
        if old_dim != self.dimension {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let new_count = old_count
            .checked_add(self.vector_count)
            .ok_or(ErrorCode::MemoryOverFlow)?;

        file.seek(SeekFrom::Start(0))?;
        write_size_type(&mut file, new_count)?;
        file.write_i32::<LittleEndian>(old_dim)?;

        file.seek(SeekFrom::End(0))?;
        file.write_all(&self.data)?;
        file.flush()?;
        Ok(())
    }

    pub fn load_from_reader(
        reader: &mut dyn Read,
        value_type: VectorValueType,
    ) -> SptagResult<Self> {
        if value_type == VectorValueType::Undefined {
            return Err(ErrorCode::FailedParseValue);
        }
        let count = read_size_type(reader)?;
        let dim = reader.read_i32::<LittleEndian>()?;
        if count < 0 || dim < 0 {
            return Err(ErrorCode::FailedParseValue);
        }
        let per_vec = (dim as usize) * value_type.element_size();
        let total_bytes = (count as usize)
            .checked_mul(per_vec)
            .ok_or(ErrorCode::MemoryOverFlow)?;
        let mut buf = vec![0u8; total_bytes];
        if total_bytes > 0 {
            reader.read_exact(&mut buf)?;
        }
        Self::from_bytes(buf, value_type, dim, count)
    }

    pub fn load(path: &Path, value_type: VectorValueType) -> SptagResult<Self> {
        Self::load_range(path, value_type, 0, -1)
    }

    /// Loads vector sub-range `[start, end)` (`end < 0` loads through EOF) by seeking into `path`.
    pub fn load_range(
        path: &Path,
        value_type: VectorValueType,
        start: SizeType,
        end: SizeType,
    ) -> SptagResult<Self> {
        if value_type == VectorValueType::Undefined {
            return Err(ErrorCode::FailedParseValue);
        }
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);
        let row = read_size_type(&mut reader)?;
        let col = reader.read_i32::<LittleEndian>()?;
        if row < 0 || col < 0 {
            return Err(ErrorCode::FailedParseValue);
        }

        let s = start.clamp(0, row);
        let e = if end < 0 || end > row { row } else { end.max(s) };
        let count = e - s;
        let per_vec = (col as usize) * value_type.element_size();
        let total_bytes = (count as usize)
            .checked_mul(per_vec)
            .ok_or(ErrorCode::MemoryOverFlow)?;

        let mut buf = vec![0u8; total_bytes];
        if total_bytes > 0 {
            let header_bytes =
                (std::mem::size_of::<SizeType>() + std::mem::size_of::<DimensionType>()) as u64;
            let byte_offset = header_bytes + ((s as u64) * (per_vec as u64));
            reader.seek(SeekFrom::Start(byte_offset))?;
            reader.read_exact(&mut buf)?;
        }
        Self::from_bytes(buf, value_type, col, count)
    }

    /// L2-normalizes all vectors in-place matching `BasicVectorSet::Normalize`.
    pub fn normalize(&mut self, threads: usize) {
        let count = self.vector_count.max(0) as usize;
        let dim = self.dimension.max(0) as usize;
        match self.value_type {
            VectorValueType::Int8 => batch_normalize_typed::<i8>(&mut self.data, count, dim, threads),
            VectorValueType::UInt8 => batch_normalize_typed::<u8>(&mut self.data, count, dim, threads),
            VectorValueType::Int16 => batch_normalize_typed::<i16>(&mut self.data, count, dim, threads),
            VectorValueType::Float => batch_normalize_typed::<f32>(&mut self.data, count, dim, threads),
            VectorValueType::Undefined => {}
        }
    }
}
