//! Binary wire serialization for `RemoteQuery`, `IndexSearchResult`, and `RemoteSearchResult`
//! ported 1:1 from `AnnService/inc/Socket/{SimpleSerialization.h, RemoteSearchQuery.h}` and `RemoteSearchQuery.cpp`.

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use crate::Core::{
    BasicResult, BasicVectorSet, DimensionType, ErrorCode, QueryResult, SizeType, SptagResult,
    VectorElement, VectorValueType,
};
use std::io::{Cursor, Read, Write};

/// Low-level binary primitives matching `SPTAG::Socket::SimpleSerialization`.
pub mod simple_serialization {
    use super::*;

    #[inline]
    pub fn estimate_string_size(val: &str) -> usize {
        4 + val.len()
    }

    #[inline]
    pub fn estimate_bytes_size(val: &[u8]) -> usize {
        4 + val.len()
    }

    pub fn write_string(writer: &mut dyn Write, val: &str) -> SptagResult<()> {
        let len = u32::try_from(val.len()).map_err(|_| ErrorCode::MemoryOverFlow)?;
        writer.write_u32::<LittleEndian>(len)?;
        writer.write_all(val.as_bytes())?;
        Ok(())
    }

    pub fn read_string(cursor: &mut Cursor<&[u8]>) -> SptagResult<String> {
        let len = cursor
            .read_u32::<LittleEndian>()
            .map_err(|_| ErrorCode::LackOfInputs)? as usize;
        let pos = cursor.position() as usize;
        let slice = *cursor.get_ref();
        if slice.len().saturating_sub(pos) < len {
            return Err(ErrorCode::LackOfInputs);
        }
        let bytes = &slice[pos..pos + len];
        cursor.set_position((pos + len) as u64);
        String::from_utf8(bytes.to_vec()).map_err(|_| ErrorCode::FailedParseValue)
    }

    pub fn write_bytes(writer: &mut dyn Write, val: &[u8]) -> SptagResult<()> {
        let len = u32::try_from(val.len()).map_err(|_| ErrorCode::MemoryOverFlow)?;
        writer.write_u32::<LittleEndian>(len)?;
        writer.write_all(val)?;
        Ok(())
    }

    pub fn read_bytes(cursor: &mut Cursor<&[u8]>) -> SptagResult<Vec<u8>> {
        let len = cursor
            .read_u32::<LittleEndian>()
            .map_err(|_| ErrorCode::LackOfInputs)? as usize;
        let pos = cursor.position() as usize;
        let slice = *cursor.get_ref();
        if slice.len().saturating_sub(pos) < len {
            return Err(ErrorCode::LackOfInputs);
        }
        let out = slice[pos..pos + len].to_vec();
        cursor.set_position((pos + len) as u64);
        Ok(out)
    }

    #[inline]
    pub fn write_bool(writer: &mut dyn Write, val: bool) -> SptagResult<()> {
        writer.write_u8(u8::from(val))?;
        Ok(())
    }

    #[inline]
    pub fn read_bool(cursor: &mut Cursor<&[u8]>) -> SptagResult<bool> {
        let b = cursor.read_u8().map_err(|_| ErrorCode::LackOfInputs)?;
        Ok(b != 0)
    }

    #[inline]
    pub fn write_size_type(writer: &mut dyn Write, val: SizeType) -> SptagResult<()> {
        writer.write_all(&val.to_le_bytes())?;
        Ok(())
    }

    #[inline]
    pub fn read_size_type(cursor: &mut Cursor<&[u8]>) -> SptagResult<SizeType> {
        let mut buf = [0u8; std::mem::size_of::<SizeType>()];
        cursor
            .read_exact(&mut buf)
            .map_err(|_| ErrorCode::LackOfInputs)?;
        Ok(SizeType::from_le_bytes(buf))
    }
}

/// Converts a typed slice `&[T]` into contiguous little-endian raw bytes.
pub fn vector_elements_to_bytes<T: VectorElement>(elements: &[T]) -> Vec<u8> {
    if elements.is_empty() {
        return Vec::new();
    }
    BasicVectorSet::from_slice::<T>(elements, elements.len() as DimensionType)
        .map(|vs| vs.data().to_vec())
        .unwrap_or_default()
}

fn value_type_from_u8(v: u8) -> VectorValueType {
    match v {
        0 => VectorValueType::Int8,
        1 => VectorValueType::UInt8,
        2 => VectorValueType::Int16,
        3 => VectorValueType::Float,
        _ => VectorValueType::Undefined,
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueryType {
    /// C++ `RemoteQuery::QueryType::String = 0` (supports delimited text vectors and `#<base64>` vectors + `$key:value` options).
    String = 0,
    /// Direct binary vector payload (`vector_bytes`, `value_type`, `result_num`, `with_metadata`, `index_names`, `options`).
    Binary = 1,
}

impl Default for QueryType {
    #[inline]
    fn default() -> Self {
        Self::String
    }
}

impl QueryType {
    pub fn from_u8(v: u8) -> SptagResult<Self> {
        match v {
            0 => Ok(Self::String),
            1 => Ok(Self::Binary),
            _ => Err(ErrorCode::FailedParseValue),
        }
    }
}

/// Remote search query payload matching `SPTAG::Socket::RemoteQuery` (`RemoteSearchQuery.h/.cpp`).
///
/// When `query_type == QueryType::String` (0), the binary wire representation is 100% byte-identical
/// to C++ (`[major: u16][mirror: u16][type: u8 = 0][len: u32][utf8_bytes]`).
/// When `query_type == QueryType::Binary` (1), raw vector bytes, `K`, `with_metadata`, `value_type`,
/// target `index_names`, and extra `(key, value)` options are transmitted directly without text encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteQuery {
    pub query_type: QueryType,
    pub query_string: String,
    pub vector_bytes: Vec<u8>,
    pub value_type: VectorValueType,
    pub result_num: SizeType,
    pub with_metadata: bool,
    pub index_names: Vec<String>,
    pub options: Vec<(String, String)>,
}

impl Default for RemoteQuery {
    fn default() -> Self {
        Self {
            query_type: QueryType::String,
            query_string: String::new(),
            vector_bytes: Vec::new(),
            value_type: VectorValueType::Undefined,
            result_num: 0,
            with_metadata: false,
            index_names: Vec::new(),
            options: Vec::new(),
        }
    }
}

impl RemoteQuery {
    pub const MAJOR_VERSION: u16 = 1;
    pub const MIRROR_VERSION: u16 = 0;

    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a C++-compatible string query (`$key:value ... v0|v1|...` or `#<base64>`).
    pub fn from_text(query_string: impl Into<String>) -> Self {
        Self {
            query_type: QueryType::String,
            query_string: query_string.into(),
            ..Self::default()
        }
    }

    /// Creates a C++-compatible `$resultnum:K $extractmetadata:bool #<base64>` `QueryType::String` query.
    pub fn from_base64_vector<T: VectorElement>(
        vector: &[T],
        k: usize,
        with_metadata: bool,
        index_names: &[&str],
    ) -> Self {
        let bytes = vector_elements_to_bytes(vector);
        let b64 = crate::Core::base64_encode(&bytes);
        let mut parts = Vec::new();
        if !index_names.is_empty() {
            parts.push(format!("$indexname:{}", index_names.join(",")));
        }
        parts.push(format!("$resultnum:{}", k));
        parts.push(format!("$extractmetadata:{}", with_metadata));
        parts.push(format!("#{}", b64));
        Self::from_text(parts.join(" "))
    }

    /// Creates a direct binary vector query (`QueryType::Binary`).
    pub fn from_vector<T: VectorElement>(vector: &[T], k: usize, with_metadata: bool) -> Self {
        Self {
            query_type: QueryType::Binary,
            query_string: String::new(),
            vector_bytes: vector_elements_to_bytes(vector),
            value_type: T::VALUE_TYPE,
            result_num: k as SizeType,
            with_metadata,
            index_names: Vec::new(),
            options: Vec::new(),
        }
    }

    /// Creates a direct binary vector query from raw little-endian bytes.
    pub fn from_raw_bytes(
        vector_bytes: Vec<u8>,
        value_type: VectorValueType,
        k: usize,
        with_metadata: bool,
    ) -> Self {
        Self {
            query_type: QueryType::Binary,
            query_string: String::new(),
            vector_bytes,
            value_type,
            result_num: k as SizeType,
            with_metadata,
            index_names: Vec::new(),
            options: Vec::new(),
        }
    }

    pub fn with_index_names<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.index_names = names.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_option(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.options.push((key.into(), value.into()));
        self
    }

    pub fn estimate_buffer_size(&self) -> usize {
        let mut sum = 2 + 2 + 1; // major(u16) + mirror(u16) + query_type(u8)
        match self.query_type {
            QueryType::String => {
                sum += simple_serialization::estimate_string_size(&self.query_string);
            }
            QueryType::Binary => {
                sum += 1; // value_type (u8)
                sum += std::mem::size_of::<SizeType>(); // result_num
                sum += 1; // with_metadata (bool)
                sum += 4; // index_names.len()
                for name in &self.index_names {
                    sum += simple_serialization::estimate_string_size(name);
                }
                sum += 4; // options.len()
                for (k, v) in &self.options {
                    sum += simple_serialization::estimate_string_size(k);
                    sum += simple_serialization::estimate_string_size(v);
                }
                sum += simple_serialization::estimate_bytes_size(&self.vector_bytes);
            }
        }
        sum
    }

    pub fn write(&self, buffer: &mut [u8]) -> SptagResult<usize> {
        let needed = self.estimate_buffer_size();
        if buffer.len() < needed {
            return Err(ErrorCode::MemoryOverFlow);
        }
        let mut cursor = Cursor::new(buffer);
        self.write_to_writer(&mut cursor)?;
        Ok(cursor.position() as usize)
    }

    pub fn write_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        writer.write_u16::<LittleEndian>(Self::MAJOR_VERSION)?;
        writer.write_u16::<LittleEndian>(Self::MIRROR_VERSION)?;
        writer.write_u8(self.query_type as u8)?;
        match self.query_type {
            QueryType::String => {
                simple_serialization::write_string(writer, &self.query_string)?;
            }
            QueryType::Binary => {
                writer.write_u8(self.value_type as u8)?;
                simple_serialization::write_size_type(writer, self.result_num)?;
                simple_serialization::write_bool(writer, self.with_metadata)?;
                writer.write_u32::<LittleEndian>(self.index_names.len() as u32)?;
                for name in &self.index_names {
                    simple_serialization::write_string(writer, name)?;
                }
                writer.write_u32::<LittleEndian>(self.options.len() as u32)?;
                for (k, v) in &self.options {
                    simple_serialization::write_string(writer, k)?;
                    simple_serialization::write_string(writer, v)?;
                }
                simple_serialization::write_bytes(writer, &self.vector_bytes)?;
            }
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> SptagResult<Vec<u8>> {
        let mut buf = Vec::with_capacity(self.estimate_buffer_size());
        self.write_to_writer(&mut buf)?;
        Ok(buf)
    }

    /// Reads `RemoteQuery` from `buffer`, returning the number of bytes consumed.
    /// Rejects incompatible `major_version != 1` with `ErrorCode::FailedParseValue` (matching `nullptr` in C++).
    pub fn read(&mut self, buffer: &[u8]) -> SptagResult<usize> {
        let mut cursor = Cursor::new(buffer);
        let major_ver = cursor
            .read_u16::<LittleEndian>()
            .map_err(|_| ErrorCode::LackOfInputs)?;
        let _mirror_ver = cursor
            .read_u16::<LittleEndian>()
            .map_err(|_| ErrorCode::LackOfInputs)?;
        if major_ver != Self::MAJOR_VERSION {
            return Err(ErrorCode::FailedParseValue);
        }

        let raw_qtype = cursor.read_u8().map_err(|_| ErrorCode::LackOfInputs)?;
        self.query_type = QueryType::from_u8(raw_qtype)?;
        match self.query_type {
            QueryType::String => {
                self.query_string = simple_serialization::read_string(&mut cursor)?;
                self.vector_bytes.clear();
                self.value_type = VectorValueType::Undefined;
                self.result_num = 0;
                self.with_metadata = false;
                self.index_names.clear();
                self.options.clear();
            }
            QueryType::Binary => {
                self.query_string.clear();
                let vt = cursor.read_u8().map_err(|_| ErrorCode::LackOfInputs)?;
                self.value_type = value_type_from_u8(vt);
                self.result_num = simple_serialization::read_size_type(&mut cursor)?;
                self.with_metadata = simple_serialization::read_bool(&mut cursor)?;
                let num_names = cursor
                    .read_u32::<LittleEndian>()
                    .map_err(|_| ErrorCode::LackOfInputs)? as usize;
                if num_names > 65536 {
                    return Err(ErrorCode::MemoryOverFlow);
                }
                self.index_names.clear();
                self.index_names.reserve(num_names);
                for _ in 0..num_names {
                    self.index_names
                        .push(simple_serialization::read_string(&mut cursor)?);
                }
                let num_opts = cursor
                    .read_u32::<LittleEndian>()
                    .map_err(|_| ErrorCode::LackOfInputs)? as usize;
                if num_opts > 65536 {
                    return Err(ErrorCode::MemoryOverFlow);
                }
                self.options.clear();
                self.options.reserve(num_opts);
                for _ in 0..num_opts {
                    let k = simple_serialization::read_string(&mut cursor)?;
                    let v = simple_serialization::read_string(&mut cursor)?;
                    self.options.push((k, v));
                }
                self.vector_bytes = simple_serialization::read_bytes(&mut cursor)?;
            }
        }
        Ok(cursor.position() as usize)
    }

    pub fn from_bytes(buffer: &[u8]) -> SptagResult<Self> {
        let mut q = Self::new();
        q.read(buffer)?;
        Ok(q)
    }
}

/// Per-index search results matching `SPTAG::Socket::IndexSearchResult`.
#[derive(Debug, Clone)]
pub struct IndexSearchResult {
    pub index_name: String,
    pub results: QueryResult,
}

impl IndexSearchResult {
    pub fn new(index_name: impl Into<String>, results: QueryResult) -> Self {
        Self {
            index_name: index_name.into(),
            results,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResultStatus {
    Success = 0,
    Timeout = 1,
    FailedNetwork = 2,
    FailedExecute = 3,
    Dropped = 4,
}

impl Default for ResultStatus {
    #[inline]
    fn default() -> Self {
        Self::Timeout
    }
}

impl ResultStatus {
    pub fn from_u8(val: u8) -> SptagResult<Self> {
        match val {
            0 => Ok(Self::Success),
            1 => Ok(Self::Timeout),
            2 => Ok(Self::FailedNetwork),
            3 => Ok(Self::FailedExecute),
            4 => Ok(Self::Dropped),
            _ => Err(ErrorCode::FailedParseValue),
        }
    }
}

/// Remote search response matching `SPTAG::Socket::RemoteSearchResult` (`RemoteSearchQuery.h/.cpp`).
///
/// Exact C++ binary layout:
/// - `major_version: u16` (1)
/// - `mirror_version: u16` (0)
/// - `status: u8` (`ResultStatus`)
/// - `num_indexes: u32`
/// - For each `IndexSearchResult`:
///   - `index_name: [len: u32][utf8]`
///   - `result_num: u32`
///   - `with_meta: u8` (`bool`)
///   - `result_num` pairs of `(vid: SizeType, dist: f32)`
///   - If `with_meta`: `result_num` byte arrays `[len: u32][meta_bytes]`
#[derive(Debug, Clone)]
pub struct RemoteSearchResult {
    pub status: ResultStatus,
    pub all_index_results: Vec<IndexSearchResult>,
}

impl Default for RemoteSearchResult {
    fn default() -> Self {
        Self {
            status: ResultStatus::Timeout,
            all_index_results: Vec::new(),
        }
    }
}

impl RemoteSearchResult {
    pub const MAJOR_VERSION: u16 = 1;
    pub const MIRROR_VERSION: u16 = 0;

    pub fn new(status: ResultStatus) -> Self {
        Self {
            status,
            all_index_results: Vec::new(),
        }
    }

    pub fn estimate_buffer_size(&self) -> usize {
        let mut sum = 2 + 2 + 1 + 4; // major(u16) + mirror(u16) + status(u8) + vec_len(u32)
        for index_res in &self.all_index_results {
            sum += simple_serialization::estimate_string_size(&index_res.index_name);
            sum += 4; // result_num (u32)
            sum += 1; // with_meta (bool)
            let n = index_res.results.results.len();
            sum += n * (std::mem::size_of::<SizeType>() + std::mem::size_of::<f32>());
            if index_res.results.with_meta {
                for r in &index_res.results.results {
                    sum += simple_serialization::estimate_bytes_size(&r.meta);
                }
            }
        }
        sum
    }

    pub fn write(&self, buffer: &mut [u8]) -> SptagResult<usize> {
        let needed = self.estimate_buffer_size();
        if buffer.len() < needed {
            return Err(ErrorCode::MemoryOverFlow);
        }
        let mut cursor = Cursor::new(buffer);
        self.write_to_writer(&mut cursor)?;
        Ok(cursor.position() as usize)
    }

    pub fn write_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        writer.write_u16::<LittleEndian>(Self::MAJOR_VERSION)?;
        writer.write_u16::<LittleEndian>(Self::MIRROR_VERSION)?;
        writer.write_u8(self.status as u8)?;
        let idx_count =
            u32::try_from(self.all_index_results.len()).map_err(|_| ErrorCode::MemoryOverFlow)?;
        writer.write_u32::<LittleEndian>(idx_count)?;

        for index_res in &self.all_index_results {
            simple_serialization::write_string(writer, &index_res.index_name)?;
            let res_num = u32::try_from(index_res.results.results.len())
                .map_err(|_| ErrorCode::MemoryOverFlow)?;
            writer.write_u32::<LittleEndian>(res_num)?;
            simple_serialization::write_bool(writer, index_res.results.with_meta)?;

            for res in &index_res.results.results {
                simple_serialization::write_size_type(writer, res.vid)?;
                writer.write_f32::<LittleEndian>(res.dist)?;
            }

            if index_res.results.with_meta {
                for res in &index_res.results.results {
                    simple_serialization::write_bytes(writer, &res.meta)?;
                }
            }
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> SptagResult<Vec<u8>> {
        let mut buf = Vec::with_capacity(self.estimate_buffer_size());
        self.write_to_writer(&mut buf)?;
        Ok(buf)
    }

    /// Reads `RemoteSearchResult` from `buffer`, returning bytes consumed.
    pub fn read(&mut self, buffer: &[u8]) -> SptagResult<usize> {
        let mut cursor = Cursor::new(buffer);
        let major_ver = cursor
            .read_u16::<LittleEndian>()
            .map_err(|_| ErrorCode::LackOfInputs)?;
        let _mirror_ver = cursor
            .read_u16::<LittleEndian>()
            .map_err(|_| ErrorCode::LackOfInputs)?;
        if major_ver != Self::MAJOR_VERSION {
            return Err(ErrorCode::FailedParseValue);
        }

        let raw_status = cursor.read_u8().map_err(|_| ErrorCode::LackOfInputs)?;
        self.status = ResultStatus::from_u8(raw_status)?;

        let num_indexes = cursor
            .read_u32::<LittleEndian>()
            .map_err(|_| ErrorCode::LackOfInputs)? as usize;
        if num_indexes > 65536 {
            return Err(ErrorCode::MemoryOverFlow);
        }

        self.all_index_results.clear();
        self.all_index_results.reserve(num_indexes);

        for _ in 0..num_indexes {
            let index_name = simple_serialization::read_string(&mut cursor)?;
            let res_num = cursor
                .read_u32::<LittleEndian>()
                .map_err(|_| ErrorCode::LackOfInputs)? as usize;
            let with_meta = simple_serialization::read_bool(&mut cursor)?;

            let min_pair_bytes = res_num
                .checked_mul(std::mem::size_of::<SizeType>() + std::mem::size_of::<f32>())
                .ok_or(ErrorCode::MemoryOverFlow)?;
            let remaining = buffer.len().saturating_sub(cursor.position() as usize);
            if remaining < min_pair_bytes {
                return Err(ErrorCode::LackOfInputs);
            }

            let mut results_vec = Vec::with_capacity(res_num);
            for _ in 0..res_num {
                let vid = simple_serialization::read_size_type(&mut cursor)?;
                let dist = cursor
                    .read_f32::<LittleEndian>()
                    .map_err(|_| ErrorCode::LackOfInputs)?;
                results_vec.push(BasicResult::new(vid, dist));
            }

            if with_meta {
                for item in &mut results_vec {
                    item.meta = simple_serialization::read_bytes(&mut cursor)?;
                }
            }

            let qr = QueryResult {
                target: Vec::new(),
                quantized_target: None,
                result_num: res_num,
                with_meta,
                results: results_vec,
                visited_nodes: 0,
            };
            self.all_index_results
                .push(IndexSearchResult::new(index_name, qr));
        }

        // Ignore any unconsumed bytes cleanly; cursor.position() gives exact read offset.
        let _ = Read::by_ref(&mut cursor);
        Ok(cursor.position() as usize)
    }

    pub fn from_bytes(buffer: &[u8]) -> SptagResult<Self> {
        let mut res = Self::default();
        res.read(buffer)?;
        Ok(res)
    }
}
