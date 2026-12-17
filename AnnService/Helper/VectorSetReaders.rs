use crate::Core::definition_list::{ErrorCode, SptagResult};
use crate::Helper::simple_ini_reader::{str_utils, StringConvert};
use crate::Core::metadata_set::{FileMetadataSet, MemMetadataSet};
use crate::Core::vector_index::MetadataSet;
use crate::Core::common_data_structure::{DimensionType, SizeType, VectorFileType, VectorValueType};
use crate::Core::vector_set::BasicVectorSet;
use byteorder::{LittleEndian, WriteBytesExt};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Configuration options matching `SPTAG::Helper::ReaderOptions`.
#[derive(Debug, Clone)]
pub struct ReaderOptions {
    pub input_value_type: VectorValueType,
    pub dimension: DimensionType,
    pub input_file_type: VectorFileType,
    pub vector_delimiter: String,
    pub thread_num: u32,
    pub normalized: bool,
}

impl ReaderOptions {
    pub fn new(
        value_type: VectorValueType,
        dimension: DimensionType,
        file_type: VectorFileType,
    ) -> Self {
        Self {
            input_value_type: value_type,
            dimension,
            input_file_type: file_type,
            vector_delimiter: "|".to_string(),
            thread_num: 32,
            normalized: false,
        }
    }

    pub fn with_delimiter(mut self, delimiter: impl Into<String>) -> Self {
        self.vector_delimiter = delimiter.into();
        self
    }

    pub fn with_threads(mut self, thread_num: u32) -> Self {
        self.thread_num = thread_num;
        self
    }

    pub fn with_normalized(mut self, normalized: bool) -> Self {
        self.normalized = normalized;
        self
    }
}

/// Abstract vector & metadata reader matching `SPTAG::Helper::VectorSetReader`.
pub trait VectorSetReader: Send + Sync {
    fn load_file(&mut self, file_paths: &str) -> SptagResult<()>;

    fn load_path(&mut self, path: &Path) -> SptagResult<()> {
        let s = path.to_str().ok_or(ErrorCode::FailedOpenFile)?;
        self.load_file(s)
    }

    fn get_vector_set(&self, start: SizeType, end: SizeType) -> SptagResult<BasicVectorSet>;

    fn get_all_vectors(&self) -> SptagResult<BasicVectorSet> {
        self.get_vector_set(0, -1)
    }

    fn get_metadata_set(&self) -> SptagResult<Option<Arc<dyn MetadataSet>>>;

    fn is_normalized(&self) -> bool;

    /// Returns the backing `DEFAULT`-format file path when this reader directly streams an entire
    /// single disk file (and `None` for in-memory or non-DEFAULT readers).
    fn default_file_path(&self) -> Option<&Path> {
        None
    }
}

/// Factory matching `VectorSetReader::CreateInstance`.
pub fn create_vector_reader(options: ReaderOptions) -> SptagResult<Box<dyn VectorSetReader>> {
    match options.input_file_type {
        VectorFileType::DEFAULT => Ok(Box::new(DefaultVectorReader::new(options))),
        VectorFileType::XVEC => Ok(Box::new(XvecVectorReader::new(options))),
        VectorFileType::TXT => Ok(Box::new(TxtVectorReader::new(options))),
        VectorFileType::Undefined => Err(ErrorCode::FailedParseValue),
    }
}

/// Binary reader for SPTAG `DEFAULT` format (`[count: SizeType][dim: DimensionType][payload]`,
/// optionally comma-paired with `,metadata.bin,metadataindex.bin`).
pub struct DefaultVectorReader {
    options: ReaderOptions,
    vector_path: Option<PathBuf>,
    meta_content_path: Option<PathBuf>,
    meta_index_path: Option<PathBuf>,
}

impl DefaultVectorReader {
    pub fn new(options: ReaderOptions) -> Self {
        Self {
            options,
            vector_path: None,
            meta_content_path: None,
            meta_index_path: None,
        }
    }
}

impl VectorSetReader for DefaultVectorReader {
    fn load_file(&mut self, file_paths: &str) -> SptagResult<()> {
        let files = str_utils::split_string(file_paths, ",");
        if files.is_empty() {
            return Err(ErrorCode::FailedOpenFile);
        }
        let vpath = PathBuf::from(&files[0]);
        if !vpath.exists() {
            return Err(ErrorCode::FailedOpenFile);
        }
        self.vector_path = Some(vpath);
        if files.len() >= 3 {
            self.meta_content_path = Some(PathBuf::from(&files[1]));
            self.meta_index_path = Some(PathBuf::from(&files[2]));
        } else {
            self.meta_content_path = None;
            self.meta_index_path = None;
        }
        Ok(())
    }

    fn get_vector_set(&self, start: SizeType, end: SizeType) -> SptagResult<BasicVectorSet> {
        let path = self.vector_path.as_ref().ok_or(ErrorCode::FailedOpenFile)?;
        let vs = BasicVectorSet::load_range(path, self.options.input_value_type, start, end)?;
        if self.options.dimension > 0 && vs.dimension() != self.options.dimension {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        Ok(vs)
    }

    fn get_metadata_set(&self) -> SptagResult<Option<Arc<dyn MetadataSet>>> {
        if let (Some(meta_path), Some(idx_path)) = (&self.meta_content_path, &self.meta_index_path)
        {
            if meta_path.exists() && idx_path.exists() {
                let fms = FileMetadataSet::open(meta_path, idx_path)?;
                return Ok(Some(Arc::new(fms)));
            }
        }
        Ok(None)
    }

    fn is_normalized(&self) -> bool {
        self.options.normalized
    }

    fn default_file_path(&self) -> Option<&Path> {
        self.vector_path.as_deref()
    }
}

/// Reads an `.fvecs` / `.ivecs` / `.bvecs` stream (`[dim: i32 (LE)][dim * elem]` per record).
pub fn read_xvec_reader(
    reader: &mut dyn Read,
    value_type: VectorValueType,
    expected_dim: DimensionType,
) -> SptagResult<BasicVectorSet> {
    if value_type == VectorValueType::Undefined {
        return Err(ErrorCode::FailedParseValue);
    }
    let elem_size = value_type.element_size();
    let mut resolved_dim = expected_dim;
    let mut data = Vec::new();
    let mut count: SizeType = 0;

    loop {
        let mut dim_bytes = [0u8; 4];
        match reader.read_exact(&mut dim_bytes) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        }
        let dim = i32::from_le_bytes(dim_bytes);
        if dim <= 0 {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        if resolved_dim <= 0 {
            resolved_dim = dim;
        } else if dim != resolved_dim {
            return Err(ErrorCode::DimensionSizeMismatch);
        }

        let row_bytes = (dim as usize)
            .checked_mul(elem_size)
            .ok_or(ErrorCode::MemoryOverFlow)?;
        let cur_len = data.len();
        data.resize(cur_len + row_bytes, 0u8);
        reader.read_exact(&mut data[cur_len..cur_len + row_bytes])?;
        count = count.checked_add(1).ok_or(ErrorCode::MemoryOverFlow)?;
    }

    BasicVectorSet::from_bytes(data, value_type, resolved_dim.max(0), count)
}

/// Writes a `BasicVectorSet` in `.fvecs` / `.ivecs` / `.bvecs` format (`[dim: i32 (LE)][row]` per row).
pub fn write_xvec_file(path: &Path, vectors: &BasicVectorSet) -> SptagResult<()> {
    let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
    let mut writer = BufWriter::new(file);
    let dim = vectors.dimension();
    for i in 0..vectors.count() {
        writer.write_i32::<LittleEndian>(dim)?;
        if let Some(row) = vectors.get_vector(i) {
            writer.write_all(row)?;
        }
    }
    writer.flush()?;
    Ok(())
}

/// Reader for `.fvecs` / `.ivecs` / `.bvecs` (`XVEC`) files matching `SPTAG::Helper::XvecVectorReader`.
pub struct XvecVectorReader {
    options: ReaderOptions,
    loaded: Option<BasicVectorSet>,
}

impl XvecVectorReader {
    pub fn new(options: ReaderOptions) -> Self {
        Self {
            options,
            loaded: None,
        }
    }
}

impl VectorSetReader for XvecVectorReader {
    fn load_file(&mut self, file_paths: &str) -> SptagResult<()> {
        let files = str_utils::split_string(file_paths, ",");
        if files.is_empty() {
            return Err(ErrorCode::FailedOpenFile);
        }

        let mut combined: Option<BasicVectorSet> = None;
        for f in &files {
            let file = File::open(f).map_err(|_| ErrorCode::FailedOpenFile)?;
            let mut reader = BufReader::new(file);
            let expected_dim = combined
                .as_ref()
                .map(|vs| vs.dimension())
                .unwrap_or(self.options.dimension);
            let part = read_xvec_reader(&mut reader, self.options.input_value_type, expected_dim)?;
            match &mut combined {
                None => combined = Some(part),
                Some(acc) => {
                    if part.count() > 0 {
                        if acc.count() == 0 && acc.dimension() == 0 {
                            *acc = part;
                        } else if acc.dimension() != part.dimension() {
                            return Err(ErrorCode::DimensionSizeMismatch);
                        } else {
                            acc.append(part.data(), part.count())?;
                        }
                    }
                }
            }
        }

        self.loaded = combined;
        Ok(())
    }

    fn get_vector_set(&self, start: SizeType, end: SizeType) -> SptagResult<BasicVectorSet> {
        let vs = self.loaded.as_ref().ok_or(ErrorCode::EmptyData)?;
        Ok(vs.slice_range(start, end))
    }

    fn get_metadata_set(&self) -> SptagResult<Option<Arc<dyn MetadataSet>>> {
        Ok(None)
    }

    fn is_normalized(&self) -> bool {
        self.options.normalized
    }
}

fn parse_typed_vector_into<T: StringConvert + bytemuck::Pod>(
    vec_str: &str,
    delimiter: &str,
    dim: usize,
    out_bytes: &mut Vec<u8>,
) -> SptagResult<()> {
    let mut count = 0usize;
    let delim = if delimiter.is_empty() { " \t," } else { delimiter };

    for token in vec_str.split(|ch: char| delim.contains(ch)) {
        if token.is_empty() {
            continue;
        }
        if count >= dim {
            return Err(ErrorCode::FailedParseValue);
        }
        let val = T::parse_sptag(token).ok_or(ErrorCode::FailedParseValue)?;
        out_bytes.extend_from_slice(bytemuck::bytes_of(&val));
        count += 1;
    }

    if count != dim {
        return Err(ErrorCode::FailedParseValue);
    }
    Ok(())
}

/// Reader for `TXT` vector files (`<optional_metadata>\t<v0>|<v1>|...` or `<v0>|<v1>|...`)
/// matching `SPTAG::Helper::TxtVectorReader`.
pub struct TxtVectorReader {
    options: ReaderOptions,
    loaded_vectors: Option<BasicVectorSet>,
    loaded_metadata: Option<Arc<dyn MetadataSet>>,
}

impl TxtVectorReader {
    pub fn new(options: ReaderOptions) -> Self {
        Self {
            options,
            loaded_vectors: None,
            loaded_metadata: None,
        }
    }

    pub fn load_from_bufread(&mut self, mut reader: impl BufRead) -> SptagResult<()> {
        if self.options.dimension <= 0 || self.options.input_value_type == VectorValueType::Undefined
        {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let dim = self.options.dimension as usize;
        let elem_size = self.options.input_value_type.element_size();
        let mut vec_bytes = Vec::new();
        let meta_set = MemMetadataSet::new();
        let mut has_any_metadata = false;
        let mut count: SizeType = 0;

        let mut raw_line = String::new();
        loop {
            raw_line.clear();
            let n = reader.read_line(&mut raw_line)?;
            if n == 0 {
                break;
            }
            let line = raw_line.trim_end_matches(&['\r', '\n'][..]);
            if line.is_empty() {
                continue;
            }

            // If a '\t' exists and is not itself a vector delimiter (or when '\t' separates metadata
            // from the vector payload as in C++ `TxtReader.cpp`), split on the last '\t'.
            let (meta_opt, vec_part) = if !self.options.vector_delimiter.contains('\t') {
                if let Some(tab_pos) = line.rfind('\t') {
                    has_any_metadata = true;
                    (Some(line[..tab_pos].as_bytes()), &line[tab_pos + 1..])
                } else {
                    (None, line)
                }
            } else {
                (None, line)
            };

            vec_bytes.reserve(dim * elem_size);
            match self.options.input_value_type {
                VectorValueType::Int8 => parse_typed_vector_into::<i8>(
                    vec_part,
                    &self.options.vector_delimiter,
                    dim,
                    &mut vec_bytes,
                )?,
                VectorValueType::UInt8 => parse_typed_vector_into::<u8>(
                    vec_part,
                    &self.options.vector_delimiter,
                    dim,
                    &mut vec_bytes,
                )?,
                VectorValueType::Int16 => parse_typed_vector_into::<i16>(
                    vec_part,
                    &self.options.vector_delimiter,
                    dim,
                    &mut vec_bytes,
                )?,
                VectorValueType::Float => parse_typed_vector_into::<f32>(
                    vec_part,
                    &self.options.vector_delimiter,
                    dim,
                    &mut vec_bytes,
                )?,
                VectorValueType::Undefined => return Err(ErrorCode::FailedParseValue),
            }

            meta_set.add(meta_opt.unwrap_or(&[]));
            count = count.checked_add(1).ok_or(ErrorCode::MemoryOverFlow)?;
        }

        let vs = BasicVectorSet::from_bytes(
            vec_bytes,
            self.options.input_value_type,
            self.options.dimension,
            count,
        )?;
        self.loaded_vectors = Some(vs);
        self.loaded_metadata = if has_any_metadata {
            Some(Arc::new(meta_set))
        } else {
            None
        };
        Ok(())
    }
}

impl VectorSetReader for TxtVectorReader {
    fn load_file(&mut self, file_paths: &str) -> SptagResult<()> {
        let files = str_utils::split_string(file_paths, ",");
        if files.is_empty() {
            return Err(ErrorCode::FailedOpenFile);
        }

        let mut combined_vecs =
            BasicVectorSet::new(self.options.input_value_type, self.options.dimension);
        let combined_meta = MemMetadataSet::new();
        let mut any_meta = false;

        for f in &files {
            let file = File::open(f).map_err(|_| ErrorCode::FailedOpenFile)?;
            let mut sub_reader = TxtVectorReader::new(self.options.clone());
            sub_reader.load_from_bufread(BufReader::new(file))?;
            let sub_vs = sub_reader.get_all_vectors()?;
            let sub_count = sub_vs.count();
            combined_vecs.append(sub_vs.data(), sub_count)?;

            if let Some(m) = sub_reader.get_metadata_set()? {
                any_meta = true;
                combined_meta.add_batch(m.as_ref());
            } else {
                for _ in 0..sub_count {
                    combined_meta.add(&[]);
                }
            }
        }

        self.loaded_vectors = Some(combined_vecs);
        self.loaded_metadata = if any_meta {
            Some(Arc::new(combined_meta))
        } else {
            None
        };
        Ok(())
    }

    fn get_vector_set(&self, start: SizeType, end: SizeType) -> SptagResult<BasicVectorSet> {
        let vs = self.loaded_vectors.as_ref().ok_or(ErrorCode::EmptyData)?;
        Ok(vs.slice_range(start, end))
    }

    fn get_metadata_set(&self) -> SptagResult<Option<Arc<dyn MetadataSet>>> {
        Ok(self.loaded_metadata.clone())
    }

    fn is_normalized(&self) -> bool {
        self.options.normalized
    }
}

/// In-memory `VectorSetReader` matching `SPTAG::Helper::MemoryVectorReader` (`MemoryReader.h`).
pub struct MemoryVectorReader {
    options: ReaderOptions,
    vectors: BasicVectorSet,
    metadata: Option<Arc<dyn MetadataSet>>,
}

impl MemoryVectorReader {
    pub fn new(options: ReaderOptions, vectors: BasicVectorSet) -> Self {
        Self {
            options,
            vectors,
            metadata: None,
        }
    }

    pub fn with_metadata(
        options: ReaderOptions,
        vectors: BasicVectorSet,
        metadata: Option<Arc<dyn MetadataSet>>,
    ) -> Self {
        Self {
            options,
            vectors,
            metadata,
        }
    }
}

impl VectorSetReader for MemoryVectorReader {
    fn load_file(&mut self, _file_paths: &str) -> SptagResult<()> {
        Ok(())
    }

    fn get_vector_set(&self, start: SizeType, end: SizeType) -> SptagResult<BasicVectorSet> {
        Ok(self.vectors.slice_range(start, end))
    }

    fn get_metadata_set(&self) -> SptagResult<Option<Arc<dyn MetadataSet>>> {
        Ok(self.metadata.clone())
    }

    fn is_normalized(&self) -> bool {
        self.options.normalized
    }
}
