use crate::Helper::base64_encode::{base64_decode, base64_encode};
use crate::Core::definition_list::{ErrorCode, SptagResult};
use crate::Core::vector_index::MetadataSet;
use crate::Core::common_data_structure::{SizeType, MAX_SIZE};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::RwLock;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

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

fn tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push("_tmp");
    PathBuf::from(os)
}

/// Computes delimiter-separated byte offsets over `meta` for `expected_count` items
/// (`expected_count + 1` offsets total), matching `SPTAG::MetadataSet::GetMetadataOffsets`.
pub fn get_metadata_offsets(
    meta: &[u8],
    expected_count: usize,
    delimiter: u8,
) -> SptagResult<Vec<u64>> {
    let offset_len = expected_count + 1;
    let mut offsets = Vec::with_capacity(offset_len);
    offsets.push(0u64);

    for (i, &b) in meta.iter().enumerate() {
        if offsets.len() >= offset_len {
            break;
        }
        if b == delimiter {
            offsets.push((i + 1) as u64);
        }
    }

    if !meta.is_empty() && meta[meta.len() - 1] != delimiter && offsets.len() < offset_len {
        offsets.push(meta.len() as u64);
    }

    if offsets.len() < offset_len {
        return Err(ErrorCode::FailedParseValue);
    }

    Ok(offsets)
}

struct MemMetadataInner {
    base_count: SizeType,
    base_data: Vec<u8>,
    offsets: Vec<u64>,
    new_data: Vec<u8>,
    capacity: usize,
}

/// In-memory metadata store matching `SPTAG::MemMetadataSet`.
///
/// Binary layout matches C++ `MetadataSet.cpp`:
/// - `offsets_file` (`p_metaIndexOut`): `[count: SizeType (LE)][offsets: u64 (LE) * (count + 1)]`
/// - `meta_file` (`p_metaOut`): raw concatenated metadata bytes (`offsets[count]` bytes)
pub struct MemMetadataSet {
    inner: RwLock<MemMetadataInner>,
}

impl Default for MemMetadataSet {
    fn default() -> Self {
        Self::new()
    }
}

impl MemMetadataSet {
    pub fn new() -> Self {
        Self::with_capacity(1024, MAX_SIZE as usize, 10)
    }

    pub fn with_capacity(block_size: usize, capacity: usize, meta_size: usize) -> Self {
        let mut offsets = Vec::with_capacity(block_size.saturating_add(1));
        offsets.push(0u64);
        Self {
            inner: RwLock::new(MemMetadataInner {
                base_count: 0,
                base_data: Vec::new(),
                offsets,
                new_data: Vec::with_capacity(block_size.saturating_mul(meta_size)),
                capacity,
            }),
        }
    }

    /// Creates a `MemMetadataSet` from raw concatenated `meta_bytes` and an `offsets` slice
    /// of length `count + 1` (without the leading `SizeType` header).
    pub fn from_raw_parts(meta_bytes: Vec<u8>, offsets: Vec<u64>) -> SptagResult<Self> {
        if offsets.is_empty() {
            return Err(ErrorCode::EmptyData);
        }
        let count = (offsets.len() - 1) as SizeType;
        let expected_bytes = *offsets.last().unwrap() as usize;
        if meta_bytes.len() < expected_bytes {
            return Err(ErrorCode::FailedParseValue);
        }
        Ok(Self {
            inner: RwLock::new(MemMetadataInner {
                base_count: count,
                base_data: meta_bytes,
                offsets,
                new_data: Vec::new(),
                capacity: MAX_SIZE as usize,
            }),
        })
    }

    /// Creates a `MemMetadataSet` from raw `meta_bytes` and raw `offsets_bytes`
    /// (`(count + 1) * sizeof(u64)` little-endian bytes, matching C++ `MemMetadataSet(ByteArray, ByteArray, SizeType)`).
    pub fn from_buffers(
        meta_bytes: Vec<u8>,
        offsets_bytes: &[u8],
        count: SizeType,
    ) -> SptagResult<Self> {
        if count < 0 {
            return Err(ErrorCode::FailedParseValue);
        }
        let needed_offsets = (count as usize) + 1;
        if offsets_bytes.len() < needed_offsets * std::mem::size_of::<u64>() {
            return Err(ErrorCode::FailedParseValue);
        }
        let mut cursor = Cursor::new(offsets_bytes);
        let mut offsets = Vec::with_capacity(needed_offsets);
        for _ in 0..needed_offsets {
            offsets.push(cursor.read_u64::<LittleEndian>()?);
        }
        Self::from_raw_parts(meta_bytes, offsets)
    }

    /// Creates a `MemMetadataSet` from serialized `(meta_stream, offsets_stream)` buffers
    /// where `offsets_stream` includes the leading `[count: SizeType]` header.
    pub fn load_from_serialized_buffers(
        meta_stream: &[u8],
        offsets_stream: &[u8],
    ) -> SptagResult<Self> {
        let mut meta_cursor = Cursor::new(meta_stream);
        let mut offsets_cursor = Cursor::new(offsets_stream);
        Self::load_from_readers(&mut meta_cursor, &mut offsets_cursor, 0, -1)
    }

    /// Parses delimiter-separated metadata bytes (default `\n`) for `count` items.
    pub fn from_delimited_bytes(
        meta_bytes: &[u8],
        count: SizeType,
        delimiter: u8,
    ) -> SptagResult<Self> {
        if count < 0 {
            return Err(ErrorCode::FailedParseValue);
        }
        let offsets = get_metadata_offsets(meta_bytes, count as usize, delimiter)?;
        let total_len = *offsets.last().unwrap() as usize;
        Self::from_raw_parts(meta_bytes[..total_len].to_vec(), offsets)
    }

    /// Parses newline-delimited Base64-encoded metadata entries into raw binary metadata.
    pub fn from_base64_lines(content: &str) -> SptagResult<Self> {
        let set = Self::new();
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            set.add_base64(trimmed)?;
        }
        Ok(set)
    }

    /// Loads `MemMetadataSet` from readers, optionally slicing `[start, start + count)`
    /// (`count < 0` loads all remaining items), matching `MemMetadataSet::Init`.
    pub fn load_from_readers(
        meta_in: &mut (impl Read + Seek),
        offsets_in: &mut dyn Read,
        start: SizeType,
        count: SizeType,
    ) -> SptagResult<Self> {
        let file_count = read_size_type(offsets_in)?;
        if file_count < 0 {
            return Err(ErrorCode::FailedParseValue);
        }

        let clamped_start = start.clamp(0, file_count);
        let actual_count = if count < 0 || count > file_count - clamped_start {
            file_count - clamped_start
        } else {
            count
        };

        let total_offsets = (file_count as usize) + 1;
        let mut tmp = Vec::with_capacity(total_offsets);
        for _ in 0..total_offsets {
            tmp.push(offsets_in.read_u64::<LittleEndian>()?);
        }

        let s_idx = clamped_start as usize;
        let e_idx = s_idx + (actual_count as usize);
        let base_offset = tmp[s_idx];

        let mut offsets = Vec::with_capacity((actual_count as usize) + 1);
        for &off in &tmp[s_idx..=e_idx] {
            offsets.push(off.saturating_sub(base_offset));
        }

        let byte_len = offsets[actual_count as usize] as usize;
        let mut base_data = vec![0u8; byte_len];
        if byte_len > 0 {
            meta_in.seek(SeekFrom::Start(base_offset))?;
            meta_in.read_exact(&mut base_data)?;
        }

        Ok(Self {
            inner: RwLock::new(MemMetadataInner {
                base_count: actual_count,
                base_data,
                offsets,
                new_data: Vec::new(),
                capacity: MAX_SIZE as usize,
            }),
        })
    }

    pub fn load_from_files(meta_file: &Path, offsets_file: &Path) -> SptagResult<Self> {
        Self::load_from_files_range(meta_file, offsets_file, 0, -1)
    }

    pub fn load_from_files_range(
        meta_file: &Path,
        offsets_file: &Path,
        start: SizeType,
        count: SizeType,
    ) -> SptagResult<Self> {
        let f_meta = File::open(meta_file).map_err(|_| ErrorCode::FailedOpenFile)?;
        let f_idx = File::open(offsets_file).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut meta_reader = BufReader::new(f_meta);
        let mut idx_reader = BufReader::new(f_idx);
        Self::load_from_readers(&mut meta_reader, &mut idx_reader, start, count)
    }

    pub fn available(&self) -> bool {
        self.inner.read().offsets.len() > 1
    }

    /// Returns `(meta_payload_bytes, offsets_index_bytes)` matching `MetadataSet::BufferSize()`.
    pub fn buffer_size(&self) -> (u64, u64) {
        let g = self.inner.read();
        let meta_bytes = *g.offsets.last().unwrap_or(&0);
        let idx_bytes = (std::mem::size_of::<SizeType>()
            + std::mem::size_of::<u64>() * g.offsets.len()) as u64;
        (meta_bytes, idx_bytes)
    }

    /// Adds a UTF-8 string metadata entry.
    pub fn add_str(&self, s: &str) {
        self.add(s.as_bytes());
    }

    /// Decodes a Base64 string and adds the decoded bytes as metadata.
    pub fn add_base64(&self, b64: &str) -> SptagResult<()> {
        let decoded = base64_decode(b64)?;
        self.add(&decoded);
        Ok(())
    }

    /// Returns metadata at `vector_id` decoded as UTF-8 if valid.
    pub fn get_metadata_string(&self, vector_id: SizeType) -> Option<String> {
        let bytes = self.get_metadata(vector_id)?;
        String::from_utf8(bytes).ok()
    }

    /// Returns metadata at `vector_id` encoded as standard Base64.
    pub fn get_metadata_base64(&self, vector_id: SizeType) -> Option<String> {
        let bytes = self.get_metadata(vector_id)?;
        Some(base64_encode(&bytes))
    }

    /// Produces a compacted `MemMetadataSet` containing only the entries in `indices`,
    /// matching `MetadataSet::RefineMetadata`.
    pub fn refine_metadata(&self, indices: &[SizeType]) -> MemMetadataSet {
        let refined = MemMetadataSet::new();
        for &idx in indices {
            let bytes = self.get_metadata(idx).unwrap_or_default();
            refined.add(&bytes);
        }
        refined
    }
}

impl MetadataSet for MemMetadataSet {
    fn get_metadata(&self, vector_id: SizeType) -> Option<Vec<u8>> {
        let g = self.inner.read();
        let total = (g.offsets.len() - 1) as SizeType;
        if vector_id < 0 || vector_id >= total {
            return None;
        }
        let idx = vector_id as usize;
        let start = g.offsets[idx] as usize;
        let end = g.offsets[idx + 1] as usize;
        let len = end.saturating_sub(start);

        if vector_id < g.base_count {
            Some(g.base_data[start..start + len].to_vec())
        } else {
            let base_end = g.offsets[g.base_count as usize] as usize;
            let rel_start = start - base_end;
            Some(g.new_data[rel_start..rel_start + len].to_vec())
        }
    }

    fn count(&self) -> SizeType {
        let g = self.inner.read();
        (g.offsets.len() - 1) as SizeType
    }

    fn byte_size(&self) -> usize {
        let g = self.inner.read();
        *g.offsets.last().unwrap_or(&0) as usize
    }

    fn add(&self, data: &[u8]) {
        let mut g = self.inner.write();
        if g.offsets.len() - 1 >= g.capacity {
            return;
        }
        let next_off = *g.offsets.last().unwrap_or(&0) + (data.len() as u64);
        g.new_data.extend_from_slice(data);
        g.offsets.push(next_off);
    }

    fn add_batch(&self, other: &dyn MetadataSet) {
        let n = other.count();
        for i in 0..n {
            if let Some(m) = other.get_metadata(i) {
                self.add(&m);
            } else {
                self.add(&[]);
            }
        }
    }

    fn save_metadata(&self, meta_out: &mut dyn Write, offsets_out: &mut dyn Write) -> SptagResult<()> {
        let g = self.inner.read();
        let count = (g.offsets.len() - 1) as SizeType;
        write_size_type(offsets_out, count)?;
        for &off in &g.offsets {
            offsets_out.write_u64::<LittleEndian>(off)?;
        }

        let base_bytes = g.offsets[g.base_count as usize] as usize;
        if base_bytes > 0 {
            meta_out.write_all(&g.base_data[..base_bytes])?;
        }
        if !g.new_data.is_empty() {
            let new_bytes = (g.offsets[count as usize] as usize) - base_bytes;
            meta_out.write_all(&g.new_data[..new_bytes])?;
        }
        Ok(())
    }

    fn save_to_files(&self, meta_file: &Path, offsets_file: &Path) -> SptagResult<()> {
        let meta_tmp = tmp_path_for(meta_file);
        let idx_tmp = tmp_path_for(offsets_file);
        {
            let f_meta = File::create(&meta_tmp).map_err(|_| ErrorCode::FailedCreateFile)?;
            let f_idx = File::create(&idx_tmp).map_err(|_| ErrorCode::FailedCreateFile)?;
            let mut w_meta = BufWriter::new(f_meta);
            let mut w_idx = BufWriter::new(f_idx);
            self.save_metadata(&mut w_meta, &mut w_idx)?;
            w_meta.flush()?;
            w_idx.flush()?;
        }
        if meta_file.exists() {
            fs::remove_file(meta_file)?;
        }
        if offsets_file.exists() {
            fs::remove_file(offsets_file)?;
        }
        fs::rename(&meta_tmp, meta_file)?;
        fs::rename(&idx_tmp, offsets_file)?;
        Ok(())
    }
}

struct FileMetadataInner {
    meta_path: PathBuf,
    file: Option<File>,
    base_count: SizeType,
    offsets: Vec<u64>,
    new_data: Vec<u8>,
}

/// On-disk metadata store with in-memory `u64` offset table and append buffer,
/// matching `SPTAG::FileMetadataSet`.
pub struct FileMetadataSet {
    inner: RwLock<FileMetadataInner>,
}

impl FileMetadataSet {
    pub fn open(meta_file: &Path, offsets_file: &Path) -> SptagResult<Self> {
        Self::open_with_options(meta_file, offsets_file, 1024 * 1024, MAX_SIZE as usize, 10)
    }

    pub fn open_with_options(
        meta_file: &Path,
        offsets_file: &Path,
        block_size: usize,
        _capacity: usize,
        meta_size: usize,
    ) -> SptagResult<Self> {
        let f_meta = File::open(meta_file).map_err(|_| ErrorCode::FailedOpenFile)?;
        let f_idx = File::open(offsets_file).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut idx_reader = BufReader::new(f_idx);

        let count = read_size_type(&mut idx_reader)?;
        if count < 0 {
            return Err(ErrorCode::FailedParseValue);
        }

        let offset_len = (count as usize) + 1;
        let mut offsets = Vec::with_capacity(offset_len.max(block_size.min(65536)));
        for _ in 0..offset_len {
            offsets.push(idx_reader.read_u64::<LittleEndian>()?);
        }

        Ok(Self {
            inner: RwLock::new(FileMetadataInner {
                meta_path: meta_file.to_path_buf(),
                file: Some(f_meta),
                base_count: count,
                offsets,
                new_data: Vec::with_capacity(block_size.min(4096).saturating_mul(meta_size)),
            }),
        })
    }

    pub fn available(&self) -> bool {
        let g = self.inner.read();
        g.file.is_some() && g.offsets.len() > 1
    }

    pub fn buffer_size(&self) -> (u64, u64) {
        let g = self.inner.read();
        let meta_bytes = *g.offsets.last().unwrap_or(&0);
        let idx_bytes = (std::mem::size_of::<SizeType>()
            + std::mem::size_of::<u64>() * g.offsets.len()) as u64;
        (meta_bytes, idx_bytes)
    }
}

impl MetadataSet for FileMetadataSet {
    fn get_metadata(&self, vector_id: SizeType) -> Option<Vec<u8>> {
        let mut g = self.inner.write();
        let total = (g.offsets.len() - 1) as SizeType;
        if vector_id < 0 || vector_id >= total {
            return None;
        }
        let idx = vector_id as usize;
        let start = g.offsets[idx];
        let bytes = (g.offsets[idx + 1] - start) as usize;

        if vector_id < g.base_count {
            let file = g.file.as_mut()?;
            let mut buf = vec![0u8; bytes];
            if bytes > 0 {
                file.seek(SeekFrom::Start(start)).ok()?;
                file.read_exact(&mut buf).ok()?;
            }
            Some(buf)
        } else {
            let base_end = g.offsets[g.base_count as usize];
            let rel_start = (start - base_end) as usize;
            Some(g.new_data[rel_start..rel_start + bytes].to_vec())
        }
    }

    fn count(&self) -> SizeType {
        let g = self.inner.read();
        (g.offsets.len() - 1) as SizeType
    }

    fn byte_size(&self) -> usize {
        let g = self.inner.read();
        *g.offsets.last().unwrap_or(&0) as usize
    }

    fn add(&self, data: &[u8]) {
        let mut g = self.inner.write();
        let next_off = *g.offsets.last().unwrap_or(&0) + (data.len() as u64);
        g.new_data.extend_from_slice(data);
        g.offsets.push(next_off);
    }

    fn add_batch(&self, other: &dyn MetadataSet) {
        let n = other.count();
        for i in 0..n {
            if let Some(m) = other.get_metadata(i) {
                self.add(&m);
            } else {
                self.add(&[]);
            }
        }
    }

    fn save_metadata(&self, meta_out: &mut dyn Write, offsets_out: &mut dyn Write) -> SptagResult<()> {
        let mut g = self.inner.write();
        let count = (g.offsets.len() - 1) as SizeType;
        write_size_type(offsets_out, count)?;
        for &off in &g.offsets {
            offsets_out.write_u64::<LittleEndian>(off)?;
        }

        let base_bytes = g.offsets[g.base_count as usize] as usize;
        if base_bytes > 0 {
            let file = g.file.as_mut().ok_or(ErrorCode::EmptyDiskIO)?;
            file.seek(SeekFrom::Start(0))?;
            let mut remaining = base_bytes;
            let mut buf = vec![0u8; remaining.min(1_000_000)];
            while remaining > 0 {
                let to_read = remaining.min(buf.len());
                file.read_exact(&mut buf[..to_read])?;
                meta_out.write_all(&buf[..to_read])?;
                remaining -= to_read;
            }
        }

        if !g.new_data.is_empty() {
            meta_out.write_all(&g.new_data)?;
        }
        Ok(())
    }

    fn save_to_files(&self, meta_file: &Path, offsets_file: &Path) -> SptagResult<()> {
        let meta_tmp = tmp_path_for(meta_file);
        let idx_tmp = tmp_path_for(offsets_file);
        {
            let f_meta = File::create(&meta_tmp).map_err(|_| ErrorCode::FailedCreateFile)?;
            let f_idx = File::create(&idx_tmp).map_err(|_| ErrorCode::FailedCreateFile)?;
            let mut w_meta = BufWriter::new(f_meta);
            let mut w_idx = BufWriter::new(f_idx);
            self.save_metadata(&mut w_meta, &mut w_idx)?;
            w_meta.flush()?;
            w_idx.flush()?;
        }

        let mut g = self.inner.write();
        let saving_in_place = g.meta_path == meta_file;
        if saving_in_place {
            // Release Windows file handle before removing/renaming over the backing file.
            g.file = None;
        }
        if meta_file.exists() {
            fs::remove_file(meta_file)?;
        }
        if offsets_file.exists() {
            fs::remove_file(offsets_file)?;
        }
        fs::rename(&meta_tmp, meta_file)?;
        fs::rename(&idx_tmp, offsets_file)?;

        if saving_in_place {
            let reopened = File::open(meta_file).map_err(|_| ErrorCode::FailedOpenFile)?;
            g.file = Some(reopened);
            g.base_count = (g.offsets.len() - 1) as SizeType;
            g.new_data.clear();
        }
        Ok(())
    }
}
