use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::RwLock;
use sptag_common::{ErrorCode, MetadataSet, SizeType, SptagResult};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

struct MemMetadataInner {
    data: Vec<u8>,
    offsets: Vec<u64>,
}

/// In-memory `MetadataSet` matching `SPTAG::MemMetadataSet`.
/// Binary format:
/// - `metadataIndex.bin`: `[count: SizeType][(count + 1) * u64 LE]`
/// - `metadata.bin`: `[offsets[count] raw bytes]`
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
        Self {
            inner: RwLock::new(MemMetadataInner {
                data: Vec::new(),
                offsets: vec![0],
            }),
        }
    }

    pub fn from_entries<I, B>(entries: I) -> Self
    where
        I: IntoIterator<Item = B>,
        B: AsRef<[u8]>,
    {
        let mut data = Vec::new();
        let mut offsets = vec![0u64];
        for entry in entries {
            let bytes = entry.as_ref();
            data.extend_from_slice(bytes);
            offsets.push(data.len() as u64);
        }
        Self {
            inner: RwLock::new(MemMetadataInner { data, offsets }),
        }
    }

    pub fn from_raw_parts(data: Vec<u8>, offsets: Vec<u64>) -> SptagResult<Self> {
        if offsets.is_empty() || *offsets.last().unwrap() as usize > data.len() {
            return Err(ErrorCode::FailedParseValue);
        }
        Ok(Self {
            inner: RwLock::new(MemMetadataInner { data, offsets }),
        })
    }

    pub fn load_from_readers(
        meta_in: &mut dyn Read,
        offsets_in: &mut dyn Read,
    ) -> SptagResult<Self> {
        let mut cnt_bytes = [0u8; std::mem::size_of::<SizeType>()];
        offsets_in.read_exact(&mut cnt_bytes)?;
        let count = SizeType::from_le_bytes(cnt_bytes);

        if count < 0 {
            return Err(ErrorCode::FailedParseValue);
        }
        let n = count as usize;
        let mut offsets = Vec::with_capacity(n + 1);
        for _ in 0..=n {
            offsets.push(offsets_in.read_u64::<LittleEndian>()?);
        }
        let total_bytes = offsets[n] as usize;
        let mut data = vec![0u8; total_bytes];
        meta_in.read_exact(&mut data)?;
        Ok(Self {
            inner: RwLock::new(MemMetadataInner { data, offsets }),
        })
    }

    pub fn load_from_files(meta_file: &Path, offsets_file: &Path) -> SptagResult<Self> {
        let mf = File::open(meta_file).map_err(|_| ErrorCode::FailedOpenFile)?;
        let of = File::open(offsets_file).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut mr = BufReader::new(mf);
        let mut or = BufReader::new(of);
        Self::load_from_readers(&mut mr, &mut or)
    }

    pub fn refine_from(source: &dyn MetadataSet, indices: &[SizeType]) -> Self {
        let refined = Self::new();
        for &idx in indices {
            if let Some(bytes) = source.get_metadata(idx) {
                refined.add(&bytes);
            } else {
                refined.add(&[]);
            }
        }
        refined
    }
}

impl MetadataSet for MemMetadataSet {
    fn get_metadata(&self, vector_id: SizeType) -> Option<Vec<u8>> {
        let g = self.inner.read();
        let count = (g.offsets.len() - 1) as SizeType;
        if vector_id < 0 || vector_id >= count {
            return None;
        }
        let idx = vector_id as usize;
        let start = g.offsets[idx] as usize;
        let end = g.offsets[idx + 1] as usize;
        Some(g.data[start..end].to_vec())
    }

    fn count(&self) -> SizeType {
        let g = self.inner.read();
        (g.offsets.len() - 1) as SizeType
    }

    fn byte_size(&self) -> usize {
        self.inner.read().data.len()
    }

    fn add(&self, data: &[u8]) {
        let mut g = self.inner.write();
        g.data.extend_from_slice(data);
        let next_off = g.data.len() as u64;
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

    fn save_metadata(
        &self,
        meta_out: &mut dyn Write,
        offsets_out: &mut dyn Write,
    ) -> SptagResult<()> {
        let g = self.inner.read();
        let count = (g.offsets.len() - 1) as SizeType;
        offsets_out.write_all(&count.to_le_bytes())?;

        for &off in &g.offsets {
            offsets_out.write_u64::<LittleEndian>(off)?;
        }
        let total = *g.offsets.last().unwrap_or(&0) as usize;
        meta_out.write_all(&g.data[..total])?;
        Ok(())
    }

    fn save_to_files(&self, meta_file: &Path, offsets_file: &Path) -> SptagResult<()> {
        let mf = File::create(meta_file).map_err(|_| ErrorCode::FailedCreateFile)?;
        let of = File::create(offsets_file).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut mw = BufWriter::new(mf);
        let mut ow = BufWriter::new(of);
        self.save_metadata(&mut mw, &mut ow)?;
        mw.flush()?;
        ow.flush()?;
        Ok(())
    }
}
