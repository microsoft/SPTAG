use crate::Core::definition_list::{ErrorCode, SptagResult};
use crate::Core::common_data_structure::{DimensionType, SizeType, MAX_SIZE};
use bytemuck::Pod;
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::RwLock;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Block-segmented 2D dataset matching `SPTAG::COMMON::Dataset<T>`.
/// Phase 1: uses `RwLock` around structural metadata + fixed/growable block list so concurrent
/// readers and `add_batch` callers are 100% memory-safe in Safe Rust while preserving exact C++ binary layout.
pub struct Dataset<T: Pod> {
    inner: RwLock<DatasetInner<T>>,
}

struct DatasetInner<T: Pod> {
    name: String,
    rows: SizeType,
    cols: DimensionType,
    base_data: Vec<T>,
    inc_rows: SizeType,
    max_rows: SizeType,
    rows_in_block_ex: usize,
    rows_in_block_mask: usize,
    inc_blocks: Vec<Box<[T]>>,
    default_byte: u8,
}

impl<T: Pod> Default for Dataset<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Pod> Dataset<T> {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(DatasetInner {
                name: "Data".to_string(),
                rows: 0,
                cols: 1,
                base_data: Vec::new(),
                inc_rows: 0,
                max_rows: MAX_SIZE,
                rows_in_block_ex: 10,
                rows_in_block_mask: 1023,
                inc_blocks: Vec::new(),
                default_byte: 0xff,
            }),
        }
    }

    pub fn with_shape(
        rows: SizeType,
        cols: DimensionType,
        rows_in_block: SizeType,
        capacity: SizeType,
        init_data: Option<&[T]>,
    ) -> Self {
        let ds = Self::new();
        ds.initialize(rows, cols, rows_in_block, capacity, init_data);
        ds
    }

    pub fn set_name(&self, name: impl Into<String>) {
        self.inner.write().name = name.into();
    }

    pub fn name(&self) -> String {
        self.inner.read().name.clone()
    }

    pub fn set_default_byte(&self, b: u8) {
        self.inner.write().default_byte = b;
    }

    fn alloc_filled(len: usize, fill_byte: u8) -> Vec<T> {
        let mut v = vec![T::zeroed(); len];
        bytemuck::cast_slice_mut::<T, u8>(&mut v).fill(fill_byte);
        v
    }

    pub fn initialize(
        &self,
        rows: SizeType,
        cols: DimensionType,
        rows_in_block: SizeType,
        capacity: SizeType,
        init_data: Option<&[T]>,
    ) {
        let mut g = self.inner.write();
        g.rows = rows;
        g.cols = cols;
        g.inc_rows = 0;
        g.inc_blocks.clear();
        g.max_rows = capacity.max(rows);

        let block_rows = rows_in_block.max(1) as f64;
        let ex = block_rows.log2().ceil().max(0.0) as usize;
        g.rows_in_block_ex = ex;
        g.rows_in_block_mask = (1usize << ex) - 1;

        let total = (rows.max(0) as usize) * (cols.max(0) as usize);
        if let Some(src) = init_data {
            let mut buf = Self::alloc_filled(total, g.default_byte);
            let copy_len = total.min(src.len());
            buf[..copy_len].copy_from_slice(&src[..copy_len]);
            g.base_data = buf;
        } else {
            g.base_data = Self::alloc_filled(total, g.default_byte);
        }
    }

    #[inline]
    pub fn rows(&self) -> SizeType {
        let g = self.inner.read();
        g.rows + g.inc_rows
    }

    #[inline]
    pub fn cols(&self) -> DimensionType {
        self.inner.read().cols
    }

    #[inline]
    pub fn buffer_size(&self) -> u64 {
        let g = self.inner.read();
        let r = (g.rows + g.inc_rows).max(0) as u64;
        let c = g.cols.max(0) as u64;
        (std::mem::size_of::<SizeType>() + std::mem::size_of::<DimensionType>()) as u64
            + r * c * (std::mem::size_of::<T>() as u64)
    }

    pub fn get_row(&self, index: SizeType) -> Option<Vec<T>> {
        let g = self.inner.read();
        if index < 0 || index >= g.rows + g.inc_rows {
            return None;
        }
        let cols = g.cols as usize;
        if index < g.rows {
            let start = (index as usize) * cols;
            Some(g.base_data[start..start + cols].to_vec())
        } else {
            let inc_idx = (index - g.rows) as usize;
            let blk = inc_idx >> g.rows_in_block_ex;
            let pos = (inc_idx & g.rows_in_block_mask) * cols;
            Some(g.inc_blocks[blk][pos..pos + cols].to_vec())
        }
    }

    pub fn with_row<R>(&self, index: SizeType, f: impl FnOnce(&[T]) -> R) -> Option<R> {
        let g = self.inner.read();
        if index < 0 || index >= g.rows + g.inc_rows {
            return None;
        }
        let cols = g.cols as usize;
        if index < g.rows {
            let start = (index as usize) * cols;
            Some(f(&g.base_data[start..start + cols]))
        } else {
            let inc_idx = (index - g.rows) as usize;
            let blk = inc_idx >> g.rows_in_block_ex;
            let pos = (inc_idx & g.rows_in_block_mask) * cols;
            Some(f(&g.inc_blocks[blk][pos..pos + cols]))
        }
    }

    pub fn with_row_mut<R>(&self, index: SizeType, f: impl FnOnce(&mut [T]) -> R) -> Option<R> {
        let mut g = self.inner.write();
        if index < 0 || index >= g.rows + g.inc_rows {
            return None;
        }
        let cols = g.cols as usize;
        if index < g.rows {
            let start = (index as usize) * cols;
            Some(f(&mut g.base_data[start..start + cols]))
        } else {
            let inc_idx = (index - g.rows) as usize;
            let blk = inc_idx >> g.rows_in_block_ex;
            let pos = (inc_idx & g.rows_in_block_mask) * cols;
            Some(f(&mut g.inc_blocks[blk][pos..pos + cols]))
        }
    }

    pub fn set_row(&self, index: SizeType, values: &[T]) -> SptagResult<()> {
        self.with_row_mut(index, |dst| {
            let n = dst.len().min(values.len());
            dst[..n].copy_from_slice(&values[..n]);
        })
        .ok_or(ErrorCode::VectorNotFound)
    }

    pub fn add_batch(&self, num: SizeType, data: Option<&[T]>) -> SptagResult<SizeType> {
        if num < 0 {
            return Err(ErrorCode::Fail);
        }
        let mut g = self.inner.write();
        let cur_total = g.rows + g.inc_rows;
        if cur_total > g.max_rows - num {
            return Err(ErrorCode::MemoryOverFlow);
        }
        let cols = g.cols as usize;
        let block_rows = g.rows_in_block_mask + 1;
        let mut written: SizeType = 0;

        while written < num {
            let inc_offset = (g.inc_rows + written) as usize;
            let blk_idx = inc_offset >> g.rows_in_block_ex;
            if blk_idx >= g.inc_blocks.len() {
                let blk = Self::alloc_filled(block_rows * cols, g.default_byte).into_boxed_slice();
                g.inc_blocks.push(blk);
            }
            let blk_pos = inc_offset & g.rows_in_block_mask;
            let to_write = ((block_rows - blk_pos) as SizeType).min(num - written);
            if let Some(src) = data {
                let dst_start = blk_pos * cols;
                let src_start = (written as usize) * cols;
                let count_elems = (to_write as usize) * cols;
                g.inc_blocks[blk_idx][dst_start..dst_start + count_elems]
                    .copy_from_slice(&src[src_start..src_start + count_elems]);
            }
            written += to_write;
        }
        g.inc_rows += written;
        Ok(cur_total)
    }

    /// Exact C++ binary format: `[R: SizeType][C: DimensionType][R * C elements of T]`.
    pub fn save_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        let g = self.inner.read();
        let total_rows = g.rows + g.inc_rows;
        #[cfg(not(feature = "large-vid"))]
        writer.write_i32::<LittleEndian>(total_rows)?;
        #[cfg(feature = "large-vid")]
        writer.write_i64::<LittleEndian>(total_rows)?;
        writer.write_i32::<LittleEndian>(g.cols)?;

        let cols = g.cols as usize;
        let base_elems = (g.rows as usize) * cols;
        writer.write_all(bytemuck::cast_slice(&g.base_data[..base_elems]))?;

        let inc_rows = g.inc_rows as usize;
        let full_blocks = inc_rows >> g.rows_in_block_ex;
        let block_elems = (g.rows_in_block_mask + 1) * cols;
        for b in 0..full_blocks {
            writer.write_all(bytemuck::cast_slice(&g.inc_blocks[b][..block_elems]))?;
        }
        let remain_rows = inc_rows & g.rows_in_block_mask;
        if remain_rows > 0 {
            writer.write_all(bytemuck::cast_slice(&g.inc_blocks[full_blocks][..remain_rows * cols]))?;
        }
        Ok(())
    }

    pub fn save_to_file(&self, path: &Path) -> SptagResult<()> {
        let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);
        self.save_to_writer(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    pub fn load_from_reader(
        &self,
        reader: &mut dyn Read,
        block_size: SizeType,
        capacity: SizeType,
    ) -> SptagResult<()> {
        #[cfg(not(feature = "large-vid"))]
        let rows = reader.read_i32::<LittleEndian>()?;
        #[cfg(feature = "large-vid")]
        let rows = reader.read_i64::<LittleEndian>()?;
        let cols = reader.read_i32::<LittleEndian>()?;

        self.initialize(rows, cols, block_size, capacity.max(rows), None);
        let mut g = self.inner.write();
        let total_elems = (rows.max(0) as usize) * (cols.max(0) as usize);
        reader.read_exact(bytemuck::cast_slice_mut(&mut g.base_data[..total_elems]))?;
        Ok(())
    }

    pub fn load_from_file(&self, path: &Path, block_size: SizeType, capacity: SizeType) -> SptagResult<()> {
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);
        self.load_from_reader(&mut reader, block_size, capacity)
    }
}
