use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::RwLock;
use crate::Core::{DimensionType, ErrorCode, SizeType, SptagResult, MAX_SIZE};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicI8, AtomicUsize, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidIDBehavior {
    Passthrough,
    AlwaysContains,
    AlwaysNotContains,
}

impl Default for InvalidIDBehavior {
    fn default() -> Self {
        Self::Passthrough
    }
}

struct LabelSetInner {
    rows: SizeType,
    max_rows: SizeType,
    block_ex: usize,
    block_mask: usize,
    blocks: Vec<Box<[AtomicI8]>>,
    invalid_behavior: InvalidIDBehavior,
}

/// Thread-safe deleted-ID bitmap matching `SPTAG::COMMON::LabelSet`.
/// Uses `AtomicI8` per slot (`-1` = live, `1` = deleted) for lock-free concurrent `Insert`/`Reset`/`Contains`,
/// while preserving exact C++ binary layout: `[deleted: SizeType][R: SizeType][1: DimensionType][R * i8]`.
pub struct LabelSet {
    inserted: AtomicUsize,
    inner: RwLock<LabelSetInner>,
}

impl Default for LabelSet {
    fn default() -> Self {
        Self::new()
    }
}

impl LabelSet {
    pub fn new() -> Self {
        Self {
            inserted: AtomicUsize::new(0),
            inner: RwLock::new(LabelSetInner {
                rows: 0,
                max_rows: MAX_SIZE,
                block_ex: 10,
                block_mask: 1023,
                blocks: Vec::new(),
                invalid_behavior: InvalidIDBehavior::Passthrough,
            }),
        }
    }

    fn alloc_block(len: usize) -> Box<[AtomicI8]> {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            v.push(AtomicI8::new(-1));
        }
        v.into_boxed_slice()
    }

    pub fn initialize(
        &self,
        size: SizeType,
        block_size: SizeType,
        capacity: SizeType,
        invalid_behavior: InvalidIDBehavior,
    ) {
        let mut g = self.inner.write();
        self.inserted.store(0, Ordering::Release);
        let ex = (block_size.max(1) as f64).log2().ceil().max(0.0) as usize;
        let block_len = 1usize << ex;
        g.rows = size.max(0);
        g.max_rows = capacity.max(g.rows);
        g.block_ex = ex;
        g.block_mask = block_len - 1;
        g.invalid_behavior = invalid_behavior;
        g.blocks.clear();

        let total = g.rows as usize;
        let num_blocks = if total == 0 {
            0
        } else {
            (total + block_len - 1) >> ex
        };
        g.blocks.reserve(num_blocks);
        for _ in 0..num_blocks {
            g.blocks.push(Self::alloc_block(block_len));
        }
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.inserted.load(Ordering::Acquire)
    }

    #[inline]
    pub fn rows(&self) -> SizeType {
        self.inner.read().rows
    }

    pub fn clone_snapshot(&self) -> Self {
        let g = self.inner.read();
        let mut new_blocks = Vec::with_capacity(g.blocks.len());
        for blk in &g.blocks {
            let mut nb = Vec::with_capacity(blk.len());
            for cell in blk.iter() {
                nb.push(AtomicI8::new(cell.load(Ordering::Acquire)));
            }
            new_blocks.push(nb.into_boxed_slice());
        }
        Self {
            inserted: AtomicUsize::new(self.inserted.load(Ordering::Acquire)),
            inner: RwLock::new(LabelSetInner {
                rows: g.rows,
                max_rows: g.max_rows,
                block_ex: g.block_ex,
                block_mask: g.block_mask,
                blocks: new_blocks,
                invalid_behavior: g.invalid_behavior,
            }),
        }
    }

    pub fn set_r(&self, num: SizeType) {
        let mut g = self.inner.write();
        let target = num.max(0);
        if target < g.rows {
            let mut removed = 0usize;
            for idx in (target as usize)..(g.rows as usize) {
                let blk = idx >> g.block_ex;
                let pos = idx & g.block_mask;
                if g.blocks[blk][pos].swap(-1, Ordering::AcqRel) == 1 {
                    removed += 1;
                }
            }
            if removed > 0 {
                self.inserted.fetch_sub(removed, Ordering::AcqRel);
            }
            g.rows = target;
        }
    }

    #[inline]
    pub fn contains(&self, key: SizeType) -> bool {
        let g = self.inner.read();
        if key < 0 || key >= g.rows {
            return match g.invalid_behavior {
                InvalidIDBehavior::AlwaysContains => true,
                InvalidIDBehavior::AlwaysNotContains => false,
                InvalidIDBehavior::Passthrough => false,
            };
        }
        let u = key as usize;
        g.blocks[u >> g.block_ex][u & g.block_mask].load(Ordering::Acquire) == 1
    }

    #[inline]
    pub fn insert(&self, key: SizeType) -> bool {
        let g = self.inner.read();
        if key < 0 || key >= g.rows {
            return match g.invalid_behavior {
                InvalidIDBehavior::AlwaysContains => true,
                InvalidIDBehavior::AlwaysNotContains => false,
                InvalidIDBehavior::Passthrough => false,
            };
        }
        let u = key as usize;
        let old = g.blocks[u >> g.block_ex][u & g.block_mask].swap(1, Ordering::AcqRel);
        if old == 1 {
            return false;
        }
        self.inserted.fetch_add(1, Ordering::AcqRel);
        true
    }

    #[inline]
    pub fn reset(&self, key: SizeType) -> bool {
        let g = self.inner.read();
        if key < 0 || key >= g.rows {
            return match g.invalid_behavior {
                InvalidIDBehavior::AlwaysContains => true,
                InvalidIDBehavior::AlwaysNotContains => false,
                InvalidIDBehavior::Passthrough => false,
            };
        }
        let u = key as usize;
        let old = g.blocks[u >> g.block_ex][u & g.block_mask].swap(-1, Ordering::AcqRel);
        if old == -1 {
            return false;
        }
        self.inserted.fetch_sub(1, Ordering::AcqRel);
        true
    }

    pub fn add_batch(&self, num: SizeType) -> SptagResult<()> {
        if num < 0 {
            return Err(ErrorCode::Fail);
        }
        let mut g = self.inner.write();
        if g.rows > g.max_rows - num {
            return Err(ErrorCode::MemoryOverFlow);
        }
        let new_rows = (g.rows + num) as usize;
        let block_len = g.block_mask + 1;
        let needed_blocks = if new_rows == 0 {
            0
        } else {
            (new_rows + block_len - 1) >> g.block_ex
        };
        while g.blocks.len() < needed_blocks {
            g.blocks.push(Self::alloc_block(block_len));
        }
        for idx in (g.rows as usize)..new_rows {
            g.blocks[idx >> g.block_ex][idx & g.block_mask].store(-1, Ordering::Release);
        }
        g.rows += num;
        Ok(())
    }

    pub fn buffer_size(&self) -> u64 {
        let g = self.inner.read();
        let dataset_hdr =
            (std::mem::size_of::<SizeType>() + std::mem::size_of::<DimensionType>()) as u64;
        (std::mem::size_of::<SizeType>() as u64) + dataset_hdr + (g.rows.max(0) as u64)
    }

    pub fn save_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        let g = self.inner.read();
        let deleted = self.inserted.load(Ordering::Acquire) as SizeType;
        writer.write_all(&deleted.to_le_bytes())?;
        writer.write_all(&g.rows.to_le_bytes())?;
        writer.write_i32::<LittleEndian>(1)?;

        let total = g.rows.max(0) as usize;
        let mut chunk = [0u8; 4096];
        let mut idx = 0usize;
        while idx < total {
            let take = (total - idx).min(chunk.len());
            for k in 0..take {
                let pos = idx + k;
                chunk[k] =
                    g.blocks[pos >> g.block_ex][pos & g.block_mask].load(Ordering::Acquire) as u8;
            }
            writer.write_all(&chunk[..take])?;
            idx += take;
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
        invalid_behavior: InvalidIDBehavior,
    ) -> SptagResult<()> {
        let mut del_bytes = [0u8; std::mem::size_of::<SizeType>()];
        reader.read_exact(&mut del_bytes)?;
        let deleted = SizeType::from_le_bytes(del_bytes);

        let mut row_bytes = [0u8; std::mem::size_of::<SizeType>()];
        reader.read_exact(&mut row_bytes)?;
        let rows = SizeType::from_le_bytes(row_bytes);

        let cols = reader.read_i32::<LittleEndian>()?;
        if cols != 1 || rows < 0 {
            return Err(ErrorCode::FailedParseValue);
        }

        self.initialize(rows, block_size, capacity.max(rows), invalid_behavior);
        {
            let g = self.inner.read();
            let total = rows as usize;
            let mut chunk = [0u8; 4096];
            let mut idx = 0usize;
            while idx < total {
                let take = (total - idx).min(chunk.len());
                reader.read_exact(&mut chunk[..take])?;
                for k in 0..take {
                    let pos = idx + k;
                    g.blocks[pos >> g.block_ex][pos & g.block_mask]
                        .store(chunk[k] as i8, Ordering::Release);
                }
                idx += take;
            }
        }
        self.inserted.store(deleted.max(0) as usize, Ordering::Release);
        Ok(())
    }

    pub fn load_from_file(
        &self,
        path: &Path,
        block_size: SizeType,
        capacity: SizeType,
        invalid_behavior: InvalidIDBehavior,
    ) -> SptagResult<()> {
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);
        self.load_from_reader(&mut reader, block_size, capacity, invalid_behavior)
    }
}
