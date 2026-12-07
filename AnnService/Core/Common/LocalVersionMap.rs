use byteorder::{ReadBytesExt, WriteBytesExt};
use parking_lot::Mutex;
use crate::Core::{
    Dataset, ErrorCode, FineGrainedLock, IVersionMap, SizeType, SptagResult, VersionReadPolicy,
    MAX_SIZE, VERSION_DELETED, VERSION_MASK, VERSION_UNINIT,
};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicI64, AtomicU8, Ordering};

#[inline]
fn write_size_type(writer: &mut dyn Write, value: SizeType) -> std::io::Result<()> {
    writer.write_all(&value.to_le_bytes())
}

#[inline]
fn read_size_type(reader: &mut dyn Read) -> std::io::Result<SizeType> {
    let mut buf = [0u8; std::mem::size_of::<SizeType>()];
    reader.read_exact(&mut buf)?;
    Ok(SizeType::from_le_bytes(buf))
}

/// Lock-free paged atomic `IVersionMap` matching `SPTAG::COMMON::LocalVersionMap`
/// (with `O(1)` wait-free `AtomicU8` array lookups — `0` reader locks, `0` cache-line RMWs —
/// and exact C++ `[CR: SizeType] + CR * (key: SizeType, val: u8)` binary serialization).
///
/// Pages of `1 << 20` (1 MiB) `AtomicU8` slots are allocated lazily on demand, so sparse upper
/// layers allocate only touched 1 MiB pages while dense layer-0 lookups execute a single array load.
pub struct LocalVersionMap {
    pages: Box<[std::sync::atomic::AtomicPtr<AtomicU8>]>,
    page_alloc_lock: Mutex<()>,
    live_count: AtomicI64,
    max_touched_page: AtomicI64,
    default_ver: AtomicU8,
}

impl Default for LocalVersionMap {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for LocalVersionMap {
    fn drop(&mut self) {
        let max_p = self.max_touched_page.load(Ordering::Acquire);
        if max_p < 0 {
            return;
        }
        let end = ((max_p as usize) + 1).min(self.pages.len());
        for slot in &self.pages[..end] {
            let p = slot.load(Ordering::Acquire);
            if !p.is_null() {
                unsafe {
                    let slice = std::slice::from_raw_parts_mut(p, Self::PAGE_LEN);
                    drop(Box::from_raw(slice as *mut [AtomicU8]));
                }
            }
        }
    }
}

impl LocalVersionMap {
    const PAGE_BITS: usize = 20;
    const PAGE_LEN: usize = 1 << Self::PAGE_BITS; // 1,048,576 bytes (1 MiB) per page
    const PAGE_MASK: usize = Self::PAGE_LEN - 1;
    const MAX_PAGES: usize = 4096; // Up to 4.29B VIDs (32 KB pointer directory)

    pub fn new() -> Self {
        let mut dir = Vec::with_capacity(Self::MAX_PAGES);
        for _ in 0..Self::MAX_PAGES {
            dir.push(std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()));
        }
        Self {
            pages: dir.into_boxed_slice(),
            page_alloc_lock: Mutex::new(()),
            live_count: AtomicI64::new(0),
            max_touched_page: AtomicI64::new(-1),
            default_ver: AtomicU8::new(VERSION_UNINIT),
        }
    }

    pub fn with_capacity(_capacity: usize) -> Self {
        Self::new()
    }

    #[inline]
    fn get_slot(&self, key: SizeType) -> Option<&AtomicU8> {
        if key < 0 {
            return None;
        }
        let u = key as usize;
        let page_idx = u >> Self::PAGE_BITS;
        let page_ptr = self.pages.get(page_idx)?.load(Ordering::Acquire);
        if page_ptr.is_null() {
            return None;
        }
        Some(unsafe { &*page_ptr.add(u & Self::PAGE_MASK) })
    }

    #[inline]
    fn get_or_alloc_slot(&self, key: SizeType) -> Option<&AtomicU8> {
        if key < 0 {
            return None;
        }
        let u = key as usize;
        let page_idx = u >> Self::PAGE_BITS;
        let slot_entry = self.pages.get(page_idx)?;
        let mut page_ptr = slot_entry.load(Ordering::Acquire);
        if page_ptr.is_null() {
            let _g = self.page_alloc_lock.lock();
            page_ptr = slot_entry.load(Ordering::Acquire);
            if page_ptr.is_null() {
                let mut vec_page = Vec::with_capacity(Self::PAGE_LEN);
                vec_page.resize_with(Self::PAGE_LEN, || AtomicU8::new(VERSION_DELETED));
                let raw = Box::into_raw(vec_page.into_boxed_slice()) as *mut AtomicU8;
                slot_entry.store(raw, Ordering::Release);
                self.max_touched_page
                    .fetch_max(page_idx as i64, Ordering::AcqRel);
                page_ptr = raw;
            }
        }
        Some(unsafe { &*page_ptr.add(u & Self::PAGE_MASK) })
    }

    /// Wait-free inline version lookup (`0` locks, `0` vtable dispatch).
    #[inline]
    pub fn fast_get_version(&self, key: SizeType) -> u8 {
        match self.get_slot(key) {
            Some(slot) => slot.load(Ordering::Acquire),
            None => VERSION_DELETED,
        }
    }

    /// Wait-free inline deletion check (`0` locks, `0` vtable dispatch).
    #[inline]
    pub fn fast_deleted(&self, key: SizeType) -> bool {
        self.fast_get_version(key) == VERSION_DELETED
    }
}

impl IVersionMap for LocalVersionMap {
    fn delete_all(&self) {
        let _g = self.page_alloc_lock.lock();
        let max_p = self.max_touched_page.load(Ordering::Acquire);
        if max_p >= 0 {
            let end = ((max_p as usize) + 1).min(self.pages.len());
            for page_slot in &self.pages[..end] {
                let p = page_slot.load(Ordering::Acquire);
                if !p.is_null() {
                    let slice = unsafe { std::slice::from_raw_parts(p, Self::PAGE_LEN) };
                    for cell in slice {
                        cell.store(VERSION_DELETED, Ordering::Release);
                    }
                }
            }
        }
        self.live_count.store(0, Ordering::Release);
    }

    fn count(&self) -> SizeType {
        self.live_count.load(Ordering::Acquire).max(0) as SizeType
    }

    fn get_delete_count(&self) -> SizeType {
        0
    }

    fn buffer_size(&self) -> u64 {
        (self.count().max(0) as u64)
            * ((std::mem::size_of::<u8>() + std::mem::size_of::<SizeType>()) as u64)
    }

    #[inline]
    fn deleted(&self, key: SizeType) -> bool {
        self.fast_deleted(key)
    }

    fn delete(&self, key: SizeType) -> bool {
        let Some(slot) = self.get_slot(key) else {
            return false;
        };
        let prev = slot.swap(VERSION_DELETED, Ordering::AcqRel);
        if prev != VERSION_DELETED {
            self.live_count.fetch_sub(1, Ordering::AcqRel);
            true
        } else {
            false
        }
    }

    fn get_contained_ids(&self) -> SptagResult<Vec<SizeType>> {
        let max_p = self.max_touched_page.load(Ordering::Acquire);
        if max_p < 0 {
            return Ok(Vec::new());
        }
        let mut ids = Vec::with_capacity(self.count().max(0) as usize);
        let end = ((max_p as usize) + 1).min(self.pages.len());
        for (p_idx, page_slot) in self.pages[..end].iter().enumerate() {
            let p = page_slot.load(Ordering::Acquire);
            if p.is_null() {
                continue;
            }
            let base = p_idx << Self::PAGE_BITS;
            let slice = unsafe { std::slice::from_raw_parts(p, Self::PAGE_LEN) };
            for (off, cell) in slice.iter().enumerate() {
                if cell.load(Ordering::Acquire) != VERSION_DELETED {
                    ids.push((base + off) as SizeType);
                }
            }
        }
        Ok(ids)
    }

    #[inline]
    fn get_version(&self, key: SizeType) -> u8 {
        self.fast_get_version(key)
    }

    fn default_version(&self) -> u8 {
        self.default_ver.load(Ordering::Acquire)
    }

    fn set_default_version(&self, default_v: u8) {
        self.default_ver.store(default_v, Ordering::Release);
    }

    fn set_version(&self, key: SizeType, version: u8) {
        if key < 0 {
            return;
        }
        if version == VERSION_DELETED {
            let _ = self.delete(key);
            return;
        }
        if let Some(slot) = self.get_or_alloc_slot(key) {
            let prev = slot.swap(version, Ordering::AcqRel);
            if prev == VERSION_DELETED {
                self.live_count.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    fn inc_version(&self, key: SizeType, expected_old: u8) -> Option<u8> {
        let slot = self.get_slot(key)?;
        let mut cur = slot.load(Ordering::Acquire);
        loop {
            if cur == VERSION_DELETED {
                return None;
            }
            if expected_old != VERSION_UNINIT && cur != expected_old {
                return None;
            }
            let new_v = cur.wrapping_add(1) & VERSION_MASK;
            match slot.compare_exchange_weak(cur, new_v, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(new_v),
                Err(actual) => {
                    if expected_old != VERSION_UNINIT {
                        return None;
                    }
                    cur = actual;
                }
            }
        }
    }

    fn initialize(
        &self,
        vector_size: SizeType,
        _block_size: SizeType,
        _capacity: SizeType,
        global_ids: Option<&[SizeType]>,
    ) -> SptagResult<()> {
        self.delete_all();
        if let Some(gids) = global_ids {
            for &gid in gids {
                if gid >= 0 {
                    self.set_version(gid, 0x00);
                }
            }
        } else {
            for vid in 0..vector_size.max(0) {
                self.set_version(vid, 0x00);
            }
        }
        Ok(())
    }

    fn save_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        let mut entries: Vec<(SizeType, u8)> = Vec::with_capacity(self.count().max(0) as usize);
        let max_p = self.max_touched_page.load(Ordering::Acquire);
        if max_p >= 0 {
            let end = ((max_p as usize) + 1).min(self.pages.len());
            for (p_idx, page_slot) in self.pages[..end].iter().enumerate() {
                let p = page_slot.load(Ordering::Acquire);
                if p.is_null() {
                    continue;
                }
                let base = p_idx << Self::PAGE_BITS;
                let slice = unsafe { std::slice::from_raw_parts(p, Self::PAGE_LEN) };
                for (off, cell) in slice.iter().enumerate() {
                    let v = cell.load(Ordering::Acquire);
                    if v != VERSION_DELETED {
                        entries.push(((base + off) as SizeType, v));
                    }
                }
            }
        }

        let cr = entries.len() as SizeType;
        write_size_type(writer, cr)?;
        for (key, value) in entries {
            write_size_type(writer, key)?;
            writer.write_u8(value)?;
        }
        Ok(())
    }

    fn save_to_file(&self, path: &Path) -> SptagResult<()> {
        let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);
        self.save_to_writer(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    fn load_from_reader(
        &self,
        reader: &mut dyn Read,
        _block_size: SizeType,
        _capacity: SizeType,
    ) -> SptagResult<()> {
        let cr = read_size_type(reader)?;
        if cr < 0 {
            return Err(ErrorCode::Fail);
        }
        self.delete_all();
        for _ in 0..(cr as usize) {
            let key = read_size_type(reader)?;
            let value = reader.read_u8()?;
            if value != VERSION_DELETED {
                self.set_version(key, value);
            }
        }
        Ok(())
    }

    fn load_from_file(
        &self,
        path: &Path,
        block_size: SizeType,
        capacity: SizeType,
    ) -> SptagResult<()> {
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);
        self.load_from_reader(&mut reader, block_size, capacity)
    }

    fn batch_get_versions(&self, vids: &[SizeType], policy: VersionReadPolicy) -> Vec<u8> {
        vids.iter()
            .map(|&vid| {
                if vid < 0 {
                    VERSION_DELETED
                } else {
                    self.get_version_with_policy(vid, policy)
                }
            })
            .collect()
    }
}

/// Dense block-backed `IVersionMap` matching `SPTAG::COMMON::VersionLabel`.
///
/// Backed by `Dataset<u8>` with `Mutex` for structural resizing, striped
/// `FineGrainedLock` for per-VID CAS/mutation, and `AtomicI64` deleted count.
pub struct VersionLabel {
    deleted: AtomicI64,
    data: Dataset<u8>,
    structural_lock: Mutex<()>,
    locks: FineGrainedLock,
    default_ver: AtomicU8,
}

impl Default for VersionLabel {
    fn default() -> Self {
        Self::new()
    }
}

impl VersionLabel {
    pub const DEFAULT_BLOCK_SIZE: SizeType = 1024 * 1024;
    const AUTO_GROW_SLACK: SizeType = 10_000;

    pub fn new() -> Self {
        let data = Dataset::new();
        data.set_name("versionLabelID");
        data.set_default_byte(VERSION_DELETED);
        data.initialize(0, 1, Self::DEFAULT_BLOCK_SIZE, MAX_SIZE, None);
        Self {
            deleted: AtomicI64::new(0),
            data,
            structural_lock: Mutex::new(()),
            locks: FineGrainedLock::new(),
            default_ver: AtomicU8::new(VERSION_UNINIT),
        }
    }

    pub fn with_initial_deleted(rows: SizeType, block_size: SizeType, capacity: SizeType) -> Self {
        let vl = Self::new();
        let rows = rows.max(0);
        let blk = if block_size <= 0 {
            Self::DEFAULT_BLOCK_SIZE
        } else {
            block_size
        };
        let cap = if capacity <= 0 {
            MAX_SIZE
        } else {
            capacity.max(rows)
        };
        vl.data.set_default_byte(VERSION_DELETED);
        vl.data.initialize(rows, 1, blk, cap, None);
        vl.deleted.store(rows as i64, Ordering::SeqCst);
        vl
    }
}

impl IVersionMap for VersionLabel {
    fn delete_all(&self) {
        let _sg = self.structural_lock.lock();
        let total = self.data.rows();
        for idx in 0..total {
            let _vg = self.locks.get(idx).lock();
            let _ = self.data.with_row_mut(idx, |row| {
                row[0] = VERSION_DELETED;
            });
        }
        self.deleted.store(total.max(0) as i64, Ordering::SeqCst);
    }

    fn count(&self) -> SizeType {
        self.data.rows()
    }

    fn get_delete_count(&self) -> SizeType {
        self.deleted.load(Ordering::SeqCst) as SizeType
    }

    fn buffer_size(&self) -> u64 {
        self.data.buffer_size() + std::mem::size_of::<SizeType>() as u64
    }

    fn deleted(&self, key: SizeType) -> bool {
        if key < 0 {
            return true;
        }
        self.data
            .get_elem(key, 0)
            .map(|v| v == VERSION_DELETED)
            .unwrap_or(true)
    }

    fn delete(&self, key: SizeType) -> bool {
        if key < 0 || key >= self.data.rows() {
            return false;
        }
        let _vg = self.locks.get(key).lock();
        let was_alive = self
            .data
            .with_row_mut(key, |row| {
                let old = row[0];
                row[0] = VERSION_DELETED;
                old != VERSION_DELETED
            })
            .unwrap_or(false);
        if was_alive {
            self.deleted.fetch_add(1, Ordering::SeqCst);
        }
        was_alive
    }

    fn get_contained_ids(&self) -> SptagResult<Vec<SizeType>> {
        let total = self.data.rows();
        let mut ids = Vec::new();
        for idx in 0..total {
            if !self.deleted(idx) {
                ids.push(idx);
            }
        }
        Ok(ids)
    }

    fn get_version(&self, key: SizeType) -> u8 {
        if key < 0 {
            return VERSION_DELETED;
        }
        self.data.get_elem(key, 0).unwrap_or(VERSION_DELETED)
    }

    fn default_version(&self) -> u8 {
        self.default_ver.load(Ordering::Acquire)
    }

    fn set_default_version(&self, default_v: u8) {
        self.default_ver.store(default_v, Ordering::Release);
    }

    fn set_version(&self, key: SizeType, version: u8) {
        if key < 0 {
            return;
        }
        if key >= self.data.rows() {
            let _sg = self.structural_lock.lock();
            let old_r = self.data.rows();
            if key >= old_r {
                let grow = key - old_r + Self::AUTO_GROW_SLACK;
                if self.data.add_batch(grow, None).is_ok() {
                    self.deleted.fetch_add(grow as i64, Ordering::SeqCst);
                } else {
                    return;
                }
            }
        }

        let _vg = self.locks.get(key).lock();
        if let Some(old_val) = self.data.with_row_mut(key, |row| {
            let old = row[0];
            row[0] = version;
            old
        }) {
            if old_val == VERSION_DELETED && version != VERSION_DELETED {
                self.deleted.fetch_sub(1, Ordering::SeqCst);
            } else if old_val != VERSION_DELETED && version == VERSION_DELETED {
                self.deleted.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    fn inc_version(&self, key: SizeType, expected_old: u8) -> Option<u8> {
        if key < 0 || key >= self.data.rows() {
            return None;
        }
        let _vg = self.locks.get(key).lock();
        self.data
            .with_row_mut(key, |row| {
                let old = row[0];
                if old == VERSION_DELETED {
                    return None;
                }
                if expected_old != VERSION_UNINIT && old != expected_old {
                    return None;
                }
                let next = old.wrapping_add(1) & VERSION_MASK;
                row[0] = next;
                Some(next)
            })
            .flatten()
    }

    fn add_batch(&self, num: SizeType, deleted: bool) -> SptagResult<()> {
        if num < 0 {
            return Err(ErrorCode::Fail);
        }
        if num == 0 {
            return Ok(());
        }
        let _sg = self.structural_lock.lock();
        if deleted {
            self.data.add_batch(num, None)?;
            self.deleted.fetch_add(num as i64, Ordering::SeqCst);
        } else {
            let alive_init = vec![0x00u8; num as usize];
            self.data.add_batch(num, Some(&alive_init))?;
        }
        Ok(())
    }

    fn initialize(
        &self,
        vector_size: SizeType,
        block_size: SizeType,
        capacity: SizeType,
        global_ids: Option<&[SizeType]>,
    ) -> SptagResult<()> {
        if vector_size < 0 {
            return Err(ErrorCode::Fail);
        }
        let _sg = self.structural_lock.lock();
        let blk = if block_size <= 0 {
            Self::DEFAULT_BLOCK_SIZE
        } else {
            block_size
        };

        if let Some(gids) = global_ids {
            // Upper layer: default all slots to 0xfe (deleted), mark contained global_ids alive at 0x00.
            let total_rows = gids
                .iter()
                .copied()
                .fold(vector_size, |acc, gid| if gid >= acc { gid + 1 } else { acc });
            let cap = if capacity <= 0 {
                MAX_SIZE
            } else {
                capacity.max(total_rows)
            };
            let mut init = vec![VERSION_DELETED; total_rows as usize];
            let mut alive_count: i64 = 0;
            for &gid in gids {
                if gid >= 0 {
                    let slot = &mut init[gid as usize];
                    if *slot == VERSION_DELETED {
                        *slot = 0x00;
                        alive_count += 1;
                    }
                }
            }
            self.data.set_default_byte(VERSION_DELETED);
            self.data
                .initialize(total_rows, 1, blk, cap, Some(&init));
            self.deleted
                .store((total_rows as i64) - alive_count, Ordering::SeqCst);
        } else {
            // Layer 0: all [0..vector_size) vectors start alive at version 0x00.
            let cap = if capacity <= 0 {
                MAX_SIZE
            } else {
                capacity.max(vector_size)
            };
            let init = vec![0x00u8; vector_size as usize];
            self.data.set_default_byte(VERSION_DELETED);
            self.data
                .initialize(vector_size, 1, blk, cap, Some(&init));
            self.deleted.store(0, Ordering::SeqCst);
        }
        Ok(())
    }

    fn save_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        let _sg = self.structural_lock.lock();
        let deleted = self.deleted.load(Ordering::SeqCst) as SizeType;
        write_size_type(writer, deleted)?;
        self.data.save_to_writer(writer)
    }

    fn save_to_file(&self, path: &Path) -> SptagResult<()> {
        let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);
        self.save_to_writer(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    fn load_from_reader(
        &self,
        reader: &mut dyn Read,
        block_size: SizeType,
        capacity: SizeType,
    ) -> SptagResult<()> {
        let _sg = self.structural_lock.lock();
        let deleted = read_size_type(reader)?;
        let blk = if block_size <= 0 {
            Self::DEFAULT_BLOCK_SIZE
        } else {
            block_size
        };
        let cap = if capacity <= 0 { MAX_SIZE } else { capacity };
        self.data.set_default_byte(VERSION_DELETED);
        self.data.load_from_reader(reader, blk, cap)?;
        self.deleted.store(deleted as i64, Ordering::SeqCst);
        Ok(())
    }

    fn load_from_file(
        &self,
        path: &Path,
        block_size: SizeType,
        capacity: SizeType,
    ) -> SptagResult<()> {
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);
        self.load_from_reader(&mut reader, block_size, capacity)
    }
}
