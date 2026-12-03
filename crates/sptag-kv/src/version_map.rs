use byteorder::{ReadBytesExt, WriteBytesExt};
use dashmap::DashMap;
use parking_lot::Mutex;
use sptag_common::{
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

/// Concurrent sparse hash-map `IVersionMap` matching `SPTAG::COMMON::LocalVersionMap`.
///
/// Stores active VID versions in a sharded `DashMap<SizeType, u8>`.
/// Absent keys are treated as deleted (`VERSION_DELETED = 0xfe`).
pub struct LocalVersionMap {
    label: DashMap<SizeType, u8>,
    default_ver: AtomicU8,
}

impl Default for LocalVersionMap {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalVersionMap {
    pub fn new() -> Self {
        Self {
            label: DashMap::new(),
            default_ver: AtomicU8::new(VERSION_UNINIT),
        }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            label: DashMap::with_capacity(capacity),
            default_ver: AtomicU8::new(VERSION_UNINIT),
        }
    }
}

impl IVersionMap for LocalVersionMap {
    fn delete_all(&self) {
        self.label.clear();
    }

    fn count(&self) -> SizeType {
        self.label.len() as SizeType
    }

    fn get_delete_count(&self) -> SizeType {
        0
    }

    fn buffer_size(&self) -> u64 {
        (self.label.len() * (std::mem::size_of::<u8>() + std::mem::size_of::<SizeType>())) as u64
    }

    fn deleted(&self, key: SizeType) -> bool {
        if key < 0 {
            return true;
        }
        match self.label.get(&key) {
            Some(v) => *v == VERSION_DELETED,
            None => true,
        }
    }

    fn delete(&self, key: SizeType) -> bool {
        self.label
            .remove(&key)
            .map_or(false, |(_, old_v)| old_v != VERSION_DELETED)
    }

    fn get_contained_ids(&self) -> SptagResult<Vec<SizeType>> {
        let mut ids: Vec<SizeType> = self
            .label
            .iter()
            .filter_map(|entry| {
                if *entry.value() != VERSION_DELETED {
                    Some(*entry.key())
                } else {
                    None
                }
            })
            .collect();
        ids.sort_unstable();
        Ok(ids)
    }

    fn get_version(&self, key: SizeType) -> u8 {
        if key < 0 {
            return VERSION_DELETED;
        }
        self.label
            .get(&key)
            .map_or(VERSION_DELETED, |entry| *entry.value())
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
            self.label.remove(&key);
        } else {
            self.label.insert(key, version);
        }
    }

    fn inc_version(&self, key: SizeType, expected_old: u8) -> Option<u8> {
        if key < 0 {
            return None;
        }
        let mut entry = self.label.get_mut(&key)?;
        let old = *entry;
        if old == VERSION_DELETED {
            return None;
        }
        if expected_old != VERSION_UNINIT && old != expected_old {
            return None;
        }
        let new_v = old.wrapping_add(1) & VERSION_MASK;
        *entry = new_v;
        Some(new_v)
    }

    fn initialize(
        &self,
        vector_size: SizeType,
        _block_size: SizeType,
        _capacity: SizeType,
        global_ids: Option<&[SizeType]>,
    ) -> SptagResult<()> {
        self.label.clear();
        if let Some(gids) = global_ids {
            for &gid in gids {
                if gid >= 0 {
                    self.label.insert(gid, 0x00);
                }
            }
        } else {
            for vid in 0..vector_size.max(0) {
                self.label.insert(vid, 0x00);
            }
        }
        Ok(())
    }

    fn save_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        let mut entries: Vec<(SizeType, u8)> = self
            .label
            .iter()
            .filter_map(|it| {
                let v = *it.value();
                if v != VERSION_DELETED {
                    Some((*it.key(), v))
                } else {
                    None
                }
            })
            .collect();
        entries.sort_unstable_by_key(|&(k, _)| k);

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
        self.label.clear();
        for _ in 0..(cr as usize) {
            let key = read_size_type(reader)?;
            let value = reader.read_u8()?;
            if value != VERSION_DELETED {
                self.label.insert(key, value);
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
            .with_row(key, |row| row[0] == VERSION_DELETED)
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
        self.data
            .with_row(key, |row| row[0])
            .unwrap_or(VERSION_DELETED)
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
