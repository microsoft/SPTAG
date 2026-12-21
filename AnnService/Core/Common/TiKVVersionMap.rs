//! Distributed per-VID version map (`TikvVersionMap`) backed by `KeyValueIO`,
//! ported from `AnnService/inc/Core/Common/TiKVVersionMap.h`.

use parking_lot::Mutex;
use crate::Core::{
    ErrorCode, IVersionMap, KeyValueIO, SizeType, SptagResult, VersionReadPolicy, VERSION_DELETED,
    VERSION_MASK, VERSION_UNINIT,
};
use std::collections::HashSet;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

const METADATA_FLUSH_INTERVAL: i64 = 65_536;
const WRITE_STRIPES: usize = 1024;
const BATCH_CHUNK_SIZE: usize = 4096;
const MAX_CAS_CONFLICTS: usize = 256;
const MAX_TIMEOUT: Duration = Duration::from_secs(60);

/// TiKV-backed distributed `IVersionMap` storing per-VID version bytes and a layer count key.
///
/// Key schema (before `TikvIo`'s `{key_prefix}_` namespace prefix):
/// - `vc:{layer}` -> `SizeType` little-endian vector count
/// - `v:{layer}:{vid:010}` -> `u8` version byte for one VID
pub struct TikvVersionMap {
    db: Arc<dyn KeyValueIO>,
    layer: i32,
    count: AtomicI64,
    max_vid: AtomicI64,
    initial_count: AtomicI64,
    deleted: AtomicI64,
    default_version: AtomicU8,
    metadata_dirty: AtomicBool,
    last_persisted_count: AtomicI64,
    metadata_lock: Mutex<()>,
    write_stripes: Box<[Mutex<()>]>,
}

impl TikvVersionMap {
    pub fn new(db: Arc<dyn KeyValueIO>, layer: i32) -> Self {
        let mut stripes = Vec::with_capacity(WRITE_STRIPES);
        for _ in 0..WRITE_STRIPES {
            stripes.push(Mutex::new(()));
        }
        Self {
            db,
            layer,
            count: AtomicI64::new(0),
            max_vid: AtomicI64::new(-1),
            initial_count: AtomicI64::new(0),
            deleted: AtomicI64::new(0),
            // Commit bbb454c: default alive slot version is VERSION_UNINIT (0xff).
            default_version: AtomicU8::new(VERSION_UNINIT),
            metadata_dirty: AtomicBool::new(false),
            last_persisted_count: AtomicI64::new(0),
            metadata_lock: Mutex::new(()),
            write_stripes: stripes.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn initial_count(&self) -> SizeType {
        self.initial_count.load(Ordering::Acquire).max(0) as SizeType
    }

    #[inline]
    pub fn max_vid(&self) -> SizeType {
        self.max_vid.load(Ordering::Acquire) as SizeType
    }

    #[inline]
    pub fn max_vid_key(&self) -> String {
        format!("vm:{}", self.layer)
    }

    #[inline]
    pub fn initial_count_key(&self) -> String {
        format!("vi:{}", self.layer)
    }

    #[inline]
    pub fn db(&self) -> &Arc<dyn KeyValueIO> {
        &self.db
    }

    #[inline]
    pub fn layer(&self) -> i32 {
        self.layer
    }

    /// Approximate local deleted counter (note `IVersionMap::get_delete_count` returns `0`
    /// matching C++ `TiKVVersionMap::GetDeleteCount()` to avoid distributed full scans).
    #[inline]
    pub fn approx_deleted_count(&self) -> SizeType {
        self.deleted.load(Ordering::Acquire).max(0) as SizeType
    }

    /// Formats the count metadata key `vc:{layer}`.
    #[inline]
    pub fn count_key(&self) -> String {
        format!("vc:{}", self.layer)
    }

    /// Formats the per-VID version key `v:{layer}:{vid:010}` (minimum 10 zero-padded digits).
    #[inline]
    pub fn version_key(&self, vid: SizeType) -> String {
        format!("v:{}:{:010}", self.layer, vid)
    }

    /// Missing-key default version for this layer (`DefaultVersionForLayer()` in `TiKVVersionMap.h`):
    /// - Layer 0: `default_version` (`0xff` by default after commit `bbb454c`, alive)
    /// - Non-leaf layers (`layer != 0`): `0xfe` (`VERSION_DELETED`)
    #[inline]
    pub fn layer_default_version(&self) -> u8 {
        if self.layer == 0 {
            self.default_version.load(Ordering::Acquire)
        } else {
            VERSION_DELETED
        }
    }

    #[inline]
    fn version_mutex(&self, vid: SizeType) -> &Mutex<()> {
        &self.write_stripes[(vid as u64 as usize) % WRITE_STRIPES]
    }

    fn put_byte(&self, key: &str, val: u8) -> SptagResult<()> {
        self.db.put_str(key, std::slice::from_ref(&val), MAX_TIMEOUT)
    }

    fn put_size_type(&self, key: &str, val: SizeType) -> SptagResult<()> {
        self.db.put_str(key, &val.to_le_bytes(), MAX_TIMEOUT)
    }

    /// Reads one version byte; missing/empty maps to `layer_default_version()`,
    /// and TiKV read failure fails closed (`Err`) while returning `VERSION_DELETED`.
    fn read_byte(&self, key: &str) -> Result<u8, ()> {
        match self.db.get_str(key, MAX_TIMEOUT) {
            Ok(Some(data)) => {
                let v = data
                    .first()
                    .copied()
                    .unwrap_or_else(|| self.layer_default_version());
                Ok(v)
            }
            Ok(None) => Ok(self.layer_default_version()),
            Err(_) => Err(()),
        }
    }

    #[inline]
    fn read_version_byte(&self, vid: SizeType) -> u8 {
        self.read_byte(&self.version_key(vid))
            .unwrap_or(VERSION_DELETED)
    }

    /// Reads `(effective_byte, not_exist, raw_existing_value)` for atomic CAS in `inc_version`.
    fn read_version_entry(&self, vid: SizeType) -> Result<(u8, bool, Vec<u8>), ()> {
        match self.db.get_str(&self.version_key(vid), MAX_TIMEOUT) {
            Ok(Some(data)) => {
                let eff = data
                    .first()
                    .copied()
                    .unwrap_or_else(|| self.layer_default_version());
                Ok((eff, false, data))
            }
            Ok(None) => Ok((self.layer_default_version(), true, Vec::new())),
            Err(_) => Err(()),
        }
    }

    fn advance_monotonic_size_key(&self, key: &str, desired: SizeType) -> SptagResult<SizeType> {
        for _ in 0..32 {
            match self.db.get_str(key, MAX_TIMEOUT)? {
                Some(raw) if raw.len() == std::mem::size_of::<SizeType>() => {
                    let mut b = [0u8; std::mem::size_of::<SizeType>()];
                    b.copy_from_slice(&raw);
                    let cur = SizeType::from_le_bytes(b);
                    if cur >= desired {
                        return Ok(cur);
                    }
                    let next_bytes = desired.to_le_bytes();
                    let cas =
                        self.db
                            .compare_and_swap(key, &next_bytes, false, &raw, MAX_TIMEOUT)?;
                    if cas.swapped {
                        return Ok(desired);
                    }
                }
                None => {
                    let next_bytes = desired.to_le_bytes();
                    let cas = self
                        .db
                        .compare_and_swap(key, &next_bytes, true, &[], MAX_TIMEOUT)?;
                    if cas.swapped {
                        return Ok(desired);
                    }
                }
                Some(raw) => {
                    let next_bytes = desired.to_le_bytes();
                    let cas =
                        self.db
                            .compare_and_swap(key, &next_bytes, false, &raw, MAX_TIMEOUT)?;
                    if cas.swapped {
                        return Ok(desired);
                    }
                }
            }
        }
        Err(ErrorCode::KeyConflict)
    }

    /// Monotonically advances both local and TiKV `vc:{layer}` / `vm:{layer}` watermarks to at
    /// least `min_count` via atomic CAS, so concurrent distributed workers never roll `vc:0` backward.
    pub fn advance_count_to(&self, min_count: SizeType) -> SptagResult<()> {
        if min_count <= 0 {
            return Ok(());
        }
        let target = min_count as i64;
        let mut cur = self.count.load(Ordering::Acquire);
        while cur < target {
            match self.count.compare_exchange_weak(
                cur,
                target,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        self.save_metadata()
    }

    fn save_metadata(&self) -> SptagResult<()> {
        let _guard = self.metadata_lock.lock();
        let current = self.count.load(Ordering::Acquire).max(0) as SizeType;
        let persisted_vc = self.advance_monotonic_size_key(&self.count_key(), current)?;
        if (persisted_vc as i64) > self.count.load(Ordering::Acquire) {
            self.count.store(persisted_vc as i64, Ordering::Release);
        }
        // Advance `vm:{layer}` monotonically via CAS so concurrent distributed VID reservations
        // on `vm:0` are never rolled backward by a lagging local count flush.
        let desired_max =
            (persisted_vc as i64 - 1).max(self.max_vid.load(Ordering::Acquire));
        if desired_max >= 0 {
            if let Ok(persisted_vm) =
                self.advance_monotonic_size_key(&self.max_vid_key(), desired_max as SizeType)
            {
                self.max_vid.store(persisted_vm as i64, Ordering::Release);
            }
        } else if desired_max == -1 {
            let vm_key = self.max_vid_key();
            if let Ok(None) = self.db.get_str(&vm_key, MAX_TIMEOUT) {
                let neg1 = (-1 as SizeType).to_le_bytes();
                let _ = self
                    .db
                    .compare_and_swap(&vm_key, &neg1, true, &[], MAX_TIMEOUT);
            }
        }
        self.last_persisted_count
            .store(persisted_vc as i64, Ordering::Release);
        self.metadata_dirty.store(false, Ordering::Release);
        Ok(())
    }

    fn maybe_flush_metadata(&self) {
        let current = self.count.load(Ordering::Acquire);
        let last = self.last_persisted_count.load(Ordering::Acquire);
        if current - last >= METADATA_FLUSH_INTERVAL {
            let _ = self.save_metadata();
        }
    }

    fn ensure_count_at_least(&self, min_count: SizeType) {
        let target = min_count as i64;
        let mut cur = self.count.load(Ordering::Acquire);
        let mut updated = false;
        while cur < target {
            match self.count.compare_exchange_weak(
                cur,
                target,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    updated = true;
                    break;
                }
                Err(actual) => cur = actual,
            }
        }
        if updated {
            self.metadata_dirty.store(true, Ordering::Release);
            self.maybe_flush_metadata();
        }
    }

    fn write_version_byte(&self, vid: SizeType, new_val: u8) -> Option<u8> {
        let _lock = self.version_mutex(vid).lock();
        let key = self.version_key(vid);
        let old_val = self.read_byte(&key).ok()?;
        self.put_byte(&key, new_val).ok()?;
        Some(old_val)
    }

    #[inline]
    fn update_delete_count(&self, old_val: u8, new_val: u8) {
        if old_val == VERSION_DELETED && new_val != VERSION_DELETED {
            self.deleted.fetch_sub(1, Ordering::Relaxed);
        } else if old_val != VERSION_DELETED && new_val == VERSION_DELETED {
            self.deleted.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Writes identical `byte_val` to `vids` in `BATCH_CHUNK_SIZE` parallel batches,
    /// returning the count of successfully written VIDs and whether all succeeded.
    fn batch_put_uniform_byte(&self, vids: &[SizeType], byte_val: u8) -> SptagResult<SizeType> {
        if vids.is_empty() {
            return Ok(0);
        }
        let mut total_written: i64 = 0;
        let mut had_error = false;

        for chunk in vids.chunks(BATCH_CHUNK_SIZE) {
            let keys: Vec<String> = chunk.iter().map(|&vid| self.version_key(vid)).collect();
            let values: Vec<Vec<u8>> = vec![vec![byte_val]; keys.len()];

            match self.db.multi_put_str(&keys, &values, MAX_TIMEOUT) {
                Ok(ok_flags) => {
                    for (i, &ok) in ok_flags.iter().enumerate() {
                        if ok {
                            total_written += 1;
                        } else if self.put_byte(&keys[i], byte_val).is_ok() {
                            total_written += 1;
                        } else {
                            had_error = true;
                        }
                    }
                }
                Err(_) => {
                    for k in &keys {
                        if self.put_byte(k, byte_val).is_ok() {
                            total_written += 1;
                        } else {
                            had_error = true;
                        }
                    }
                }
            }
        }

        if had_error {
            Err(ErrorCode::Fail)
        } else {
            Ok(total_written as SizeType)
        }
    }

    pub fn load_metadata_from_tikv(&self) -> SptagResult<()> {
        let _guard = self.metadata_lock.lock();
        let loaded_count_res = self.db.get_str(&self.count_key(), MAX_TIMEOUT)?;
        let Some(raw_count) = loaded_count_res else {
            self.count.store(0, Ordering::Release);
            self.max_vid.store(-1, Ordering::Release);
            self.initial_count.store(0, Ordering::Release);
            self.deleted.store(0, Ordering::Release);
            self.last_persisted_count.store(0, Ordering::Release);
            self.metadata_dirty.store(false, Ordering::Release);
            return Ok(());
        };
        if raw_count.len() < std::mem::size_of::<SizeType>() {
            return Err(ErrorCode::Fail);
        }
        let mut buf = [0u8; std::mem::size_of::<SizeType>()];
        buf.copy_from_slice(&raw_count[..std::mem::size_of::<SizeType>()]);
        let loaded_count = SizeType::from_le_bytes(buf);
        let cnt = loaded_count.max(0) as i64;

        // Read `vm:{layer}` strictly (fail closed on IO error so we never overwrite a durable
        // distributed reservation watermark with `count - 1`).
        let loaded_max = match self.db.get_str(&self.max_vid_key(), MAX_TIMEOUT)? {
            Some(raw_vm) => {
                if raw_vm.len() < std::mem::size_of::<SizeType>() {
                    return Err(ErrorCode::Fail);
                }
                let mut vb = [0u8; std::mem::size_of::<SizeType>()];
                vb.copy_from_slice(&raw_vm[..std::mem::size_of::<SizeType>()]);
                SizeType::from_le_bytes(vb) as i64
            }
            None => cnt - 1,
        };
        let loaded_init = match self.db.get_str(&self.initial_count_key(), MAX_TIMEOUT)? {
            Some(raw_vi) if raw_vi.len() >= std::mem::size_of::<SizeType>() => {
                let mut ib = [0u8; std::mem::size_of::<SizeType>()];
                ib.copy_from_slice(&raw_vi[..std::mem::size_of::<SizeType>()]);
                SizeType::from_le_bytes(ib).max(0) as i64
            }
            _ => cnt,
        };

        let effective_cnt = cnt.max(loaded_max + 1);
        self.count.store(effective_cnt, Ordering::Release);
        self.max_vid.store(loaded_max, Ordering::Release);
        self.initial_count.store(loaded_init, Ordering::Release);
        let init_deleted = if self.layer != 0 { effective_cnt } else { 0 };
        self.deleted.store(init_deleted, Ordering::Release);
        self.last_persisted_count
            .store(effective_cnt, Ordering::Release);
        self.metadata_dirty.store(false, Ordering::Release);
        Ok(())
    }
}

impl IVersionMap for TikvVersionMap {
    fn delete_all(&self) {
        let cnt = self.count.load(Ordering::Acquire).max(0);
        self.deleted.store(cnt, Ordering::Release);
        let _ = self.save_metadata();

        let mut start: i64 = 0;
        while start < cnt {
            let end = (start + BATCH_CHUNK_SIZE as i64).min(cnt);
            let vids: Vec<SizeType> = (start..end).map(|v| v as SizeType).collect();
            let _ = self.batch_put_uniform_byte(&vids, VERSION_DELETED);
            start = end;
        }
    }

    fn count(&self) -> SizeType {
        self.count.load(Ordering::Acquire).max(0) as SizeType
    }

    fn get_delete_count(&self) -> SizeType {
        // Matches TiKVVersionMap.h: returns 0 to avoid expensive distributed full scans.
        0
    }

    fn buffer_size(&self) -> u64 {
        let cnt = self.count.load(Ordering::Acquire).max(0) as u64;
        cnt + (std::mem::size_of::<SizeType>() * 2 + std::mem::size_of::<u8>()) as u64
    }

    fn deleted(&self, key: SizeType) -> bool {
        if key < 0 {
            return true;
        }
        self.read_version_byte(key) == VERSION_DELETED
    }

    fn deleted_with_policy(&self, key: SizeType, _policy: VersionReadPolicy) -> bool {
        self.deleted(key)
    }

    fn delete(&self, key: SizeType) -> bool {
        if key < 0 {
            return false;
        }
        let Some(old_val) = self.write_version_byte(key, VERSION_DELETED) else {
            return false;
        };
        if old_val == VERSION_DELETED {
            return false;
        }
        self.update_delete_count(old_val, VERSION_DELETED);
        true
    }

    fn get_contained_ids(&self) -> SptagResult<Vec<SizeType>> {
        let cnt = self.count.load(Ordering::Acquire);
        if cnt <= 0 {
            return Ok(Vec::new());
        }

        let mut contained = Vec::new();
        let mut result = Ok(());
        let layer_default = self.layer_default_version();

        let mut batch_start: i64 = 0;
        while batch_start < cnt {
            let batch_end = (batch_start + BATCH_CHUNK_SIZE as i64).min(cnt);
            let keys: Vec<String> = (batch_start..batch_end)
                .map(|v| self.version_key(v as SizeType))
                .collect();

            match self.db.multi_get_str(&keys, MAX_TIMEOUT) {
                Ok(values) => {
                    for (idx, vid) in (batch_start..batch_end).enumerate() {
                        let ver = values
                            .get(idx)
                            .and_then(|v| v.as_ref())
                            .and_then(|b| b.first().copied())
                            .unwrap_or(layer_default);
                        if ver != VERSION_DELETED {
                            contained.push(vid as SizeType);
                        }
                    }
                }
                Err(_) => {
                    // Fail-closed for this batch range matching TiKVVersionMap.h.
                    result = Err(ErrorCode::Fail);
                }
            }
            batch_start = batch_end;
        }

        result.map(|()| contained)
    }

    fn get_version(&self, key: SizeType) -> u8 {
        if key < 0 {
            return VERSION_DELETED;
        }
        self.read_version_byte(key)
    }

    fn get_version_with_policy(&self, key: SizeType, _policy: VersionReadPolicy) -> u8 {
        self.get_version(key)
    }

    fn default_version(&self) -> u8 {
        self.default_version.load(Ordering::Acquire)
    }

    fn set_default_version(&self, default_v: u8) {
        self.default_version.store(default_v, Ordering::Release);
    }

    fn set_version(&self, key: SizeType, version: u8) {
        if key < 0 {
            return;
        }
        let Some(old_val) = self.write_version_byte(key, version) else {
            return;
        };
        self.ensure_count_at_least(key + 1);
        self.update_delete_count(old_val, version);
    }

    fn inc_version(&self, key: SizeType, expected_old: u8) -> Option<u8> {
        if key < 0 {
            return None;
        }

        let (mut current, mut current_not_exist, mut expected_raw) =
            self.read_version_entry(key).ok()?;
        let vkey = self.version_key(key);

        for _attempt in 0..MAX_CAS_CONFLICTS {
            if current == VERSION_DELETED {
                return None;
            }

            let target = if expected_old != VERSION_UNINIT {
                let tgt = expected_old.wrapping_add(1) & VERSION_MASK;
                if current == tgt {
                    // Idempotent hit: another worker/path already performed this exact increment.
                    return Some(tgt);
                }
                if current != expected_old {
                    return None;
                }
                tgt
            } else {
                current.wrapping_add(1) & VERSION_MASK
            };

            let cas_res = self
                .db
                .compare_and_swap(
                    &vkey,
                    std::slice::from_ref(&target),
                    current_not_exist,
                    &expected_raw,
                    MAX_TIMEOUT,
                )
                .ok()?;

            if cas_res.swapped {
                return Some(target);
            }

            // Re-evaluate returned actual_value on CAS conflict.
            current_not_exist = cas_res.actual_not_exist;
            current = if cas_res.actual_not_exist || cas_res.actual_value.is_empty() {
                self.layer_default_version()
            } else {
                cas_res.actual_value[0]
            };
            expected_raw = if cas_res.actual_not_exist {
                Vec::new()
            } else {
                cas_res.actual_value
            };
        }

        None
    }

    fn add_batch(&self, num: SizeType, deleted: bool) -> SptagResult<()> {
        if num <= 0 {
            return Ok(());
        }

        let (old_count, new_count) = {
            let _guard = self.metadata_lock.lock();
            let old_c = self.count.load(Ordering::Acquire).max(0);
            let new_c = old_c + (num as i64);
            self.count.store(new_c, Ordering::Release);
            (old_c, new_c)
        };

        let layer_default = self.layer_default_version();
        if deleted {
            if layer_default != VERSION_DELETED {
                let mut start = old_count;
                while start < new_count {
                    let end = (start + BATCH_CHUNK_SIZE as i64).min(new_count);
                    let vids: Vec<SizeType> = (start..end).map(|v| v as SizeType).collect();
                    self.batch_put_uniform_byte(&vids, VERSION_DELETED)?;
                    start = end;
                }
            }
            self.deleted.fetch_add(num as i64, Ordering::Relaxed);
        } else if layer_default == VERSION_DELETED {
            let mut start = old_count;
            while start < new_count {
                let end = (start + BATCH_CHUNK_SIZE as i64).min(new_count);
                let vids: Vec<SizeType> = (start..end).map(|v| v as SizeType).collect();
                self.batch_put_uniform_byte(&vids, 0x00)?;
                start = end;
            }
        }

        self.save_metadata()?;
        Ok(())
    }

    fn initialize(
        &self,
        vector_size: SizeType,
        _block_size: SizeType,
        _capacity: SizeType,
        global_ids: Option<&[SizeType]>,
    ) -> SptagResult<()> {
        let sz = vector_size.max(0);
        self.count.store(sz as i64, Ordering::Release);
        self.max_vid.store((sz as i64) - 1, Ordering::Release);
        self.initial_count.store(sz as i64, Ordering::Release);
        let _ = self.put_size_type(&self.initial_count_key(), sz);
        let _ = self.put_size_type(&self.max_vid_key(), sz - 1);

        if self.layer > 0 {
            if let Some(ids) = global_ids {
                if !ids.is_empty() {
                    let mut unique_alive = Vec::with_capacity(ids.len());
                    let mut seen = HashSet::with_capacity(ids.len());
                    for &gid in ids {
                        if gid >= 0 && gid < sz && seen.insert(gid) {
                            unique_alive.push(gid);
                        }
                    }
                    unique_alive.sort_unstable();

                    self.deleted.store(sz as i64, Ordering::Release);
                    self.save_metadata()?;

                    let written = self.batch_put_uniform_byte(&unique_alive, 0x00)?;
                    self.deleted
                        .store((sz - written).max(0) as i64, Ordering::Release);
                    return Ok(());
                }
            }
        }

        let init_del = if self.layer != 0 { sz as i64 } else { 0 };
        self.deleted.store(init_del, Ordering::Release);
        self.save_metadata()?;
        Ok(())
    }

    fn save_to_writer(&self, _writer: &mut dyn Write) -> SptagResult<()> {
        self.save_metadata()
    }

    fn save_to_file(&self, _path: &Path) -> SptagResult<()> {
        self.save_metadata()
    }

    fn load_from_reader(
        &self,
        _reader: &mut dyn Read,
        _block_size: SizeType,
        _capacity: SizeType,
    ) -> SptagResult<()> {
        self.load_metadata_from_tikv()
    }

    fn load_from_file(
        &self,
        _path: &Path,
        _block_size: SizeType,
        _capacity: SizeType,
    ) -> SptagResult<()> {
        self.load_metadata_from_tikv()
    }

    fn batch_get_versions(&self, vids: &[SizeType], _policy: VersionReadPolicy) -> Vec<u8> {
        let mut versions = vec![VERSION_DELETED; vids.len()];
        if vids.is_empty() {
            return versions;
        }

        let mut valid_indices = Vec::with_capacity(vids.len());
        let mut keys = Vec::with_capacity(vids.len());
        for (i, &vid) in vids.iter().enumerate() {
            if vid >= 0 {
                valid_indices.push(i);
                keys.push(self.version_key(vid));
            }
        }
        if keys.is_empty() {
            return versions;
        }

        // Fail-closed: if MultiGet fails, unresolved entries stay VERSION_DELETED (0xfe).
        let Ok(values) = self.db.multi_get_str(&keys, MAX_TIMEOUT) else {
            return versions;
        };

        let layer_default = self.layer_default_version();
        for (k_idx, &orig_idx) in valid_indices.iter().enumerate() {
            versions[orig_idx] = values
                .get(k_idx)
                .and_then(|v| v.as_ref())
                .and_then(|b| b.first().copied())
                .unwrap_or(layer_default);
        }

        versions
    }
}
