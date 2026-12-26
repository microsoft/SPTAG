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
use std::sync::atomic::{AtomicI64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

const WRITE_STRIPES: usize = 1024;
const BATCH_CHUNK_SIZE: usize = 4096;
const MAX_CAS_CONFLICTS: usize = 256;
const MAX_TIMEOUT: Duration = Duration::from_secs(60);

/// Deterministic 1-byte Murmur3/SplitMix finalizer bucket (`0x00..=0xff`) for uniform TiKV region sharding.
#[inline]
pub fn tikv_shard_bucket(id: SizeType) -> u8 {
    let mut x = id as u32;
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    x = x.wrapping_mul(0xc2b2_ae35);
    x ^= x >> 16;
    (x & 0xff) as u8
}

/// TiKV-backed distributed `IVersionMap` storing per-VID version bytes and a layer count key.
///
/// Key schema (before `TikvIo`'s `{key_prefix}_` namespace prefix):
/// - `vi:{layer}` -> initial count, `vc:{layer}` -> published count
/// - `vm:{layer}` -> highest reserved VID (may be ahead of `vc - 1`)
/// - `v:{layer}:{vid:010}` (or `s/{bucket:02x}/v:{layer}:{vid:010}` when hash-sharded) -> `u8` version byte
pub struct TikvVersionMap {
    db: Arc<dyn KeyValueIO>,
    layer: i32,
    sharded_keys: bool,
    count: AtomicI64,
    pending_min_count: AtomicI64,
    max_vid: AtomicI64,
    initial_count: AtomicI64,
    deleted: AtomicI64,
    default_version: AtomicU8,
    metadata_lock: Mutex<()>,
    write_stripes: Box<[Mutex<()>]>,
}

impl TikvVersionMap {
    pub fn new(db: Arc<dyn KeyValueIO>, layer: i32) -> Self {
        Self::with_sharding(db, layer, false)
    }

    pub fn with_sharding(db: Arc<dyn KeyValueIO>, layer: i32, sharded_keys: bool) -> Self {
        let mut stripes = Vec::with_capacity(WRITE_STRIPES);
        for _ in 0..WRITE_STRIPES {
            stripes.push(Mutex::new(()));
        }
        Self {
            db,
            layer,
            sharded_keys,
            count: AtomicI64::new(0),
            pending_min_count: AtomicI64::new(0),
            max_vid: AtomicI64::new(-1),
            initial_count: AtomicI64::new(-1),
            deleted: AtomicI64::new(0),
            // Commit bbb454c: default alive slot version is VERSION_UNINIT (0xff).
            default_version: AtomicU8::new(VERSION_UNINIT),
            metadata_lock: Mutex::new(()),
            write_stripes: stripes.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn is_sharded(&self) -> bool {
        self.sharded_keys
    }

    #[inline]
    pub fn initial_count(&self) -> SizeType {
        let cached = self.initial_count.load(Ordering::Acquire);
        if cached >= 0 {
            cached as SizeType
        } else {
            self.durable_initial_count().unwrap_or(0)
        }
    }

    pub(crate) fn durable_initial_count(&self) -> SptagResult<SizeType> {
        let cached = self.initial_count.load(Ordering::Acquire);
        if cached >= 0 {
            return Ok(cached as SizeType);
        }
        let init = self.read_size(&self.initial_count_key())?;
        if init < 0 {
            return Err(ErrorCode::DiskIOFail);
        }
        self.initial_count.store(init as i64, Ordering::Release);
        Ok(init)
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

    /// Formats the per-VID version key (`v:{layer}:{vid:010}` or `s/{bucket:02x}/v:{layer}:{vid:010}`).
    #[inline]
    pub fn version_key(&self, vid: SizeType) -> String {
        if self.sharded_keys {
            format!("s/{:02x}/v:{}:{:010}", tikv_shard_bucket(vid), self.layer, vid)
        } else {
            format!("v:{}:{:010}", self.layer, vid)
        }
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
            .map_err(|_| ErrorCode::DiskIOFail)
    }

    fn put_size_type(&self, key: &str, val: SizeType) -> SptagResult<()> {
        self.db.put_str(key, &val.to_le_bytes(), MAX_TIMEOUT)
    }

    #[inline]
    fn missing_key_version(&self, vid: SizeType, initial_count: SizeType) -> u8 {
        if vid >= 0 && vid < initial_count {
            self.layer_default_version()
        } else {
            VERSION_DELETED
        }
    }

    #[inline]
    fn decode_stored_byte(&self, bytes: &[u8]) -> SptagResult<u8> {
        match bytes {
            &[v] if v <= VERSION_MASK || v == VERSION_DELETED || v == VERSION_UNINIT => Ok(v),
            _ => Err(ErrorCode::DiskIOFail),
        }
    }

    #[inline]
    fn decode_version_for(
        &self,
        vid: SizeType,
        initial_count: SizeType,
        data: Option<&[u8]>,
    ) -> SptagResult<u8> {
        match data {
            None => Ok(self.missing_key_version(vid, initial_count)),
            Some(bytes) => self.decode_stored_byte(bytes),
        }
    }

    /// Cold base VIDs `[0, initial_count)` use the layer default when absent;
    /// dynamic VIDs `>= initial_count` must be explicitly materialized to exist.
    pub(crate) fn try_get_version(&self, vid: SizeType) -> SptagResult<u8> {
        if vid < 0 {
            return Err(ErrorCode::KeyOverFlow);
        }
        let initial = self.durable_initial_count()?;
        let data = self.db.get_str(&self.version_key(vid), MAX_TIMEOUT)
            .map_err(|_| ErrorCode::DiskIOFail)?;
        self.decode_version_for(vid, initial, data.as_deref())
    }

    pub(crate) fn try_batch_get_versions(&self, vids: &[SizeType]) -> SptagResult<Vec<u8>> {
        let initial = self.durable_initial_count()?;
        let mut versions = vec![VERSION_DELETED; vids.len()];
        for (chunk, dst) in vids
            .chunks(BATCH_CHUNK_SIZE)
            .zip(versions.chunks_mut(BATCH_CHUNK_SIZE))
        {
            let keys: Vec<_> = chunk
                .iter()
                .filter(|&&v| v >= 0)
                .map(|&v| self.version_key(v))
                .collect();
            if keys.is_empty() {
                continue;
            }
            let values = self.db.multi_get_str(&keys, MAX_TIMEOUT)
                .map_err(|_| ErrorCode::DiskIOFail)?;
            if values.len() != keys.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            let valid = chunk.iter().zip(dst).filter(|(vid, _)| **vid >= 0);
            for ((&vid, ver), value) in valid.zip(values) {
                *ver = self.decode_version_for(vid, initial, value.as_deref())?;
            }
        }
        Ok(versions)
    }

    pub(crate) fn has_allocated_slot(&self, vid: SizeType) -> SptagResult<bool> {
        if vid < 0 {
            return Ok(false);
        }
        let initial = self.durable_initial_count()?;
        if vid < initial && self.layer_default_version() != VERSION_DELETED {
            return Ok(true);
        }
        let raw = self
            .db
            .get_str(&self.version_key(vid), MAX_TIMEOUT)
            .map_err(|_| ErrorCode::DiskIOFail)?;
        match raw.as_deref() {
            Some(bytes) => {
                let _ = self.decode_stored_byte(bytes)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    pub fn ensure_insert_versions(
        &self,
        vids: &[SizeType],
        default_ver: u8,
        fail_if_deleted: bool,
    ) -> SptagResult<Vec<u8>> {
        if default_ver == VERSION_DELETED
            || (default_ver > VERSION_MASK && default_ver != VERSION_UNINIT)
        {
            return Err(ErrorCode::Fail);
        }
        if vids.is_empty() {
            return Ok(Vec::new());
        }
        if vids.iter().any(|&v| v < 0) {
            return Err(ErrorCode::KeyOverFlow);
        }
        let initial = self.durable_initial_count()?;
        let layer_def = self.layer_default_version();
        let mut out = vec![default_ver; vids.len()];

        for (chunk, dst) in vids
            .chunks(BATCH_CHUNK_SIZE)
            .zip(out.chunks_mut(BATCH_CHUNK_SIZE))
        {
            let keys: Vec<String> = chunk.iter().map(|&vid| self.version_key(vid)).collect();
            let mut to_materialize: Vec<(SizeType, String, Vec<usize>)> = Vec::new();
            let mut mat_index: std::collections::HashMap<SizeType, usize> =
                std::collections::HashMap::new();
            let mut revive_list: Vec<(usize, SizeType)> = Vec::new();

            // Dynamic VIDs (`vid >= initial` or non-leaf layers whose default is `VERSION_DELETED`)
            // never rely on missing-key defaults; `multi_compare_and_swap(..., not_exist = true)`
            // materializes fresh keys in 1 RTT and returns `actual_value` on idempotent retries,
            // saving a full 64-key `multi_get_str` RTT on every foreground insert batch!
            let all_dynamic =
                layer_def == VERSION_DELETED || chunk.iter().all(|&vid| vid >= initial);

            if all_dynamic {
                for (pos, (&vid, key)) in chunk.iter().zip(keys.iter()).enumerate() {
                    if let Some(&idx) = mat_index.get(&vid) {
                        to_materialize[idx].2.push(pos);
                    } else {
                        let idx = to_materialize.len();
                        mat_index.insert(vid, idx);
                        to_materialize.push((vid, key.clone(), vec![pos]));
                    }
                }
            } else {
                let values = self
                    .db
                    .multi_get_str(&keys, MAX_TIMEOUT)
                    .map_err(|_| ErrorCode::DiskIOFail)?;
                if values.len() != keys.len() {
                    return Err(ErrorCode::DiskIOFail);
                }

                for (pos, (((&vid, key), raw_opt), slot_ver)) in chunk
                    .iter()
                    .zip(keys.iter())
                    .zip(values.into_iter())
                    .zip(dst.iter_mut())
                    .enumerate()
                {
                    match raw_opt {
                        Some(raw) => {
                            let v = self.decode_stored_byte(&raw)?;
                            if v != VERSION_DELETED {
                                *slot_ver = v;
                            } else if fail_if_deleted {
                                return Err(ErrorCode::VectorNotFound);
                            } else {
                                revive_list.push((pos, vid));
                            }
                        }
                        None if vid < initial && layer_def != VERSION_DELETED => {
                            *slot_ver = layer_def;
                        }
                        None => {
                            if let Some(&idx) = mat_index.get(&vid) {
                                to_materialize[idx].2.push(pos);
                            } else {
                                let idx = to_materialize.len();
                                mat_index.insert(vid, idx);
                                to_materialize.push((vid, key.clone(), vec![pos]));
                            }
                        }
                    }
                }
            }

            if !to_materialize.is_empty() {
                let mut stripe_ids: Vec<usize> = to_materialize
                    .iter()
                    .map(|&(vid, _, _)| (vid as u64 as usize) % WRITE_STRIPES)
                    .collect();
                stripe_ids.sort_unstable();
                stripe_ids.dedup();
                let guards: Vec<_> = stripe_ids
                    .iter()
                    .map(|&sid| self.write_stripes[sid].lock())
                    .collect();

                let cas_keys: Vec<String> =
                    to_materialize.iter().map(|(_, k, _)| k.clone()).collect();
                let cas_vals: Vec<Vec<u8>> = vec![vec![default_ver]; cas_keys.len()];
                let not_exist = vec![true; cas_keys.len()];
                let empty_prev = vec![Vec::new(); cas_keys.len()];

                let cas_res = self
                    .db
                    .multi_compare_and_swap(
                        &cas_keys,
                        &cas_vals,
                        &not_exist,
                        &empty_prev,
                        MAX_TIMEOUT,
                    )
                    .map_err(|_| ErrorCode::DiskIOFail);
                drop(guards);
                let cas_vec = cas_res?;
                if cas_vec.len() != to_materialize.len() {
                    return Err(ErrorCode::DiskIOFail);
                }

                for ((vid, _, positions), cas) in to_materialize.into_iter().zip(cas_vec) {
                    if cas.swapped {
                        for p in positions {
                            dst[p] = default_ver;
                        }
                    } else {
                        if cas.actual_not_exist {
                            return Err(ErrorCode::DiskIOFail);
                        }
                        let actual = self.decode_stored_byte(&cas.actual_value)?;
                        if actual != VERSION_DELETED {
                            for p in positions {
                                dst[p] = actual;
                            }
                        } else if fail_if_deleted {
                            return Err(ErrorCode::VectorNotFound);
                        } else {
                            for p in positions {
                                revive_list.push((p, vid));
                            }
                        }
                    }
                }
            }

            for (pos, vid) in revive_list {
                self.try_set_version(vid, default_ver)?;
                dst[pos] = default_ver;
            }
        }
        Ok(out)
    }

    #[inline]
    pub fn observe_max_vid(&self, max_vid: SizeType) {
        if max_vid >= 0 && max_vid < SizeType::MAX {
            self.max_vid.fetch_max(max_vid as i64, Ordering::Release);
        }
    }

    fn read_size(&self, key: &str) -> SptagResult<SizeType> {
        let raw = self.db.get_str(key, MAX_TIMEOUT)
            .map_err(|_| ErrorCode::DiskIOFail)?.ok_or(ErrorCode::DiskIOFail)?;
        Ok(SizeType::from_le_bytes(
            raw.try_into().map_err(|_| ErrorCode::DiskIOFail)?,
        ))
    }

    /// `vm` may include uncommitted reservations; `vc` is the published end.
    /// Neither a stale local count nor an absent version key establishes that a VID exists.
    fn durable_watermarks(&self) -> SptagResult<(SizeType, SizeType)> {
        let count = self.read_size(&self.count_key())?;
        let max_vid = self.read_size(&self.max_vid_key())?;
        if count < 0 || max_vid < count - 1 || max_vid == SizeType::MAX {
            return Err(ErrorCode::DiskIOFail);
        }
        Ok((count, max_vid))
    }

    pub(crate) fn durable_count(&self) -> SptagResult<SizeType> {
        let (count, max_vid) = self.durable_watermarks()?;
        self.max_vid.fetch_max(max_vid as i64, Ordering::Release);
        self.count.fetch_max(count as i64, Ordering::Release);
        Ok(count)
    }

    fn advance_monotonic_size_key(
        &self,
        key: &str,
        desired: SizeType,
        min_value: SizeType,
        initialize: bool,
        hint_cur: Option<SizeType>,
    ) -> SptagResult<SizeType> {
        let mut observed_raw: Option<Vec<u8>> = hint_cur
            .filter(|&h| !initialize && h >= min_value && h < desired && (min_value != -1 || h < SizeType::MAX))
            .map(|h| h.to_le_bytes().to_vec());

        for _ in 0..32 {
            let current_opt = match observed_raw.take() {
                Some(raw) => Some(raw),
                None => self.db.get_str(key, MAX_TIMEOUT)?,
            };
            match current_opt {
                Some(raw) if raw.len() == std::mem::size_of::<SizeType>() => {
                    let mut b = [0u8; std::mem::size_of::<SizeType>()];
                    b.copy_from_slice(&raw);
                    let cur = SizeType::from_le_bytes(b);
                    if cur < min_value || (min_value == -1 && cur == SizeType::MAX) {
                        return Err(ErrorCode::DiskIOFail);
                    }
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
                    if !cas.actual_not_exist && cas.actual_value.len() == std::mem::size_of::<SizeType>() {
                        observed_raw = Some(cas.actual_value);
                    }
                }
                None if initialize => {
                    let next_bytes = desired.to_le_bytes();
                    let cas = self
                        .db
                        .compare_and_swap(key, &next_bytes, true, &[], MAX_TIMEOUT)?;
                    if cas.swapped {
                        return Ok(desired);
                    }
                    if !cas.actual_not_exist && cas.actual_value.len() == std::mem::size_of::<SizeType>() {
                        observed_raw = Some(cas.actual_value);
                    }
                }
                _ => return Err(ErrorCode::DiskIOFail),
            }
        }
        Err(ErrorCode::KeyConflict)
    }

    /// Monotonically advances both local and TiKV `vc:{layer}` / `vm:{layer}` watermarks to at
    /// least `min_count` via coalesced 1-RTT atomic CAS, so concurrent threads on the same worker
    /// collapse into a single `vc:0` CAS wave and concurrent workers never roll `vc:0` backward.
    pub fn advance_count_to(&self, min_count: SizeType) -> SptagResult<()> {
        if min_count <= self.count() {
            return Ok(());
        }
        self.pending_min_count
            .fetch_max(min_count as i64, Ordering::AcqRel);
        let _guard = self.metadata_lock.lock();
        if min_count <= self.count() {
            return Ok(());
        }
        let coalesced_target = (self.pending_min_count.load(Ordering::Acquire) as SizeType)
            .max(min_count)
            .max(self.count());
        self.persist_count(coalesced_target, false)
    }

    fn save_metadata(&self) -> SptagResult<()> {
        let _guard = self.metadata_lock.lock();
        self.persist_count(self.count(), false)
    }

    // Called under metadata_lock. Reserve before publishing, and only then update the local view.
    fn persist_count(&self, count: SizeType, initialize: bool) -> SptagResult<()> {
        let known_max = self.max_vid.load(Ordering::Acquire);
        let max_hint = (!initialize && known_max >= -1 && known_max < SizeType::MAX as i64)
            .then_some(known_max as SizeType);
        let mut max_vid = if !initialize
            && known_max >= (count - 1) as i64
            && known_max < SizeType::MAX as i64
        {
            known_max as SizeType
        } else {
            self.advance_monotonic_size_key(&self.max_vid_key(), count - 1, -1, initialize, max_hint)?
        };
        let cur_count_hint = (!initialize).then(|| self.count.load(Ordering::Acquire).max(0) as SizeType);
        let published = self.advance_monotonic_size_key(
            &self.count_key(),
            count,
            0,
            initialize,
            cur_count_hint,
        )?;
        if published - 1 > max_vid {
            // A concurrent publisher may have advanced both keys between our reads.
            max_vid = self.read_size(&self.max_vid_key())?;
            if published - 1 > max_vid || max_vid == SizeType::MAX {
                return Err(ErrorCode::DiskIOFail);
            }
        }
        self.max_vid.fetch_max(max_vid as i64, Ordering::Release);
        self.count.fetch_max(published as i64, Ordering::Release);
        self.pending_min_count
            .fetch_max(published as i64, Ordering::Release);
        Ok(())
    }

    pub(crate) fn try_set_version(&self, vid: SizeType, version: u8) -> SptagResult<()> {
        if vid < 0 {
            return Err(ErrorCode::KeyOverFlow);
        }
        let initial = self.durable_initial_count()?;
        if vid >= self.count() {
            self.advance_count_to(vid.checked_add(1).ok_or(ErrorCode::KeyOverFlow)?)?;
        }
        let _lock = self.version_mutex(vid).lock();
        let vkey = self.version_key(vid);
        let raw = self
            .db
            .get_str(&vkey, MAX_TIMEOUT)
            .map_err(|_| ErrorCode::DiskIOFail)?;
        let was_counted_deleted = match raw.as_deref() {
            Some(bytes) => self.decode_stored_byte(bytes)? == VERSION_DELETED,
            None => vid < initial && self.layer_default_version() == VERSION_DELETED,
        };
        self.put_byte(&vkey, version)?;
        if was_counted_deleted && version != VERSION_DELETED {
            self.deleted.fetch_sub(1, Ordering::Relaxed);
        } else if !was_counted_deleted && version == VERSION_DELETED {
            self.deleted.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    pub(crate) fn try_delete_with(
        &self,
        vid: SizeType,
        before_write: impl FnOnce() -> SptagResult<()>,
    ) -> SptagResult<()> {
        if vid < 0 {
            return Err(ErrorCode::VectorNotFound);
        }
        let initial = self.durable_initial_count()?;
        if vid >= self.durable_count()? {
            return Err(ErrorCode::VectorNotFound);
        }
        let _lock = self.version_mutex(vid).lock();
        let vkey = self.version_key(vid);
        let raw = self
            .db
            .get_str(&vkey, MAX_TIMEOUT)
            .map_err(|_| ErrorCode::DiskIOFail)?;
        let mut missing = raw.is_none();
        let mut current = self.decode_version_for(vid, initial, raw.as_deref())?;
        if current == VERSION_DELETED {
            return Err(ErrorCode::VectorNotFound);
        }
        let mut expected_raw = raw.unwrap_or_default();
        before_write()?;

        for _ in 0..MAX_CAS_CONFLICTS {
            let cas = self
                .db
                .compare_and_swap(
                    &vkey,
                    std::slice::from_ref(&VERSION_DELETED),
                    missing,
                    &expected_raw,
                    MAX_TIMEOUT,
                )
                .map_err(|_| ErrorCode::DiskIOFail)?;
            if cas.swapped {
                self.update_delete_count(current, VERSION_DELETED);
                return Ok(());
            }
            missing = cas.actual_not_exist;
            current = self.decode_version_for(
                vid,
                initial,
                (!missing).then_some(cas.actual_value.as_slice()),
            )?;
            if current == VERSION_DELETED {
                return Err(ErrorCode::VectorNotFound);
            }
            expected_raw = if missing {
                Vec::new()
            } else {
                cas.actual_value
            };
        }
        Err(ErrorCode::KeyConflict)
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
                    if ok_flags.len() != keys.len() {
                        return Err(ErrorCode::DiskIOFail);
                    }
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
        let (count, max_vid) = self.durable_watermarks()?;
        let initial = self.read_size(&self.initial_count_key())?;
        if initial < 0 || initial > count {
            return Err(ErrorCode::DiskIOFail);
        }
        self.count.store(count as i64, Ordering::Release);
        self.pending_min_count.store(count as i64, Ordering::Release);
        self.max_vid.store(max_vid as i64, Ordering::Release);
        self.initial_count.store(initial as i64, Ordering::Release);
        let init_deleted = if self.layer != 0 { count as i64 } else { 0 };
        self.deleted.store(init_deleted, Ordering::Release);
        Ok(())
    }
}

impl IVersionMap for TikvVersionMap {
    fn delete_all(&self) {
        let Ok(cnt) = self.durable_count() else {
            return;
        };
        for start in (0..cnt).step_by(BATCH_CHUNK_SIZE) {
            let end = start.saturating_add(BATCH_CHUNK_SIZE as SizeType).min(cnt);
            let vids: Vec<_> = (start..end).collect();
            if self.batch_put_uniform_byte(&vids, VERSION_DELETED).is_err() {
                return;
            }
        }
        self.deleted.store(cnt as i64, Ordering::Release);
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
        self.get_version(key) == VERSION_DELETED
    }

    fn deleted_with_policy(&self, key: SizeType, _policy: VersionReadPolicy) -> bool {
        self.deleted(key)
    }

    fn delete(&self, key: SizeType) -> bool {
        self.try_delete_with(key, || Ok(())).is_ok()
    }

    fn get_contained_ids(&self) -> SptagResult<Vec<SizeType>> {
        let cnt = self.durable_count()?;
        let mut contained = Vec::new();
        for start in (0..cnt).step_by(BATCH_CHUNK_SIZE) {
            let end = start.saturating_add(BATCH_CHUNK_SIZE as SizeType).min(cnt);
            let vids: Vec<_> = (start..end).collect();
            let versions = self.try_batch_get_versions(&vids)?;
            for (vid, ver) in vids.into_iter().zip(versions) {
                if ver != VERSION_DELETED {
                    contained.push(vid);
                }
            }
        }
        Ok(contained)
    }

    fn get_version(&self, key: SizeType) -> u8 {
        self.try_get_version(key).unwrap_or(VERSION_DELETED)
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
        let _ = self.try_set_version(key, version);
    }

    fn inc_version(&self, key: SizeType, expected_old: u8) -> Option<u8> {
        if key < 0 {
            return None;
        }
        let initial = self.durable_initial_count().ok()?;

        let vkey = self.version_key(key);
        let raw = self.db.get_str(&vkey, MAX_TIMEOUT).ok()?;
        let mut current = self.decode_version_for(key, initial, raw.as_deref()).ok()?;
        let mut current_not_exist = raw.is_none();
        let mut expected_raw = raw.unwrap_or_default();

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
            current = self
                .decode_version_for(
                    key,
                    initial,
                    (!current_not_exist).then_some(cas_res.actual_value.as_slice()),
                )
                .ok()?;
            expected_raw = if current_not_exist {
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

        let _guard = self.metadata_lock.lock();
        let initial = self.durable_initial_count()?;
        let old_count = self.count.load(Ordering::Acquire);
        let new_count = old_count
            .checked_add(num as i64)
            .filter(|&n| n <= SizeType::MAX as i64)
            .ok_or(ErrorCode::KeyOverFlow)?;

        let layer_default = self.layer_default_version();
        if deleted {
            if old_count < initial as i64 && layer_default != VERSION_DELETED {
                let end_cold = new_count.min(initial as i64);
                let mut start = old_count;
                while start < end_cold {
                    let end = (start + BATCH_CHUNK_SIZE as i64).min(end_cold);
                    let vids: Vec<SizeType> = (start..end).map(|v| v as SizeType).collect();
                    self.batch_put_uniform_byte(&vids, VERSION_DELETED)?;
                    start = end;
                }
            }
        } else {
            let alive_byte = if self.layer == 0 {
                self.default_version()
            } else {
                0x00
            };
            let dyn_start = if layer_default == VERSION_DELETED {
                old_count
            } else {
                old_count.max(initial as i64)
            };
            let mut start = dyn_start;
            while start < new_count {
                let end = (start + BATCH_CHUNK_SIZE as i64).min(new_count);
                let vids: Vec<SizeType> = (start..end).map(|v| v as SizeType).collect();
                self.batch_put_uniform_byte(&vids, alive_byte)?;
                start = end;
            }
        }

        self.persist_count(new_count as SizeType, false)?;
        if deleted {
            self.deleted.fetch_add(num as i64, Ordering::Relaxed);
        }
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
        let _guard = self.metadata_lock.lock();
        self.count.store(sz as i64, Ordering::Release);
        self.pending_min_count.store(sz as i64, Ordering::Release);
        self.max_vid.store((sz - 1) as i64, Ordering::Release);
        self.put_size_type(&self.initial_count_key(), sz)?;
        self.persist_count(sz, true)?;
        self.initial_count.store(sz as i64, Ordering::Release);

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

                    let written = self.batch_put_uniform_byte(&unique_alive, 0x00)?;
                    self.deleted
                        .store((sz - written).max(0) as i64, Ordering::Release);
                    return Ok(());
                }
            }
        }

        let init_del = if self.layer != 0 { sz as i64 } else { 0 };
        self.deleted.store(init_del, Ordering::Release);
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
        self.try_batch_get_versions(vids)
            .unwrap_or_else(|_| vec![VERSION_DELETED; vids.len()])
    }
}
