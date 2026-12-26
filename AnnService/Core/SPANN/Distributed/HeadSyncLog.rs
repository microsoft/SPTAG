//! Durable per-shard head topology log (`HeadSyncLog`) backed by `KeyValueIO`,
//! with idempotent event receipts, 64-bucket COW snapshots (`HSS2`) for cold/lagging
//! rejoin, and bounded snapshot compaction to prevent unbounded storage growth.

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use crate::Core::SPANN::Distributed::distributed_protocol::{HeadSyncEntry, HeadSyncOp};
use crate::Core::{ErrorCode, KeyValueIO, SizeType, SptagResult};
use parking_lot::{Condvar, Mutex};
use rand::Rng;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

const HS_TIMEOUT: Duration = Duration::from_secs(2);
const BUCKETS: usize = 64;
const PAGE_BYTES: usize = 128 * 1024;
/// Retain recent snapshot manifests for lag-free reader cuts while bounding old manifest/page growth.
const SNAPSHOT_RETENTION_VERSIONS: u64 = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionedHeadSyncEntry {
    pub version: u64,
    pub entry: HeadSyncEntry,
}

pub type HeadSyncCursors = BTreeMap<i32, u64>;
pub type ApplyFn = Arc<dyn Fn(&VersionedHeadSyncEntry) -> bool + Send + Sync + 'static>;
pub type InstallFn =
    Arc<dyn Fn(&[VersionedHeadSyncEntry], &HeadSyncCursors, u64) -> bool + Send + Sync + 'static>;
pub type PersistFn =
    Arc<dyn Fn(&[VersionedHeadSyncEntry], usize) -> bool + Send + Sync + 'static>;

#[derive(Clone, Copy, Default)]
struct BucketMeta {
    version: u64,
    bytes: u64,
    checksum: u64,
}

type Image = [BucketMeta; BUCKETS];

struct ReconcileState {
    shards: Vec<i32>,
    apply: Option<ApplyFn>,
    install: Option<InstallFn>,
    persist: Option<PersistFn>,
    applied: HeadSyncCursors,
    acknowledged: BTreeSet<i32>,
}

pub struct HeadSyncLog {
    db: Arc<dyn KeyValueIO>,
    node_index: i32,
    reconcile_interval: Duration,
    replay_state: Arc<Mutex<ReconcileState>>,
    stop_flag: Arc<(Mutex<bool>, Condvar)>,
    reconciler: Mutex<Option<JoinHandle<()>>>,
    stopped: AtomicBool,
}

impl HeadSyncLog {
    pub fn new(db: Arc<dyn KeyValueIO>, node_index: i32, reconcile_interval_ms: u64) -> Self {
        Self {
            db,
            node_index,
            reconcile_interval: Duration::from_millis(reconcile_interval_ms.max(20)),
            replay_state: Arc::new(Mutex::new(ReconcileState {
                shards: Vec::new(),
                apply: None,
                install: None,
                persist: None,
                applied: BTreeMap::new(),
                acknowledged: BTreeSet::new(),
            })),
            stop_flag: Arc::new((Mutex::new(false), Condvar::new())),
            reconciler: Mutex::new(None),
            stopped: AtomicBool::new(false),
        }
    }

    pub fn ensure_event_id(entry: &mut HeadSyncEntry) {
        if entry.event_id.is_empty() {
            let mut rng = rand::thread_rng();
            let hi: u64 = rng.gen();
            let lo: u64 = rng.gen();
            entry.event_id = format!("{hi:016x}-{lo:016x}");
        }
    }

    pub fn encode_entry(e: &HeadSyncEntry) -> Vec<u8> {
        e.encode()
    }

    pub fn decode_entry(bytes: &[u8]) -> Option<HeadSyncEntry> {
        let header_len = 1 + std::mem::size_of::<SizeType>() + 4 + 8;
        if bytes.len() < header_len || bytes[0] > 1 {
            return None;
        }
        let id_sz = std::mem::size_of::<SizeType>();
        let vec_len = u32::from_le_bytes([
            bytes[1 + id_sz],
            bytes[2 + id_sz],
            bytes[3 + id_sz],
            bytes[4 + id_sz],
        ]) as usize;
        if vec_len != bytes.len() - header_len || ((bytes[0] == 0) != (vec_len != 0)) {
            return None;
        }
        let mut cur = Cursor::new(bytes);
        let parsed = HeadSyncEntry::read_from(&mut cur)?;
        if parsed.head_vid < 0 || parsed.layer != 0 {
            return None;
        }
        Some(parsed)
    }

    pub fn published(&self, shard: i32, mut entry: HeadSyncEntry) -> bool {
        entry.shard = shard;
        let Some(latest) = self.read_counter(&Self::make_version_key(shard)) else {
            return false;
        };
        matches!(self.find_receipt(shard, &entry, latest), Some(v) if v != 0)
    }

    pub(crate) fn partition_count(&self, initial: i32) -> SptagResult<i32> {
        let init = self.db.compare_and_swap(
            "hs/partitions", &initial.to_le_bytes(), true, &[], HS_TIMEOUT,
        )?;
        let count = if init.swapped {
            initial
        } else {
            i32::from_le_bytes(init.actual_value.try_into().map_err(|_| ErrorCode::DiskIOFail)?)
        };
        if !(1..=65536).contains(&count) {
            return Err(ErrorCode::DiskIOFail);
        }
        Ok(count)
    }

    pub(crate) fn shard_extent(&self, minimum: i32) -> SptagResult<i32> {
        let mut extent = minimum;
        for (key, _) in self.db.scan_prefix("hs/v/", 0, HS_TIMEOUT)? {
            let shard = key.strip_prefix("hs/v/").and_then(|s| s.parse::<i32>().ok())
                .filter(|s| (0..65536).contains(s)).ok_or(ErrorCode::DiskIOFail)?;
            extent = extent.max(shard + 1);
        }
        Ok(extent)
    }

    pub fn read_base_cut(
        &self,
        shards: i32,
    ) -> Option<(HeadSyncCursors, Vec<VersionedHeadSyncEntry>)> {
        if shards <= 0 {
            return Some((BTreeMap::new(), Vec::new()));
        }
        let shard_ids: Vec<i32> = (0..shards).collect();
        let ver_keys: Vec<String> = shard_ids.iter().map(|&s| Self::make_version_key(s)).collect();
        let versions = Self::read_counters_batch_with(&self.db, &ver_keys)?;
        let mut cut = BTreeMap::new();
        let mut entries = Vec::new();
        for (&shard, version) in shard_ids.iter().zip(versions) {
            if version > 0 {
                let mut state = Vec::new();
                if !self.read_snapshot(shard, version, &mut state, true) {
                    return None;
                }
                entries.extend(state);
            }
            cut.insert(shard, version);
        }
        Some((cut, entries))
    }

    /// Appends `entries` to `shard`'s log and publishes an updated `HSS2` snapshot.
    /// `hs/p/<shard>` selects one immutable batch per base version. Any writer can
    /// finish that batch after a crash; only the `hs/v/<shard>` CAS makes it visible.
    /// Returns the committed version (`>= 1`) or `0` on failure.
    pub fn append(&self, shard: i32, entries: &mut [HeadSyncEntry]) -> u64 {
        if entries.is_empty() || shard < 0 {
            return 0;
        }
        if crate::Core::SPANN::Distributed::hit_fault("worker.headsync.append.before", shard as i64)
            .is_some()
        {
            return 0;
        }
        for e in entries.iter_mut() {
            Self::ensure_event_id(e);
        }
        if !Self::prepare_batch(shard, entries) {
            return 0;
        }
        let ver_key = Self::make_version_key(shard);
        let pending_key = format!("hs/p/{shard}");

        for _attempt in 0..8 {
            let (base, base_absent, base_raw) = match self.db.get_str(&ver_key, HS_TIMEOUT) {
                Ok(None) => (0u64, true, Vec::new()),
                Ok(Some(raw)) if raw.len() == 8 => {
                    let mut b = [0u8; 8];
                    b.copy_from_slice(&raw);
                    (u64::from_le_bytes(b), false, raw)
                }
                _ => return 0,
            };
            let mut fresh = Vec::new();
            let mut last_receipt = 0;
            for e in entries.iter() {
                let Some(prior) = self.find_receipt(shard, e, base) else {
                    return 0;
                };
                if prior == 0 {
                    fresh.push(e.clone());
                } else {
                    last_receipt = last_receipt.max(prior);
                }
            }
            if fresh.is_empty() {
                return last_receipt;
            }
            let Ok(pending) = self.db.get_str(&pending_key, HS_TIMEOUT) else {
                return 0;
            };
            let mut active = None;
            if let Some(raw) = pending.as_deref() {
                if raw.len() <= 8 {
                    return 0;
                }
                let pending_base = u64::from_le_bytes(raw[..8].try_into().unwrap());
                if pending_base > base {
                    continue;
                }
                if pending_base == base {
                    active = Some(&raw[8..]);
                }
            }
            let batch = if let Some(bytes) = active {
                let Some(mut batch) = HeadSyncEntry::decode_batch(bytes) else {
                    return 0;
                };
                if !Self::prepare_batch(shard, &mut batch) {
                    return 0;
                }
                batch
            } else {
                if base.checked_add(fresh.len() as u64).is_none() {
                    return 0;
                }

                // The protocol's unpublished batch form includes the event IDs.
                for e in &mut fresh {
                    e.shard = -1;
                }
                let Some(encoded) = HeadSyncEntry::encode_batch(&fresh) else {
                    return 0;
                };
                for e in &mut fresh {
                    e.shard = shard;
                }
                let mut proposal = base.to_le_bytes().to_vec();
                proposal.extend_from_slice(&encoded);
                // Never delete this key: increasing bases fence stale CAS attempts
                // even after the corresponding log slots are compacted.
                let Ok(claim) = self.db.compare_and_swap(
                    &pending_key,
                    &proposal,
                    pending.is_none(),
                    pending.as_deref().unwrap_or_default(),
                    HS_TIMEOUT,
                ) else {
                    return 0;
                };
                if !claim.swapped {
                    continue;
                }
                fresh
            };

            let Some(v) = base.checked_add(batch.len() as u64) else {
                return 0;
            };
            for (i, e) in batch.iter().enumerate() {
                let slot = base + i as u64 + 1;
                let encoded = Self::encode_entry(e);
                let mut receipt = slot.to_le_bytes().to_vec();
                receipt.extend_from_slice(&encoded);
                if !self.stage(shard, base, &Self::make_entry_key(shard, slot), &encoded)
                    || !self.stage(shard, base, &Self::event_key(shard, slot), e.event_id.as_bytes())
                    || !self.stage(shard, base, &Self::receipt_key(shard, &e.event_id), &receipt)
                {
                    return 0;
                }
            }
            if !self.publish_snapshot(shard, base, &batch) {
                return 0;
            }
            if crate::Core::SPANN::Distributed::hit_fault(
                "worker.headsync.before_version_cas",
                shard as i64,
            )
            .is_some()
            {
                return 0;
            }
            let cas_ver = match self.db.compare_and_swap(
                &ver_key,
                &v.to_le_bytes(),
                base_absent,
                &base_raw,
                HS_TIMEOUT,
            ) {
                Ok(c) => c,
                Err(_) => return 0,
            };
            if !cas_ver.swapped {
                continue;
            }

            // Best-effort bounded cleanup of obsolete snapshot root manifests AND any unreferenced
            // bucket page sub-keys older than the retention window!
            if v > SNAPSHOT_RETENTION_VERSIONS {
                let start_obsolete = base.saturating_sub(SNAPSHOT_RETENTION_VERSIONS) + 1;
                let end_obsolete = v - SNAPSHOT_RETENTION_VERSIONS;
                for obs in start_obsolete..=end_obsolete {
                    self.prune_snapshot_version(shard, obs);
                }
            }

            if active.is_none() {
                return v;
            }
            // Recheck the caller's receipts, including partial overlap with the
            // batch we just helped publish. Never return another writer's version.
        }

        0
    }

    fn prepare_batch(shard: i32, entries: &mut [HeadSyncEntry]) -> bool {
        let mut seen = BTreeSet::new();
        !entries.is_empty() && entries.iter_mut().all(|e| {
            e.shard = shard;
            e.head_vid >= 0
                && e.layer == 0
                && (e.op == HeadSyncOp::Add) != e.head_vector.is_empty()
                && e.head_vector.len() <= u32::MAX as usize
                && !e.event_id.is_empty()
                && e.event_id.len() <= 256
                && seen.insert(e.event_id.clone())
        })
    }

    fn stage(&self, shard: i32, base: u64, key: &str, bytes: &[u8]) -> bool {
        let Ok(first) = self.db.compare_and_swap(key, bytes, true, &[], HS_TIMEOUT) else {
            return false;
        };
        if first.swapped || (!first.actual_not_exist && first.actual_value == bytes) {
            return true;
        }
        // A pre-proposal-format writer may have left a different uncommitted
        // value. Only the selected batch can repair it: all helpers for this
        // base agree on `bytes`, and advancement requires that repair first.
        if first.actual_not_exist || self.read_counter(&Self::make_version_key(shard)) != Some(base) {
            return false;
        }
        matches!(
            self.db.compare_and_swap(key, bytes, false, &first.actual_value, HS_TIMEOUT),
            Ok(cas) if cas.swapped || (!cas.actual_not_exist && cas.actual_value == bytes)
        )
    }

    /// Deletes snapshot manifest `hs/s/<shard>/<obs>` and every page sub-key written specifically
    /// at version `obs` (`hs/s/<shard>/<obs>/<bucket>/<page>`) that is NOT referenced by newer
    /// retained manifests (`bucket.version == obs` means written at `obs`; if a newer manifest still
    /// points to `obs`, wait until that bucket is overwritten or Check latest manifest first).
    pub fn prune_snapshot_version(&self, shard: i32, obs: u64) {
        if obs == 0 {
            return;
        }
        // Check if the latest retained manifest still references any bucket written at `obs`!
        let latest = self.get_latest_version(shard);
        let mut pinned_buckets = BTreeSet::new();
        if latest > obs {
            let view = HeadSyncLogView {
                db: &self.db,
                node_index: self.node_index,
            };
            // Inspect the oldest still-retained manifest (`obs + 1`..=`latest`) — since bucket
            // versions are monotonic, if `obs + 1` no longer points to `obs` for bucket `i`,
            // NO manifest `>= obs + 1` can ever point to `obs` for bucket `i`!
            let mut next_img: Image = [BucketMeta::default(); BUCKETS];
            if view.manifest(shard, obs + 1, &mut next_img, false) {
                for (bidx, bmeta) in next_img.iter().enumerate() {
                    if bmeta.version == obs && bmeta.bytes > 0 {
                        pinned_buckets.insert(bidx);
                    }
                }
            } else {
                // Conservative safety: if `obs + 1` manifest cannot be read, check `latest`.
                let mut cur_img: Image = [BucketMeta::default(); BUCKETS];
                if view.manifest(shard, latest, &mut cur_img, false) {
                    for (bidx, bmeta) in cur_img.iter().enumerate() {
                        if bmeta.version == obs && bmeta.bytes > 0 {
                            pinned_buckets.insert(bidx);
                        }
                    }
                } else {
                    return;
                }
            }
        }

        let obs_root = Self::image_key(shard, obs);
        let _ = self.db.delete_str(&obs_root, HS_TIMEOUT);

        // Scan and prune unpinned bucket pages under `hs/s/<shard>/<obs>/`
        let page_prefix = format!("{obs_root}/");
        if let Ok(kvs) = self.db.scan_prefix(&page_prefix, 0, HS_TIMEOUT) {
            let mut to_del = Vec::new();
            for (k, _) in kvs {
                let keep = k
                    .strip_prefix(&page_prefix)
                    .and_then(|rest| rest.split('/').next())
                    .and_then(|b| b.parse::<usize>().ok())
                    .is_some_and(|bidx| pinned_buckets.contains(&bidx));
                if !keep {
                    to_del.push(k);
                }
            }
            if !to_del.is_empty() {
                let _ = self.db.multi_delete_str(&to_del, HS_TIMEOUT);
            }
        }
    }

    /// Compacts historical log entries + receipts (`hs/e/<shard>/<v>`, `hs/i/<shard>/<v>`, `hs/r/<shard>/<evt>`)
    /// strictly older than `before_version`, provided a valid `HSS2` snapshot exists at `latest >= before_version`.
    pub fn compact_log_before(&self, shard: i32, before_version: u64) -> SptagResult<usize> {
        if shard < 0 || before_version <= 1 {
            return Ok(0);
        }
        let latest = self.get_latest_version(shard);
        if latest < before_version {
            return Ok(0);
        }
        let mut verify = Vec::new();
        if !self.read_snapshot(shard, latest, &mut verify, false) {
            return Err(ErrorCode::Fail);
        }

        let mut deleted = 0usize;
        let entry_prefix = format!("hs/e/{shard}/");
        let kvs = self.db.scan_prefix(&entry_prefix, 0, HS_TIMEOUT)?;
        let mut del_keys = Vec::new();
        for (k, _) in kvs {
            let Some(hex_v) = k.strip_prefix(&entry_prefix) else {
                continue;
            };
            let Ok(ver) = u64::from_str_radix(hex_v, 16) else {
                continue;
            };
            if ver < before_version {
                if let Some(evt_bytes) = self.db.get_str(&Self::event_key(shard, ver), HS_TIMEOUT)? {
                    let evt_id = std::str::from_utf8(&evt_bytes).map_err(|_| ErrorCode::DiskIOFail)?;
                    // A decided journal may replay long after log compaction.
                    // Preserve its receipt and winner together to prevent a stale Add.
                    if !evt_id.starts_with("wal/split/v2/") {
                        del_keys.push(Self::receipt_key(shard, evt_id));
                        del_keys.push(Self::event_key(shard, ver));
                    }
                }
                del_keys.push(k);
                deleted += 1;
                if del_keys.len() >= 256 {
                    self.db.multi_delete_str(&del_keys, HS_TIMEOUT)?;
                    del_keys.clear();
                }
            }
        }
        if !del_keys.is_empty() {
            self.db.multi_delete_str(&del_keys, HS_TIMEOUT)?;
        }
        Ok(deleted)
    }

    pub fn get_latest_version(&self, shard: i32) -> u64 {
        self.read_counter(&Self::make_version_key(shard)).unwrap_or(0)
    }

    pub fn read_since(
        &self,
        shard: i32,
        cursor: u64,
        latest: u64,
        max_batch: usize,
    ) -> (Vec<VersionedHeadSyncEntry>, bool) {
        // A caller's upper bound is not proof that staged slots are committed.
        HeadSyncLogView {
            db: &self.db,
            node_index: self.node_index,
        }
        .read_since(shard, cursor, latest.min(self.get_latest_version(shard)), max_batch)
    }

    pub fn load_cursor(&self, shard: i32) -> u64 {
        self.read_counter(&Self::make_cursor_key(self.node_index, shard))
            .unwrap_or(0)
    }

    pub fn store_cursor(&self, shard: i32, version: u64) -> bool {
        self.db
            .put_str(
                &Self::make_cursor_key(self.node_index, shard),
                &version.to_le_bytes(),
                HS_TIMEOUT,
            )
            .is_ok()
    }

    pub fn start_reconciler(
        &self,
        shards: Vec<i32>,
        apply: ApplyFn,
        install: Option<InstallFn>,
        loaded: HeadSyncCursors,
        persist: Option<PersistFn>,
        require_initial_ack: bool,
    ) -> Result<(), ErrorCode> {
        let mut handle_guard = self.reconciler.lock();
        if handle_guard.is_some() {
            return Ok(());
        }
        {
            let mut st = self.replay_state.lock();
            st.shards = shards.clone();
            st.apply = Some(apply);
            st.install = install;
            st.persist = persist;
            st.applied = loaded;
            st.acknowledged.clear();
            if require_initial_ack {
                for &shard in &shards {
                    let cur = *st.applied.get(&shard).unwrap_or(&0);
                    if !self.confirm_local_floor_locked(&mut st, shard, cur) {
                        st.apply = None;
                        return Err(ErrorCode::DiskIOFail);
                    }
                }
            }
        }

        *self.stop_flag.0.lock() = false;
        self.stopped.store(false, Ordering::Release);
        let db = Arc::clone(&self.db);
        let node_index = self.node_index;
        let interval = self.reconcile_interval;
        let state = Arc::clone(&self.replay_state);
        let stop_pair = Arc::clone(&self.stop_flag);

        let handle = thread::Builder::new()
            .name(format!("sptag-hs-rec-{node_index}"))
            .spawn(move || {
                loop {
                    Self::reconcile_all_shards_with(&db, node_index, &state);
                    let mut stop_g = stop_pair.0.lock();
                    if *stop_g {
                        break;
                    }
                    let _ = stop_pair.1.wait_for(&mut stop_g, interval);
                    if *stop_g {
                        break;
                    }
                }
            })
            .map_err(|_| ErrorCode::Fail)?;

        *handle_guard = Some(handle);
        Ok(())
    }

    pub fn reconcile_shard(&self, shard: i32) {
        Self::reconcile_shard_with(&self.db, self.node_index, &self.replay_state, shard);
    }

    /// Verify the local head image, not a previous process's durable cursor.
    pub fn catch_up(&self) -> SptagResult<()> {
        let shards: Vec<i32> = self
            .replay_state
            .lock()
            .shards
            .iter()
            .copied()
            .filter(|&s| s >= 0)
            .collect();
        if shards.is_empty() {
            return Ok(());
        }
        let ver_keys: Vec<String> = shards.iter().map(|&s| Self::make_version_key(s)).collect();
        let committed_vers =
            Self::read_counters_batch_with(&self.db, &ver_keys).ok_or(ErrorCode::DiskIOFail)?;
        Self::batch_confirm_local_floors_with(&self.db, self.node_index, &self.replay_state);
        for (&shard, &committed) in shards.iter().zip(&committed_vers) {
            let cur = self
                .replay_state
                .lock()
                .applied
                .get(&shard)
                .copied()
                .unwrap_or(0);
            if cur < committed {
                self.reconcile_shard(shard);
            }
            let after = self
                .replay_state
                .lock()
                .applied
                .get(&shard)
                .copied()
                .unwrap_or(0);
            if after < committed {
                return Err(ErrorCode::DiskIOFail);
            }
        }
        Ok(())
    }

    pub(crate) fn catch_up_shard(&self, shard: i32) -> SptagResult<()> {
        let committed = self.read_counter(&Self::make_version_key(shard))
            .ok_or(ErrorCode::DiskIOFail)?;
        self.reconcile_shard(shard);
        if self.replay_state.lock().applied.get(&shard).copied().unwrap_or(0) < committed {
            return Err(ErrorCode::DiskIOFail);
        }
        Ok(())
    }

    pub fn checkpoint_heads(&self, save: &InstallFn) -> bool {
        let st = self.replay_state.lock();
        if st.shards.is_empty() {
            return false;
        }
        let ver_keys: Vec<String> = st.shards.iter().map(|&s| Self::make_version_key(s)).collect();
        let Some(latest_vers) = Self::read_counters_batch_with(&self.db, &ver_keys) else {
            return false;
        };
        let mut cut = BTreeMap::new();
        let mut entries = Vec::new();
        for (&shard, latest) in st.shards.iter().zip(latest_vers) {
            let v = *st.applied.get(&shard).unwrap_or(&0);
            cut.insert(shard, v);
            if v > latest {
                return false;
            }
            let mut state_entries = Vec::new();
            if v > 0 && (v != latest || !self.read_snapshot(shard, v, &mut state_entries, false)) {
                state_entries.clear();
                let mut cursor = 0u64;
                while cursor < v {
                    let (part, _) = self.read_since(shard, cursor, v, 256);
                    if part.is_empty() {
                        return false;
                    }
                    cursor = part.last().unwrap().version;
                    state_entries.extend(part);
                }
            }
            entries.extend(state_entries);
        }
        save(&entries, &cut, 0)
    }

    pub fn stop(&self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        {
            let mut g = self.stop_flag.0.lock();
            *g = true;
            self.stop_flag.1.notify_all();
        }
        if let Some(h) = self.reconciler.lock().take() {
            let _ = h.join();
        }
    }

    fn reconcile_shard_with(
        db: &Arc<dyn KeyValueIO>,
        node_index: i32,
        replay_state: &Mutex<ReconcileState>,
        shard: i32,
    ) {
        if shard < 0 {
            return;
        }
        let helper = HeadSyncLogView { db, node_index };
        let mut st = replay_state.lock();
        let Some(apply_fn) = st.apply.clone() else {
            return;
        };
        let mut cursor = *st.applied.get(&shard).unwrap_or(&0);
        if !helper.confirm_local_floor(&mut st, shard, cursor) {
            return;
        }

        loop {
            let Some(latest) = helper.read_counter(&Self::make_version_key(shard)) else {
                return;
            };
            if latest <= cursor {
                return;
            }

            let (entries, gap) = helper.read_since(shard, cursor, latest, 256);
            if entries.is_empty() {
                if !gap {
                    return;
                }
                let Some(ref install_fn) = st.install else {
                    return;
                };
                let mut snap_entries = Vec::new();
                if !helper.read_snapshot(shard, latest, &mut snap_entries, false) {
                    return;
                }
                let mut cut = st.applied.clone();
                cut.insert(shard, latest);
                if !install_fn(&snap_entries, &cut, latest) {
                    return;
                }
                st.applied = cut;
                cursor = latest;
                st.acknowledged.remove(&shard);
                if !helper.store_cursor(shard, cursor) {
                    return;
                }
                st.acknowledged.insert(shard);
                continue;
            }

            let mut advanced = cursor;
            for ve in &entries {
                if !apply_fn(ve) {
                    break;
                }
                advanced = ve.version;
            }
            if advanced == cursor {
                return;
            }
            if let Some(ref persist_fn) = st.persist {
                if !persist_fn(&entries, (advanced - cursor) as usize) {
                    return;
                }
            }
            st.applied.insert(shard, advanced);
            st.acknowledged.remove(&shard);
            if !helper.store_cursor(shard, advanced) {
                return;
            }
            st.acknowledged.insert(shard);
            cursor = advanced;
            if advanced != entries.last().unwrap().version {
                return;
            }
        }
    }

    fn confirm_local_floor_locked(
        &self,
        st: &mut ReconcileState,
        shard: i32,
        cursor: u64,
    ) -> bool {
        let helper = HeadSyncLogView {
            db: &self.db,
            node_index: self.node_index,
        };
        helper.confirm_local_floor(st, shard, cursor)
    }

    fn make_version_key(shard: i32) -> String {
        format!("hs/v/{shard}")
    }

    fn make_entry_key(shard: i32, version: u64) -> String {
        format!("hs/e/{shard}/{version:016x}")
    }

    fn make_cursor_key(node: i32, shard: i32) -> String {
        format!("hs/c/{node}/{shard}")
    }

    fn receipt_key(shard: i32, event_id: &str) -> String {
        format!("hs/r/{shard}/{event_id}")
    }

    fn event_key(shard: i32, version: u64) -> String {
        format!("hs/i/{shard}/{version:016x}")
    }

    fn image_key(shard: i32, version: u64) -> String {
        format!("hs/s/{shard}/{version}")
    }

    fn checksum(bytes: &[u8]) -> u64 {
        (1u64 << 32) | (crc32fast::hash(bytes) as u64)
    }

    fn read_counters_batch_with(db: &Arc<dyn KeyValueIO>, keys: &[String]) -> Option<Vec<u64>> {
        if keys.is_empty() {
            return Some(Vec::new());
        }
        let mut out = Vec::with_capacity(keys.len());
        for chunk in keys.chunks(1024) {
            match db.multi_get_str(chunk, HS_TIMEOUT) {
                Ok(raws) => {
                    if raws.len() != chunk.len() {
                        return None;
                    }
                    for raw_opt in raws {
                        match raw_opt {
                            None => out.push(0),
                            Some(raw) if raw.len() == 8 => {
                                let mut b = [0u8; 8];
                                b.copy_from_slice(&raw);
                                out.push(u64::from_le_bytes(b));
                            }
                            _ => return None,
                        }
                    }
                }
                Err(ErrorCode::Undefined) => {
                    for k in chunk {
                        let v = HeadSyncLogView { db, node_index: 0 }.read_counter(k)?;
                        out.push(v);
                    }
                }
                Err(_) => return None,
            }
        }
        Some(out)
    }

    fn batch_confirm_local_floors_with(
        db: &Arc<dyn KeyValueIO>,
        node_index: i32,
        replay_state: &Mutex<ReconcileState>,
    ) {
        let unacked: Vec<(i32, u64)> = {
            let st = replay_state.lock();
            if st.apply.is_none() {
                return;
            }
            st.shards
                .iter()
                .copied()
                .filter(|&s| s >= 0 && !st.acknowledged.contains(&s))
                .map(|s| (s, *st.applied.get(&s).unwrap_or(&0)))
                .collect()
        };
        if unacked.is_empty() {
            return;
        }
        let cursor_keys: Vec<String> = unacked
            .iter()
            .map(|&(s, _)| Self::make_cursor_key(node_index, s))
            .collect();
        let Some(reported_vers) = Self::read_counters_batch_with(db, &cursor_keys) else {
            return;
        };

        let mut mismatch_keys = Vec::new();
        let mut mismatch_vals = Vec::new();
        let mut mismatch_shards = Vec::new();
        let mut clean_shards = Vec::new();
        for ((shard, cur), reported) in unacked.into_iter().zip(reported_vers) {
            if reported == cur {
                clean_shards.push(shard);
            } else {
                mismatch_keys.push(Self::make_cursor_key(node_index, shard));
                mismatch_vals.push(cur.to_le_bytes().to_vec());
                mismatch_shards.push(shard);
            }
        }
        if !clean_shards.is_empty() {
            let mut st = replay_state.lock();
            for s in clean_shards {
                st.acknowledged.insert(s);
            }
        }
        for ((k_chunk, v_chunk), s_chunk) in mismatch_keys
            .chunks(1024)
            .zip(mismatch_vals.chunks(1024))
            .zip(mismatch_shards.chunks(1024))
        {
            if let Ok(flags) = db.multi_put_str(k_chunk, v_chunk, HS_TIMEOUT) {
                if flags.len() == s_chunk.len() {
                    let mut st = replay_state.lock();
                    for (&s, &ok) in s_chunk.iter().zip(&flags) {
                        if ok {
                            st.acknowledged.insert(s);
                        }
                    }
                }
            }
        }
    }

    fn reconcile_all_shards_with(
        db: &Arc<dyn KeyValueIO>,
        node_index: i32,
        replay_state: &Mutex<ReconcileState>,
    ) {
        Self::batch_confirm_local_floors_with(db, node_index, replay_state);
        let shards_and_cursors: Vec<(i32, u64)> = {
            let st = replay_state.lock();
            if st.apply.is_none() || st.shards.is_empty() {
                return;
            }
            st.shards
                .iter()
                .copied()
                .filter(|&s| s >= 0)
                .map(|s| (s, *st.applied.get(&s).unwrap_or(&0)))
                .collect()
        };
        if shards_and_cursors.is_empty() {
            return;
        }
        let ver_keys: Vec<String> = shards_and_cursors
            .iter()
            .map(|&(s, _)| Self::make_version_key(s))
            .collect();
        let Some(latest_vers) = Self::read_counters_batch_with(db, &ver_keys) else {
            for (s, _) in shards_and_cursors {
                Self::reconcile_shard_with(db, node_index, replay_state, s);
            }
            return;
        };
        for ((shard, cur), latest) in shards_and_cursors.into_iter().zip(latest_vers) {
            if latest > cur || !replay_state.lock().acknowledged.contains(&shard) {
                Self::reconcile_shard_with(db, node_index, replay_state, shard);
            }
        }
    }

    fn read_counter(&self, key: &str) -> Option<u64> {
        HeadSyncLogView {
            db: &self.db,
            node_index: self.node_index,
        }
        .read_counter(key)
    }

    fn find_receipt(&self, shard: i32, e: &HeadSyncEntry, latest: u64) -> Option<u64> {
        let receipt = match self.db.get_str(&Self::receipt_key(shard, &e.event_id), HS_TIMEOUT) {
            Ok(None) => return Some(0),
            Ok(Some(v)) => v,
            Err(_) => return None,
        };
        if receipt.len() < 8 || receipt[8..] != Self::encode_entry(e)[..] {
            return None;
        }
        let mut vb = [0u8; 8];
        vb.copy_from_slice(&receipt[..8]);
        let staged = u64::from_le_bytes(vb);
        if staged == 0 {
            return None;
        }
        if staged > latest {
            return Some(0);
        }
        let winner = self
            .db
            .get_str(&Self::event_key(shard, staged), HS_TIMEOUT)
            .ok()??;
        if winner == e.event_id.as_bytes() {
            Some(staged)
        } else {
            Some(0)
        }
    }

    fn read_snapshot(
        &self,
        shard: i32,
        v: u64,
        out: &mut Vec<VersionedHeadSyncEntry>,
        strict: bool,
    ) -> bool {
        HeadSyncLogView {
            db: &self.db,
            node_index: self.node_index,
        }
        .read_snapshot(shard, v, out, strict)
    }

    fn publish_snapshot(&self, shard: i32, base: u64, entries: &[HeadSyncEntry]) -> bool {
        let view = HeadSyncLogView {
            db: &self.db,
            node_index: self.node_index,
        };
        let mut image: Image = [BucketMeta::default(); BUCKETS];
        let mut changes: BTreeMap<usize, Vec<VersionedHeadSyncEntry>> = BTreeMap::new();

        if base > 0 {
            let img_key = Self::image_key(shard, base);
            match self.db.get_str(&img_key, HS_TIMEOUT) {
                Ok(None) => {
                    let mut c = 0u64;
                    while c < base {
                        let (batch, _) = self.read_since(shard, c, base, 256);
                        if batch.is_empty() {
                            return false;
                        }
                        c = batch.last().unwrap().version;
                        for ve in batch {
                            let bidx = (ve.entry.head_vid as u32 as usize) % BUCKETS;
                            changes.entry(bidx).or_default().push(ve);
                        }
                    }
                }
                Ok(Some(_)) => {
                    if !view.manifest(shard, base, &mut image, false) {
                        return false;
                    }
                }
                Err(_) => return false,
            }
        }

        let mut v = base;
        for e in entries {
            v += 1;
            let bidx = (e.head_vid as u32 as usize) % BUCKETS;
            changes.entry(bidx).or_default().push(VersionedHeadSyncEntry {
                version: v,
                entry: e.clone(),
            });
        }

        for (bidx, delta) in changes {
            let mut old = Vec::new();
            if !view.bucket_records(shard, bidx, image[bidx], &mut old) {
                return false;
            }
            let mut records: BTreeMap<SizeType, (Option<VersionedHeadSyncEntry>, Option<VersionedHeadSyncEntry>)> =
                BTreeMap::new();
            let mut fold = |ve: VersionedHeadSyncEntry| {
                let slot = records.entry(ve.entry.head_vid).or_insert((None, None));
                if ve.entry.op == HeadSyncOp::Add {
                    if slot.0.is_none() {
                        slot.0 = Some(ve);
                    }
                    slot.1 = None;
                } else {
                    slot.1 = Some(ve);
                }
            };
            for ve in old {
                fold(ve);
            }
            for ve in delta {
                fold(ve);
            }

            let mut data = Vec::new();
            for (_hid, (first_add, last_del)) in records {
                for opt_ve in [first_add, last_del] {
                    if let Some(ve) = opt_ve {
                        let enc = Self::encode_entry(&ve.entry);
                        let _ = data.write_u64::<LittleEndian>(ve.version);
                        let _ = data.write_u64::<LittleEndian>(enc.len() as u64);
                        data.extend_from_slice(&enc);
                    }
                }
            }

            image[bidx] = BucketMeta {
                version: v,
                bytes: data.len() as u64,
                checksum: Self::checksum(&data),
            };
            let page_prefix = format!("{}/{}/", Self::image_key(shard, v), bidx);
            let mut pos = 0usize;
            while pos < data.len() {
                let end = (pos + PAGE_BYTES).min(data.len());
                let page_key = format!("{}{}", page_prefix, pos / PAGE_BYTES);
                if !self.stage(shard, base, &page_key, &data[pos..end]) {
                    return false;
                }
                pos = end;
            }
        }

        let img_key = Self::image_key(shard, v);
        let mut manifest = Vec::with_capacity(4 + BUCKETS * 24 + 8);
        manifest.extend_from_slice(b"HSS2");
        for b in &image {
            let _ = manifest.write_u64::<LittleEndian>(b.version);
            let _ = manifest.write_u64::<LittleEndian>(b.bytes);
            let _ = manifest.write_u64::<LittleEndian>(b.checksum);
        }
        let mut to_check = Vec::with_capacity(img_key.len() + manifest.len());
        to_check.extend_from_slice(img_key.as_bytes());
        to_check.extend_from_slice(&manifest);
        let csum = Self::checksum(&to_check);
        let _ = manifest.write_u64::<LittleEndian>(csum);
        self.stage(shard, base, &img_key, &manifest)
    }
}

impl Drop for HeadSyncLog {
    fn drop(&mut self) {
        self.stop();
    }
}

struct HeadSyncLogView<'a> {
    db: &'a Arc<dyn KeyValueIO>,
    node_index: i32,
}

impl HeadSyncLogView<'_> {
    fn read_counter(&self, key: &str) -> Option<u64> {
        match self.db.get_str(key, HS_TIMEOUT) {
            Ok(None) => Some(0),
            Ok(Some(raw)) if raw.len() == 8 => {
                let mut b = [0u8; 8];
                b.copy_from_slice(&raw);
                Some(u64::from_le_bytes(b))
            }
            _ => None,
        }
    }

    fn store_cursor(&self, shard: i32, version: u64) -> bool {
        self.db
            .put_str(
                &HeadSyncLog::make_cursor_key(self.node_index, shard),
                &version.to_le_bytes(),
                HS_TIMEOUT,
            )
            .is_ok()
    }

    fn confirm_local_floor(&self, st: &mut ReconcileState, shard: i32, cursor: u64) -> bool {
        if st.acknowledged.contains(&shard) {
            return true;
        }
        let Some(reported) = self.read_counter(&HeadSyncLog::make_cursor_key(self.node_index, shard)) else {
            return false;
        };
        if reported != cursor && !self.store_cursor(shard, cursor) {
            return false;
        }
        st.acknowledged.insert(shard);
        true
    }

    fn read_since(
        &self,
        shard: i32,
        cursor: u64,
        latest: u64,
        max_batch: usize,
    ) -> (Vec<VersionedHeadSyncEntry>, bool) {
        let mut out = Vec::new();
        if cursor >= latest {
            return (out, false);
        }
        let want = max_batch.min((latest - cursor) as usize);
        let keys: Vec<String> = (0..want)
            .map(|i| HeadSyncLog::make_entry_key(shard, cursor + 1 + (i as u64)))
            .collect();
        let Ok(values) = self.db.multi_get_str(&keys, HS_TIMEOUT) else {
            return (out, false);
        };
        if values.len() != want {
            return (out, false);
        }
        let mut gap = false;
        for (i, opt_val) in values.into_iter().enumerate() {
            let Some(val) = opt_val else {
                if i == 0 {
                    gap = matches!(self.db.get_str(&keys[0], HS_TIMEOUT), Ok(None));
                }
                break;
            };
            if val.is_empty() {
                if i == 0 {
                    gap = matches!(self.db.get_str(&keys[0], HS_TIMEOUT), Ok(None));
                }
                break;
            }
            let Some(entry) = HeadSyncLog::decode_entry(&val) else {
                break;
            };
            if entry.shard != shard {
                break;
            }
            out.push(VersionedHeadSyncEntry {
                version: cursor + 1 + (i as u64),
                entry,
            });
        }
        (out, gap)
    }

    fn manifest(&self, shard: i32, v: u64, image: &mut Image, strict: bool) -> bool {
        let key = HeadSyncLog::image_key(shard, v);
        let Ok(Some(raw)) = self.db.get_str(&key, HS_TIMEOUT) else {
            return false;
        };
        if raw.len() == 4 + BUCKETS * 24 + 8 && &raw[..4] == b"HSS2" {
            let payload_end = raw.len() - 8;
            let mut to_check = Vec::with_capacity(key.len() + payload_end);
            to_check.extend_from_slice(key.as_bytes());
            to_check.extend_from_slice(&raw[..payload_end]);
            let expected = HeadSyncLog::checksum(&to_check).to_le_bytes();
            if raw[payload_end..] != expected {
                return false;
            }
            let mut cur = Cursor::new(&raw[4..payload_end]);
            for b in image.iter_mut() {
                b.version = cur.read_u64::<LittleEndian>().unwrap_or(0);
                b.bytes = cur.read_u64::<LittleEndian>().unwrap_or(0);
                b.checksum = cur.read_u64::<LittleEndian>().unwrap_or(0);
            }
        } else if !strict && raw.len() == 4 + BUCKETS * 16 && &raw[..4] == b"HSS1" {
            let mut cur = Cursor::new(&raw[4..]);
            for b in image.iter_mut() {
                b.version = cur.read_u64::<LittleEndian>().unwrap_or(0);
                b.bytes = cur.read_u64::<LittleEndian>().unwrap_or(0);
                b.checksum = 0;
            }
        } else {
            return false;
        }
        for b in image.iter() {
            if b.version > v
                || ((b.version == 0) != (b.bytes == 0))
                || (strict && b.bytes != 0 && b.checksum == 0)
            {
                return false;
            }
        }
        true
    }

    fn bucket_records(
        &self,
        shard: i32,
        bidx: usize,
        b: BucketMeta,
        out: &mut Vec<VersionedHeadSyncEntry>,
    ) -> bool {
        if b.bytes == 0 {
            return true;
        }
        let prefix = format!("{}/{}/", HeadSyncLog::image_key(shard, b.version), bidx);
        let mut data = Vec::with_capacity(b.bytes as usize);
        let mut page_no = 0u64;
        while (data.len() as u64) < b.bytes {
            let Ok(Some(page)) = self.db.get_str(&format!("{prefix}{page_no}"), HS_TIMEOUT) else {
                return false;
            };
            let want = (PAGE_BYTES as u64).min(b.bytes - (data.len() as u64)) as usize;
            if page.len() != want {
                return false;
            }
            data.extend_from_slice(&page);
            page_no += 1;
        }
        if b.checksum != 0 && HeadSyncLog::checksum(&data) != b.checksum {
            return false;
        }
        let mut pos = 0usize;
        while pos < data.len() {
            if data.len() - pos < 16 {
                return false;
            }
            let ver = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
            let len = u64::from_le_bytes(data[pos + 8..pos + 16].try_into().unwrap()) as usize;
            pos += 16;
            if ver == 0 || ver > b.version || len > data.len() - pos {
                return false;
            }
            let Some(entry) = HeadSyncLog::decode_entry(&data[pos..pos + len]) else {
                return false;
            };
            if entry.shard != shard || ((entry.head_vid as u32 as usize) % BUCKETS) != bidx {
                return false;
            }
            pos += len;
            out.push(VersionedHeadSyncEntry { version: ver, entry });
        }
        true
    }

    fn read_snapshot(
        &self,
        shard: i32,
        v: u64,
        out: &mut Vec<VersionedHeadSyncEntry>,
        strict: bool,
    ) -> bool {
        let mut image: Image = [BucketMeta::default(); BUCKETS];
        if !self.manifest(shard, v, &mut image, strict) {
            return false;
        }
        for (i, b) in image.iter().enumerate() {
            if !self.bucket_records(shard, i, *b, out) {
                return false;
            }
        }
        out.sort_by_key(|ve| ve.version);
        !out.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Core::SPANN::Distributed::{FaultAction, FaultController, FaultRule, FaultStorage};
    use crate::Core::SPANN::MemoryKV;

    fn event(id: SizeType) -> HeadSyncEntry {
        HeadSyncEntry {
            head_vid: id,
            head_vector: vec![id as u8],
            event_id: format!("event-{id}"),
            ..HeadSyncEntry::default()
        }
    }

    #[test]
    fn another_publisher_resumes_partial_batch_and_deduplicates_overlap() {
        let db = Arc::new(MemoryKV::new());
        let faults = FaultController::new();
        let writer = HeadSyncLog::new(FaultStorage::new(db.clone(), faults.clone()), 0, 100);
        // Lose the first slot's CAS reply, after selection but before its receipt.
        faults.arm(FaultRule::one_shot("storage.cas.after", -1, 2, FaultAction::Fail));
        let mut batch = [event(1), event(2)];
        assert_eq!(writer.append(0, &mut batch), 0);
        drop(writer);

        let helper = HeadSyncLog::new(db, 1, 100);
        assert_eq!(helper.read_since(0, 0, 2, 8), (Vec::new(), false));
        assert!(!helper.published(0, event(1)));
        assert_eq!(helper.append(0, &mut [event(2), event(3)]), 3);
        assert_eq!(helper.append(0, &mut batch), 2);
        let (cut, image) = helper.read_base_cut(1).unwrap();
        assert_eq!(cut[&0], 3);
        assert_eq!(helper.read_since(0, 0, 3, 8), (image, false));
        assert!((1..=3).all(|id| helper.published(0, event(id))));
    }

    #[test]
    fn catch_up_requires_local_replay_and_a_readable_version() {
        let db = Arc::new(MemoryKV::new());
        let log = HeadSyncLog::new(db.clone(), 0, 100);
        assert_eq!(log.append(0, &mut [event(1)]), 1);
        assert!(log.store_cursor(0, 1));
        let ready = Arc::new(AtomicBool::new(false));
        let apply = ready.clone();
        log.start_reconciler(
            vec![0],
            Arc::new(move |_| apply.load(Ordering::Acquire)),
            None,
            BTreeMap::new(),
            None,
            false,
        )
        .unwrap();
        assert!(log.catch_up().is_err());
        ready.store(true, Ordering::Release);
        log.catch_up().unwrap();
        db.put_str("hs/v/0", b"bad", HS_TIMEOUT).unwrap();
        assert!(log.catch_up().is_err());
        log.stop();
    }
}
