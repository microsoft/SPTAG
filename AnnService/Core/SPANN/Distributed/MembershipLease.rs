//! Lease-based cluster membership, cooperative handover, and RawKV guard-band
//! posting IO (`MembershipLease` + `LeaseGuardedPostingIO`).
//!
//! Architecture:
//! - Cluster roster lives in `membership/v1/roster` (`SPTAG-LEASE1`).
//! - Active workers renew `membership/v1/lease/<epoch>/<slot>` (`SPTAG-SLOT1`)
//!   using monotonic `std::time::Instant` bounds (`renew_start + lease_ttl`).
//! - Leased writes use versioned posting records over the immutable cold base.
//!   The handover invalidates unresolved CAS operands before opening the next epoch.
//! - Planned scale-out / scale-in (`Cooperative Handover`): departing or
//!   reassigned workers drain in-flight writes and call `surrender_slot_lease`,
//!   allowing `wait_and_activate_epoch` to activate the new ring with zero wait.
//! - Crash / partition failover (`Guard Band`): before issuing any write RPC,
//!   `LeaseGuardedPostingIO` verifies in-memory that
//!   `remaining_lease > rpc_deadline + guard_band` and bounds the outbound
//!   RPC timeout to `rpc_deadline`.

use crate::Core::SPANN::Distributed::consistent_hash_ring::ConsistentHashRing;
use crate::Core::{CasResult, ErrorCode, KeyValueIO, SizeType, SptagResult};
use parking_lot::Mutex;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[path = "FencedPosting.rs"]
pub mod fenced_posting;

const CONTROL_TIMEOUT: Duration = Duration::from_secs(3);
const MIN_RPC_BUDGET: Duration = Duration::from_millis(100);
const EPOCH_FENCE_SHARDS: usize = 16;
const RETIRED_TICKET_BATCH_TRIGGER: usize = 512;
pub const MAX_ROSTER_SLOTS: usize = 65_536;

#[derive(Debug, Clone, Copy)]
pub struct MembershipLeaseConfig {
    pub lease_ttl: Duration,
    pub renew_interval: Duration,
    pub guard_band: Duration,
    pub max_write_rpc_deadline: Duration,
}

impl Default for MembershipLeaseConfig {
    fn default() -> Self {
        Self {
            lease_ttl: Duration::from_millis(4000),
            renew_interval: Duration::from_millis(1000),
            guard_band: Duration::from_millis(500),
            max_write_rpc_deadline: Duration::from_millis(2000),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Roster {
    pub epoch: u32,
    pub vnodes: u32,
    pub revision: u64,
    pub active: bool,
    /// 0-indexed worker slots (`slots[0]` = worker slot 1); empty string = evacuated.
    pub slots: Vec<String>,
    pub prev_slots: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SlotLease {
    pub epoch: u32,
    pub slot: u32,
    pub seq: u64,
    pub surrendered: bool,
    pub endpoint: String,
}

pub struct MembershipLease {
    db: Arc<dyn KeyValueIO>,
    cfg: MembershipLeaseConfig,
    epoch_base: Instant,
}

impl MembershipLease {
    pub fn new(db: Arc<dyn KeyValueIO>) -> Self {
        Self::with_config(db, MembershipLeaseConfig::default())
    }

    pub fn with_config(db: Arc<dyn KeyValueIO>, cfg: MembershipLeaseConfig) -> Self {
        Self {
            db,
            cfg,
            epoch_base: Instant::now(),
        }
    }

    #[inline]
    pub fn config(&self) -> MembershipLeaseConfig {
        self.cfg
    }

    #[inline]
    pub fn db(&self) -> &Arc<dyn KeyValueIO> {
        &self.db
    }

    #[inline]
    pub(crate) fn now_ns(&self) -> u64 {
        self.epoch_base.elapsed().as_nanos() as u64
    }

    #[inline]
    pub fn roster_key() -> &'static str {
        "membership/v1/roster"
    }

    #[inline]
    pub fn lease_key(epoch: u32, slot: u32) -> String {
        format!("membership/v1/lease/{epoch}/{slot}")
    }

    #[inline]
    pub fn epoch_fence_shard_key(shard: usize) -> String {
        format!("s/{:02x}/membership/v2/ef", shard % EPOCH_FENCE_SHARDS)
    }

    #[inline]
    pub const fn epoch_fence_seq(epoch: u32, active: bool) -> u64 {
        ((epoch as u64) << 1) | (active as u64)
    }

    /// Monotonically advances all 16 hash-sharded 8-byte epoch fence keys (`s/00..0f/membership/v2/ef`)
    /// to at least `epoch_fence_seq(epoch, active)`.
    ///
    /// Linearizability invariant: `activate(target_epoch)` advances all 16 shards to `(target_epoch, false)`
    /// BEFORE waiting for prior leases or scanning `fence_pending(target_epoch - 1)`. Thus every writer in
    /// `target_epoch - 1` reading its local shard `slot % 16` after writing its pending ticket either
    /// observes `seq > epoch_fence_seq(target_epoch - 1, true)` (aborting before CAS) or wrote its ticket
    /// before `fence_pending` scanned, eliminating 35-70 KB single-key `roster` hotspot reads at 1,000+ nodes.
    pub(crate) fn init_epoch_fence_shards(&self, epoch: u32, active: bool) -> SptagResult<()> {
        let desired = Self::epoch_fence_seq(epoch, active);
        let desired_bytes = desired.to_le_bytes().to_vec();
        let all_keys: Vec<String> = (0..EPOCH_FENCE_SHARDS)
            .map(Self::epoch_fence_shard_key)
            .collect();
        let vals = vec![desired_bytes; EPOCH_FENCE_SHARDS];
        let not_exist = vec![true; EPOCH_FENCE_SHARDS];
        let prev = vec![Vec::new(); EPOCH_FENCE_SHARDS];
        let res =
            self.db
                .multi_compare_and_swap(&all_keys, &vals, &not_exist, &prev, CONTROL_TIMEOUT)?;
        if res.len() == EPOCH_FENCE_SHARDS && res.iter().all(|c| c.swapped) {
            return Ok(());
        }
        self.advance_epoch_fence_shards(epoch, active)
    }

    pub(crate) fn advance_epoch_fence_shards(&self, epoch: u32, active: bool) -> SptagResult<()> {
        let desired = Self::epoch_fence_seq(epoch, active);
        let desired_bytes = desired.to_le_bytes().to_vec();
        let all_keys: Vec<String> = (0..EPOCH_FENCE_SHARDS)
            .map(Self::epoch_fence_shard_key)
            .collect();

        for _ in 0..8 {
            let raws = self.db.multi_get_str(&all_keys, CONTROL_TIMEOUT)?;
            if raws.len() != all_keys.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            let mut cas_keys = Vec::new();
            let mut cas_vals = Vec::new();
            let mut not_exist = Vec::new();
            let mut prev_vals = Vec::new();
            for (k, raw_opt) in all_keys.iter().zip(raws) {
                match raw_opt {
                    Some(ref b) if b.len() == 8 => {
                        let cur = u64::from_le_bytes(b.as_slice().try_into().unwrap());
                        if cur >= desired {
                            continue;
                        }
                        cas_keys.push(k.clone());
                        cas_vals.push(desired_bytes.clone());
                        not_exist.push(false);
                        prev_vals.push(b.clone());
                    }
                    None => {
                        cas_keys.push(k.clone());
                        cas_vals.push(desired_bytes.clone());
                        not_exist.push(true);
                        prev_vals.push(Vec::new());
                    }
                    Some(_) => return Err(ErrorCode::DiskIOFail),
                }
            }
            if cas_keys.is_empty() {
                return Ok(());
            }
            let res = self.db.multi_compare_and_swap(
                &cas_keys,
                &cas_vals,
                &not_exist,
                &prev_vals,
                CONTROL_TIMEOUT,
            )?;
            if res.len() != cas_keys.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            let all_ok = res.iter().all(|c| {
                c.swapped
                    || (!c.actual_not_exist
                        && c.actual_value.len() == 8
                        && u64::from_le_bytes(c.actual_value.as_slice().try_into().unwrap())
                            >= desired)
            });
            if all_ok {
                return Ok(());
            }
        }
        Err(ErrorCode::KeyConflict)
    }

    /// Reads the caller's 8-byte sharded epoch fence key (`slot % 16`), avoiding a 35-70 KB
    /// single-key `roster` read on every fenced write and steady-state lease renewal.
    /// Falls back to full `read_with_timeout` if the shard key is uninitialized or behind `roster`.
    pub fn verify_active_epoch_fast(
        &self,
        epoch: u32,
        slot: u32,
        timeout: Duration,
    ) -> SptagResult<bool> {
        let shard_key = Self::epoch_fence_shard_key(slot as usize);
        let expected = Self::epoch_fence_seq(epoch, true);
        if let Some(raw) = self.db.get_str(&shard_key, timeout)? {
            if raw.len() != 8 {
                return Err(ErrorCode::DiskIOFail);
            }
            let seq = u64::from_le_bytes(raw.as_slice().try_into().unwrap());
            if seq == expected {
                return Ok(true);
            }
            if seq > expected {
                return Ok(false);
            }
        }
        let (r, _) = self.read_with_timeout(timeout)?;
        Ok(r.active && r.epoch == epoch)
    }

    /// Fast 8-byte sharded probe returning `(epoch, active)` if initialized.
    pub fn peek_epoch_fence(&self, shard_hint: usize, timeout: Duration) -> SptagResult<Option<(u32, bool)>> {
        let shard_key = Self::epoch_fence_shard_key(shard_hint);
        match self.db.get_str(&shard_key, timeout)? {
            None => Ok(None),
            Some(raw) if raw.len() == 8 => {
                let seq = u64::from_le_bytes(raw.as_slice().try_into().unwrap());
                Ok(Some(((seq >> 1) as u32, (seq & 1) != 0)))
            }
            Some(_) => Err(ErrorCode::DiskIOFail),
        }
    }

    pub fn format_endpoint(host: &str, port: &str) -> String {
        let h = host.trim();
        let p = port.trim();
        if h.is_empty() || p.is_empty() {
            String::new()
        } else {
            format!("{}:{}:{}", h.len(), h, p)
        }
    }

    pub fn parse_endpoint(encoded: &str) -> Option<(String, String)> {
        let colon1 = encoded.find(':')?;
        if colon1 == 0 {
            return None;
        }
        let host_len: usize = encoded[..colon1].parse().ok()?;
        let rest = &encoded[colon1 + 1..];
        if rest.len() <= host_len || rest.as_bytes()[host_len] != b':' {
            return None;
        }
        let host = &rest[..host_len];
        let port = &rest[host_len + 1..];
        if host.is_empty()
            || port.is_empty()
            || host.contains(char::is_whitespace)
            || port.contains(char::is_whitespace)
        {
            return None;
        }
        Some((host.to_string(), port.to_string()))
    }

    pub fn valid_slots(slots: &[String], vnodes: u32) -> bool {
        if slots.is_empty() || slots.len() > MAX_ROSTER_SLOTS || vnodes == 0 || vnodes > 65536 {
            return false;
        }
        let mut seen = BTreeSet::new();
        for s in slots {
            if !s.is_empty() {
                if s.contains([' ', '\n', '\r', '\t'])
                    || s == "-"
                    || Self::parse_endpoint(s).is_none()
                    || !seen.insert(s.as_str())
                {
                    return false;
                }
            }
        }
        !seen.is_empty()
    }

    pub fn build_ring(roster: &Roster) -> Arc<ConsistentHashRing> {
        let active_nodes = roster
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| Self::parse_endpoint(slot).map(|_| (i + 1) as i32));
        Arc::new(ConsistentHashRing::from_nodes(
            roster.vnodes as i32,
            active_nodes,
        ))
    }

    pub fn read(&self) -> SptagResult<(Roster, Vec<u8>)> {
        self.read_with_timeout(CONTROL_TIMEOUT)
    }

    pub fn read_with_timeout(&self, timeout: Duration) -> SptagResult<(Roster, Vec<u8>)> {
        let raw = self
            .db
            .get_str(Self::roster_key(), timeout)?
            .ok_or(ErrorCode::KeyNotFound)?;
        let text = std::str::from_utf8(&raw).map_err(|_| ErrorCode::Fail)?;
        let mut it = text.split_ascii_whitespace();
        let magic = it.next().ok_or(ErrorCode::Fail)?;
        if magic != "SPTAG-LEASE1" {
            return Err(ErrorCode::Fail);
        }
        let epoch: u32 = it.next().ok_or(ErrorCode::Fail)?.parse().map_err(|_| ErrorCode::Fail)?;
        let revision: u64 = it.next().ok_or(ErrorCode::Fail)?.parse().map_err(|_| ErrorCode::Fail)?;
        let active_u8: u8 = it.next().ok_or(ErrorCode::Fail)?.parse().map_err(|_| ErrorCode::Fail)?;
        let vnodes: u32 = it.next().ok_or(ErrorCode::Fail)?.parse().map_err(|_| ErrorCode::Fail)?;
        let n: usize = it.next().ok_or(ErrorCode::Fail)?.parse().map_err(|_| ErrorCode::Fail)?;
        if epoch == 0 || n > MAX_ROSTER_SLOTS {
            return Err(ErrorCode::Fail);
        }
        let mut slots = Vec::with_capacity(n);
        for _ in 0..n {
            let tok = it.next().ok_or(ErrorCode::Fail)?;
            slots.push(if tok == "-" { String::new() } else { tok.to_string() });
        }
        let prev_n: usize = it.next().ok_or(ErrorCode::Fail)?.parse().map_err(|_| ErrorCode::Fail)?;
        if prev_n > MAX_ROSTER_SLOTS {
            return Err(ErrorCode::Fail);
        }
        let mut prev_slots = Vec::with_capacity(prev_n);
        for _ in 0..prev_n {
            let tok = it.next().ok_or(ErrorCode::Fail)?;
            prev_slots.push(if tok == "-" { String::new() } else { tok.to_string() });
        }
        if !Self::valid_slots(&slots, vnodes)
            || prev_slots
                .iter()
                .any(|s| !s.is_empty() && Self::parse_endpoint(s).is_none())
        {
            return Err(ErrorCode::Fail);
        }
        Ok((
            Roster {
                epoch,
                vnodes,
                revision,
                active: active_u8 != 0,
                slots,
                prev_slots,
            },
            raw,
        ))
    }

    pub fn bootstrap(&self, slots: &[String], vnodes: u32) -> SptagResult<()> {
        if !Self::valid_slots(slots, vnodes) {
            return Err(ErrorCode::Fail);
        }
        let roster = Roster {
            epoch: 1,
            vnodes,
            revision: 0,
            active: true,
            slots: slots.to_vec(),
            prev_slots: Vec::new(),
        };
        self.publish_roster(&[], &roster, true)?;
        self.init_epoch_fence_shards(1, true)
    }

    pub fn authorize(&self, expected_epoch: u32, next_slots: &[String], vnodes: u32) -> SptagResult<()> {
        if !Self::valid_slots(next_slots, vnodes) || expected_epoch == u32::MAX {
            return Err(ErrorCode::Fail);
        }
        for _ in 0..32 {
            let (r, raw) = self.read()?;
            if r.epoch == expected_epoch + 1 && r.slots == next_slots && r.vnodes == vnodes {
                self.advance_epoch_fence_shards(expected_epoch + 1, r.active)?;
                return Ok(());
            }
            if r.epoch != expected_epoch || !r.active {
                return Err(ErrorCode::KeyConflict);
            }
            let next = Roster {
                epoch: r.epoch + 1,
                revision: r.revision + 1,
                vnodes,
                active: false,
                slots: next_slots.to_vec(),
                prev_slots: r.slots.clone(),
            };
            match self.publish_roster(&raw, &next, false) {
                Ok(()) => {
                    self.advance_epoch_fence_shards(next.epoch, false)?;
                    return Ok(());
                }
                Err(ErrorCode::KeyConflict | ErrorCode::DiskIOFail) => continue,
                Err(e) => return Err(e),
            }
        }
        Err(ErrorCode::Fail)
    }

    pub fn renew_slot_lease(
        &self,
        epoch: u32,
        slot: u32,
        endpoint: &str,
        io_seq: &mut u64,
        timeout: Duration,
    ) -> SptagResult<u64> {
        if epoch == 0 || slot == 0 || endpoint.is_empty() {
            return Err(ErrorCode::Fail);
        }
        if *io_seq == 0 {
            let (r, _) = self.read_with_timeout(timeout)?;
            let slot_idx = (slot - 1) as usize;
            if !r.active
                || r.epoch != epoch
                || slot_idx >= r.slots.len()
                || r.slots[slot_idx] != endpoint
            {
                return Err(ErrorCode::KeyConflict);
            }
        } else if !self.verify_active_epoch_fast(epoch, slot, timeout)? {
            return Err(ErrorCode::KeyConflict);
        }

        let key = Self::lease_key(epoch, slot);
        let (missing, prev_raw) = match self.db.get_str(&key, timeout)? {
            None => (true, Vec::new()),
            Some(bytes) => {
                let prev = Self::decode_lease(&bytes, slot).ok_or(ErrorCode::KeyConflict)?;
                if prev.endpoint != endpoint {
                    return Err(ErrorCode::KeyConflict);
                }
                if prev.epoch != epoch || (prev.surrendered && *io_seq != 0)
                    || (!prev.surrendered && prev.seq != *io_seq)
                {
                    return Err(ErrorCode::KeyConflict);
                }
                if prev.seq > *io_seq {
                    *io_seq = prev.seq;
                }
                (false, bytes)
            }
        };

        let renew_start_ns = self.now_ns();
        let next = SlotLease {
            epoch,
            slot,
            seq: io_seq.checked_add(1).ok_or(ErrorCode::KeyOverFlow)?,
            surrendered: false,
            endpoint: endpoint.to_string(),
        };
        // Two new processes can propose the same endpoint and sequence. Only
        // this attempt's nonce can prove ownership after an ambiguous reply.
        let mut encoded = Self::encode_lease(&next);
        encoded.extend_from_slice(format!(" {:032x}", rand::random::<u128>()).as_bytes());
        match self.db.compare_and_swap(&key, &encoded, missing, &prev_raw, timeout) {
            Ok(cas) if cas.swapped || cas.actual_value == encoded => {}
            Ok(_) => return Err(ErrorCode::KeyConflict),
            Err(e) => {
                if self.db.get_str(&key, timeout)?.as_deref() != Some(&encoded) {
                    return Err(e);
                }
            }
        }
        *io_seq = next.seq;
        Ok(renew_start_ns.saturating_add(self.cfg.lease_ttl.as_nanos() as u64))
    }

    pub fn surrender_slot_lease(&self, epoch: u32, slot: u32, endpoint: &str) -> SptagResult<()> {
        if epoch == 0 || slot == 0 || endpoint.is_empty() {
            return Err(ErrorCode::Fail);
        }
        let key = Self::lease_key(epoch, slot);
        for _ in 0..8 {
            let (seq, prev_raw) = match self.db.get_str(&key, CONTROL_TIMEOUT)? {
                None => (0, Vec::new()),
                Some(bytes) => {
                    let prev = Self::decode_lease(&bytes, slot).ok_or(ErrorCode::DiskIOFail)?;
                    if prev.epoch != epoch || prev.endpoint != endpoint {
                        return Err(ErrorCode::KeyConflict);
                    }
                    if prev.surrendered {
                        return Ok(());
                    }
                    (prev.seq, bytes)
                }
            };
            let surrendered = SlotLease {
                epoch,
                slot,
                seq,
                surrendered: true,
                endpoint: endpoint.to_string(),
            };
            let cas = self.db.compare_and_swap(
                &key,
                &Self::encode_lease(&surrendered),
                prev_raw.is_empty(),
                &prev_raw,
                CONTROL_TIMEOUT,
            )?;
            if cas.swapped {
                return Ok(());
            }
        }
        Err(ErrorCode::KeyConflict)
    }

    pub fn read_slot_lease(&self, epoch: u32, slot: u32) -> SptagResult<SlotLease> {
        let raw = self
            .db
            .get_str(&Self::lease_key(epoch, slot), CONTROL_TIMEOUT)?
            .ok_or(ErrorCode::KeyNotFound)?;
        Self::decode_lease(&raw, slot).ok_or(ErrorCode::Fail)
    }

    pub fn read_slot_leases_batch(
        &self,
        epoch: u32,
        slots: &[u32],
    ) -> SptagResult<Vec<Option<SlotLease>>> {
        if slots.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(slots.len());
        for chunk in slots.chunks(1024) {
            let keys: Vec<String> = chunk.iter().map(|&s| Self::lease_key(epoch, s)).collect();
            let raws = self.db.multi_get_str(&keys, CONTROL_TIMEOUT)?;
            if raws.len() != chunk.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            for (&slot, raw_opt) in chunk.iter().zip(raws) {
                match raw_opt {
                    None => out.push(None),
                    Some(bytes) => {
                        let parsed = Self::decode_lease(&bytes, slot).ok_or(ErrorCode::Fail)?;
                        out.push(Some(parsed));
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn wait_and_activate_epoch(&self, target_epoch: u32, deadline: Instant) -> SptagResult<()> {
        self.activate(target_epoch, deadline, false)
    }

    /// Daemon handover requires a fresh per-attempt response from every target
    /// after the old generation has been fenced. Embedded users provision their
    /// workers out of band and own the readiness barrier.
    pub fn wait_for_ready_epoch(&self, target_epoch: u32, deadline: Instant) -> SptagResult<()> {
        self.activate(target_epoch, deadline, true)
    }

    fn activate(&self, target_epoch: u32, deadline: Instant, require_ready: bool) -> SptagResult<()> {
        struct Watched {
            slot: u32,
            last_seq: u64,
            initialized: bool,
            safe: bool,
            quiet_since: Instant,
        }

        let mut watched: Vec<Watched> = Vec::new();
        let mut initialized_watch = false;
        let mut staged_fence_shards = false;
        let expiry_wait = self.cfg.lease_ttl + self.cfg.guard_band;

        while Instant::now() < deadline {
            let (r, raw) = self.read()?;
            if r.epoch > target_epoch {
                return Err(ErrorCode::KeyConflict);
            }
            if r.epoch == target_epoch && r.active {
                let _ = self.advance_epoch_fence_shards(target_epoch, true);
                return Ok(());
            }
            if r.epoch != target_epoch {
                thread::sleep(Duration::from_millis(25));
                continue;
            }
            if !staged_fence_shards {
                self.advance_epoch_fence_shards(target_epoch, false)?;
                staged_fence_shards = true;
            }

            if !initialized_watch {
                for (i, prev_ep) in r.prev_slots.iter().enumerate() {
                    if prev_ep.is_empty() {
                        continue;
                    }
                    watched.push(Watched {
                        slot: (i + 1) as u32,
                        last_seq: 0,
                        initialized: false,
                        safe: false,
                        quiet_since: Instant::now(),
                    });
                }
                initialized_watch = true;
            }

            let mut all_safe = true;
            let now = Instant::now();
            let pending_indices: Vec<usize> = watched
                .iter()
                .enumerate()
                .filter_map(|(idx, w)| (!w.safe).then_some(idx))
                .collect();
            if !pending_indices.is_empty() {
                let pending_slots: Vec<u32> =
                    pending_indices.iter().map(|&idx| watched[idx].slot).collect();
                let batch_leases =
                    self.read_slot_leases_batch(target_epoch - 1, &pending_slots)?;
                for (idx, lease_opt) in pending_indices.into_iter().zip(batch_leases) {
                    let w = &mut watched[idx];
                    match lease_opt {
                        Some(lease) if lease.surrendered => {
                            w.safe = true;
                        }
                        None => {
                            if !w.initialized {
                                w.initialized = true;
                                w.last_seq = 0;
                                w.quiet_since = now;
                                all_safe = false;
                            } else if now.duration_since(w.quiet_since) >= expiry_wait {
                                if let Some(ep) = r.prev_slots.get((w.slot - 1) as usize) {
                                    if !ep.is_empty() {
                                        self.surrender_slot_lease(target_epoch - 1, w.slot, ep)?;
                                    }
                                }
                                w.safe = true;
                            } else {
                                all_safe = false;
                            }
                        }
                        Some(lease) => {
                            if !w.initialized || lease.seq != w.last_seq {
                                w.initialized = true;
                                w.last_seq = lease.seq;
                                w.quiet_since = now;
                                all_safe = false;
                            } else if now.duration_since(w.quiet_since) >= expiry_wait {
                                self.surrender_slot_lease(
                                    target_epoch - 1,
                                    w.slot,
                                    &lease.endpoint,
                                )?;
                                w.safe = true;
                            } else {
                                all_safe = false;
                            }
                        }
                    }
                }
            }

            if all_safe {
                self.fence_pending(target_epoch - 1)?;
                if require_ready {
                    self.wait_for_targets(&r, deadline)?;
                }
                let mut active = r.clone();
                active.active = true;
                active.prev_slots.clear();
                active.revision = r.revision + 1;
                match self.publish_roster(&raw, &active, false) {
                    Ok(()) => {
                        let _ = self.advance_epoch_fence_shards(target_epoch, true);
                        return Ok(());
                    }
                    Err(ErrorCode::KeyConflict | ErrorCode::DiskIOFail) => continue,
                    Err(e) => return Err(e),
                }
            }

            thread::sleep(Duration::from_millis(25));
        }

        Err(ErrorCode::Fail)
    }

    fn wait_for_targets(&self, r: &Roster, deadline: Instant) -> SptagResult<()> {
        let challenge = rand::random::<u128>().to_le_bytes();
        let root = format!("membership/v2/prepare/{}", r.epoch);
        self.db.put_str(&root, &challenge, CONTROL_TIMEOUT)?;
        let keys: Vec<_> = r.slots.iter().enumerate().filter(|(_, ep)| !ep.is_empty())
            .map(|(i, _)| format!("{root}/{i}")).collect();
        while Instant::now() < deadline {
            let replies = self.db.multi_get_str(&keys, CONTROL_TIMEOUT)?;
            if replies.len() == keys.len()
                && replies.iter().all(|v| v.as_deref() == Some(&challenge[..]))
            {
                return Ok(());
            }
            if self.read()?.0.active {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(25));
        }
        Err(ErrorCode::SocketFailedConnectToEndPoint)
    }

    pub fn confirm_ready(
        &self, r: &Roster, slot: usize, endpoint: &str, verify: impl FnOnce() -> SptagResult<()>,
    ) -> SptagResult<()> {
        if r.active || endpoint.is_empty() || r.slots.get(slot).map(String::as_str) != Some(endpoint) {
            return Err(ErrorCode::KeyConflict);
        }
        let root = format!("membership/v2/prepare/{}", r.epoch);
        let Some(challenge) = self.db.get_str(&root, CONTROL_TIMEOUT)? else {
            return Ok(());
        };
        verify()?;
        self.db.put_str(&format!("{root}/{slot}"), &challenge, CONTROL_TIMEOUT)
    }

    fn encode_roster(r: &Roster) -> Vec<u8> {
        let mut s = format!(
            "SPTAG-LEASE1 {} {} {} {} {}",
            r.epoch,
            r.revision,
            u8::from(r.active),
            r.vnodes,
            r.slots.len()
        );
        for slot in &r.slots {
            s.push(' ');
            s.push_str(if slot.is_empty() { "-" } else { slot });
        }
        s.push(' ');
        s.push_str(&r.prev_slots.len().to_string());
        for slot in &r.prev_slots {
            s.push(' ');
            s.push_str(if slot.is_empty() { "-" } else { slot });
        }
        s.into_bytes()
    }

    fn encode_lease(l: &SlotLease) -> Vec<u8> {
        format!(
            "SPTAG-SLOT1 {} {} {} {}",
            l.epoch,
            l.seq,
            u8::from(l.surrendered),
            l.endpoint
        )
        .into_bytes()
    }

    fn decode_lease(raw: &[u8], slot: u32) -> Option<SlotLease> {
        let text = std::str::from_utf8(raw).ok()?;
        let mut it = text.split_ascii_whitespace();
        if it.next()? != "SPTAG-SLOT1" {
            return None;
        }
        let epoch: u32 = it.next()?.parse().ok()?;
        let seq: u64 = it.next()?.parse().ok()?;
        let surr: u8 = it.next()?.parse().ok()?;
        let endpoint = it.next()?.to_string();
        if epoch == 0 || endpoint.is_empty() {
            return None;
        }
        Some(SlotLease {
            epoch,
            slot,
            seq,
            surrendered: surr != 0,
            endpoint,
        })
    }

    fn publish_roster(&self, expected_raw: &[u8], next: &Roster, absent: bool) -> SptagResult<()> {
        let cas = self.db.compare_and_swap(
            Self::roster_key(),
            &Self::encode_roster(next),
            absent,
            expected_raw,
            CONTROL_TIMEOUT,
        )?;
        if cas.swapped {
            Ok(())
        } else {
            Err(ErrorCode::KeyConflict)
        }
    }
}

struct LeaseGuardState {
    parent: Option<Arc<LeaseGuardedPostingIO>>,
    backing: Arc<dyn KeyValueIO>,
    authority: Arc<MembershipLease>,
    ring: Arc<ConsistentHashRing>,
    epoch: u32,
    slot: u32,
    endpoint: String,
    base_key: SizeType,
    layer: usize,
    pub(super) unified_sharded: bool,
    valid_until_ns: AtomicU64,
    inflight_writes: AtomicUsize,
    revoked: AtomicBool,
    stopped: AtomicBool,
    retired_tickets: crossbeam_queue::SegQueue<String>,
    retired_tickets_len: AtomicUsize,
    ticket_flushing: AtomicBool,
}

impl LeaseGuardState {
    pub(super) fn retire_ticket(&self, ticket: String) {
        if let Some(ref parent) = self.parent {
            parent.state.retire_ticket(ticket);
            return;
        }
        self.retired_tickets.push(ticket);
        let prev = self.retired_tickets_len.fetch_add(1, Ordering::Relaxed);
        if prev + 1 >= RETIRED_TICKET_BATCH_TRIGGER {
            self.flush_retired_tickets(false);
        }
    }

    pub(super) fn flush_retired_tickets(&self, drain_all: bool) {
        if let Some(ref parent) = self.parent {
            parent.state.flush_retired_tickets(drain_all);
            return;
        }
        if self.retired_tickets_len.load(Ordering::Relaxed) == 0 {
            return;
        }
        if !drain_all
            && self
                .ticket_flushing
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        struct FlushGuard<'a>(&'a AtomicBool, bool);
        impl Drop for FlushGuard<'_> {
            fn drop(&mut self) {
                if self.1 {
                    self.0.store(false, Ordering::Release);
                }
            }
        }
        let _fg = FlushGuard(&self.ticket_flushing, !drain_all);

        loop {
            let mut batch = Vec::with_capacity(RETIRED_TICKET_BATCH_TRIGGER);
            while batch.len() < RETIRED_TICKET_BATCH_TRIGGER {
                let Some(tk) = self.retired_tickets.pop() else {
                    break;
                };
                self.retired_tickets_len.fetch_sub(1, Ordering::Relaxed);
                batch.push(tk);
            }
            if batch.is_empty() {
                break;
            }
            if let Err(e) = self.authority.db.multi_delete_str(&batch, CONTROL_TIMEOUT) {
                tracing::warn!(?e, count = batch.len(), "retired ticket batch cleanup deferred");
            }
            if !drain_all && self.retired_tickets_len.load(Ordering::Relaxed) < RETIRED_TICKET_BATCH_TRIGGER {
                break;
            }
        }
    }

    fn has_write_grant(&self, requested: Duration) -> Option<Duration> {
        if self.revoked.load(Ordering::Acquire) || self.stopped.load(Ordering::Acquire) {
            return None;
        }
        if let Some(parent) = &self.parent {
            return parent.state.has_write_grant(requested);
        }
        let cfg = self.authority.config();
        let now_ns = self.authority.now_ns();
        let valid_ns = self.valid_until_ns.load(Ordering::Acquire);
        let guard_ns = cfg.guard_band.as_nanos() as u64;
        if valid_ns <= now_ns.saturating_add(guard_ns) {
            return None;
        }
        let budget = Duration::from_nanos(valid_ns - now_ns - guard_ns);
        if budget < MIN_RPC_BUDGET {
            return None;
        }
        let mut capped = budget.min(cfg.max_write_rpc_deadline);
        if !requested.is_zero() {
            capped = capped.min(requested);
        }
        Some(capped)
    }

    fn owns_all_keys(&self, keys: &[SizeType]) -> bool {
        for &k in keys {
            if k < self.base_key || self.ring.get_owner(k - self.base_key) != (self.slot as i32) {
                return false;
            }
        }
        true
    }
}

/// Active per-worker lease holder and fenced `KeyValueIO` wrapper.
pub struct LeaseGuardedPostingIO {
    state: Arc<LeaseGuardState>,
    renew_thread: Mutex<Option<JoinHandle<()>>>,
}

impl LeaseGuardedPostingIO {
    pub fn new(
        backing: Arc<dyn KeyValueIO>,
        authority: Arc<MembershipLease>,
        roster: &Roster,
        slot: u32,
        base_key: SizeType,
    ) -> SptagResult<Self> {
        Self::for_layer(backing, authority, roster, slot, base_key, 0, None)
    }

    pub(super) fn for_layer(
        backing: Arc<dyn KeyValueIO>, authority: Arc<MembershipLease>, roster: &Roster,
        slot: u32, base_key: SizeType, layer: usize,
        parent: Option<Arc<LeaseGuardedPostingIO>>,
    ) -> SptagResult<Self> {
        if !roster.active || slot == 0 || authority.read()?.0 != *roster {
            return Err(ErrorCode::KeyConflict);
        }
        let slot_idx = (slot.saturating_sub(1)) as usize;
        let endpoint = roster
            .slots
            .get(slot_idx)
            .cloned()
            .filter(|s| !s.is_empty())
            .ok_or(ErrorCode::KeyConflict)?;

        let mut seq = 0u64;
        let valid_until_ns = if let Some(ref primary) = parent {
            if primary.epoch() != roster.epoch || primary.slot() != slot || !primary.has_write_grant() {
                return Err(ErrorCode::KeyConflict);
            }
            0
        } else {
            let v = authority.renew_slot_lease(
                roster.epoch,
                slot,
                &endpoint,
                &mut seq,
                CONTROL_TIMEOUT,
            )?;
            if authority
                .peek_epoch_fence(slot as usize, CONTROL_TIMEOUT)
                .ok()
                .flatten()
                != Some((roster.epoch, true))
            {
                let _ = authority.advance_epoch_fence_shards(roster.epoch, true);
            }
            v
        };

        let unified_sharded = authority.read_unified_sharded_mode(layer)?;
        let state = Arc::new(LeaseGuardState {
            parent,
            backing,
            authority,
            ring: MembershipLease::build_ring(roster),
            epoch: roster.epoch,
            slot,
            endpoint,
            base_key,
            layer,
            unified_sharded,
            valid_until_ns: AtomicU64::new(valid_until_ns),
            inflight_writes: AtomicUsize::new(0),
            revoked: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
            retired_tickets: crossbeam_queue::SegQueue::new(),
            retired_tickets_len: AtomicUsize::new(0),
            ticket_flushing: AtomicBool::new(false),
        });

        if state.parent.is_some() {
            return Ok(Self { state, renew_thread: Mutex::new(None) });
        }
        let bg_state = Arc::clone(&state);
        let handle = thread::Builder::new()
            .name(format!("sptag-lease-{slot}"))
            .spawn(move || Self::renew_loop(bg_state, seq))
            .map_err(|_| ErrorCode::Fail)?;

        Ok(Self {
            state,
            renew_thread: Mutex::new(Some(handle)),
        })
    }

    #[inline]
    pub fn epoch(&self) -> u32 {
        self.state.epoch
    }

    #[inline]
    pub fn slot(&self) -> u32 {
        self.state.slot
    }

    #[inline]
    pub fn endpoint(&self) -> &str {
        &self.state.endpoint
    }

    #[inline]
    pub fn has_write_grant(&self) -> bool {
        self.state.has_write_grant(Duration::ZERO).is_some()
    }

    fn renew_loop(state: Arc<LeaseGuardState>, mut seq: u64) {
        let step = Duration::from_millis(25);
        while !state.stopped.load(Ordering::Acquire) {
            let interval = state.authority.config().renew_interval;
            let steps = (interval.as_millis() / step.as_millis()).max(1);
            for _ in 0..steps {
                if state.stopped.load(Ordering::Acquire) {
                    return;
                }
                state.flush_retired_tickets(false);
                thread::sleep(step);
            }
            if state.stopped.load(Ordering::Acquire) {
                return;
            }
            state.flush_retired_tickets(false);

            let rpc_timeout = state.authority.config().max_write_rpc_deadline;
            match state.authority.renew_slot_lease(
                state.epoch,
                state.slot,
                &state.endpoint,
                &mut seq,
                rpc_timeout,
            ) {
                Ok(valid_ns) => {
                    state.valid_until_ns.store(valid_ns, Ordering::Release);
                }
                Err(ErrorCode::KeyConflict) => {
                    state.revoked.store(true, Ordering::Release);
                    state.valid_until_ns.store(0, Ordering::Release);
                    while state.inflight_writes.load(Ordering::Acquire) > 0
                        && !state.stopped.load(Ordering::Acquire)
                    {
                        thread::sleep(Duration::from_millis(5));
                    }
                    state.flush_retired_tickets(true);
                    if let Err(e) = state.authority.surrender_slot_lease(
                        state.epoch,
                        state.slot,
                        &state.endpoint,
                    ) {
                        tracing::warn!(?e, "revoked lease surrender unconfirmed");
                    }
                    return;
                }
                Err(_) => {
                    // Transient network/storage timeout: retain current monotonic validity window.
                }
            }
        }
    }

    fn guarded_posting_write<R, F>(&self, keys: &[SizeType], requested: Duration, op: F) -> SptagResult<R>
    where
        F: FnOnce(Duration) -> SptagResult<R>,
    {
        if !self.state.owns_all_keys(keys) {
            return Err(ErrorCode::KeyConflict);
        }
        self.state.inflight_writes.fetch_add(1, Ordering::AcqRel);
        struct Unpin<'a>(&'a AtomicUsize);
        impl Drop for Unpin<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let _guard = Unpin(&self.state.inflight_writes);
        let bounded = self
            .state
            .has_write_grant(requested)
            .ok_or(ErrorCode::KeyConflict)?;
        op(bounded)
    }

    fn guarded_meta_write<R, F>(&self, requested: Duration, op: F) -> SptagResult<R>
    where
        F: FnOnce(Duration) -> SptagResult<R>,
    {
        self.state.inflight_writes.fetch_add(1, Ordering::AcqRel);
        struct Unpin<'a>(&'a AtomicUsize);
        impl Drop for Unpin<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let _guard = Unpin(&self.state.inflight_writes);
        let bounded = self
            .state
            .has_write_grant(requested)
            .ok_or(ErrorCode::KeyConflict)?;
        op(bounded)
    }
}

impl Drop for LeaseGuardedPostingIO {
    fn drop(&mut self) {
        self.shut_down();
    }
}

impl KeyValueIO for LeaseGuardedPostingIO {
    fn shut_down(&self) {
        if self.state.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(handle) = self.renew_thread.lock().take() {
            let _ = handle.join();
        }
        while self.state.inflight_writes.load(Ordering::Acquire) > 0 {
            thread::sleep(Duration::from_millis(5));
        }
        self.state.flush_retired_tickets(true);
        if self.state.parent.is_none() && !self.state.revoked.load(Ordering::Acquire) {
            if let Err(e) = self.state.authority.surrender_slot_lease(
                self.state.epoch, self.state.slot, &self.state.endpoint,
            ) {
                tracing::warn!(?e, "lease surrender unconfirmed");
            }
        }
    }

    fn available(&self) -> bool {
        self.state.backing.available() && self.has_write_grant()
    }

    fn checkpoint(&self, prefix: &str) -> SptagResult<()> {
        self.state.backing.checkpoint(prefix)
    }

    // ---- RawKV reads ----

    fn get_str(&self, key: &str, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        self.state.backing.get_str(key, timeout)
    }

    fn get(&self, key: SizeType, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        Ok(self.read_postings(&[key], timeout)?.pop().flatten())
    }

    fn multi_get(&self, keys: &[SizeType], timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> {
        self.read_postings(keys, timeout)
    }

    fn multi_get_streaming(
        &self,
        keys: &[SizeType],
        _buffers: &mut [Vec<u8>],
        lengths: &mut Vec<Option<usize>>,
        timeout: Duration,
        on_posting: &mut dyn FnMut(usize, &[u8]),
    ) -> SptagResult<f64> {
        self.read_postings_streaming(keys, lengths, timeout, on_posting)
    }

    fn multi_get_str(&self, keys: &[String], timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> {
        self.state.backing.multi_get_str(keys, timeout)
    }

    fn scan_prefix(
        &self,
        prefix: &str,
        limit: usize,
        timeout: Duration,
    ) -> SptagResult<Vec<(String, Vec<u8>)>> {
        self.state.backing.scan_prefix(prefix, limit, timeout)
    }

    fn start_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        // A raw cursor would silently expose retired or superseded cold rows.
        Err(ErrorCode::Undefined)
    }

    fn next_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        Err(ErrorCode::Undefined)
    }

    // ---- Lease-guarded writes ----

    fn put_str(&self, key: &str, value: &[u8], timeout: Duration) -> SptagResult<()> {
        self.guarded_meta_write(timeout, |b| self.state.backing.put_str(key, value, b))
    }

    fn multi_put_str(&self, keys: &[String], values: &[Vec<u8>], timeout: Duration) -> SptagResult<Vec<bool>> {
        self.guarded_meta_write(timeout, |b| self.state.backing.multi_put_str(keys, values, b))
    }

    fn delete_str(&self, key: &str, timeout: Duration) -> SptagResult<()> {
        self.guarded_meta_write(timeout, |b| self.state.backing.delete_str(key, b))
    }

    fn multi_delete_str(&self, keys: &[String], timeout: Duration) -> SptagResult<()> {
        self.guarded_meta_write(timeout, |b| self.state.backing.multi_delete_str(keys, b))
    }

    fn compare_and_swap(
        &self,
        key: &str,
        value: &[u8],
        previous_not_exist: bool,
        previous_value: &[u8],
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        self.guarded_meta_write(timeout, |b| {
            self.state
                .backing
                .compare_and_swap(key, value, previous_not_exist, previous_value, b)
        })
    }

    fn multi_compare_and_swap(
        &self,
        keys: &[String],
        values: &[Vec<u8>],
        previous_not_exist: &[bool],
        previous_values: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<Vec<CasResult>> {
        self.guarded_meta_write(timeout, |b| {
            self.state.backing.multi_compare_and_swap(
                keys,
                values,
                previous_not_exist,
                previous_values,
                b,
            )
        })
    }

    fn compare_and_swap_posting(
        &self,
        key: SizeType,
        value: &[u8],
        previous_not_exist: bool,
        previous_value: &[u8],
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        self.mutate(key, Some((!previous_not_exist).then_some(previous_value)), value, false, timeout)
    }

    fn put(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<()> {
        self.mutate(key, None, value, false, timeout).map(|_| ())
    }

    fn multi_put(&self, keys: &[SizeType], values: &[Vec<u8>], timeout: Duration) -> SptagResult<()> {
        self.mutate_batch(keys, values, false, None, timeout)
            .map(|_| ())
    }

    fn merge(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
        self.mutate(key, None, value, true, timeout).map(|r| r.actual_value.len() + value.len())
    }

    fn merge_with_cas(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
        self.merge(key, value, timeout)
    }

    fn multi_merge(&self, keys: &[SizeType], values: &[Vec<u8>], timeout: Duration) -> SptagResult<Vec<usize>> {
        self.mutate_batch(keys, values, true, None, timeout)
    }

    fn multi_merge_dedup(
        &self,
        keys: &[SizeType],
        values: &[Vec<u8>],
        record_stride: usize,
        timeout: Duration,
    ) -> SptagResult<Vec<usize>> {
        self.mutate_batch(keys, values, true, Some(record_stride), timeout)
    }

    fn delete(&self, key: SizeType) -> SptagResult<()> {
        self.put(key, &[], CONTROL_TIMEOUT)
    }

    fn delete_range(&self, _start: SizeType, _end: SizeType) -> SptagResult<()> {
        Err(ErrorCode::Undefined)
    }
}
