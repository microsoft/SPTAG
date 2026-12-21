//! Lease-based cluster membership, cooperative handover, and RawKV guard-band
//! posting IO (`MembershipLease` + `LeaseGuardedPostingIO`).
//!
//! Architecture:
//! - Cluster roster lives in `membership/v1/roster` (`SPTAG-LEASE1`).
//! - Active workers renew `membership/v1/lease/<epoch>/<slot>` (`SPTAG-SLOT1`)
//!   using monotonic `std::time::Instant` bounds (`renew_start + lease_ttl`).
//! - Posting reads (`get`, `multi_get`) pass straight through to the backing
//!   `KeyValueIO` with zero extra RPCs, preserving full `RawBatchGet` and
//!   `MultiChunkPosting` throughput.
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

const CONTROL_TIMEOUT: Duration = Duration::from_secs(3);
const MIN_RPC_BUDGET: Duration = Duration::from_millis(100);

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

    pub fn format_endpoint(host: &str, port: &str) -> String {
        format!("{}:{}:{}", host.len(), host, port)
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
        if host.is_empty() || port.is_empty() {
            return None;
        }
        Some((host.to_string(), port.to_string()))
    }

    pub fn valid_slots(slots: &[String], vnodes: u32) -> bool {
        if slots.is_empty() || slots.len() > 4096 || vnodes == 0 || vnodes > 65536 {
            return false;
        }
        let mut seen = BTreeSet::new();
        for s in slots {
            if !s.is_empty() {
                if s.contains([' ', '\n', '\r', '\t']) || s == "-" || !seen.insert(s.as_str()) {
                    return false;
                }
            }
        }
        !seen.is_empty()
    }

    pub fn build_ring(roster: &Roster) -> Arc<ConsistentHashRing> {
        let mut ring = ConsistentHashRing::new(roster.vnodes as i32);
        for (i, slot) in roster.slots.iter().enumerate() {
            if !slot.is_empty() {
                ring.add_node((i + 1) as i32);
            }
        }
        Arc::new(ring)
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
        if epoch == 0 || n > 4096 {
            return Err(ErrorCode::Fail);
        }
        let mut slots = Vec::with_capacity(n);
        for _ in 0..n {
            let tok = it.next().ok_or(ErrorCode::Fail)?;
            slots.push(if tok == "-" { String::new() } else { tok.to_string() });
        }
        let prev_n: usize = it.next().ok_or(ErrorCode::Fail)?.parse().map_err(|_| ErrorCode::Fail)?;
        if prev_n > 4096 {
            return Err(ErrorCode::Fail);
        }
        let mut prev_slots = Vec::with_capacity(prev_n);
        for _ in 0..prev_n {
            let tok = it.next().ok_or(ErrorCode::Fail)?;
            prev_slots.push(if tok == "-" { String::new() } else { tok.to_string() });
        }
        if !Self::valid_slots(&slots, vnodes) {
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
        self.publish_roster(&[], &roster, true)
    }

    pub fn authorize(&self, expected_epoch: u32, next_slots: &[String], vnodes: u32) -> SptagResult<()> {
        if !Self::valid_slots(next_slots, vnodes) || expected_epoch == u32::MAX {
            return Err(ErrorCode::Fail);
        }
        for _ in 0..32 {
            let (r, raw) = self.read()?;
            if r.epoch == expected_epoch + 1 && r.slots == next_slots && r.vnodes == vnodes {
                return self.advance_handover(&r, &raw);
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
                    if let Ok((updated, updated_raw)) = self.read() {
                        let _ = self.advance_handover(&updated, &updated_raw);
                    }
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
        let (r, _) = self.read_with_timeout(timeout)?;
        let slot_idx = (slot - 1) as usize;
        if !r.active || r.epoch != epoch || slot_idx >= r.slots.len() || r.slots[slot_idx] != endpoint
        {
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
                if prev.surrendered && !r.active {
                    // During an active epoch transition (`!r.active`), a surrendered lease
                    // means this slot yielded for handover and MUST NOT re-acquire on `epoch`!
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
            seq: *io_seq + 1,
            surrendered: false,
            endpoint: endpoint.to_string(),
        };
        let encoded = Self::encode_lease(&next);
        let cas = self
            .db
            .compare_and_swap(&key, &encoded, missing, &prev_raw, timeout)?;
        if !cas.swapped {
            return Err(ErrorCode::KeyConflict);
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
            let (missing, prev_raw) = match self.db.get_str(&key, CONTROL_TIMEOUT)? {
                None => (true, Vec::new()),
                Some(bytes) => {
                    if let Some(prev) = Self::decode_lease(&bytes, slot) {
                        if prev.surrendered {
                            return Ok(());
                        }
                    }
                    (false, bytes)
                }
            };
            let surrendered = SlotLease {
                epoch,
                slot,
                seq: 0,
                surrendered: true,
                endpoint: endpoint.to_string(),
            };
            let cas = self.db.compare_and_swap(
                &key,
                &Self::encode_lease(&surrendered),
                missing,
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

    pub fn wait_and_activate_epoch(&self, target_epoch: u32, deadline: Instant) -> SptagResult<()> {
        struct Watched {
            slot: u32,
            last_seq: u64,
            initialized: bool,
            safe: bool,
            quiet_since: Instant,
        }

        let mut watched: Vec<Watched> = Vec::new();
        let mut initialized_watch = false;
        let expiry_wait = self.cfg.lease_ttl + self.cfg.guard_band;

        while Instant::now() < deadline {
            let (r, raw) = self.read()?;
            if r.epoch > target_epoch {
                return Err(ErrorCode::KeyConflict);
            }
            if r.epoch == target_epoch && r.active {
                return Ok(());
            }
            if r.epoch != target_epoch {
                thread::sleep(Duration::from_millis(25));
                continue;
            }

            if !initialized_watch {
                let ring_changed = r.prev_slots != r.slots;
                for (i, prev_ep) in r.prev_slots.iter().enumerate() {
                    if prev_ep.is_empty() {
                        continue;
                    }
                    let same_slot_ep = r.slots.get(i).map(|s| s == prev_ep).unwrap_or(false);
                    if !same_slot_ep || ring_changed {
                        watched.push(Watched {
                            slot: (i + 1) as u32,
                            last_seq: 0,
                            initialized: false,
                            safe: false,
                            quiet_since: Instant::now(),
                        });
                    }
                }
                initialized_watch = true;
            }

            let mut all_safe = true;
            let now = Instant::now();
            for w in &mut watched {
                if w.safe {
                    continue;
                }
                match self.read_slot_lease(target_epoch - 1, w.slot) {
                    Ok(lease) if lease.surrendered => {
                        w.safe = true;
                    }
                    Err(ErrorCode::KeyNotFound) => {
                        if !w.initialized {
                            w.initialized = true;
                            w.last_seq = 0;
                            w.quiet_since = now;
                            all_safe = false;
                        } else if now.duration_since(w.quiet_since) >= expiry_wait {
                            if let Some(ep) = r.prev_slots.get((w.slot - 1) as usize) {
                                if !ep.is_empty() {
                                    let _ = self.surrender_slot_lease(target_epoch - 1, w.slot, ep);
                                }
                            }
                            w.safe = true;
                        } else {
                            all_safe = false;
                        }
                    }
                    Ok(lease) => {
                        if !w.initialized || lease.seq != w.last_seq {
                            w.initialized = true;
                            w.last_seq = lease.seq;
                            w.quiet_since = now;
                            all_safe = false;
                        } else if now.duration_since(w.quiet_since) >= expiry_wait {
                            let _ = self.surrender_slot_lease(
                                target_epoch - 1,
                                w.slot,
                                &lease.endpoint,
                            );
                            w.safe = true;
                        } else {
                            all_safe = false;
                        }
                    }
                    Err(e) => return Err(e),
                }
            }

            if all_safe {
                let mut active = r.clone();
                active.active = true;
                active.prev_slots.clear();
                active.revision = r.revision + 1;
                match self.publish_roster(&raw, &active, false) {
                    Ok(()) => return Ok(()),
                    Err(ErrorCode::KeyConflict | ErrorCode::DiskIOFail) => continue,
                    Err(e) => return Err(e),
                }
            }

            thread::sleep(Duration::from_millis(25));
        }

        Err(ErrorCode::Fail)
    }

    fn advance_handover(&self, r: &Roster, raw: &[u8]) -> SptagResult<()> {
        if r.active {
            return Ok(());
        }
        for (i, prev_ep) in r.prev_slots.iter().enumerate() {
            if prev_ep.is_empty() {
                continue;
            }
            match self.read_slot_lease(r.epoch - 1, (i + 1) as u32) {
                Ok(l) if l.surrendered => {}
                _ => return Ok(()),
            }
        }
        let mut active = r.clone();
        active.active = true;
        active.prev_slots.clear();
        active.revision = r.revision + 1;
        match self.publish_roster(raw, &active, false) {
            Ok(()) | Err(ErrorCode::KeyConflict | ErrorCode::DiskIOFail) => Ok(()),
            Err(e) => Err(e),
        }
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
    backing: Arc<dyn KeyValueIO>,
    authority: Arc<MembershipLease>,
    ring: Arc<ConsistentHashRing>,
    epoch: u32,
    slot: u32,
    endpoint: String,
    base_key: SizeType,
    valid_until_ns: AtomicU64,
    inflight_writes: AtomicUsize,
    revoked: AtomicBool,
    stopped: AtomicBool,
}

impl LeaseGuardState {
    fn has_write_grant(&self, requested: Duration) -> Option<Duration> {
        if self.revoked.load(Ordering::Acquire) || self.stopped.load(Ordering::Acquire) {
            return None;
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

/// Active per-worker lease holder and zero-read-overhead `KeyValueIO` wrapper.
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
        if !roster.active {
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
        let valid_until_ns = authority.renew_slot_lease(
            roster.epoch,
            slot,
            &endpoint,
            &mut seq,
            CONTROL_TIMEOUT,
        )?;

        let state = Arc::new(LeaseGuardState {
            backing,
            authority,
            ring: MembershipLease::build_ring(roster),
            epoch: roster.epoch,
            slot,
            endpoint,
            base_key,
            valid_until_ns: AtomicU64::new(valid_until_ns),
            inflight_writes: AtomicUsize::new(0),
            revoked: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
        });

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
                thread::sleep(step);
            }
            if state.stopped.load(Ordering::Acquire) {
                return;
            }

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
                    let _ = state.authority.surrender_slot_lease(
                        state.epoch,
                        state.slot,
                        &state.endpoint,
                    );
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
        let _ = self.state.authority.surrender_slot_lease(
            self.state.epoch,
            self.state.slot,
            &self.state.endpoint,
        );
    }

    fn available(&self) -> bool {
        self.state.backing.available() && self.has_write_grant()
    }

    fn checkpoint(&self, prefix: &str) -> SptagResult<()> {
        self.state.backing.checkpoint(prefix)
    }

    // ---- Direct zero-overhead RawKV reads ----

    fn get_str(&self, key: &str, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        self.state.backing.get_str(key, timeout)
    }

    fn get(&self, key: SizeType, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        self.state.backing.get(key, timeout)
    }

    fn multi_get(&self, keys: &[SizeType], timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> {
        self.state.backing.multi_get(keys, timeout)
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
        self.state.backing.start_to_scan()
    }

    fn next_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        self.state.backing.next_to_scan()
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

    fn compare_and_swap_posting(
        &self,
        key: SizeType,
        value: &[u8],
        previous_not_exist: bool,
        previous_value: &[u8],
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        self.guarded_posting_write(&[key], timeout, |b| {
            if self.state.has_write_grant(Duration::ZERO).is_none() {
                return Err(ErrorCode::KeyConflict);
            }
            self.state.backing.compare_and_swap_posting(
                key,
                value,
                previous_not_exist,
                previous_value,
                b,
            )
        })
    }

    fn put(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<()> {
        self.guarded_posting_write(&[key], timeout, |b| {
            if self.state.has_write_grant(Duration::ZERO).is_none() {
                return Err(ErrorCode::KeyConflict);
            }
            self.state.backing.put(key, value, b)
        })
    }

    fn multi_put(&self, keys: &[SizeType], values: &[Vec<u8>], timeout: Duration) -> SptagResult<()> {
        self.guarded_posting_write(keys, timeout, |b| {
            if self.state.has_write_grant(Duration::ZERO).is_none() {
                return Err(ErrorCode::KeyConflict);
            }
            self.state.backing.multi_put(keys, values, b)
        })
    }

    fn merge(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
        self.guarded_posting_write(&[key], timeout, |b| {
            if self.state.has_write_grant(Duration::ZERO).is_none() {
                return Err(ErrorCode::KeyConflict);
            }
            // Prefer atomic single-key CAS merge so a paused former owner waking up mid-RMW
            // cannot overwrite a new owner's committed appends; fall back to `merge` only when
            // `MultiChunkPosting` mode returns `ErrorCode::Undefined`.
            match self.state.backing.merge_with_cas(key, value, b) {
                Err(ErrorCode::Undefined) => {
                    if self.state.has_write_grant(Duration::ZERO).is_none() {
                        return Err(ErrorCode::KeyConflict);
                    }
                    self.state.backing.merge(key, value, b)
                }
                other => other,
            }
        })
    }

    fn merge_with_cas(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
        self.guarded_posting_write(&[key], timeout, |b| {
            if self.state.has_write_grant(Duration::ZERO).is_none() {
                return Err(ErrorCode::KeyConflict);
            }
            self.state.backing.merge_with_cas(key, value, b)
        })
    }

    fn multi_merge(&self, keys: &[SizeType], values: &[Vec<u8>], timeout: Duration) -> SptagResult<Vec<usize>> {
        self.guarded_posting_write(keys, timeout, |b| {
            self.state.backing.multi_merge(keys, values, b)
        })
    }

    fn delete(&self, key: SizeType) -> SptagResult<()> {
        self.guarded_posting_write(&[key], CONTROL_TIMEOUT, |_| self.state.backing.delete(key))
    }

    fn delete_range(&self, start: SizeType, end: SizeType) -> SptagResult<()> {
        self.guarded_meta_write(CONTROL_TIMEOUT, |_| self.state.backing.delete_range(start, end))
    }
}
