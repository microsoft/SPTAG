//! RawKV has no cross-key transactions. Register the expected generation before
//! validating the roster. Once the roster is staged, the controller can invalidate
//! every outstanding compare operand, including an absent key, before activation.
use super::{LeaseGuardedPostingIO, MembershipLease, CONTROL_TIMEOUT};
use crate::Core::Common::tikv_version_map::tikv_shard_bucket;
use crate::Core::{CasResult, ErrorCode, KeyValueIO, SizeType, SptagResult};
use std::time::{Duration, Instant};

const PENDING: &str = "membership/v2/pending/";
const DATA: &str = "membership/v2/posting/";
const UNIFIED_PREFIX: &str = "membership/v2/unified/";
pub const UNIFIED_SHARDED_V1: &[u8] = b"sharded_v1";
const COLD: u8 = 0;
const LIVE: u8 = 1;
const RETIRED: u8 = 2;
const HEADER: usize = 17;

/// Control-plane marker key enabling single-key sharded fenced postings for `layer`
/// (eliminating dual-key cold `backing` fallback reads and cold-promotion copy amplification).
#[inline]
pub fn unified_posting_mode_key(layer: usize) -> String {
    format!("{UNIFIED_PREFIX}{layer}")
}

/// Formats the hash-sharded fenced posting record key `s/{bucket:02x}/p/{layer}/{head}`.
#[inline]
pub fn fenced_posting_sharded_key(layer: usize, head: SizeType) -> String {
    format!("s/{:02x}/p/{layer}/{head}", tikv_shard_bucket(head))
}

/// Encodes `payload` as an initial `LIVE` fenced posting record (`[1B LIVE | 16B random gen | payload]`).
#[inline]
pub fn encode_fenced_live_posting(payload: &[u8]) -> Vec<u8> {
    encode(LIVE, payload)
}

#[inline]
fn is_valid_posting_record_key(key: &str) -> bool {
    if key.starts_with(DATA) {
        return true;
    }
    let b = key.as_bytes();
    b.len() > 7
        && b[0] == b's'
        && b[1] == b'/'
        && b[2].is_ascii_hexdigit()
        && b[3].is_ascii_hexdigit()
        && b[4] == b'/'
        && b[5] == b'p'
        && b[6] == b'/'
}

fn encode(tag: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER + payload.len());
    out.push(tag);
    out.extend_from_slice(&rand::random::<u128>().to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn decode(raw: Option<&[u8]>) -> SptagResult<(u8, &[u8])> {
    match raw {
        None => Ok((COLD, &[])),
        Some(v) if v.len() >= HEADER && v[0] <= RETIRED => Ok((v[0], &v[HEADER..])),
        _ => Err(ErrorCode::DiskIOFail),
    }
}

impl MembershipLease {
    pub(super) fn read_unified_sharded_mode(&self, layer: usize) -> SptagResult<bool> {
        match self.db.get_str(&unified_posting_mode_key(layer), CONTROL_TIMEOUT)? {
            None => Ok(false),
            Some(v) if v.as_slice() == UNIFIED_SHARDED_V1 => Ok(true),
            Some(_) => Err(ErrorCode::DiskIOFail),
        }
    }

    pub(super) fn fence_pending(&self, epoch: u32) -> SptagResult<()> {
        let prefix = format!("{PENDING}{epoch}/");
        let tickets = self.db.scan_prefix(&prefix, 0, CONTROL_TIMEOUT)?;
        if tickets.is_empty() {
            return Ok(());
        }
        let mut ticket_names = Vec::with_capacity(tickets.len());
        let mut unique_keys = Vec::new();
        let mut seen_keys = std::collections::HashSet::new();
        for (ticket, bytes) in tickets {
            let text = std::str::from_utf8(&bytes).map_err(|_| ErrorCode::DiskIOFail)?;
            let mut any_key = false;
            for key in text.split('\n').filter(|s| !s.is_empty()) {
                any_key = true;
                if !is_valid_posting_record_key(key) {
                    return Err(ErrorCode::DiskIOFail);
                }
                if seen_keys.insert(key.to_string()) {
                    unique_keys.push(key.to_string());
                }
            }
            if !any_key {
                return Err(ErrorCode::DiskIOFail);
            }
            ticket_names.push(ticket);
        }

        for chunk in unique_keys.chunks(1024) {
            let raws = self.db.multi_get_str(chunk, CONTROL_TIMEOUT)?;
            if raws.len() != chunk.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            let mut next_vals = Vec::with_capacity(chunk.len());
            let mut not_exist = Vec::with_capacity(chunk.len());
            let mut prev_vals = Vec::with_capacity(chunk.len());
            for raw in raws {
                let (tag, payload) = decode(raw.as_deref())?;
                next_vals.push(encode(tag, payload));
                not_exist.push(raw.is_none());
                prev_vals.push(raw.unwrap_or_default());
            }
            // A failed comparison means another commit already invalidated the
            // previous generation. Neither tombstones nor cold markers are erased.
            let cas_res = self.db.multi_compare_and_swap(
                chunk,
                &next_vals,
                &not_exist,
                &prev_vals,
                CONTROL_TIMEOUT,
            )?;
            if cas_res.len() != chunk.len() {
                return Err(ErrorCode::DiskIOFail);
            }
        }

        for chunk in ticket_names.chunks(1024) {
            self.db.multi_delete_str(chunk, CONTROL_TIMEOUT)?;
        }
        Ok(())
    }
}

impl LeaseGuardedPostingIO {
    #[inline]
    fn record(&self, head: SizeType) -> String {
        if self.state.unified_sharded {
            fenced_posting_sharded_key(self.state.layer, head)
        } else {
            format!("{DATA}{}/{head}", self.state.layer)
        }
    }

    pub(super) fn read_postings_streaming(
        &self,
        keys: &[SizeType],
        lengths: &mut Vec<Option<usize>>,
        timeout: Duration,
        on_posting: &mut dyn FnMut(usize, &[u8]),
    ) -> SptagResult<f64> {
        if keys.is_empty() {
            lengths.clear();
            return Ok(0.0);
        }
        if self.state.unified_sharded {
            if !self.state.backing.available() {
                return Err(ErrorCode::EmptyDiskIO);
            }
            let t0 = Instant::now();
            let names: Vec<_> = keys.iter().map(|&k| self.record(k)).collect();
            let values = self.state.authority.db.multi_get_str(&names, timeout)?;
            let io_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
            if values.len() != keys.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            lengths.clear();
            lengths.reserve(values.len());
            for (i, val) in values.iter().enumerate() {
                match decode(val.as_deref())? {
                    (LIVE, payload) => {
                        lengths.push(Some(payload.len()));
                        on_posting(i, payload);
                    }
                    _ => lengths.push(None),
                }
            }
            return Ok(io_us);
        }

        let t0 = Instant::now();
        let values = self.read_postings(keys, timeout)?;
        let io_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        lengths.clear();
        lengths.reserve(values.len());
        for (i, opt) in values.iter().enumerate() {
            if let Some(ref bytes) = opt {
                lengths.push(Some(bytes.len()));
                on_posting(i, bytes);
            } else {
                lengths.push(None);
            }
        }
        Ok(io_us)
    }

    pub(super) fn read_postings(
        &self,
        keys: &[SizeType],
        timeout: Duration,
    ) -> SptagResult<Vec<Option<Vec<u8>>>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let names: Vec<_> = keys.iter().map(|&k| self.record(k)).collect();
        if self.state.unified_sharded {
            if !self.state.backing.available() {
                return Err(ErrorCode::EmptyDiskIO);
            }
            let mut values = self.state.authority.db.multi_get_str(&names, timeout)?;
            if values.len() != keys.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            for val in &mut values {
                match decode(val.as_deref())?.0 {
                    LIVE => {
                        val.as_mut().unwrap().drain(..HEADER);
                    }
                    _ => *val = None,
                }
            }
            return Ok(values);
        }
        if keys.len() >= 2 {
            let (values_res, backing_res) = std::thread::scope(|s| {
                let names_ref = &names;
                let h_ctrl = s.spawn(move || self.state.authority.db.multi_get_str(names_ref, timeout));
                let h_base = s.spawn(move || self.state.backing.multi_get(keys, timeout));
                let v = h_ctrl.join().map_err(|_| ErrorCode::DiskIOFail)?;
                let b = h_base.join().map_err(|_| ErrorCode::DiskIOFail);
                Ok::<_, ErrorCode>((v, b))
            })?;
            let mut values = values_res?;
            if values.len() != keys.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            let mut cold = Vec::new();
            for (i, val) in values.iter_mut().enumerate() {
                match decode(val.as_deref())?.0 {
                    COLD => cold.push(i),
                    LIVE => {
                        val.as_mut().unwrap().drain(..HEADER);
                    }
                    _ => *val = None,
                }
            }
            if !cold.is_empty() {
                let mut base = backing_res??;
                if base.len() != keys.len() {
                    return Err(ErrorCode::DiskIOFail);
                }
                for i in cold {
                    values[i] = base[i].take();
                }
            }
            return Ok(values);
        }

        let mut values = self.state.authority.db.multi_get_str(&names, timeout)?;
        if values.len() != keys.len() {
            return Err(ErrorCode::DiskIOFail);
        }
        let mut cold = Vec::new();
        for (i, val) in values.iter_mut().enumerate() {
            match decode(val.as_deref())?.0 {
                COLD => cold.push(i),
                LIVE => {
                    val.as_mut().unwrap().drain(..HEADER);
                }
                _ => *val = None,
            }
        }
        if !cold.is_empty() {
            let ids: Vec<_> = cold.iter().map(|&i| keys[i]).collect();
            let base = self.state.backing.multi_get(&ids, timeout)?;
            if base.len() != cold.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            for (i, v) in cold.into_iter().zip(base) {
                values[i] = v;
            }
        }
        Ok(values)
    }

    pub(super) fn mutate(
        &self,
        head: SizeType,
        expected: Option<Option<&[u8]>>,
        payload: &[u8],
        append: bool,
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        self.guarded_posting_write(&[head], timeout, |budget| {
            let state = &self.state;
            let db = state.authority.db.as_ref();
            let key = self.record(head);
            let raw = db.get_str(&key, budget)?;
            let (tag, bytes) = decode(raw.as_deref())?;
            let current = match tag {
                COLD if state.unified_sharded => None,
                COLD => state.backing.get(head, budget)?.filter(|v| !v.is_empty()),
                LIVE => Some(bytes.to_vec()),
                _ => None,
            };
            let mut result = CasResult {
                swapped: false,
                actual_not_exist: current.is_none(),
                actual_value: current.clone().unwrap_or_default(),
            };
            if expected.is_some_and(|e| e != current.as_deref()) {
                return Ok(result);
            }
            let next = if append {
                if payload.is_empty() || tag == RETIRED {
                    return Err(ErrorCode::KeyConflict);
                }
                let mut combined = current.unwrap_or_default();
                combined.extend_from_slice(payload);
                encode(LIVE, &combined)
            } else if payload.is_empty() {
                encode(RETIRED, &[])
            } else {
                encode(LIVE, payload)
            };
            let ticket = format!("{PENDING}{}/{:032x}", state.epoch, rand::random::<u128>());
            db.put_str(&ticket, key.as_bytes(), budget)?;
            let (r, _) = state.authority.read_with_timeout(budget)?;
            if !r.active || r.epoch != state.epoch || !self.has_write_grant() {
                db.delete_str(&ticket, budget)?;
                return Err(ErrorCode::KeyConflict);
            }
            // Do not erase an ambiguous ticket: the revoker must be able to
            // neutralize a delayed RPC even if its sender has already timed out.
            let cas =
                state
                    .backing
                    .commit_posting(db, head, &key, raw.as_deref(), &next, budget)?;
            if let Err(e) = db.delete_str(&ticket, budget) {
                tracing::warn!(?e, %ticket, "posting ticket retained for handover");
            }
            if !cas.swapped && cas.actual_value != next {
                return Err(ErrorCode::KeyConflict);
            }
            result.swapped = true;
            Ok(result)
        })
    }

    pub(super) fn mutate_batch(
        &self,
        heads: &[SizeType],
        payloads: &[Vec<u8>],
        append: bool,
        dedup_stride: Option<usize>,
        timeout: Duration,
    ) -> SptagResult<Vec<usize>> {
        if heads.len() != payloads.len() || dedup_stride == Some(0) {
            return Err(ErrorCode::Undefined);
        }
        if heads.is_empty() {
            return Ok(Vec::new());
        }
        {
            let mut seen_heads = std::collections::HashSet::with_capacity(heads.len());
            if !heads.iter().all(|&h| seen_heads.insert(h)) {
                if !self.state.owns_all_keys(heads) {
                    return Err(ErrorCode::KeyConflict);
                }
                let mut out = Vec::with_capacity(heads.len());
                for (&h, val) in heads.iter().zip(payloads) {
                    if let Some(stride) = dedup_stride {
                        let cur = KeyValueIO::get(self, h, timeout)?.unwrap_or_default();
                        if cur.len() % stride != 0 || val.len() % stride != 0 {
                            return Err(ErrorCode::DiskIOFail);
                        }
                        let mut seen: std::collections::HashSet<&[u8]> =
                            cur.chunks_exact(stride).collect();
                        let mut delta = Vec::new();
                        for entry in val.chunks_exact(stride) {
                            if seen.insert(entry) {
                                delta.extend_from_slice(entry);
                            }
                        }
                        if delta.is_empty() {
                            out.push(cur.len());
                        } else {
                            let r = self.mutate(h, None, &delta, append, timeout)?;
                            out.push(r.actual_value.len() + delta.len());
                        }
                    } else {
                        let r = self.mutate(h, None, val, append, timeout)?;
                        out.push(if append {
                            r.actual_value.len() + val.len()
                        } else {
                            val.len()
                        });
                    }
                }
                return Ok(out);
            }
        }

        self.guarded_posting_write(heads, timeout, |budget| {
            let state = &self.state;
            let db = state.authority.db.as_ref();
            let names: Vec<String> = heads.iter().map(|&h| self.record(h)).collect();
            let raws = db.multi_get_str(&names, budget)?;
            if raws.len() != heads.len() {
                return Err(ErrorCode::DiskIOFail);
            }

            let mut cold_pos = Vec::new();
            let mut cold_heads = Vec::new();
            let mut tags = Vec::with_capacity(heads.len());
            for (i, raw_opt) in raws.iter().enumerate() {
                let (tag, _) = decode(raw_opt.as_deref())?;
                if tag == COLD && !state.unified_sharded {
                    cold_pos.push(i);
                    cold_heads.push(heads[i]);
                }
                tags.push(tag);
            }

            let mut cold_map = vec![None; heads.len()];
            if !cold_heads.is_empty() {
                let base_vals = state.backing.multi_get(&cold_heads, budget)?;
                if base_vals.len() != cold_heads.len() {
                    return Err(ErrorCode::DiskIOFail);
                }
                for (pos, val) in cold_pos.into_iter().zip(base_vals) {
                    cold_map[pos] = val.filter(|v| !v.is_empty());
                }
            }

            let mut out_sizes = vec![0usize; heads.len()];
            let mut commit_heads = Vec::with_capacity(heads.len());
            let mut commit_names = Vec::with_capacity(heads.len());
            let mut commit_expected = Vec::with_capacity(heads.len());
            let mut commit_next = Vec::with_capacity(heads.len());

            for i in 0..heads.len() {
                let tag = tags[i];
                let current: Option<Vec<u8>> = match tag {
                    COLD => cold_map[i].take(),
                    LIVE => Some(raws[i].as_deref().unwrap()[HEADER..].to_vec()),
                    _ => None,
                };
                let payload = &payloads[i];

                if append {
                    if payload.is_empty() || tag == RETIRED {
                        return Err(ErrorCode::KeyConflict);
                    }
                    let mut combined = current.unwrap_or_default();
                    if let Some(stride) = dedup_stride {
                        if combined.len() % stride != 0 || payload.len() % stride != 0 {
                            return Err(ErrorCode::DiskIOFail);
                        }
                        let mut added = Vec::new();
                        {
                            let mut seen: std::collections::HashSet<&[u8]> =
                                combined.chunks_exact(stride).collect();
                            for entry in payload.chunks_exact(stride) {
                                if seen.insert(entry) {
                                    added.extend_from_slice(entry);
                                }
                            }
                        }
                        if added.is_empty() {
                            out_sizes[i] = combined.len();
                            continue;
                        }
                        combined.extend_from_slice(&added);
                    } else {
                        combined.extend_from_slice(payload);
                    }
                    out_sizes[i] = combined.len();
                    commit_heads.push(heads[i]);
                    commit_names.push(names[i].clone());
                    commit_expected.push(raws[i].clone());
                    commit_next.push(encode(LIVE, &combined));
                } else {
                    out_sizes[i] = payload.len();
                    let next = if payload.is_empty() {
                        encode(RETIRED, &[])
                    } else {
                        encode(LIVE, payload)
                    };
                    commit_heads.push(heads[i]);
                    commit_names.push(names[i].clone());
                    commit_expected.push(raws[i].clone());
                    commit_next.push(next);
                }
            }

            if commit_names.is_empty() {
                return Ok(out_sizes);
            }

            let ticket = format!("{PENDING}{}/{:032x}", state.epoch, rand::random::<u128>());
            let ticket_body = commit_names.join("\n");
            db.put_str(&ticket, ticket_body.as_bytes(), budget)?;

            let (r, _) = state.authority.read_with_timeout(budget)?;
            if !r.active || r.epoch != state.epoch || !self.has_write_grant() {
                db.delete_str(&ticket, budget)?;
                return Err(ErrorCode::KeyConflict);
            }

            // Retain the multi-key ticket if any CAS outcome is unknown.
            let cas_vec = state.backing.commit_postings(
                db,
                &commit_heads,
                &commit_names,
                &commit_expected,
                &commit_next,
                budget,
            )?;
            if let Err(e) = db.delete_str(&ticket, budget) {
                tracing::warn!(?e, %ticket, "posting batch ticket retained for handover");
            }
            if cas_vec.len() != commit_next.len() {
                return Err(ErrorCode::DiskIOFail);
            }
            for (cas, next) in cas_vec.iter().zip(commit_next.iter()) {
                if !cas.swapped && &cas.actual_value != next {
                    return Err(ErrorCode::KeyConflict);
                }
            }
            Ok(out_sizes)
        })
    }
}
