//! RawKV has no cross-key transactions. Register the expected generation before
//! validating the roster. Once the roster is staged, the controller can invalidate
//! every outstanding compare operand, including an absent key, before activation.
use super::{LeaseGuardedPostingIO, MembershipLease, CONTROL_TIMEOUT};
use crate::Core::{CasResult, ErrorCode, SizeType, SptagResult};
use std::time::Duration;

const PENDING: &str = "membership/v2/pending/";
const DATA: &str = "membership/v2/posting/";
const COLD: u8 = 0;
const LIVE: u8 = 1;
const RETIRED: u8 = 2;
const HEADER: usize = 17;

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
    pub(super) fn fence_pending(&self, epoch: u32) -> SptagResult<()> {
        let prefix = format!("{PENDING}{epoch}/");
        for (ticket, bytes) in self.db.scan_prefix(&prefix, 0, CONTROL_TIMEOUT)? {
            let key = std::str::from_utf8(&bytes).map_err(|_| ErrorCode::DiskIOFail)?;
            if !key.starts_with(DATA) {
                return Err(ErrorCode::DiskIOFail);
            }
            let raw = self.db.get_str(key, CONTROL_TIMEOUT)?;
            let (tag, payload) = decode(raw.as_deref())?;
            // A failed comparison means another commit already invalidated the
            // previous generation. Neither tombstones nor cold markers are erased.
            self.db.compare_and_swap(
                key,
                &encode(tag, payload),
                raw.is_none(),
                raw.as_deref().unwrap_or_default(),
                CONTROL_TIMEOUT,
            )?;
            self.db.delete_str(&ticket, CONTROL_TIMEOUT)?;
        }
        Ok(())
    }
}

impl LeaseGuardedPostingIO {
    fn record(&self, head: SizeType) -> String {
        format!("{DATA}{}/{head}", self.state.layer)
    }

    pub(super) fn read_postings(
        &self,
        keys: &[SizeType],
        timeout: Duration,
    ) -> SptagResult<Vec<Option<Vec<u8>>>> {
        let names: Vec<_> = keys.iter().map(|&k| self.record(k)).collect();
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
}
