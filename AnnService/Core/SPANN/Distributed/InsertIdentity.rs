//! Idempotent distributed insert VID reservation (`resolve_insert_vids`).
//!
//! Batches existence checks with `multi_get_str`, reserves the entire unresolved
//! strided VID range with a single `vm:0` CAS, and writes compact 16-byte
//! `(vid, digest64, width32)` mappings under `insert/item/<key>`. HTTP request
//! receipts in `insert/request/<id>` bind the entire batch before allocation.

use crate::Core::{ErrorCode, KeyValueIO, SizeType, SptagResult, VectorValueType};
use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::thread;
use std::time::Duration;

const INSERT_ID_TIMEOUT: Duration = Duration::from_secs(60);
const COMPACT_RECORD_BYTES: usize = std::mem::size_of::<SizeType>() + 8 + 4;
const MAX_VM_CAS_ATTEMPTS: usize = 256;

struct CoalescedWaiter {
    id: u64,
    need: i64,
    result: Option<SptagResult<(SizeType, SizeType)>>,
}

#[derive(Default)]
struct CoalescerState {
    leader_active: bool,
    next_id: u64,
    queue: Vec<CoalescedWaiter>,
    cached_next: SizeType,
    cached_end: SizeType,
    last_vm_raw: Option<[u8; std::mem::size_of::<SizeType>()]>,
}

/// Coalesces concurrent same-worker `vm:0` reservations into one batched CAS,
/// and supports pre-reserving contiguous VID blocks (`min_block_size`) at large
/// cluster scales (e.g. 1,000 workers) to cut `vm:0` CAS contention by orders of magnitude.
pub struct VmReservationCoalescer {
    mu: Mutex<CoalescerState>,
    cv: Condvar,
    min_block_size: std::sync::atomic::AtomicI64,
}

impl Default for VmReservationCoalescer {
    fn default() -> Self {
        Self::new()
    }
}

fn reserve_strided_range(
    db: &dyn KeyValueIO,
    base: SizeType,
    limit: SizeType,
    need: i64,
    stride: SizeType,
    worker: SizeType,
) -> SptagResult<(SizeType, SizeType)> {
    reserve_strided_range_with_hint(db, base, limit, need, stride, worker, None).map(|(f, l, _)| (f, l))
}

fn reserve_strided_range_with_hint(
    db: &dyn KeyValueIO,
    base: SizeType,
    limit: SizeType,
    need: i64,
    stride: SizeType,
    worker: SizeType,
    hint_raw: Option<[u8; std::mem::size_of::<SizeType>()]>,
) -> SptagResult<(SizeType, SizeType, usize)> {
    let stride64 = stride as i64;
    let worker64 = worker as i64;
    let base64 = base as i64;
    let limit64 = limit as i64;

    let mut current: Vec<u8> = match hint_raw {
        Some(hb) => {
            let hi = SizeType::from_le_bytes(hb) as i64;
            if hi >= base64 - 1 && hi < limit64 - 1 {
                hb.to_vec()
            } else {
                db.get_str("vm:0", INSERT_ID_TIMEOUT)
                    .map_err(receipt_io_error)?
                    .ok_or(ErrorCode::KeyNotFound)?
            }
        }
        None => db
            .get_str("vm:0", INSERT_ID_TIMEOUT)
            .map_err(receipt_io_error)?
            .ok_or(ErrorCode::KeyNotFound)?,
    };

    for attempt in 0..MAX_VM_CAS_ATTEMPTS {
        if current.len() != std::mem::size_of::<SizeType>() {
            return Err(ErrorCode::Fail);
        }
        let mut hb = [0u8; std::mem::size_of::<SizeType>()];
        hb.copy_from_slice(&current);
        let hi = SizeType::from_le_bytes(hb) as i64;
        if hi < base64 - 1 || hi >= limit64 - 1 {
            return Err(ErrorCode::Fail);
        }
        let first = hi + 1;
        let pad = (worker64 + stride64 - ((first - base64).rem_euclid(stride64))) % stride64;
        if pad >= limit64 - first || (need - 1) > (limit64 - 1 - first - pad) / stride64 {
            return Err(ErrorCode::KeyOverFlow);
        }
        let last = (first + pad + (need - 1) * stride64) as SizeType;
        let cas = db
            .compare_and_swap("vm:0", &last.to_le_bytes(), false, &current, INSERT_ID_TIMEOUT)
            .map_err(receipt_io_error)?;
        if cas.swapped {
            return Ok(((first + pad) as SizeType, last, attempt));
        }
        if cas.actual_not_exist {
            return Err(ErrorCode::Fail);
        }
        current = cas.actual_value;
        if attempt >= 2 {
            thread::sleep(Duration::from_micros((50 * (attempt as u64)).min(400)));
        }
    }
    Err(ErrorCode::Fail)
}

impl VmReservationCoalescer {
    pub fn new() -> Self {
        Self::with_block_size(0)
    }

    pub fn with_block_size(min_block_size: SizeType) -> Self {
        Self {
            mu: Mutex::new(CoalescerState {
                cached_next: 0,
                cached_end: -1,
                ..CoalescerState::default()
            }),
            cv: Condvar::new(),
            min_block_size: std::sync::atomic::AtomicI64::new(min_block_size.max(0) as i64),
        }
    }

    pub fn set_min_block_size(&self, min_block_size: SizeType) {
        self.min_block_size
            .store(min_block_size.max(0) as i64, std::sync::atomic::Ordering::Release);
    }

    pub fn clear_cached_block(&self) {
        let mut st = self.mu.lock();
        st.cached_next = 0;
        st.cached_end = -1;
        st.last_vm_raw = None;
    }

    fn reserve_contiguous(
        &self,
        db: &dyn KeyValueIO,
        base: SizeType,
        limit: SizeType,
        need: i64,
    ) -> SptagResult<(SizeType, SizeType)> {
        let mut st = self.mu.lock();
        if st.cached_next >= base
            && st.cached_end < limit
            && (st.cached_end as i64) - (st.cached_next as i64) + 1 >= need
        {
            let first = st.cached_next;
            st.cached_next = (first as i64 + need) as SizeType;
            return Ok((first, st.cached_end));
        }

        let my_id = st.next_id;
        st.next_id = st.next_id.wrapping_add(1);
        st.queue.push(CoalescedWaiter {
            id: my_id,
            need,
            result: None,
        });

        loop {
            if let Some(pos) = st.queue.iter().position(|w| w.id == my_id) {
                if st.queue[pos].result.is_some() {
                    return st.queue.swap_remove(pos).result.unwrap();
                }
            }
            if st.leader_active {
                self.cv.wait(&mut st);
                continue;
            }

            let cap = (limit as i64).saturating_sub(base as i64).max(1);
            let mut batch: Vec<(u64, i64)> = Vec::with_capacity(st.queue.len());
            let mut total_need = 0i64;
            for w in &st.queue {
                if w.result.is_none() {
                    if !batch.is_empty() && total_need.saturating_add(w.need) > cap {
                        break;
                    }
                    total_need = total_need.saturating_add(w.need);
                    batch.push((w.id, w.need));
                }
            }

            if st.cached_next >= base
                && st.cached_end < limit
                && (st.cached_end as i64) - (st.cached_next as i64) + 1 >= total_need
            {
                let mut cur_first = st.cached_next;
                let block_end = st.cached_end;
                for (wid, wneed) in batch {
                    if let Some(w) = st.queue.iter_mut().find(|x| x.id == wid) {
                        w.result = Some(Ok((cur_first, block_end)));
                    }
                    cur_first = (cur_first as i64 + wneed) as SizeType;
                }
                st.cached_next = cur_first;
                self.cv.notify_all();
                continue;
            }

            st.cached_next = 0;
            st.cached_end = -1;
            st.leader_active = true;
            let hint_raw = st.last_vm_raw;
            let min_blk = self
                .min_block_size
                .load(std::sync::atomic::Ordering::Acquire);
            let mut alloc_need = total_need;
            if min_blk > alloc_need {
                let floor = hint_raw
                    .map(|hb| (SizeType::from_le_bytes(hb) as i64 + 1).max(base as i64))
                    .unwrap_or(base as i64);
                let avail = (limit as i64).saturating_sub(floor);
                if avail >= total_need {
                    alloc_need = min_blk.min(avail).max(total_need);
                }
            }
            drop(st);

            struct LeaderReset<'a>(&'a VmReservationCoalescer, bool);
            impl Drop for LeaderReset<'_> {
                fn drop(&mut self) {
                    if self.1 {
                        let mut g = self.0.mu.lock();
                        g.leader_active = false;
                        self.0.cv.notify_all();
                    }
                }
            }
            let mut guard = LeaderReset(self, true);
            let mut rpc_res =
                reserve_strided_range_with_hint(db, base, limit, alloc_need, 1, 0, hint_raw);
            if matches!(rpc_res, Err(ErrorCode::KeyOverFlow)) && alloc_need > total_need {
                rpc_res =
                    reserve_strided_range_with_hint(db, base, limit, total_need, 1, 0, None);
            }

            st = self.mu.lock();
            match rpc_res {
                Ok((mut cur_first, last_vid, _retries)) => {
                    st.last_vm_raw = Some(last_vid.to_le_bytes());
                    for (wid, wneed) in batch {
                        if let Some(w) = st.queue.iter_mut().find(|x| x.id == wid) {
                            w.result = Some(Ok((cur_first, last_vid)));
                        }
                        cur_first = (cur_first as i64 + wneed) as SizeType;
                    }
                    if (cur_first as i64) <= (last_vid as i64) {
                        st.cached_next = cur_first;
                        st.cached_end = last_vid;
                    }
                }
                Err(e) => {
                    st.last_vm_raw = None;
                    for (wid, _) in batch {
                        if let Some(w) = st.queue.iter_mut().find(|x| x.id == wid) {
                            w.result = Some(Err(e));
                        }
                    }
                }
            }
            st.leader_active = false;
            guard.1 = false;
            self.cv.notify_all();
        }
    }
}

#[derive(Serialize, Deserialize, PartialEq)]
struct RequestIdentity {
    count: usize,
    dimension: usize,
    value_type: u8,
    digest: [u8; 32],
}

#[derive(Serialize, Deserialize)]
struct RequestReceipt {
    identity: RequestIdentity,
    vids: Option<Vec<SizeType>>,
}

fn receipt_io_error(err: ErrorCode) -> ErrorCode {
    match err {
        ErrorCode::Fail | ErrorCode::EmptyDiskIO => ErrorCode::DiskIOFail,
        other => other,
    }
}

/// A pending receipt allows interrupted delivery to resume using the same item
/// keys. Only a successful delivery can CAS it to a replayable VID response.
pub(crate) fn with_insert_request(
    db: &dyn KeyValueIO,
    request_id: &str,
    vectors: &[Vec<f32>],
    value_type: VectorValueType,
    apply: impl FnOnce(&[String]) -> SptagResult<Vec<SizeType>>,
) -> SptagResult<Vec<SizeType>> {
    let dimension = vectors.first().ok_or(ErrorCode::EmptyData)?.len();
    let mut hash = Sha256::new();
    for row in vectors {
        if row.len() != dimension {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        // Hash the client values before integer conversion/normalization.
        #[cfg(target_endian = "little")]
        hash.update(bytemuck::cast_slice::<f32, u8>(row));
        #[cfg(target_endian = "big")]
        for value in row {
            hash.update(value.to_le_bytes());
        }
    }
    with_insert_request_digest(
        db,
        request_id,
        vectors.len(),
        dimension,
        value_type,
        hash.finalize().into(),
        apply,
    )
}

pub(crate) fn with_insert_request_flat(
    db: &dyn KeyValueIO,
    request_id: &str,
    flat_f32: &[f32],
    count: usize,
    dimension: usize,
    value_type: VectorValueType,
    apply: impl FnOnce(&[String]) -> SptagResult<Vec<SizeType>>,
) -> SptagResult<Vec<SizeType>> {
    if count == 0 {
        return Err(ErrorCode::EmptyData);
    }
    if dimension == 0 || count.checked_mul(dimension) != Some(flat_f32.len()) {
        return Err(ErrorCode::DimensionSizeMismatch);
    }
    let mut hash = Sha256::new();
    #[cfg(target_endian = "little")]
    hash.update(bytemuck::cast_slice::<f32, u8>(flat_f32));
    #[cfg(target_endian = "big")]
    for value in flat_f32 {
        hash.update(value.to_le_bytes());
    }
    with_insert_request_digest(
        db,
        request_id,
        count,
        dimension,
        value_type,
        hash.finalize().into(),
        apply,
    )
}

fn with_insert_request_digest(
    db: &dyn KeyValueIO,
    request_id: &str,
    count: usize,
    dimension: usize,
    value_type: VectorValueType,
    digest: [u8; 32],
    apply: impl FnOnce(&[String]) -> SptagResult<Vec<SizeType>>,
) -> SptagResult<Vec<SizeType>> {
    let mut receipt = RequestReceipt {
        identity: RequestIdentity {
            count,
            dimension,
            value_type: value_type as u8,
            digest,
        },
        vids: None,
    };
    let key = format!("insert/request/{request_id}");
    let pending = serde_json::to_vec(&receipt).map_err(|_| ErrorCode::Fail)?;
    let cas = db
        .compare_and_swap(&key, &pending, true, &[], INSERT_ID_TIMEOUT)
        .map_err(receipt_io_error)?;
    let valid_vids = |vids: &[SizeType]| {
        let mut seen = HashSet::with_capacity(vids.len());
        vids.len() == count && vids.iter().all(|&vid| vid >= 0 && seen.insert(vid))
    };
    if !cas.swapped {
        if cas.actual_not_exist {
            return Err(ErrorCode::DiskIOFail);
        }
        let stored: RequestReceipt =
            serde_json::from_slice(&cas.actual_value).map_err(|_| ErrorCode::DiskIOFail)?;
        if stored.identity != receipt.identity {
            return Err(ErrorCode::IdempotencyConflict);
        }
        if let Some(vids) = stored.vids {
            if !valid_vids(&vids) {
                return Err(ErrorCode::DiskIOFail);
            }
            return Ok(vids);
        }
    }

    // NUL is reserved in the external key space; caller item keys cannot alias these.
    let keys: Vec<_> = (0..count)
        .map(|i| format!("{request_id}\0{i}"))
        .collect();
    let vids = apply(&keys)?;
    if !valid_vids(&vids) {
        return Err(ErrorCode::Fail);
    }
    receipt.vids = Some(vids);
    let committed = serde_json::to_vec(&receipt).map_err(|_| ErrorCode::Fail)?;
    let cas = db
        .compare_and_swap(&key, &committed, false, &pending, INSERT_ID_TIMEOUT)
        .map_err(receipt_io_error)?;
    if !cas.swapped && (cas.actual_not_exist || cas.actual_value != committed) {
        return Err(ErrorCode::DiskIOFail);
    }
    receipt.vids.ok_or(ErrorCode::Fail)
}

#[inline]
pub fn insert_payload_digest(bytes: &[u8]) -> u64 {
    let crc = crc32fast::hash(bytes) as u64;
    let mut fnv: u64 = 14_695_981_039_346_656_037;
    for &b in bytes {
        fnv ^= b as u64;
        fnv = fnv.wrapping_mul(1_099_511_628_211);
    }
    (crc << 32) ^ fnv
}

pub fn resolve_insert_vids(
    db: &dyn KeyValueIO,
    base: SizeType,
    limit: SizeType,
    count: SizeType,
    keys: Option<&[String]>,
    data: &[u8],
    width: usize,
    stride: SizeType,
    worker: SizeType,
) -> SptagResult<Vec<SizeType>> {
    resolve_insert_vids_with_coalescer(
        db, base, limit, count, keys, data, width, stride, worker, None,
    )
    .map(|(ids, _)| ids)
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_insert_vids_with_coalescer(
    db: &dyn KeyValueIO,
    base: SizeType,
    limit: SizeType,
    count: SizeType,
    keys: Option<&[String]>,
    data: &[u8],
    width: usize,
    stride: SizeType,
    worker: SizeType,
    coalescer: Option<&VmReservationCoalescer>,
) -> SptagResult<(Vec<SizeType>, Option<SizeType>)> {
    if count <= 0 || base < 0 || base >= limit || stride < 1 || worker < 0 || worker >= stride {
        return Err(ErrorCode::Fail);
    }
    let count_u = count as usize;
    if data.len() < count_u.saturating_mul(width) {
        return Err(ErrorCode::LackOfInputs);
    }
    if let Some(ks) = keys {
        if ks.len() != count_u {
            return Err(ErrorCode::LackOfInputs);
        }
    }

    let mut ids = vec![-1 as SizeType; count_u];
    let width32 = width as u32;

    let encode_mapping = |vid: SizeType, row_idx: usize| -> Vec<u8> {
        let row_slice = &data[row_idx * width..(row_idx + 1) * width];
        let digest = insert_payload_digest(row_slice);
        let mut out = Vec::with_capacity(COMPACT_RECORD_BYTES);
        out.extend_from_slice(&vid.to_le_bytes());
        out.extend_from_slice(&digest.to_le_bytes());
        out.extend_from_slice(&width32.to_le_bytes());
        out
    };

    let decode_mapping = |val: &[u8], row_idx: usize| -> SptagResult<SizeType> {
        let row_slice = &data[row_idx * width..(row_idx + 1) * width];
        let vid_sz = std::mem::size_of::<SizeType>();
        if val.len() == COMPACT_RECORD_BYTES {
            let mut vb = [0u8; std::mem::size_of::<SizeType>()];
            vb.copy_from_slice(&val[..vid_sz]);
            let out_vid = SizeType::from_le_bytes(vb);
            let mut dbuf = [0u8; 8];
            dbuf.copy_from_slice(&val[vid_sz..vid_sz + 8]);
            let stored_digest = u64::from_le_bytes(dbuf);
            let mut wbuf = [0u8; 4];
            wbuf.copy_from_slice(&val[vid_sz + 8..vid_sz + 12]);
            let stored_width = u32::from_le_bytes(wbuf);
            if stored_width != width32 || stored_digest != insert_payload_digest(row_slice) {
                return Err(ErrorCode::IdempotencyConflict);
            }
            if out_vid >= base && out_vid < limit {
                return Ok(out_vid);
            }
            return Err(ErrorCode::Fail);
        }
        if val.len() == vid_sz + width {
            if &val[vid_sz..] != row_slice {
                return Err(ErrorCode::IdempotencyConflict);
            }
            let mut vb = [0u8; std::mem::size_of::<SizeType>()];
            vb.copy_from_slice(&val[..vid_sz]);
            let out_vid = SizeType::from_le_bytes(vb);
            if out_vid >= base && out_vid < limit {
                return Ok(out_vid);
            }
        }
        Err(ErrorCode::Fail)
    };

    let mut item_keys = Vec::new();
    let mut unresolved = Vec::with_capacity(count_u);

    if let Some(ks) = keys {
        item_keys.reserve(count_u);
        let mut seen = HashSet::with_capacity(count_u);
        for k in ks {
            if k.is_empty() || !seen.insert(k) {
                return Err(ErrorCode::LackOfInputs);
            }
            item_keys.push(format!("insert/item/{k}"));
        }
        let existing = db
            .multi_get_str(&item_keys, INSERT_ID_TIMEOUT)
            .map_err(receipt_io_error)?;
        if existing.len() != count_u {
            return Err(ErrorCode::Fail);
        }
        for (i, opt_v) in existing.into_iter().enumerate() {
            if let Some(val) = opt_v {
                ids[i] = decode_mapping(&val, i)?;
            } else {
                unresolved.push(i);
            }
        }
    } else {
        unresolved.extend(0..count_u);
    }

    if unresolved.is_empty() {
        return Ok((ids, None));
    }

    // Reserve all needed VIDs via coalesced or single `vm:0` CAS.
    let need = unresolved.len() as i64;
    let (first_reserved, observed_last) = match coalescer.filter(|_| stride == 1 && worker == 0) {
        Some(c) => c.reserve_contiguous(db, base, limit, need)?,
        None => reserve_strided_range(db, base, limit, need, stride, worker)?,
    };

    if keys.is_some() {
        let mut cas_keys = Vec::with_capacity(unresolved.len());
        let mut cas_vals = Vec::with_capacity(unresolved.len());
        for (idx, &row) in unresolved.iter().enumerate() {
            let candidate = first_reserved + (idx as SizeType) * stride;
            ids[row] = candidate;
            cas_keys.push(item_keys[row].clone());
            cas_vals.push(encode_mapping(candidate, row));
        }
        let not_exist = vec![true; unresolved.len()];
        let empty_prev = vec![Vec::new(); unresolved.len()];
        let cas_results = db
            .multi_compare_and_swap(
                &cas_keys,
                &cas_vals,
                &not_exist,
                &empty_prev,
                INSERT_ID_TIMEOUT,
            )
            .map_err(receipt_io_error)?;
        if cas_results.len() != unresolved.len() {
            return Err(ErrorCode::Fail);
        }
        for (&row, cas) in unresolved.iter().zip(cas_results) {
            if !cas.swapped {
                if cas.actual_not_exist {
                    return Err(ErrorCode::Fail);
                }
                ids[row] = decode_mapping(&cas.actual_value, row)?;
            }
        }
    } else {
        for (idx, &row) in unresolved.iter().enumerate() {
            ids[row] = first_reserved + (idx as SizeType) * stride;
        }
    }

    Ok((ids, Some(observed_last)))
}

/// Deletes expired item and request receipts matching the same caller prefix.
/// Only purge namespaces outside the retry window, with no in-flight writes.
/// Returns total number of deleted receipt keys.
pub fn purge_insert_receipts_by_prefix(
    db: &dyn KeyValueIO,
    namespace_prefix: &str,
    batch_size: usize,
) -> SptagResult<usize> {
    let step = batch_size.clamp(1, 4096);
    let mut total_deleted = 0usize;
    for family in ["item", "request"] {
        let full_prefix = format!("insert/{family}/{namespace_prefix}");
        loop {
            let kvs = db.scan_prefix(&full_prefix, step, INSERT_ID_TIMEOUT)?;
            if kvs.is_empty() {
                break;
            }
            let count = kvs.len();
            let keys: Vec<String> = kvs.into_iter().map(|(k, _)| k).collect();
            db.multi_delete_str(&keys, INSERT_ID_TIMEOUT)?;
            total_deleted += count;
            if count < step {
                break;
            }
        }
    }
    Ok(total_deleted)
}

/// Deletes an explicit slice of caller `item_keys` from `insert/item/<key>`.
pub fn delete_insert_receipts(db: &dyn KeyValueIO, item_keys: &[String]) -> SptagResult<usize> {
    if item_keys.is_empty() {
        return Ok(0);
    }
    let mut count = 0usize;
    for chunk in item_keys.chunks(1024) {
        let full_keys: Vec<String> = chunk
            .iter()
            .filter(|k| !k.is_empty())
            .map(|k| format!("insert/item/{k}"))
            .collect();
        if !full_keys.is_empty() {
            db.multi_delete_str(&full_keys, INSERT_ID_TIMEOUT)?;
            count += full_keys.len();
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Core::SPANN::MemoryKV;

    #[test]
    fn request_identity_survives_interrupted_delivery_and_lost_ack() {
        let db = MemoryKV::new();
        db.put_str("vm:0", &(9 as SizeType).to_le_bytes(), INSERT_ID_TIMEOUT)
            .unwrap();
        let batch = vec![vec![1.1], vec![2.2]];
        let kind = VectorValueType::Int8;
        let reserve = |keys: &[String], worker| {
            resolve_insert_vids(&db, 10, 100, 2, Some(keys), &[1, 2], 1, 2, worker)
        };
        let interrupted = with_insert_request(&db, "day/r", &batch, kind, |keys| {
            assert_eq!(reserve(keys, 0)?, [10, 12]);
            Err(ErrorCode::DiskIOFail)
        });
        assert_eq!(interrupted, Err(ErrorCode::DiskIOFail));

        for changed in [
            vec![vec![1.1]],
            vec![vec![1.1], vec![2.2], vec![3.3]],
            vec![vec![1.1], vec![2.3]],
            vec![vec![1.1, 2.2]],
        ] {
            let result = with_insert_request(&db, "day/r", &changed, kind, |_| panic!("allocated"));
            assert_eq!(result, Err(ErrorCode::IdempotencyConflict));
        }
        let retry = with_insert_request(&db, "day/r", &batch, kind, |keys| reserve(keys, 1));
        assert_eq!(retry, Ok(vec![10, 12]));
        let replay = with_insert_request(&db, "day/r", &batch, kind, |_| panic!("redelivered"));
        assert_eq!(replay, retry);
        let conflict = with_insert_request(&db, "day/r", &batch[..1], kind, |_| panic!("allocated"));
        assert_eq!(conflict, Err(ErrorCode::IdempotencyConflict));
        assert_eq!(purge_insert_receipts_by_prefix(&db, "day/", 1), Ok(3));
    }
}
