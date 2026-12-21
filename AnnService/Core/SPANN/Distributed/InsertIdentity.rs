//! Idempotent distributed insert VID reservation (`resolve_insert_vids`).
//!
//! Batches existence checks with `multi_get_str`, reserves the entire unresolved
//! strided VID range with a single `vm:0` CAS, and writes compact 16-byte
//! `(vid, digest64, width32)` mappings under `insert/item/<key>`.

use crate::Core::{ErrorCode, KeyValueIO, SizeType, SptagResult};
use std::time::Duration;

const INSERT_ID_TIMEOUT: Duration = Duration::from_secs(60);
const COMPACT_RECORD_BYTES: usize = std::mem::size_of::<SizeType>() + 8 + 4;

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
    if count <= 0 || base < 0 || base >= limit || stride < 1 || worker < 0 || worker >= stride {
        return Err(ErrorCode::Fail);
    }
    let count_u = count as usize;
    if data.len() < count_u.saturating_mul(width) {
        return Err(ErrorCode::LackOfInputs);
    }
    if let Some(ks) = keys {
        if ks.len() < count_u {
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
                return Err(ErrorCode::Fail);
            }
            if out_vid >= base && out_vid < limit {
                return Ok(out_vid);
            }
            return Err(ErrorCode::Fail);
        }
        if val.len() == vid_sz + width {
            if &val[vid_sz..] != row_slice {
                return Err(ErrorCode::Fail);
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
        for k in ks.iter().take(count_u) {
            if k.is_empty() {
                return Err(ErrorCode::Fail);
            }
            item_keys.push(format!("insert/item/{k}"));
        }
        let existing = db.multi_get_str(&item_keys, INSERT_ID_TIMEOUT)?;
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
        return Ok(ids);
    }

    // Reserve all needed VIDs in ONE CAS on `vm:0`.
    let need = unresolved.len() as i64;
    let stride64 = stride as i64;
    let worker64 = worker as i64;
    let base64 = base as i64;
    let limit64 = limit as i64;

    let mut current = db
        .get_str("vm:0", INSERT_ID_TIMEOUT)?
        .ok_or(ErrorCode::KeyNotFound)?;

    let mut next_vid: Option<SizeType> = None;
    for _ in 0..64 {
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
        let cas = db.compare_and_swap("vm:0", &last.to_le_bytes(), false, &current, INSERT_ID_TIMEOUT)?;
        if cas.swapped {
            next_vid = Some((first + pad) as SizeType);
            break;
        }
        if cas.actual_not_exist {
            return Err(ErrorCode::Fail);
        }
        current = cas.actual_value;
    }

    let first_reserved = next_vid.ok_or(ErrorCode::Fail)?;
    for (idx, &row) in unresolved.iter().enumerate() {
        let candidate = first_reserved + (idx as SizeType) * stride;
        ids[row] = candidate;
        if keys.is_none() {
            continue;
        }
        let desired = encode_mapping(candidate, row);
        let cas = db.compare_and_swap(&item_keys[row], &desired, true, &[], INSERT_ID_TIMEOUT)?;
        if !cas.swapped {
            if cas.actual_not_exist {
                return Err(ErrorCode::Fail);
            }
            ids[row] = decode_mapping(&cas.actual_value, row)?;
        }
    }

    Ok(ids)
}

/// Deletes expired idempotent insert receipts matching `insert/item/<namespace_prefix>*` in batches
/// of `batch_size` (e.g., hourly/daily caller batch prefixes such as `"2026-12-05/"`), preventing
/// unbounded growth of `insert/item/*` in long-running production clusters.
/// Returns total number of deleted receipt keys.
pub fn purge_insert_receipts_by_prefix(
    db: &dyn KeyValueIO,
    namespace_prefix: &str,
    batch_size: usize,
) -> SptagResult<usize> {
    let full_prefix = format!("insert/item/{namespace_prefix}");
    let step = batch_size.clamp(1, 4096);
    let mut total_deleted = 0usize;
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
