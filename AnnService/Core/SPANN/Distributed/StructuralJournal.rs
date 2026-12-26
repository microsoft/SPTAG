//! Head-sharded physical undo/redo journal (`StructuralJournal`) for cross-node
//! `Split` and `Merge` operations (`wal/split/v2/<layer>/<src_head_id>`).
//!
//! Sharded by `src_head_id` (not worker slot index) so that if a worker is
//! evacuated during scale-in, the new ring owner of `src_head_id` automatically
//! discovers and completes or rolls back any interrupted structural job.

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use crate::Core::{KeyValueIO, SizeType};
use std::io::{Cursor, Read};
use std::sync::Arc;
use std::time::Duration;

const JOURNAL_TIMEOUT: Duration = Duration::from_secs(2);
const CLEARED: &[u8; 4] = b"SJC1";

fn cleared_job(bytes: &[u8]) -> Option<u64> {
    let id = u64::from_le_bytes(bytes.strip_prefix(CLEARED)?.try_into().ok()?);
    (id != 0).then_some(id)
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructuralStage {
    Begin = 0,
    LocalDone = 1,
    RemoteDone = 2,
    BothDone = 3,
    RollingBack = 4,
}

impl Default for StructuralStage {
    fn default() -> Self {
        Self::Begin
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SplitWalHeader {
    pub job_id: u64,
    pub src_head_id: SizeType,
    pub local_child_head_id: SizeType,
    pub remote_child_head_id: SizeType,
    pub remote_owner_node_index: i32,
    pub start_timestamp_sec: i64,
    pub stage: StructuralStage,
}

impl SplitWalHeader {
    pub const ENCODED_SIZE: usize =
        8 + std::mem::size_of::<SizeType>() * 3 + 4 + 8 + 1;

    pub fn encode_into(&self, out: &mut Vec<u8>) {
        let _ = out.write_u64::<LittleEndian>(self.job_id);
        out.extend_from_slice(&self.src_head_id.to_le_bytes());
        out.extend_from_slice(&self.local_child_head_id.to_le_bytes());
        out.extend_from_slice(&self.remote_child_head_id.to_le_bytes());
        let _ = out.write_i32::<LittleEndian>(self.remote_owner_node_index);
        let _ = out.write_i64::<LittleEndian>(self.start_timestamp_sec);
        out.push(self.stage as u8);
    }

    pub fn decode_from(cur: &mut Cursor<&[u8]>) -> Option<Self> {
        let job_id = cur.read_u64::<LittleEndian>().ok()?;
        let read_id = |c: &mut Cursor<&[u8]>| -> Option<SizeType> {
            let mut b = [0u8; std::mem::size_of::<SizeType>()];
            c.read_exact(&mut b).ok()?;
            Some(SizeType::from_le_bytes(b))
        };
        let src_head_id = read_id(cur)?;
        let local_child_head_id = read_id(cur)?;
        let remote_child_head_id = read_id(cur)?;
        let remote_owner_node_index = cur.read_i32::<LittleEndian>().ok()?;
        let start_timestamp_sec = cur.read_i64::<LittleEndian>().ok()?;
        let stage = match cur.read_u8().ok()? {
            0 => StructuralStage::Begin,
            1 => StructuralStage::LocalDone,
            2 => StructuralStage::RemoteDone,
            3 => StructuralStage::BothDone,
            4 => StructuralStage::RollingBack,
            _ => return None,
        };
        Some(Self {
            job_id,
            src_head_id,
            local_child_head_id,
            remote_child_head_id,
            remote_owner_node_index,
            start_timestamp_sec,
            stage,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StructuralChild {
    pub id: SizeType,
    pub fresh: bool,
    pub center: Vec<u8>,
    pub bytes: Vec<u8>,
    pub before: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StructuralRecord {
    pub header: SplitWalHeader,
    pub merge: bool,
    pub retired: SizeType,
    pub retired_bytes: Vec<u8>,
    pub children: Vec<StructuralChild>,
}

impl StructuralRecord {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(SplitWalHeader::ENCODED_SIZE + 64 + self.retired_bytes.len());
        self.header.encode_into(&mut out);
        out.extend_from_slice(b"SJ01");
        out.push(u8::from(self.merge));
        out.extend_from_slice(&self.retired.to_le_bytes());
        let write_blob = |dst: &mut Vec<u8>, b: &[u8]| {
            let _ = dst.write_u64::<LittleEndian>(b.len() as u64);
            dst.extend_from_slice(b);
        };
        write_blob(&mut out, &self.retired_bytes);
        out.push(self.children.len() as u8);
        for c in &self.children {
            out.extend_from_slice(&c.id.to_le_bytes());
            out.push(u8::from(c.fresh));
            write_blob(&mut out, &c.center);
            write_blob(&mut out, &c.bytes);
            write_blob(&mut out, &c.before);
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut cur = Cursor::new(bytes);
        let header = SplitWalHeader::decode_from(&mut cur)?;
        let mut magic = [0u8; 4];
        cur.read_exact(&mut magic).ok()?;
        if &magic != b"SJ01" {
            return None;
        }
        if !matches!(header.stage, StructuralStage::Begin | StructuralStage::BothDone | StructuralStage::RollingBack) {
            return None;
        }
        let kind = cur.read_u8().ok()?;
        if kind > 1 {
            return None;
        }
        let merge = kind != 0;
        let mut ret_b = [0u8; std::mem::size_of::<SizeType>()];
        cur.read_exact(&mut ret_b).ok()?;
        let retired = SizeType::from_le_bytes(ret_b);

        let read_blob = |c: &mut Cursor<&[u8]>| -> Option<Vec<u8>> {
            let n = c.read_u64::<LittleEndian>().ok()? as usize;
            let rem = c.get_ref().len().saturating_sub(c.position() as usize);
            if n > rem {
                return None;
            }
            let mut v = vec![0u8; n];
            c.read_exact(&mut v).ok()?;
            Some(v)
        };

        let retired_bytes = read_blob(&mut cur)?;
        if retired_bytes.is_empty() {
            return None;
        }
        let count = cur.read_u8().ok()?;
        if count != if merge { 1 } else { 2 } {
            return None;
        }
        let mut children = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let mut cid_b = [0u8; std::mem::size_of::<SizeType>()];
            cur.read_exact(&mut cid_b).ok()?;
            let id = SizeType::from_le_bytes(cid_b);
            let fresh_u8 = cur.read_u8().ok()?;
            if id < 0 || fresh_u8 > 1 {
                return None;
            }
            let fresh = fresh_u8 != 0;
            let center = read_blob(&mut cur)?;
            let cbytes = read_blob(&mut cur)?;
            let before = read_blob(&mut cur)?;
            if cbytes.is_empty() {
                return None;
            }
            if merge {
                if !center.is_empty() || fresh {
                    return None;
                }
            } else if center.is_empty() || ((fresh || id == header.src_head_id) != before.is_empty()) {
                return None;
            }
            children.push(StructuralChild {
                id,
                fresh,
                center,
                bytes: cbytes,
                before,
            });
        }

        if cur.position() as usize != bytes.len() || header.job_id == 0 || header.src_head_id < 0 {
            return None;
        }
        let valid_shape = if merge {
            retired >= 0
                && retired != children[0].id
                && (header.src_head_id == retired || header.src_head_id == children[0].id)
        } else {
            let expected_ret = if children[0].id == header.src_head_id
                || children[1].id == header.src_head_id
            {
                -1
            } else {
                header.src_head_id
            };
            children[0].id != children[1].id && retired == expected_ret
        };
        if !valid_shape {
            return None;
        }

        Some(Self {
            header,
            merge,
            retired,
            retired_bytes,
            children,
        })
    }
}

pub struct StructuralJournal {
    db: Arc<dyn KeyValueIO>,
    prefix: String,
}

impl StructuralJournal {
    pub fn new(db: Arc<dyn KeyValueIO>, layer: usize) -> Self {
        Self {
            db,
            prefix: format!("wal/split/v2/{layer}/"),
        }
    }

    #[inline]
    pub fn key(&self, source_head_id: SizeType) -> String {
        format!("{}{}", self.prefix, source_head_id)
    }

    /// Job IDs must increase per source, so a delayed CAS cannot match a
    /// byte-identical re-creation of a previously cleared record.
    pub fn create(&self, record: &StructuralRecord) -> bool {
        let Ok(old) = self.db.get_str(&self.key(record.header.src_head_id), JOURNAL_TIMEOUT) else {
            return false;
        };
        self.create_from(record, old.as_deref())
    }

    /// A new owner may have a lower node-local operation counter. Advance it
    /// past this source's durable floor before deriving any topology event IDs.
    pub fn create_next(&self, record: &mut StructuralRecord) -> bool {
        let Ok(old) = self.db.get_str(&self.key(record.header.src_head_id), JOURNAL_TIMEOUT) else {
            return false;
        };
        if let Some(last) = old.as_deref().and_then(cleared_job) {
            let Some(next) = last.checked_add(1) else {
                return false;
            };
            record.header.job_id = record.header.job_id.max(next);
        }
        self.create_from(record, old.as_deref())
    }

    fn create_from(&self, record: &StructuralRecord, old: Option<&[u8]>) -> bool {
        if record.header.job_id == 0 || record.header.stage != StructuralStage::Begin {
            return false;
        }
        match old {
            None => self.swap(record, &[], true),
            Some(bytes) => match cleared_job(bytes) {
                Some(last) if record.header.job_id > last => self.swap(record, bytes, false),
                Some(_) => false,
                None => bytes == record.encode(),
            },
        }
    }

    pub fn decide(&self, record: &mut StructuralRecord) -> bool {
        if record.header.stage != StructuralStage::Begin {
            return false;
        }
        let mut decided = record.clone();
        decided.header.stage = StructuralStage::BothDone;
        if !self.swap(&decided, &record.encode(), false) {
            return false;
        }
        *record = decided;
        true
    }

    pub fn update(&self, record: &StructuralRecord, previous: &[u8]) -> bool {
        let Some(old) = SplitWalHeader::decode_from(&mut Cursor::new(previous)) else {
            return false;
        };
        if old.job_id != record.header.job_id
            || old.src_head_id != record.header.src_head_id
            || old.stage != StructuralStage::Begin
            || record.header.stage != StructuralStage::Begin
        {
            return false;
        }
        self.swap(record, previous, false)
    }

    pub fn read(&self, source: SizeType) -> Option<Vec<u8>> {
        self.db
            .get_str(&self.key(source), JOURNAL_TIMEOUT)
            .ok()
            .flatten()
            .filter(|bytes| cleared_job(bytes).is_none())
    }

    pub fn list(&self) -> Option<Vec<(String, Vec<u8>)>> {
        let mut rows = self.db.scan_prefix(&self.prefix, 0, JOURNAL_TIMEOUT).ok()?;
        rows.retain(|(_, bytes)| cleared_job(bytes).is_none());
        Some(rows)
    }

    pub fn clear(&self, record: &StructuralRecord) -> bool {
        if record.header.job_id == 0 {
            return false;
        }
        let mut tombstone = CLEARED.to_vec();
        tombstone.extend_from_slice(&record.header.job_id.to_le_bytes());
        let Ok(cas) = self.db.compare_and_swap(
            &self.key(record.header.src_head_id),
            &tombstone,
            false,
            &record.encode(),
            JOURNAL_TIMEOUT,
        ) else {
            return false;
        };
        cas.swapped || (!cas.actual_not_exist && cas.actual_value == tombstone)
    }

    /// Completes or rolls back `record` while source, loser, and child locks are held.
    ///
    /// - `read_fn(id)` -> `Some(Some(bytes))` if present, `Some(None)` if missing, `None` on IO error.
    /// - `put_fn(id, expected, next)` -> `true` on success.
    /// - `remove_fn(id, expected)` -> `true` on success.
    /// - `publish_fn(id, center)` -> `true` on success (`center.is_empty()` = delete head).
    pub fn finish<ReadFn, PutFn, RemoveFn, PublishFn>(
        &self,
        r: &StructuralRecord,
        mut read_fn: ReadFn,
        mut put_fn: PutFn,
        mut remove_fn: RemoveFn,
        mut publish_fn: PublishFn,
    ) -> bool
    where
        ReadFn: FnMut(SizeType) -> Option<Option<Vec<u8>>>,
        PutFn: FnMut(SizeType, &[u8], &[u8]) -> bool,
        RemoveFn: FnMut(SizeType, &[u8]) -> bool,
        PublishFn: FnMut(SizeType, &[u8]) -> bool,
    {
        // A timed-out decide RPC can still arrive. Win the same CAS before undoing
        // any child, so a late decision cannot commit an already rolled-back job.
        let mut rollback;
        let r = if r.header.stage == StructuralStage::Begin {
            rollback = r.clone();
            rollback.header.stage = StructuralStage::RollingBack;
            if !self.swap(&rollback, &r.encode(), false) {
                return false;
            }
            &rollback
        } else {
            if self.read(r.header.src_head_id) != Some(r.encode()) {
                return false;
            }
            r
        };
        if r.header.stage == StructuralStage::RollingBack && !r.merge {
            let Some(Some(source)) = read_fn(r.header.src_head_id) else {
                return false;
            };
            if !source.starts_with(&r.retired_bytes) {
                let mut restored = false;
                for c in &r.children {
                    if c.id == r.header.src_head_id && source == c.bytes {
                        restored = put_fn(c.id, &c.bytes, &r.retired_bytes);
                    }
                }
                if !restored {
                    return false;
                }
            }
            for c in &r.children {
                if c.fresh {
                    if !remove_fn(c.id, &c.bytes) || !publish_fn(c.id, &[]) {
                        return false;
                    }
                } else if c.id != r.header.src_head_id {
                    let Some(Some(current)) = read_fn(c.id) else {
                        return false;
                    };
                    if current != c.before
                        && (current != c.bytes || !put_fn(c.id, &c.bytes, &c.before))
                    {
                        return false;
                    }
                }
            }
        } else if r.header.stage == StructuralStage::BothDone {
            if r.retired >= 0 {
                let Some(cur_opt) = read_fn(r.retired) else {
                    return false;
                };
                if let Some(ref cur) = cur_opt {
                    if cur != &r.retired_bytes {
                        return false;
                    }
                }
            }
            let retained_source = |c: &StructuralChild| !r.merge && c.id == r.header.src_head_id;
            for c in r.children.iter().filter(|c| !retained_source(c)) {
                let Some(Some(current)) = read_fn(c.id) else {
                    return false;
                };
                if current.is_empty() || !current.starts_with(&c.bytes) {
                    return false;
                }
                if !r.merge && !publish_fn(c.id, &c.center) {
                    return false;
                }
            }
            for c in r.children.iter().filter(|c| retained_source(c)) {
                let Some(Some(current)) = read_fn(c.id) else {
                    return false;
                };
                if let Some(delta) = current.strip_prefix(&r.retired_bytes[..]) {
                    let mut compacted = c.bytes.clone();
                    compacted.extend_from_slice(delta);
                    if !put_fn(c.id, &current, &compacted) {
                        return false;
                    }
                } else if !current.starts_with(&c.bytes) {
                    return false;
                }
            }
            if r.retired >= 0
                && (!publish_fn(r.retired, &[]) || !remove_fn(r.retired, &r.retired_bytes))
            {
                return false;
            }
        }

        self.clear(r)
    }

    fn swap(&self, record: &StructuralRecord, old: &[u8], missing: bool) -> bool {
        let next = record.encode();
        let Ok(cas) = self.db.compare_and_swap(
            &self.key(record.header.src_head_id),
            &next,
            missing,
            old,
            JOURNAL_TIMEOUT,
        ) else {
            return false;
        };
        cas.swapped || (!cas.actual_not_exist && cas.actual_value == next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Core::SPANN::MemoryKV;

    #[test]
    fn stale_cleanup_cannot_clear_a_decision_or_a_new_incarnation() {
        let db = Arc::new(MemoryKV::new());
        let journal = StructuralJournal::new(db.clone(), 0);
        let begin = StructuralRecord {
            header: SplitWalHeader {
                job_id: 17,
                src_head_id: 3,
                ..SplitWalHeader::default()
            },
            merge: true,
            retired: 4,
            retired_bytes: vec![2],
            children: vec![StructuralChild {
                id: 3,
                bytes: vec![1, 2],
                ..StructuralChild::default()
            }],
        };
        assert!(journal.create(&begin));
        let mut decided = begin.clone();
        assert!(journal.decide(&mut decided));
        assert!(!journal.clear(&begin));
        assert!(journal.clear(&decided));
        assert!(journal.clear(&decided));
        assert!(journal.read(3).is_none());
        assert!(journal.list().unwrap().is_empty());

        let successor = StructuralJournal::new(db, 0);
        assert!(!successor.create(&begin));
        let mut next = begin.clone();
        next.header.job_id = 1;
        assert!(successor.create_next(&mut next));
        assert!(next.header.job_id > begin.header.job_id);
        assert!(!journal.clear(&begin));
        assert!(!journal.clear(&decided));
        assert_eq!(successor.read(3), Some(next.encode()));
    }
}
