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

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructuralStage {
    Begin = 0,
    LocalDone = 1,
    RemoteDone = 2,
    BothDone = 3,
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
        if header.stage != StructuralStage::Begin && header.stage != StructuralStage::BothDone {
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

    pub fn create(&self, record: &StructuralRecord) -> bool {
        self.swap(record, &[], true)
    }

    pub fn decide(&self, record: &mut StructuralRecord) -> bool {
        let old = record.encode();
        record.header.stage = StructuralStage::BothDone;
        self.swap(record, &old, false)
    }

    pub fn update(&self, record: &StructuralRecord, previous: &[u8]) -> bool {
        self.swap(record, previous, false)
    }

    pub fn read(&self, source: SizeType) -> Option<Vec<u8>> {
        self.db.get_str(&self.key(source), JOURNAL_TIMEOUT).ok().flatten()
    }

    pub fn list(&self) -> Option<Vec<(String, Vec<u8>)>> {
        self.db.scan_prefix(&self.prefix, 0, JOURNAL_TIMEOUT).ok()
    }

    pub fn clear(&self, record: &StructuralRecord) -> bool {
        self.db
            .multi_delete_str(&[self.key(record.header.src_head_id)], JOURNAL_TIMEOUT)
            .is_ok()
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
        if r.header.stage == StructuralStage::Begin && !r.merge {
            let Some(Some(source)) = read_fn(r.header.src_head_id) else {
                return false;
            };
            if source != r.retired_bytes {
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
            for c in &r.children {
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
