//! Wire protocol messages for distributed SPANN/SPFresh compute nodes.
//!
//! Binary layout matches `AnnService/inc/Core/SPANN/Distributed/DistributedProtocol.h`
//! byte-for-byte, including grant-epoch versioning, structural `ReplacePosting` /
//! `DeletePosting` sentinels, apply-complete `BatchRemoteAppendResponse` v1.1,
//! `HeadSyncEntry` event IDs, `DispatchCommand`/`DispatchResult`, and ring messages.

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use crate::Core::SizeType;
use std::io::{Cursor, Read};

fn write_bytes_prefixed(out: &mut Vec<u8>, bytes: &[u8]) {
    let _ = out.write_u32::<LittleEndian>(bytes.len() as u32);
    out.extend_from_slice(bytes);
}

fn read_bytes_prefixed(cur: &mut Cursor<&[u8]>) -> Option<Vec<u8>> {
    let len = cur.read_u32::<LittleEndian>().ok()? as usize;
    let rem = cur.get_ref().len().saturating_sub(cur.position() as usize);
    if len > rem {
        return None;
    }
    let mut buf = vec![0u8; len];
    cur.read_exact(&mut buf).ok()?;
    Some(buf)
}

fn read_string_prefixed(cur: &mut Cursor<&[u8]>) -> Option<String> {
    let bytes = read_bytes_prefixed(cur)?;
    String::from_utf8(bytes).ok()
}

/// Identifies a compute node target for consistent-hash routing decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteTarget {
    pub node_index: i32,
    pub is_local: bool,
}

impl Default for RouteTarget {
    fn default() -> Self {
        Self {
            node_index: -1,
            is_local: true,
        }
    }
}

/// Serializable request for remote `Append` or fenced structural posting mutation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RemoteAppendRequest {
    pub head_id: SizeType,
    pub head_vec: Vec<u8>,
    pub append_num: i32,
    pub append_posting: Vec<u8>,
    pub layer: i32,
    pub fencing_token: u64,
    pub grant_epoch: u32,
}

impl RemoteAppendRequest {
    pub const REPLACE_POSTING: i32 = -1;
    pub const DELETE_POSTING: i32 = -2;

    pub fn estimate_size(&self) -> usize {
        let mut size = 2 * 2
            + std::mem::size_of::<SizeType>()
            + 4
            + self.head_vec.len()
            + 4
            + 4
            + self.append_posting.len()
            + 4
            + 8;
        if self.grant_epoch != 0 {
            size += 4;
        }
        size
    }

    pub fn write_to(&self, out: &mut Vec<u8>) {
        let major: u16 = if self.grant_epoch != 0 {
            if self.append_num < 0 { 4 } else { 3 }
        } else if self.append_num < 0 {
            2
        } else {
            1
        };
        let mirror: u16 = if self.grant_epoch != 0 { 3 } else { 2 };
        let _ = out.write_u16::<LittleEndian>(major);
        let _ = out.write_u16::<LittleEndian>(mirror);
        let _ = out.extend_from_slice(&self.head_id.to_le_bytes());
        write_bytes_prefixed(out, &self.head_vec);
        let _ = out.write_i32::<LittleEndian>(self.append_num);
        write_bytes_prefixed(out, &self.append_posting);
        let _ = out.write_i32::<LittleEndian>(self.layer);
        let _ = out.write_u64::<LittleEndian>(self.fencing_token);
        if self.grant_epoch != 0 {
            let _ = out.write_u32::<LittleEndian>(self.grant_epoch);
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.estimate_size());
        self.write_to(&mut out);
        out
    }

    pub fn read_from(cur: &mut Cursor<&[u8]>) -> Option<Self> {
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let mirror = cur.read_u16::<LittleEndian>().ok()?;
        if !(1..=4).contains(&major) || (if major >= 3 { mirror != 3 } else { mirror > 2 }) {
            return None;
        }
        let mut id_bytes = [0u8; std::mem::size_of::<SizeType>()];
        cur.read_exact(&mut id_bytes).ok()?;
        let head_id = SizeType::from_le_bytes(id_bytes);
        let head_vec = read_bytes_prefixed(cur)?;
        let append_num = cur.read_i32::<LittleEndian>().ok()?;
        if major == 2 || major == 4 {
            if append_num != Self::REPLACE_POSTING && append_num != Self::DELETE_POSTING {
                return None;
            }
        } else if append_num < 0 {
            return None;
        }
        let append_posting = read_bytes_prefixed(cur)?;
        let layer = if mirror >= 1 {
            cur.read_i32::<LittleEndian>().ok()?
        } else {
            0
        };
        let fencing_token = if mirror >= 2 {
            cur.read_u64::<LittleEndian>().ok()?
        } else {
            0
        };
        let grant_epoch = if mirror >= 3 {
            cur.read_u32::<LittleEndian>().ok()?
        } else {
            0
        };
        if major >= 3 && grant_epoch == 0 {
            return None;
        }
        Some(Self {
            head_id,
            head_vec,
            append_num,
            append_posting,
            layer,
            fencing_token,
            grant_epoch,
        })
    }

    pub fn decode_exact(bytes: &[u8]) -> Option<Self> {
        let mut cur = Cursor::new(bytes);
        let parsed = Self::read_from(&mut cur)?;
        if cur.position() as usize != bytes.len() {
            return None;
        }
        Some(parsed)
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteAppendStatus {
    Success = 0,
    Failed = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteAppendResponse {
    pub status: RemoteAppendStatus,
}

impl RemoteAppendResponse {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(5);
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u16::<LittleEndian>(0);
        out.push(self.status as u8);
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut cur = Cursor::new(bytes);
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let _mirror = cur.read_u16::<LittleEndian>().ok()?;
        if major != 1 {
            return None;
        }
        let raw = cur.read_u8().ok()?;
        let status = match raw {
            0 => RemoteAppendStatus::Success,
            1 => RemoteAppendStatus::Failed,
            _ => return None,
        };
        Some(Self { status })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BatchRemoteAppendRequest {
    pub items: Vec<RemoteAppendRequest>,
}

impl BatchRemoteAppendRequest {
    pub fn encode(&self) -> Vec<u8> {
        let mut size = 4 + 4;
        for item in &self.items {
            size += item.estimate_size();
        }
        let mut out = Vec::with_capacity(size);
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u16::<LittleEndian>(0);
        let _ = out.write_u32::<LittleEndian>(self.items.len() as u32);
        for item in &self.items {
            item.write_to(&mut out);
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut cur = Cursor::new(bytes);
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let _mirror = cur.read_u16::<LittleEndian>().ok()?;
        if major != 1 {
            return None;
        }
        let count = cur.read_u32::<LittleEndian>().ok()? as usize;
        if count > bytes.len() / 8 {
            return None;
        }
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            items.push(RemoteAppendRequest::read_from(&mut cur)?);
        }
        if cur.position() as usize != bytes.len() {
            return None;
        }
        Some(Self { items })
    }
}

/// Apply-complete response (`Major=1, Mirror=1`); rejects legacy admission-only `Mirror=0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BatchRemoteAppendResponse {
    pub success_count: u32,
    pub fail_count: u32,
}

impl BatchRemoteAppendResponse {
    pub const WIRE_SIZE: usize = 12;

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::WIRE_SIZE);
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u32::<LittleEndian>(self.success_count);
        let _ = out.write_u32::<LittleEndian>(self.fail_count);
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::WIRE_SIZE {
            return None;
        }
        let mut cur = Cursor::new(bytes);
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let mirror = cur.read_u16::<LittleEndian>().ok()?;
        if major != 1 || mirror != 1 {
            return None;
        }
        let success_count = cur.read_u32::<LittleEndian>().ok()?;
        let fail_count = cur.read_u32::<LittleEndian>().ok()?;
        Some(Self {
            success_count,
            fail_count,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RemoteMergeRequest {
    pub head_id: SizeType,
    pub layer: i32,
}

impl RemoteMergeRequest {
    pub fn write_to(&self, out: &mut Vec<u8>) {
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u16::<LittleEndian>(0);
        out.extend_from_slice(&self.head_id.to_le_bytes());
        let _ = out.write_i32::<LittleEndian>(self.layer);
    }

    pub fn read_from(cur: &mut Cursor<&[u8]>) -> Option<Self> {
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let _mirror = cur.read_u16::<LittleEndian>().ok()?;
        if major != 1 {
            return None;
        }
        let mut id_bytes = [0u8; std::mem::size_of::<SizeType>()];
        cur.read_exact(&mut id_bytes).ok()?;
        let head_id = SizeType::from_le_bytes(id_bytes);
        let layer = cur.read_i32::<LittleEndian>().ok()?;
        Some(Self { head_id, layer })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BatchRemoteMergeRequest {
    pub items: Vec<RemoteMergeRequest>,
}

impl BatchRemoteMergeRequest {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.items.len() * 12);
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u16::<LittleEndian>(0);
        let _ = out.write_u32::<LittleEndian>(self.items.len() as u32);
        for item in &self.items {
            item.write_to(&mut out);
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut cur = Cursor::new(bytes);
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let _mirror = cur.read_u16::<LittleEndian>().ok()?;
        if major != 1 {
            return None;
        }
        let count = cur.read_u32::<LittleEndian>().ok()? as usize;
        if count > bytes.len() / 8 {
            return None;
        }
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            items.push(RemoteMergeRequest::read_from(&mut cur)?);
        }
        Some(Self { items })
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadSyncOp {
    Add = 0,
    Delete = 1,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadSyncEntry {
    pub op: HeadSyncOp,
    pub head_vid: SizeType,
    pub head_vector: Vec<u8>,
    pub layer: i32,
    pub shard: i32,
    pub event_id: String,
}

impl Default for HeadSyncEntry {
    fn default() -> Self {
        Self {
            op: HeadSyncOp::Add,
            head_vid: 0,
            head_vector: Vec::new(),
            layer: 0,
            shard: -1,
            event_id: String::new(),
        }
    }
}

impl HeadSyncEntry {
    pub fn estimate_size(&self) -> usize {
        1 + std::mem::size_of::<SizeType>() + 4 + self.head_vector.len() + 8
    }

    pub fn write_to(&self, out: &mut Vec<u8>) {
        out.push(self.op as u8);
        out.extend_from_slice(&self.head_vid.to_le_bytes());
        write_bytes_prefixed(out, &self.head_vector);
        let _ = out.write_i32::<LittleEndian>(self.layer);
        let _ = out.write_i32::<LittleEndian>(self.shard);
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.estimate_size());
        self.write_to(&mut out);
        out
    }

    pub fn read_from(cur: &mut Cursor<&[u8]>) -> Option<Self> {
        let raw_op = cur.read_u8().ok()?;
        let op = match raw_op {
            0 => HeadSyncOp::Add,
            1 => HeadSyncOp::Delete,
            _ => return None,
        };
        let mut id_bytes = [0u8; std::mem::size_of::<SizeType>()];
        cur.read_exact(&mut id_bytes).ok()?;
        let head_vid = SizeType::from_le_bytes(id_bytes);
        let head_vector = read_bytes_prefixed(cur)?;
        let layer = cur.read_i32::<LittleEndian>().ok()?;
        let shard = cur.read_i32::<LittleEndian>().ok()?;
        Some(Self {
            op,
            head_vid,
            head_vector,
            layer,
            shard,
            event_id: String::new(),
        })
    }

    pub fn encode_batch(entries: &[Self]) -> Option<Vec<u8>> {
        if entries.len() >= 0x8000_0000 {
            return None;
        }
        let publish_ids = entries
            .iter()
            .any(|e| e.shard < 0 && !e.event_id.is_empty());
        let mut body_size = 4usize;
        for e in entries {
            body_size += e.estimate_size();
            if publish_ids {
                if e.event_id.len() > 256 {
                    return None;
                }
                body_size += 4 + e.event_id.len();
            }
        }
        if body_size > u32::MAX as usize {
            return None;
        }
        let mut out = Vec::with_capacity(body_size);
        let header_count = (entries.len() as u32) | if publish_ids { 0x8000_0000 } else { 0 };
        let _ = out.write_u32::<LittleEndian>(header_count);
        for e in entries {
            e.write_to(&mut out);
        }
        if publish_ids {
            for e in entries {
                write_bytes_prefixed(&mut out, e.event_id.as_bytes());
            }
        }
        Some(out)
    }

    pub fn decode_batch(bytes: &[u8]) -> Option<Vec<Self>> {
        let mut cur = Cursor::new(bytes);
        let raw_count = cur.read_u32::<LittleEndian>().ok()?;
        let publish_ids = (raw_count & 0x8000_0000) != 0;
        let count = (raw_count & 0x7FFF_FFFF) as usize;
        let min_hdr = 1 + std::mem::size_of::<SizeType>() + 4 + 8;
        if count > bytes.len() / min_hdr.max(1) + 1 {
            return None;
        }
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            entries.push(Self::read_from(&mut cur)?);
        }
        if publish_ids {
            for e in &mut entries {
                let s = read_string_prefixed(&mut cur)?;
                if s.len() > 256 {
                    return None;
                }
                e.event_id = s;
            }
        }
        if cur.position() as usize != bytes.len() {
            return None;
        }
        Some(entries)
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchCommandType {
    Search = 0,
    Insert = 1,
    Stop = 2,
    Heartbeat = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchCommand {
    pub command_type: DispatchCommandType,
    pub dispatch_id: u64,
    pub round: u32,
}

impl DispatchCommand {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(17);
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u16::<LittleEndian>(0);
        out.push(self.command_type as u8);
        let _ = out.write_u64::<LittleEndian>(self.dispatch_id);
        let _ = out.write_u32::<LittleEndian>(self.round);
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut cur = Cursor::new(bytes);
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let _mirror = cur.read_u16::<LittleEndian>().ok()?;
        if major != 1 {
            return None;
        }
        let command_type = match cur.read_u8().ok()? {
            0 => DispatchCommandType::Search,
            1 => DispatchCommandType::Insert,
            2 => DispatchCommandType::Stop,
            3 => DispatchCommandType::Heartbeat,
            _ => return None,
        };
        let dispatch_id = cur.read_u64::<LittleEndian>().ok()?;
        let round = cur.read_u32::<LittleEndian>().ok()?;
        Some(Self {
            command_type,
            dispatch_id,
            round,
        })
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchStatus {
    Success = 0,
    Failed = 1,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DispatchResult {
    pub status: DispatchStatus,
    pub dispatch_id: u64,
    pub round: u32,
    pub wall_time: f64,
    pub node_index: i32,
    pub error_code: i32,
}

impl Default for DispatchResult {
    fn default() -> Self {
        Self {
            status: DispatchStatus::Success,
            dispatch_id: 0,
            round: 0,
            wall_time: 0.0,
            node_index: -1,
            error_code: 0,
        }
    }
}

impl DispatchResult {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(33);
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u16::<LittleEndian>(2);
        out.push(self.status as u8);
        let _ = out.write_u64::<LittleEndian>(self.dispatch_id);
        let _ = out.write_u32::<LittleEndian>(self.round);
        let _ = out.write_f64::<LittleEndian>(self.wall_time);
        let _ = out.write_i32::<LittleEndian>(self.node_index);
        let _ = out.write_i32::<LittleEndian>(self.error_code);
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut cur = Cursor::new(bytes);
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let mirror = cur.read_u16::<LittleEndian>().ok()?;
        if major != 1 {
            return None;
        }
        let status = match cur.read_u8().ok()? {
            0 => DispatchStatus::Success,
            1 => DispatchStatus::Failed,
            _ => return None,
        };
        let dispatch_id = cur.read_u64::<LittleEndian>().ok()?;
        let round = cur.read_u32::<LittleEndian>().ok()?;
        let wall_time = cur.read_f64::<LittleEndian>().ok()?;
        let node_index = if mirror >= 1 {
            cur.read_i32::<LittleEndian>().ok()?
        } else {
            -1
        };
        let error_code = if mirror >= 2 {
            cur.read_i32::<LittleEndian>().ok()?
        } else {
            0
        };
        Some(Self {
            status,
            dispatch_id,
            round,
            wall_time,
            node_index,
            error_code,
        })
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteLockOp {
    Lock = 0,
    Unlock = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteLockRequest {
    pub op: RemoteLockOp,
    pub head_id: SizeType,
    pub layer: i32,
    pub token: u64,
    pub grant_epoch: u32,
}

impl RemoteLockRequest {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(25);
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u16::<LittleEndian>(3);
        out.push(self.op as u8);
        out.extend_from_slice(&self.head_id.to_le_bytes());
        let _ = out.write_i32::<LittleEndian>(self.layer);
        let _ = out.write_u64::<LittleEndian>(self.token);
        let _ = out.write_u32::<LittleEndian>(self.grant_epoch);
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut cur = Cursor::new(bytes);
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let mirror = cur.read_u16::<LittleEndian>().ok()?;
        if major != 1 {
            return None;
        }
        let op = match cur.read_u8().ok()? {
            0 => RemoteLockOp::Lock,
            1 => RemoteLockOp::Unlock,
            _ => return None,
        };
        let mut id_bytes = [0u8; std::mem::size_of::<SizeType>()];
        cur.read_exact(&mut id_bytes).ok()?;
        let head_id = SizeType::from_le_bytes(id_bytes);
        let layer = if mirror >= 1 {
            cur.read_i32::<LittleEndian>().ok()?
        } else {
            0
        };
        let token = if mirror >= 2 {
            cur.read_u64::<LittleEndian>().ok()?
        } else {
            0
        };
        let grant_epoch = if mirror >= 3 { cur.read_u32::<LittleEndian>().ok()? } else { 0 };
        if mirror > 3 || cur.position() as usize != bytes.len() {
            return None;
        }
        Some(Self { op, head_id, layer, token, grant_epoch })
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteLockStatus {
    Granted = 0,
    Denied = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteLockResponse {
    pub status: RemoteLockStatus,
    pub token: u64,
}

impl RemoteLockResponse {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(13);
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u16::<LittleEndian>(1);
        out.push(self.status as u8);
        let _ = out.write_u64::<LittleEndian>(self.token);
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut cur = Cursor::new(bytes);
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let mirror = cur.read_u16::<LittleEndian>().ok()?;
        if major != 1 {
            return None;
        }
        let status = match cur.read_u8().ok()? {
            0 => RemoteLockStatus::Granted,
            1 => RemoteLockStatus::Denied,
            _ => return None,
        };
        let token = if mirror >= 1 {
            cur.read_u64::<LittleEndian>().ok()?
        } else {
            0
        };
        Some(Self { status, token })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NodeRegisterMsg {
    pub node_index: i32,
    pub host: String,
    pub port: String,
    pub store: String,
}

impl NodeRegisterMsg {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(20 + self.host.len() + self.port.len() + self.store.len());
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u16::<LittleEndian>(0);
        let _ = out.write_i32::<LittleEndian>(self.node_index);
        write_bytes_prefixed(&mut out, self.host.as_bytes());
        write_bytes_prefixed(&mut out, self.port.as_bytes());
        write_bytes_prefixed(&mut out, self.store.as_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut cur = Cursor::new(bytes);
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let _mirror = cur.read_u16::<LittleEndian>().ok()?;
        if major != 1 {
            return None;
        }
        let node_index = cur.read_i32::<LittleEndian>().ok()?;
        let host = read_string_prefixed(&mut cur)?;
        let port = read_string_prefixed(&mut cur)?;
        let store = read_string_prefixed(&mut cur)?;
        Some(Self {
            node_index,
            host,
            port,
            store,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RingUpdateMsg {
    pub ring_version: u32,
    pub vnode_count: i32,
    pub node_indices: Vec<i32>,
}

impl Default for RingUpdateMsg {
    fn default() -> Self {
        Self {
            ring_version: 0,
            vnode_count: 150,
            node_indices: Vec::new(),
        }
    }
}

impl RingUpdateMsg {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.node_indices.len() * 4);
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u16::<LittleEndian>(0);
        let _ = out.write_u32::<LittleEndian>(self.ring_version);
        let _ = out.write_i32::<LittleEndian>(self.vnode_count);
        let _ = out.write_u32::<LittleEndian>(self.node_indices.len() as u32);
        for &idx in &self.node_indices {
            let _ = out.write_i32::<LittleEndian>(idx);
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut cur = Cursor::new(bytes);
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let _mirror = cur.read_u16::<LittleEndian>().ok()?;
        if major != 1 {
            return None;
        }
        let ring_version = cur.read_u32::<LittleEndian>().ok()?;
        let vnode_count = cur.read_i32::<LittleEndian>().ok()?;
        let count = cur.read_u32::<LittleEndian>().ok()? as usize;
        if count > bytes.len() / 4 {
            return None;
        }
        let mut node_indices = Vec::with_capacity(count);
        for _ in 0..count {
            node_indices.push(cur.read_i32::<LittleEndian>().ok()?);
        }
        Some(Self {
            ring_version,
            vnode_count,
            node_indices,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RingUpdateAckMsg {
    pub node_index: i32,
    pub ring_version: u32,
}

impl RingUpdateAckMsg {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(12);
        let _ = out.write_u16::<LittleEndian>(1);
        let _ = out.write_u16::<LittleEndian>(0);
        let _ = out.write_i32::<LittleEndian>(self.node_index);
        let _ = out.write_u32::<LittleEndian>(self.ring_version);
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut cur = Cursor::new(bytes);
        let major = cur.read_u16::<LittleEndian>().ok()?;
        let _mirror = cur.read_u16::<LittleEndian>().ok()?;
        if major != 1 {
            return None;
        }
        let node_index = cur.read_i32::<LittleEndian>().ok()?;
        let ring_version = cur.read_u32::<LittleEndian>().ok()?;
        Some(Self {
            node_index,
            ring_version,
        })
    }
}
