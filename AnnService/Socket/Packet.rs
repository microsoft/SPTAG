//! Framed packet header, packet buffer, handler registry, and correlation `ResourceManager`
//! ported 1:1 from `AnnService/inc/Socket/{Common.h, Packet.h, ResourceManager.h}` and `Packet.cpp`.

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::{Condvar, Mutex};
use crate::Core::{ErrorCode, SptagResult};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub type ConnectionID = u32;
pub type ResourceID = u32;

pub const INVALID_CONNECTION_ID: ConnectionID = 0;
pub const INVALID_RESOURCE_ID: ResourceID = 0;

/// Wire header frame size (`PacketHeader::c_bufferSize = 16` in C++ `Packet.h`).
///
/// Fields occupy bytes `0..14` (`1 + 1 + 4 + 4 + 4`), followed by 2 padding bytes `14..16`
/// matching `m_packetHeaderReadBuffer[PacketHeader::c_bufferSize]` and `Packet::Body()` offset 16.
pub const PACKET_HEADER_BUFFER_SIZE: usize = 16;

/// Exact byte count of serialized `PacketHeader` fields before the 2-byte frame padding.
pub const PACKET_HEADER_SERIALIZED_SIZE: usize = 14;

/// Maximum allowed packet body size (256 MiB) to guard against malformed frame lengths.
pub const MAX_PACKET_BODY_LENGTH: u32 = 256 * 1024 * 1024;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PacketType {
    Undefined = 0x00,
    HeartbeatRequest = 0x01,
    RegisterRequest = 0x02,
    SearchRequest = 0x03,
    AppendRequest = 0x04,
    BatchAppendRequest = 0x05,
    HeadSyncRequest = 0x07,
    RemoteLockRequest = 0x08,
    DispatchCommand = 0x09,
    NodeRegisterRequest = 0x0A,
    RingUpdate = 0x0B,
    RingUpdateACK = 0x0C,
    MergeRequest = 0x11,
    ResponseMask = 0x80,
    HeartbeatResponse = 0x81,
    RegisterResponse = 0x82,
    SearchResponse = 0x83,
    AppendResponse = 0x84,
    BatchAppendResponse = 0x85,
    RemoteLockResponse = 0x88,
    DispatchResult = 0x89,
    NodeRegisterResponse = 0x8A,
}

impl Default for PacketType {
    #[inline]
    fn default() -> Self {
        Self::Undefined
    }
}

impl PacketType {
    #[inline]
    pub fn from_u8(val: u8) -> Self {
        match val {
            0x00 => Self::Undefined,
            0x01 => Self::HeartbeatRequest,
            0x02 => Self::RegisterRequest,
            0x03 => Self::SearchRequest,
            0x04 => Self::AppendRequest,
            0x05 => Self::BatchAppendRequest,
            0x07 => Self::HeadSyncRequest,
            0x08 => Self::RemoteLockRequest,
            0x09 => Self::DispatchCommand,
            0x0A => Self::NodeRegisterRequest,
            0x0B => Self::RingUpdate,
            0x0C => Self::RingUpdateACK,
            0x11 => Self::MergeRequest,
            0x80 => Self::ResponseMask,
            0x81 => Self::HeartbeatResponse,
            0x82 => Self::RegisterResponse,
            0x83 => Self::SearchResponse,
            0x84 => Self::AppendResponse,
            0x85 => Self::BatchAppendResponse,
            0x88 => Self::RemoteLockResponse,
            0x89 => Self::DispatchResult,
            0x8A => Self::NodeRegisterResponse,
            _ => Self::Undefined,
        }
    }

    #[inline]
    pub fn is_request_packet(self) -> bool {
        if self == Self::Undefined || self == Self::ResponseMask {
            return false;
        }
        ((self as u8) & (Self::ResponseMask as u8)) == 0
    }

    #[inline]
    pub fn is_response_packet(self) -> bool {
        if self == Self::Undefined || self == Self::ResponseMask {
            return false;
        }
        ((self as u8) & (Self::ResponseMask as u8)) != 0
    }

    #[inline]
    pub fn corresponding_response_type(self) -> Self {
        if self == Self::Undefined || self == Self::ResponseMask {
            return Self::Undefined;
        }
        Self::from_u8((self as u8) | (Self::ResponseMask as u8))
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PacketProcessStatus {
    Ok = 0x00,
    Timeout = 0x01,
    Dropped = 0x02,
    Failed = 0x03,
}

impl Default for PacketProcessStatus {
    #[inline]
    fn default() -> Self {
        Self::Ok
    }
}

impl PacketProcessStatus {
    #[inline]
    pub fn from_u8(val: u8) -> Self {
        match val {
            0x00 => Self::Ok,
            0x01 => Self::Timeout,
            0x02 => Self::Dropped,
            0x03 => Self::Failed,
            _ => Self::Failed,
        }
    }
}

/// Binary packet header matching `SPTAG::Socket::packetHeader` (`Packet.h` / `Packet.cpp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketHeader {
    pub packet_type: PacketType,
    pub process_status: PacketProcessStatus,
    pub body_length: u32,
    pub connection_id: ConnectionID,
    pub resource_id: ResourceID,
}

impl Default for PacketHeader {
    fn default() -> Self {
        Self {
            packet_type: PacketType::Undefined,
            process_status: PacketProcessStatus::Ok,
            body_length: 0,
            connection_id: INVALID_CONNECTION_ID,
            resource_id: INVALID_RESOURCE_ID,
        }
    }
}

impl PacketHeader {
    pub fn new(
        packet_type: PacketType,
        process_status: PacketProcessStatus,
        body_length: u32,
        connection_id: ConnectionID,
        resource_id: ResourceID,
    ) -> Self {
        Self {
            packet_type,
            process_status,
            body_length,
            connection_id,
            resource_id,
        }
    }

    /// Writes the header into `buffer` (requires at least `PACKET_HEADER_SERIALIZED_SIZE` = 14 bytes;
    /// zeroes bytes `14..16` when `buffer.len() >= PACKET_HEADER_BUFFER_SIZE`).
    /// Returns the number of field bytes written (`PACKET_HEADER_SERIALIZED_SIZE` = 14) or `Err` if too small.
    pub fn write_buffer(&self, buffer: &mut [u8]) -> SptagResult<usize> {
        if buffer.len() < PACKET_HEADER_SERIALIZED_SIZE {
            return Err(ErrorCode::MemoryOverFlow);
        }
        if buffer.len() >= PACKET_HEADER_BUFFER_SIZE {
            buffer[..PACKET_HEADER_BUFFER_SIZE].fill(0);
        }
        let mut cursor = Cursor::new(&mut buffer[..PACKET_HEADER_SERIALIZED_SIZE]);
        cursor.write_u8(self.packet_type as u8)?;
        cursor.write_u8(self.process_status as u8)?;
        cursor.write_u32::<LittleEndian>(self.body_length)?;
        cursor.write_u32::<LittleEndian>(self.connection_id)?;
        cursor.write_u32::<LittleEndian>(self.resource_id)?;
        Ok(PACKET_HEADER_SERIALIZED_SIZE)
    }

    /// Encodes the full 16-byte wire header frame (`PacketHeader::c_bufferSize = 16`).
    pub fn to_bytes(&self) -> [u8; PACKET_HEADER_BUFFER_SIZE] {
        let mut buf = [0u8; PACKET_HEADER_BUFFER_SIZE];
        let _ = self.write_buffer(&mut buf);
        buf
    }

    /// Reads `PacketHeader` from a wire header buffer (`>= 14` bytes, typically 16 bytes).
    pub fn read_buffer(buffer: &[u8]) -> SptagResult<Self> {
        if buffer.len() < PACKET_HEADER_SERIALIZED_SIZE {
            return Err(ErrorCode::LackOfInputs);
        }
        let mut cursor = Cursor::new(&buffer[..PACKET_HEADER_SERIALIZED_SIZE]);
        let raw_type = cursor.read_u8()?;
        let raw_status = cursor.read_u8()?;
        let body_length = cursor.read_u32::<LittleEndian>()?;
        let connection_id = cursor.read_u32::<LittleEndian>()?;
        let resource_id = cursor.read_u32::<LittleEndian>()?;
        Ok(Self {
            packet_type: PacketType::from_u8(raw_type),
            process_status: PacketProcessStatus::from_u8(raw_status),
            body_length,
            connection_id,
            resource_id,
        })
    }
}

/// Framed SPTAG socket packet (`16-byte PacketHeader` + variable-length body).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Packet {
    pub header: PacketHeader,
    pub body: Vec<u8>,
}

impl Packet {
    pub fn new(header: PacketHeader, body: Vec<u8>) -> Self {
        let mut pkt = Self { header, body };
        pkt.header.body_length = pkt.body.len() as u32;
        pkt
    }

    pub fn empty(
        packet_type: PacketType,
        process_status: PacketProcessStatus,
        connection_id: ConnectionID,
        resource_id: ResourceID,
    ) -> Self {
        Self {
            header: PacketHeader::new(packet_type, process_status, 0, connection_id, resource_id),
            body: Vec::new(),
        }
    }

    #[inline]
    pub fn allocate_buffer(&mut self, body_capacity: u32) {
        self.body.clear();
        self.body.reserve(body_capacity as usize);
    }

    #[inline]
    pub fn body_slice(&self) -> &[u8] {
        &self.body
    }

    #[inline]
    pub fn buffer_length(&self) -> u32 {
        (PACKET_HEADER_BUFFER_SIZE + self.body.len()) as u32
    }

    /// Serializes the full wire frame (`16-byte header` + `body`).
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut header = self.header;
        header.body_length = self.body.len() as u32;
        let mut out = Vec::with_capacity(PACKET_HEADER_BUFFER_SIZE + self.body.len());
        out.extend_from_slice(&header.to_bytes());
        out.extend_from_slice(&self.body);
        out
    }

    /// Deserializes a full wire frame (`16-byte header` + `body_length` bytes).
    pub fn from_wire_bytes(wire: &[u8]) -> SptagResult<Self> {
        if wire.len() < PACKET_HEADER_BUFFER_SIZE {
            return Err(ErrorCode::LackOfInputs);
        }
        let header = PacketHeader::read_buffer(&wire[..PACKET_HEADER_BUFFER_SIZE])?;
        if header.body_length > MAX_PACKET_BODY_LENGTH {
            return Err(ErrorCode::MemoryOverFlow);
        }
        let total = PACKET_HEADER_BUFFER_SIZE + (header.body_length as usize);
        if wire.len() < total {
            return Err(ErrorCode::LackOfInputs);
        }
        let body = wire[PACKET_HEADER_BUFFER_SIZE..total].to_vec();
        Ok(Self { header, body })
    }
}

pub type PacketHandler = Arc<dyn Fn(ConnectionID, Packet) + Send + Sync + 'static>;
pub type PacketHandlerMap = HashMap<PacketType, PacketHandler>;

struct TimeoutItem {
    expire_at: Instant,
    seq: u64,
    resource_id: ResourceID,
}

impl PartialEq for TimeoutItem {
    fn eq(&self, other: &Self) -> bool {
        self.expire_at == other.expire_at && self.seq == other.seq
    }
}

impl Eq for TimeoutItem {}

impl PartialOrd for TimeoutItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TimeoutItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.expire_at
            .cmp(&other.expire_at)
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

struct ResourceEntry<T> {
    resource: T,
    timeout_callback: Option<Box<dyn FnOnce(T) + Send + 'static>>,
}

struct ResourceInner<T> {
    entries: HashMap<ResourceID, ResourceEntry<T>>,
    deadlines: BinaryHeap<Reverse<TimeoutItem>>,
    next_seq: u64,
    stopped: bool,
}

/// Request-response correlation registry with background timeout cleanup,
/// ported from `SPTAG::Socket::ResourceManager<ResourceType>` (`ResourceManager.h`).
pub struct ResourceManager<T: Send + 'static> {
    next_resource_id: AtomicU32,
    stopped_flag: Arc<AtomicBool>,
    state: Arc<(Mutex<ResourceInner<T>>, Condvar)>,
    checker_thread: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> Default for ResourceManager<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Send + 'static> ResourceManager<T> {
    pub fn new() -> Self {
        let stopped_flag = Arc::new(AtomicBool::new(false));
        let state = Arc::new((
            Mutex::new(ResourceInner {
                entries: HashMap::new(),
                deadlines: BinaryHeap::new(),
                next_seq: 0,
                stopped: false,
            }),
            Condvar::new(),
        ));

        let state_clone = Arc::clone(&state);
        let stopped_clone = Arc::clone(&stopped_flag);
        let checker_thread = thread::Builder::new()
            .name("sptag-resource-timeout".to_string())
            .spawn(move || Self::timeout_loop(state_clone, stopped_clone))
            .ok();

        Self {
            next_resource_id: AtomicU32::new(1),
            stopped_flag,
            state,
            checker_thread,
        }
    }

    fn alloc_id(&self) -> ResourceID {
        loop {
            let rid = self.next_resource_id.fetch_add(1, Ordering::Relaxed);
            if rid != INVALID_RESOURCE_ID {
                return rid;
            }
        }
    }

    pub fn add<F>(&self, resource: T, timeout_ms: u32, timeout_callback: F) -> ResourceID
    where
        F: FnOnce(T) + Send + 'static,
    {
        let rid = self.alloc_id();
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock();
        let cb: Option<Box<dyn FnOnce(T) + Send + 'static>> = if timeout_ms > 0 {
            Some(Box::new(timeout_callback))
        } else {
            None
        };
        guard.entries.insert(
            rid,
            ResourceEntry {
                resource,
                timeout_callback: cb,
            },
        );
        if timeout_ms > 0 {
            let expire_at = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
            let seq = guard.next_seq;
            guard.next_seq = guard.next_seq.wrapping_add(1);
            let wake = guard
                .deadlines
                .peek()
                .map_or(true, |top| expire_at < top.0.expire_at);
            guard.deadlines.push(Reverse(TimeoutItem {
                expire_at,
                seq,
                resource_id: rid,
            }));
            if wake {
                cvar.notify_one();
            }
        }
        rid
    }

    pub fn add_without_timeout(&self, resource: T) -> ResourceID {
        let rid = self.alloc_id();
        let (lock, _) = &*self.state;
        lock.lock().entries.insert(
            rid,
            ResourceEntry {
                resource,
                timeout_callback: None,
            },
        );
        rid
    }

    pub fn get_and_remove(&self, resource_id: ResourceID) -> Option<T> {
        if resource_id == INVALID_RESOURCE_ID {
            return None;
        }
        let (lock, _) = &*self.state;
        lock.lock()
            .entries
            .remove(&resource_id)
            .map(|entry| entry.resource)
    }

    pub fn remove(&self, resource_id: ResourceID) -> bool {
        self.get_and_remove(resource_id).is_some()
    }

    pub fn len(&self) -> usize {
        self.state.0.lock().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn timeout_loop(
        state: Arc<(Mutex<ResourceInner<T>>, Condvar)>,
        stopped_flag: Arc<AtomicBool>,
    ) {
        let mut expired_batch: Vec<(T, Box<dyn FnOnce(T) + Send + 'static>)> = Vec::new();
        let (lock, cvar) = &*state;

        loop {
            if stopped_flag.load(Ordering::Acquire) {
                break;
            }
            {
                let mut guard = lock.lock();
                if guard.stopped {
                    break;
                }
                let now = Instant::now();
                while let Some(top) = guard.deadlines.peek() {
                    if top.0.expire_at <= now {
                        let item = guard.deadlines.pop().unwrap().0;
                        if let Some(entry) = guard.entries.remove(&item.resource_id) {
                            if let Some(cb) = entry.timeout_callback {
                                expired_batch.push((entry.resource, cb));
                            }
                        }
                    } else {
                        break;
                    }
                }

                if expired_batch.is_empty() {
                    if let Some(next_deadline) = guard.deadlines.peek().map(|x| x.0.expire_at) {
                        let wait_dur = next_deadline.saturating_duration_since(Instant::now());
                        if !wait_dur.is_zero() {
                            cvar.wait_for(&mut guard, wait_dur);
                        }
                    } else {
                        cvar.wait(&mut guard);
                    }
                    continue;
                }
            }

            for (res, cb) in expired_batch.drain(..) {
                cb(res);
            }
        }
    }
}

impl<T: Send + 'static> Drop for ResourceManager<T> {
    fn drop(&mut self) {
        self.stopped_flag.store(true, Ordering::Release);
        {
            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock();
            guard.stopped = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.checker_thread.take() {
            let _ = handle.join();
        }
    }
}
