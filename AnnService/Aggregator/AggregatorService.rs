//! Distributed `AggregatorSettings`, `AggregatorContext`, `AggregatorExecutionContext`,
//! and `AggregatorService` ported from `AnnService/inc/Aggregator/*` and `src/Aggregator/*`.
//!
//! Supports both broadcast fan-out across all connected shard servers and `TopK` centroid-routed
//! fan-out via either `CenterIndex` (any `BKT`/`KDT`/`SPANN` index loaded via `load_any_index`)
//! or `Centers` (`BasicVectorSet` binary centroid file), followed by distance-sorted Top-K merge
//! and global VID / metadata deduplication.

use crate::Socket::packet::{
    ConnectionID, Packet, PacketHandler, PacketHandlerMap, PacketHeader, PacketProcessStatus,
    PacketType, ResourceID, ResourceManager, INVALID_CONNECTION_ID,
};
use crate::Socket::remote_search_query::{
    IndexSearchResult, QueryType, RemoteQuery, RemoteSearchResult, ResultStatus,
};
use crate::Server::search_service::{
    convert_vector_by_type, decode_base64_flexible, resolve_config_path, QueryParser,
};
use crate::Socket::connection::{SocketClient, SocketServer};
use byteorder::{LittleEndian, ReadBytesExt};
use dashmap::DashMap;
use parking_lot::{Condvar, Mutex};
use crate::Core::{
    compute_scalar_distance, convert, str_utils, BasicResult, BasicVectorSet, DimensionType,
    DistCalcMethod, ErrorCode, IniReader, QueryResult, SizeType, SptagResult, VectorIndex,
    VectorValueType, MAX_DIST,
};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, Read};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Aggregator service configuration matching `SPTAG::Aggregator::AggregatorSettings`.
#[derive(Debug, Clone)]
pub struct AggregatorSettings {
    pub listen_addr: String,
    pub listen_port: String,
    /// Per-shard search timeout in milliseconds.
    pub search_timeout: u32,
    pub thread_num: usize,
    pub socket_thread_num: usize,
    /// Optional binary `BasicVectorSet` centroid file (`Centers` in `[Service]`).
    pub centers: String,
    /// Optional SPTAG routing index folder (`CenterIndex` in `[Service]`, loaded via `crate::Core::SPANN::load_any_index`).
    pub center_index: String,
    pub value_type: VectorValueType,
    /// When `top_k > 0`, routes each query to the `top_k` closest shards; when `<= 0`, broadcasts to all shards.
    pub top_k: SizeType,
    pub dist_method: DistCalcMethod,
    pub vector_separator: String,
    pub default_max_result_number: SizeType,
    pub deduplicate_vids: bool,
    pub reconnect_interval_ms: u64,
    pub heartbeat_interval_seconds: u32,
}

impl Default for AggregatorSettings {
    fn default() -> Self {
        Self {
            listen_addr: "0.0.0.0".to_string(),
            listen_port: "8100".to_string(),
            search_timeout: 5000,
            thread_num: 8,
            socket_thread_num: 8,
            centers: String::new(),
            center_index: String::new(),
            value_type: VectorValueType::Float,
            top_k: -1,
            dist_method: DistCalcMethod::L2,
            vector_separator: "|".to_string(),
            default_max_result_number: 10,
            deduplicate_vids: true,
            reconnect_interval_ms: 500,
            heartbeat_interval_seconds: 30,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteMachineStatus {
    Disconnected = 0,
    Connecting = 1,
    Connected = 2,
}

impl RemoteMachineStatus {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Connecting,
            2 => Self::Connected,
            _ => Self::Disconnected,
        }
    }
}

/// Remote shard endpoint descriptor matching `SPTAG::Aggregator::RemoteMachine`.
pub struct RemoteMachine {
    pub address: String,
    pub port: String,
    /// Optional global VID offset added to local shard `VID`s (`VidOffset` in `[Server_i]`).
    pub vid_offset: SizeType,
    connection_id: AtomicU32,
    status: AtomicU8,
}

impl RemoteMachine {
    pub fn new(address: impl Into<String>, port: impl Into<String>) -> Self {
        Self {
            address: address.into(),
            port: port.into(),
            vid_offset: 0,
            connection_id: AtomicU32::new(INVALID_CONNECTION_ID),
            status: AtomicU8::new(RemoteMachineStatus::Disconnected as u8),
        }
    }

    pub fn with_vid_offset(mut self, vid_offset: SizeType) -> Self {
        self.vid_offset = vid_offset;
        self
    }

    #[inline]
    pub fn connection_id(&self) -> ConnectionID {
        self.connection_id.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_connection_id(&self, cid: ConnectionID) {
        self.connection_id.store(cid, Ordering::Release);
    }

    #[inline]
    pub fn status(&self) -> RemoteMachineStatus {
        RemoteMachineStatus::from_u8(self.status.load(Ordering::Acquire))
    }

    #[inline]
    pub fn set_status(&self, s: RemoteMachineStatus) {
        self.status.store(s as u8, Ordering::Release);
    }

    #[inline]
    pub fn try_begin_connect(&self) -> bool {
        self.status
            .compare_exchange(
                RemoteMachineStatus::Disconnected as u8,
                RemoteMachineStatus::Connecting as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }
}

/// Loaded shard topology and optional routing centers/index matching `SPTAG::Aggregator::AggregatorContext`.
pub struct AggregatorContext {
    remote_servers: Vec<Arc<RemoteMachine>>,
    centers: Option<Arc<BasicVectorSet>>,
    center_index: Option<Arc<dyn VectorIndex>>,
    settings: Arc<AggregatorSettings>,
    initialized: bool,
}

impl AggregatorContext {
    pub fn from_ini_file(file_path: impl AsRef<Path>) -> SptagResult<Self> {
        let path = file_path.as_ref();
        let mut ini = IniReader::new();
        ini.load_ini_file(path)?;
        Self::from_ini_reader(&ini, path.parent())
    }

    pub fn from_ini_str(content: &str, base_dir: Option<&Path>) -> SptagResult<Self> {
        let mut ini = IniReader::new();
        ini.load_ini_str(content)?;
        Self::from_ini_reader(&ini, base_dir)
    }

    pub fn from_ini_reader(ini: &IniReader, base_dir: Option<&Path>) -> SptagResult<Self> {
        let listen_addr = ini.get_parameter("Service", "ListenAddr", "0.0.0.0".to_string());
        let listen_port = ini.get_parameter("Service", "ListenPort", "8100".to_string());
        let search_timeout = ini.get_parameter("Service", "SearchTimeout", 5000u32);
        let thread_num = ini.get_parameter("Service", "ThreadNumber", 8u32).max(1) as usize;
        let socket_thread_num =
            ini.get_parameter("Service", "SocketThreadNumber", 8u32).max(1) as usize;
        let centers = ini.get_parameter("Service", "Centers", String::new());
        let center_index = ini.get_parameter("Service", "CenterIndex", String::new());
        let value_type =
            ini.get_parameter("Service", "ValueType", VectorValueType::Float);
        let top_k = ini.get_parameter("Service", "TopK", -1 as SizeType);
        let dist_method =
            ini.get_parameter("Service", "DistCalcMethod", DistCalcMethod::L2);
        let vector_separator =
            ini.get_parameter("Service", "DefaultSeparator", "|".to_string());
        let default_max_result_number =
            ini.get_parameter("Service", "DefaultMaxResultNumber", 10 as SizeType);
        let deduplicate_vids = ini.get_parameter("Service", "DeduplicateVids", true);
        let reconnect_interval_ms = ini.get_parameter("Service", "ReconnectIntervalMs", 500u64);
        let heartbeat_interval_seconds =
            ini.get_parameter("Service", "HeartbeatIntervalSeconds", 30u32);

        let settings = Arc::new(AggregatorSettings {
            listen_addr,
            listen_port,
            search_timeout,
            thread_num,
            socket_thread_num,
            centers: centers.clone(),
            center_index: center_index.clone(),
            value_type,
            top_k,
            dist_method,
            vector_separator,
            default_max_result_number,
            deduplicate_vids,
            reconnect_interval_ms,
            heartbeat_interval_seconds,
        });

        let server_num = ini.get_parameter("Servers", "Number", 0 as SizeType);
        let mut remote_servers = Vec::new();
        for i in 0..server_num {
            let section_name = format!("Server_{}", i);
            if !ini.does_section_exist(&section_name) {
                continue;
            }
            let address = ini.get_parameter(&section_name, "Address", String::new());
            let port = ini.get_parameter(&section_name, "Port", String::new());
            if address.is_empty() || port.is_empty() {
                continue;
            }
            let vid_offset = ini.get_parameter(&section_name, "VidOffset", 0 as SizeType);
            remote_servers.push(Arc::new(
                RemoteMachine::new(address, port).with_vid_offset(vid_offset),
            ));
        }

        let mut loaded_center_index: Option<Arc<dyn VectorIndex>> = None;
        let mut loaded_centers: Option<Arc<BasicVectorSet>> = None;

        if settings.top_k > 0 {
            if !center_index.is_empty() {
                let idx_path = resolve_config_path(&center_index, base_dir);
                let idx = crate::Core::SPANN::load_any_index(&idx_path)?;
                loaded_center_index = Some(idx);
            } else {
                let centers_name = if centers.is_empty() {
                    "centers"
                } else {
                    centers.as_str()
                };
                let centers_path = resolve_config_path(centers_name, base_dir);
                let vs = load_centers_file(&centers_path, settings.value_type, server_num)?;
                loaded_centers = Some(Arc::new(vs));
            }
        }

        Ok(Self {
            remote_servers,
            centers: loaded_centers,
            center_index: loaded_center_index,
            settings,
            initialized: true,
        })
    }

    pub fn from_parts(
        settings: AggregatorSettings,
        remote_servers: Vec<Arc<RemoteMachine>>,
        center_index: Option<Arc<dyn VectorIndex>>,
        centers: Option<Arc<BasicVectorSet>>,
    ) -> Self {
        Self {
            remote_servers,
            centers,
            center_index,
            settings: Arc::new(settings),
            initialized: true,
        }
    }

    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    #[inline]
    pub fn remote_servers(&self) -> &[Arc<RemoteMachine>] {
        &self.remote_servers
    }

    #[inline]
    pub fn settings(&self) -> &Arc<AggregatorSettings> {
        &self.settings
    }

    #[inline]
    pub fn centers(&self) -> Option<&Arc<BasicVectorSet>> {
        self.centers.as_ref()
    }

    #[inline]
    pub fn center_index(&self) -> Option<&Arc<dyn VectorIndex>> {
        self.center_index.as_ref()
    }
}

fn load_centers_file(
    path: &Path,
    value_type: VectorValueType,
    max_servers: SizeType,
) -> SptagResult<BasicVectorSet> {
    let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
    let mut reader = BufReader::new(file);
    let mut row_bytes = [0u8; std::mem::size_of::<SizeType>()];
    reader.read_exact(&mut row_bytes)?;
    let mut row = SizeType::from_le_bytes(row_bytes);
    let col: DimensionType = reader.read_i32::<LittleEndian>()?;
    if row < 0 || col <= 0 {
        return Err(ErrorCode::FailedParseValue);
    }
    if max_servers > 0 && row > max_servers {
        row = max_servers;
    }
    let elem_sz = value_type.element_size();
    let total_bytes = (row as usize)
        .checked_mul(col as usize)
        .and_then(|n| n.checked_mul(elem_sz))
        .ok_or(ErrorCode::MemoryOverFlow)?;
    let mut buf = vec![0u8; total_bytes];
    reader.read_exact(&mut buf)?;
    BasicVectorSet::from_bytes(buf, value_type, col, row)
}

/// Per-request fan-in state matching `SPTAG::Aggregator::AggregatorExecutionContext`.
pub struct AggregatorExecutionContext {
    unfinished_count: AtomicU32,
    results: Vec<Mutex<Option<RemoteSearchResult>>>,
    vid_offsets: Vec<SizeType>,
    request_header: PacketHeader,
    requested_k: Option<usize>,
}

impl AggregatorExecutionContext {
    pub fn new(
        total_server_number: usize,
        vid_offsets: Vec<SizeType>,
        request_header: PacketHeader,
        requested_k: Option<usize>,
    ) -> Self {
        let mut results = Vec::with_capacity(total_server_number);
        for _ in 0..total_server_number {
            results.push(Mutex::new(None));
        }
        Self {
            unfinished_count: AtomicU32::new(total_server_number as u32),
            results,
            vid_offsets,
            request_header,
            requested_k,
        }
    }

    #[inline]
    pub fn server_number(&self) -> usize {
        self.results.len()
    }

    pub fn set_result(&self, slot: usize, result: RemoteSearchResult) {
        if let Some(m) = self.results.get(slot) {
            *m.lock() = Some(result);
        }
    }

    pub fn take_result(&self, slot: usize) -> Option<RemoteSearchResult> {
        self.results.get(slot).and_then(|m| m.lock().take())
    }

    #[inline]
    pub fn vid_offset(&self, slot: usize) -> SizeType {
        self.vid_offsets.get(slot).copied().unwrap_or(0)
    }

    #[inline]
    pub fn request_header(&self) -> &PacketHeader {
        &self.request_header
    }

    #[inline]
    pub fn requested_k(&self) -> Option<usize> {
        self.requested_k
    }

    #[inline]
    pub fn is_completed_after_finish(&self, finished_count: u32) -> bool {
        let last = self
            .unfinished_count
            .fetch_sub(finished_count, Ordering::AcqRel);
        last <= finished_count
    }
}

type AggregatorCallback = Box<dyn FnOnce(RemoteSearchResult) + Send + 'static>;

struct ExtractedQueryMeta {
    requested_k: Option<usize>,
    raw_vector: Option<(Vec<u8>, DimensionType)>,
}

fn extract_query_meta(
    remote_query: &RemoteQuery,
    target_type: VectorValueType,
    vector_separator: &str,
) -> ExtractedQueryMeta {
    let elem_size = target_type.element_size();
    match remote_query.query_type {
        QueryType::Binary => {
            let requested_k = if remote_query.result_num > 0 {
                Some(remote_query.result_num as usize)
            } else {
                None
            };
            let raw_vector = if elem_size > 0
                && (remote_query.value_type == VectorValueType::Undefined
                    || remote_query.value_type == target_type)
                && !remote_query.vector_bytes.is_empty()
                && remote_query.vector_bytes.len() % elem_size == 0
            {
                let dim = (remote_query.vector_bytes.len() / elem_size) as DimensionType;
                Some((remote_query.vector_bytes.clone(), dim))
            } else {
                None
            };
            ExtractedQueryMeta {
                requested_k,
                raw_vector,
            }
        }
        QueryType::String => {
            let mut parser = QueryParser::new();
            if parser
                .parse(&remote_query.query_string, Some(vector_separator))
                .is_err()
            {
                return ExtractedQueryMeta {
                    requested_k: None,
                    raw_vector: None,
                };
            }
            let mut requested_k = None;
            for (k, v) in parser.options() {
                if str_utils::str_equal_ignore_case(k, "resultnum") {
                    if let Some(n) = convert::convert_string_to::<SizeType>(v) {
                        if n > 0 {
                            requested_k = Some(n as usize);
                        }
                    }
                }
            }

            let raw_vector = if elem_size == 0 {
                None
            } else if !parser.vector_elements().is_empty() {
                convert_vector_by_type(parser.vector_elements(), target_type).ok()
            } else if let Some(b64) = parser.vector_base64() {
                decode_base64_flexible(b64).ok().and_then(|bytes| {
                    if !bytes.is_empty() && bytes.len() % elem_size == 0 {
                        let dim = (bytes.len() / elem_size) as DimensionType;
                        Some((bytes, dim))
                    } else {
                        None
                    }
                })
            } else {
                None
            };

            ExtractedQueryMeta {
                requested_k,
                raw_vector,
            }
        }
    }
}

fn compute_center_distance_bytes(
    query_bytes: &[u8],
    center_bytes: &[u8],
    value_type: VectorValueType,
    method: DistCalcMethod,
) -> f32 {
    match value_type {
        VectorValueType::Int8 => {
            let q: Vec<i8> = query_bytes.iter().map(|&b| b as i8).collect();
            let c: Vec<i8> = center_bytes.iter().map(|&b| b as i8).collect();
            compute_scalar_distance(&q, &c, method)
        }
        VectorValueType::UInt8 => compute_scalar_distance(query_bytes, center_bytes, method),
        VectorValueType::Int16 => {
            let q: Vec<i16> = query_bytes
                .chunks_exact(2)
                .map(|ch| i16::from_le_bytes([ch[0], ch[1]]))
                .collect();
            let c: Vec<i16> = center_bytes
                .chunks_exact(2)
                .map(|ch| i16::from_le_bytes([ch[0], ch[1]]))
                .collect();
            compute_scalar_distance(&q, &c, method)
        }
        VectorValueType::Float => {
            let q: Vec<f32> = query_bytes
                .chunks_exact(4)
                .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                .collect();
            let c: Vec<f32> = center_bytes
                .chunks_exact(4)
                .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                .collect();
            compute_scalar_distance(&q, &c, method)
        }
        VectorValueType::Undefined => MAX_DIST,
    }
}

fn decode_shard_id_from_meta(meta: &[u8]) -> Option<usize> {
    if meta.is_empty() {
        return None;
    }
    if let Ok(s) = std::str::from_utf8(meta) {
        if let Ok(idx) = s.trim().parse::<usize>() {
            return Some(idx);
        }
    }
    if meta.len() == 4 {
        let idx = u32::from_le_bytes([meta[0], meta[1], meta[2], meta[3]]) as usize;
        return Some(idx);
    }
    None
}

struct AggregatorRuntimeState {
    context: Arc<AggregatorContext>,
    pending_servers: Mutex<Vec<Arc<RemoteMachine>>>,
    in_flight_by_conn: DashMap<ConnectionID, Vec<ResourceID>>,
    callback_manager: ResourceManager<AggregatorCallback>,
    stopped: AtomicBool,
}

impl AggregatorRuntimeState {
    fn track_in_flight(&self, cid: ConnectionID, rid: ResourceID) {
        self.in_flight_by_conn.entry(cid).or_default().push(rid);
    }

    fn untrack_in_flight(&self, cid: ConnectionID, rid: ResourceID) {
        if let Some(mut list) = self.in_flight_by_conn.get_mut(&cid) {
            if let Some(pos) = list.iter().position(|&x| x == rid) {
                list.swap_remove(pos);
            }
        }
    }

    fn add_to_pending(&self, server: Arc<RemoteMachine>) {
        let mut pending = self.pending_servers.lock();
        if !pending.iter().any(|s| Arc::ptr_eq(s, &server)) {
            pending.push(server);
        }
    }
}

/// Distributed fan-out/fan-in aggregator service matching `SPTAG::Aggregator::aggregator_service`.
pub struct AggregatorService {
    context: Option<Arc<AggregatorContext>>,
    state: Option<Arc<AggregatorRuntimeState>>,
    socket_client: Option<Arc<SocketClient>>,
    socket_server: Option<Arc<SocketServer>>,
    initialized: bool,
    shutdown_pair: Arc<(Mutex<bool>, Condvar)>,
}

impl Default for AggregatorService {
    fn default() -> Self {
        Self::new()
    }
}

impl AggregatorService {
    pub fn new() -> Self {
        Self {
            context: None,
            state: None,
            socket_client: None,
            socket_server: None,
            initialized: false,
            shutdown_pair: Arc::new((Mutex::new(false), Condvar::new())),
        }
    }

    pub fn from_context(context: Arc<AggregatorContext>) -> Self {
        let initialized = context.is_initialized();
        Self {
            context: Some(context),
            state: None,
            socket_client: None,
            socket_server: None,
            initialized,
            shutdown_pair: Arc::new((Mutex::new(false), Condvar::new())),
        }
    }

    pub fn from_config_file(path: impl AsRef<Path>) -> SptagResult<Self> {
        let ctx = Arc::new(AggregatorContext::from_ini_file(path)?);
        Ok(Self::from_context(ctx))
    }

    pub fn initialize(&mut self) -> bool {
        self.initialize_with_config("Aggregator.ini")
    }

    pub fn initialize_with_config(&mut self, config_path: impl AsRef<Path>) -> bool {
        match AggregatorContext::from_ini_file(config_path) {
            Ok(ctx) => {
                self.initialized = ctx.is_initialized();
                self.context = Some(Arc::new(ctx));
                self.initialized
            }
            Err(_) => {
                self.initialized = false;
                false
            }
        }
    }

    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    #[inline]
    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.socket_server.as_ref().map(|s| s.local_addr())
    }

    #[inline]
    pub fn bound_port(&self) -> Option<u16> {
        self.socket_server.as_ref().map(|s| s.bound_port())
    }

    pub fn connected_shard_count(&self) -> usize {
        let Some(ctx) = &self.context else {
            return 0;
        };
        ctx.remote_servers()
            .iter()
            .filter(|s| s.status() == RemoteMachineStatus::Connected)
            .count()
    }

    pub fn wait_for_shards(&self, expected: usize, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if self.connected_shard_count() >= expected {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        self.connected_shard_count() >= expected
    }

    /// Starts outbound shard connections (with heartbeat & auto-reconnect) and starts listening
    /// for incoming client `SearchRequest` packets, returning the bound listener `SocketAddr`.
    pub fn start(&mut self) -> SptagResult<SocketAddr> {
        if !self.initialized {
            return Err(ErrorCode::Fail);
        }
        if let Some(existing) = &self.socket_server {
            return Ok(existing.local_addr());
        }

        let context = Arc::clone(self.context.as_ref().ok_or(ErrorCode::Fail)?);
        let settings = context.settings();

        let state = Arc::new(AggregatorRuntimeState {
            context: Arc::clone(&context),
            pending_servers: Mutex::new(context.remote_servers().to_vec()),
            in_flight_by_conn: DashMap::new(),
            callback_manager: ResourceManager::new(),
            stopped: AtomicBool::new(false),
        });

        // 1. Outbound SocketClient to shard servers
        let mut client_handlers = PacketHandlerMap::new();
        let state_for_resp = Arc::clone(&state);
        let resp_handler: PacketHandler =
            Arc::new(move |local_cid: ConnectionID, packet: Packet| {
                let rid = packet.header.resource_id;
                state_for_resp.untrack_in_flight(local_cid, rid);
                let Some(callback) = state_for_resp.callback_manager.get_and_remove(rid) else {
                    return;
                };
                if packet.header.process_status != PacketProcessStatus::Ok
                    || packet.header.body_length == 0
                    || packet.body.is_empty()
                {
                    let status = match packet.header.process_status {
                        PacketProcessStatus::Timeout => ResultStatus::Timeout,
                        PacketProcessStatus::Dropped => ResultStatus::Dropped,
                        _ => ResultStatus::FailedExecute,
                    };
                    callback(RemoteSearchResult::new(status));
                } else {
                    match RemoteSearchResult::from_bytes(&packet.body) {
                        Ok(res) => callback(res),
                        Err(_) => callback(RemoteSearchResult::new(ResultStatus::FailedExecute)),
                    }
                }
            });
        client_handlers.insert(PacketType::SearchResponse, resp_handler);

        let socket_client = Arc::new(SocketClient::with_connect_timeout(
            Arc::new(client_handlers),
            settings.socket_thread_num.max(1),
            settings.heartbeat_interval_seconds,
            Duration::from_millis(500),
        )?);

        let state_on_close = Arc::clone(&state);
        socket_client.set_event_on_connection_close(move |dead_cid| {
            for srv in state_on_close.context.remote_servers() {
                if srv.connection_id() == dead_cid {
                    srv.set_connection_id(INVALID_CONNECTION_ID);
                    srv.set_status(RemoteMachineStatus::Disconnected);
                    state_on_close.add_to_pending(Arc::clone(srv));
                }
            }
            if let Some((_, rids)) = state_on_close.in_flight_by_conn.remove(&dead_cid) {
                for rid in rids {
                    if let Some(cb) = state_on_close.callback_manager.get_and_remove(rid) {
                        cb(RemoteSearchResult::new(ResultStatus::FailedNetwork));
                    }
                }
            }
        });

        // Initial synchronous connect attempt to all configured shards
        Self::connect_pending_once(&state, &socket_client);

        // Periodic background reconnect task
        let reconnect_ms = settings.reconnect_interval_ms.max(50);
        let state_reconn = Arc::clone(&state);
        let client_reconn = Arc::clone(&socket_client);
        socket_client.runtime_handle().spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(reconnect_ms)).await;
                if state_reconn.stopped.load(Ordering::Acquire) {
                    break;
                }
                let st = Arc::clone(&state_reconn);
                let cli = Arc::clone(&client_reconn);
                let _ = tokio::task::spawn_blocking(move || {
                    Self::connect_pending_once(&st, &cli);
                })
                .await;
            }
        });

        // 2. Inbound SocketServer for clients
        let server_slot: Arc<Mutex<Option<Arc<SocketServer>>>> = Arc::new(Mutex::new(None));
        let server_slot_req = Arc::clone(&server_slot);
        let state_for_req = Arc::clone(&state);
        let client_for_req = Arc::clone(&socket_client);

        let mut server_handlers = PacketHandlerMap::new();
        let req_handler: PacketHandler =
            Arc::new(move |local_cid: ConnectionID, packet: Packet| {
                let Some(srv) = server_slot_req.lock().clone() else {
                    return;
                };
                let st = Arc::clone(&state_for_req);
                let cli = Arc::clone(&client_for_req);
                let handle = srv.runtime_handle().clone();
                handle.spawn_blocking(move || {
                    Self::handle_search_request(&st, &cli, &srv, local_cid, packet);
                });
            });
        server_handlers.insert(PacketType::SearchRequest, req_handler);

        let socket_server = Arc::new(SocketServer::new(
            &settings.listen_addr,
            &settings.listen_port,
            Arc::new(server_handlers),
            settings.socket_thread_num.max(1),
        )?);
        *server_slot.lock() = Some(Arc::clone(&socket_server));
        let bound = socket_server.local_addr();

        self.state = Some(state);
        self.socket_client = Some(socket_client);
        self.socket_server = Some(socket_server);
        *self.shutdown_pair.0.lock() = false;
        Ok(bound)
    }

    fn connect_pending_once(state: &Arc<AggregatorRuntimeState>, client: &Arc<SocketClient>) {
        if state.stopped.load(Ordering::Acquire) {
            return;
        }
        let batch: Vec<Arc<RemoteMachine>> = {
            let mut guard = state.pending_servers.lock();
            std::mem::take(&mut *guard)
        };
        for server in batch {
            if state.stopped.load(Ordering::Acquire) {
                break;
            }
            if !server.try_begin_connect() {
                continue;
            }
            match client.connect_to_server(&server.address, &server.port) {
                Ok(cid) => {
                    server.set_connection_id(cid);
                    server.set_status(RemoteMachineStatus::Connected);
                }
                Err(ErrorCode::SocketFailedResolveEndPoint) => {
                    server.set_status(RemoteMachineStatus::Disconnected);
                }
                Err(_) => {
                    server.set_status(RemoteMachineStatus::Disconnected);
                    state.add_to_pending(server);
                }
            }
        }
    }

    fn select_target_shards(
        context: &AggregatorContext,
        remote_query: &RemoteQuery,
    ) -> (Vec<Arc<RemoteMachine>>, Option<usize>) {
        let settings = context.settings();
        let all_servers = context.remote_servers();
        let num_servers = all_servers.len();

        let routing_vtype = context
            .center_index()
            .map(|idx| idx.get_vector_value_type())
            .or_else(|| context.centers().map(|vs| vs.value_type()))
            .unwrap_or(settings.value_type);

        let meta = extract_query_meta(remote_query, routing_vtype, &settings.vector_separator);
        let requested_k = meta.requested_k;

        if settings.top_k > 0 && num_servers > 0 {
            let top_k = (settings.top_k as usize).min(num_servers);

            if let Some(center_index) = context.center_index() {
                if let Some((vec_bytes, dim)) = &meta.raw_vector {
                    if *dim == center_index.get_feature_dim() {
                        let has_meta = center_index.get_metadata().is_some();
                        let total_centers = center_index.get_num_samples().max(1) as usize;
                        let mult = (total_centers / num_servers.max(1)).max(2);
                        let search_k = (top_k * mult).max(num_servers).min(total_centers.max(1));
                        let mut qr = QueryResult::new(vec_bytes, search_k, has_meta);
                        if center_index.search_index(&mut qr, false).is_ok() {
                            let mut chosen = Vec::with_capacity(top_k);
                            let mut seen = HashSet::with_capacity(top_k);
                            for item in &qr.results {
                                if item.vid < 0 {
                                    continue;
                                }
                                let shard_id = if has_meta {
                                    decode_shard_id_from_meta(&item.meta)
                                        .unwrap_or(item.vid as usize)
                                } else {
                                    item.vid as usize
                                };
                                let mapped = if shard_id < num_servers {
                                    shard_id
                                } else {
                                    shard_id % num_servers
                                };
                                if seen.insert(mapped) {
                                    let srv = &all_servers[mapped];
                                    if srv.status() == RemoteMachineStatus::Connected {
                                        chosen.push(Arc::clone(srv));
                                    }
                                    if seen.len() >= top_k {
                                        break;
                                    }
                                }
                            }
                            return (chosen, requested_k);
                        }
                    }
                }
            } else if let Some(centers_vs) = context.centers() {
                if let Some((vec_bytes, dim)) = &meta.raw_vector {
                    if *dim == centers_vs.dimension() {
                        let cnt = (centers_vs.count().max(0) as usize).min(num_servers);
                        let mut scored: Vec<BasicResult> = Vec::with_capacity(cnt);
                        for i in 0..cnt {
                            if let Some(c_bytes) = centers_vs.get_vector(i as SizeType) {
                                let d = compute_center_distance_bytes(
                                    vec_bytes,
                                    c_bytes,
                                    centers_vs.value_type(),
                                    settings.dist_method,
                                );
                                scored.push(BasicResult::new(i as SizeType, d));
                            }
                        }
                        scored.sort_by(|a, b| a.dist.total_cmp(&b.dist));
                        let mut chosen = Vec::with_capacity(top_k);
                        for item in scored.into_iter().take(top_k) {
                            let srv = &all_servers[item.vid as usize];
                            if srv.status() == RemoteMachineStatus::Connected {
                                chosen.push(Arc::clone(srv));
                            }
                        }
                        return (chosen, requested_k);
                    }
                }
            }
        }

        let connected: Vec<Arc<RemoteMachine>> = all_servers
            .iter()
            .filter(|s| s.status() == RemoteMachineStatus::Connected)
            .cloned()
            .collect();
        (connected, requested_k)
    }

    fn handle_search_request(
        state: &Arc<AggregatorRuntimeState>,
        socket_client: &Arc<SocketClient>,
        socket_server: &Arc<SocketServer>,
        local_cid: ConnectionID,
        packet: Packet,
    ) {
        let mut req_header = packet.header;
        if req_header.connection_id == INVALID_CONNECTION_ID {
            req_header.connection_id = local_cid;
        }
        let reply_cid = req_header.connection_id;
        let reply_rid = req_header.resource_id;

        if req_header.body_length == 0 || packet.body.is_empty() {
            let fail_pkt = Packet::empty(
                PacketType::SearchResponse,
                PacketProcessStatus::Failed,
                reply_cid,
                reply_rid,
            );
            socket_server.send_packet(reply_cid, fail_pkt, None);
            return;
        }

        let Ok(remote_query) = RemoteQuery::from_bytes(&packet.body) else {
            let fail_pkt = Packet::empty(
                PacketType::SearchResponse,
                PacketProcessStatus::Failed,
                reply_cid,
                reply_rid,
            );
            socket_server.send_packet(reply_cid, fail_pkt, None);
            return;
        };

        let (selected_shards, requested_k) =
            Self::select_target_shards(&state.context, &remote_query);

        let targets: Vec<(ConnectionID, SizeType)> = selected_shards
            .iter()
            .filter_map(|srv| {
                let cid = srv.connection_id();
                if srv.status() == RemoteMachineStatus::Connected && cid != INVALID_CONNECTION_ID {
                    Some((cid, srv.vid_offset))
                } else {
                    None
                }
            })
            .collect();

        if targets.is_empty() {
            let empty_res = RemoteSearchResult::new(ResultStatus::FailedNetwork);
            if let Ok(body_bytes) = empty_res.to_bytes() {
                let hdr = PacketHeader::new(
                    PacketType::SearchResponse,
                    PacketProcessStatus::Ok,
                    body_bytes.len() as u32,
                    reply_cid,
                    reply_rid,
                );
                socket_server.send_packet(reply_cid, Packet::new(hdr, body_bytes), None);
            }
            return;
        }

        let vid_offsets: Vec<SizeType> = targets.iter().map(|&(_, off)| off).collect();
        let exec_ctx = Arc::new(AggregatorExecutionContext::new(
            targets.len(),
            vid_offsets,
            req_header,
            requested_k,
        ));
        let timeout_ms = state.context.settings().search_timeout;

        for (slot_idx, &(shard_cid, _)) in targets.iter().enumerate() {
            let exec_for_cb = Arc::clone(&exec_ctx);
            let srv_for_cb = Arc::clone(socket_server);
            let ctx_for_cb = Arc::clone(&state.context);

            let cb: AggregatorCallback = Box::new(move |shard_res: RemoteSearchResult| {
                exec_for_cb.set_result(slot_idx, shard_res);
                if exec_for_cb.is_completed_after_finish(1) {
                    Self::aggregate_and_reply(&ctx_for_cb, &srv_for_cb, &exec_for_cb);
                }
            });

            let state_for_to = Arc::clone(state);
            let rid = state.callback_manager.add(
                cb,
                timeout_ms,
                move |expired_cb: AggregatorCallback| {
                    state_for_to.untrack_in_flight(shard_cid, INVALID_CONNECTION_ID);
                    expired_cb(RemoteSearchResult::new(ResultStatus::Timeout));
                },
            );
            state.track_in_flight(shard_cid, rid);

            let out_header = PacketHeader::new(
                PacketType::SearchRequest,
                PacketProcessStatus::Ok,
                packet.body.len() as u32,
                INVALID_CONNECTION_ID,
                rid,
            );
            let out_pkt = Packet::new(out_header, packet.body.clone());

            let state_for_send = Arc::clone(state);
            socket_client.send_packet(
                shard_cid,
                out_pkt,
                Some(Box::new(move |sent_ok: bool| {
                    if !sent_ok {
                        state_for_send.untrack_in_flight(shard_cid, rid);
                        if let Some(pending_cb) =
                            state_for_send.callback_manager.get_and_remove(rid)
                        {
                            pending_cb(RemoteSearchResult::new(ResultStatus::FailedNetwork));
                        }
                    }
                })),
            );
        }
    }

    fn aggregate_and_reply(
        context: &AggregatorContext,
        socket_server: &SocketServer,
        exec_ctx: &AggregatorExecutionContext,
    ) {
        let settings = context.settings();
        let mut any_success = false;
        let mut any_timeout = false;
        let mut with_meta = false;
        let mut max_shard_k: usize = 0;
        let mut chosen_index_name: Option<String> = None;
        let mut candidates: Vec<BasicResult> = Vec::new();
        let mut any_nonzero_vid_offset = false;

        for slot in 0..exec_ctx.server_number() {
            let vid_offset = exec_ctx.vid_offset(slot);
            if vid_offset != 0 {
                any_nonzero_vid_offset = true;
            }
            let Some(shard_res) = exec_ctx.take_result(slot) else {
                continue;
            };
            match shard_res.status {
                ResultStatus::Success => {
                    any_success = true;
                    for idx_res in shard_res.all_index_results {
                        if chosen_index_name.is_none() && !idx_res.index_name.is_empty() {
                            chosen_index_name = Some(idx_res.index_name);
                        }
                        if idx_res.results.with_meta {
                            with_meta = true;
                        }
                        max_shard_k = max_shard_k.max(idx_res.results.result_num);
                        for mut r in idx_res.results.results {
                            if r.vid >= 0 {
                                r.vid = r.vid.saturating_add(vid_offset);
                                candidates.push(r);
                            }
                        }
                    }
                }
                ResultStatus::Timeout => {
                    any_timeout = true;
                }
                _ => {}
            }
        }

        let final_status = if any_success {
            ResultStatus::Success
        } else if any_timeout {
            ResultStatus::Timeout
        } else {
            ResultStatus::FailedNetwork
        };

        let mut aggregated = RemoteSearchResult::new(final_status);
        if any_success {
            candidates.sort_by(|a, b| {
                a.dist
                    .total_cmp(&b.dist)
                    .then_with(|| a.vid.cmp(&b.vid))
            });

            let target_k = exec_ctx
                .requested_k()
                .or_else(|| (max_shard_k > 0).then_some(max_shard_k))
                .unwrap_or(settings.default_max_result_number.max(1) as usize);

            let mut merged = Vec::with_capacity(candidates.len().min(target_k));
            if settings.deduplicate_vids {
                if with_meta && !any_nonzero_vid_offset {
                    // When shards use local 0..M VIDs and encode global identity in metadata,
                    // deduplicate by metadata bytes when non-empty (falling back to VID if empty).
                    let mut seen_meta: HashSet<Vec<u8>> = HashSet::new();
                    let mut seen_vids: HashSet<SizeType> = HashSet::new();
                    for item in candidates {
                        let is_new = if !item.meta.is_empty() {
                            seen_meta.insert(item.meta.clone())
                        } else {
                            seen_vids.insert(item.vid)
                        };
                        if is_new {
                            merged.push(item);
                            if merged.len() >= target_k {
                                break;
                            }
                        }
                    }
                } else {
                    let mut seen_vids: HashSet<SizeType> = HashSet::new();
                    for item in candidates {
                        if seen_vids.insert(item.vid) {
                            merged.push(item);
                            if merged.len() >= target_k {
                                break;
                            }
                        }
                    }
                }
            } else {
                merged.extend(candidates.into_iter().take(target_k));
            }

            let qr = QueryResult {
                target: Vec::new(),
                quantized_target: None,
                result_num: merged.len(),
                with_meta,
                results: merged,
                visited_nodes: 0,
            };
            let idx_name = chosen_index_name.unwrap_or_else(|| "aggregated".to_string());
            aggregated
                .all_index_results
                .push(IndexSearchResult::new(idx_name, qr));
        }

        let req_hdr = exec_ctx.request_header();
        if let Ok(body_bytes) = aggregated.to_bytes() {
            let resp_hdr = PacketHeader::new(
                PacketType::SearchResponse,
                PacketProcessStatus::Ok,
                body_bytes.len() as u32,
                req_hdr.connection_id,
                req_hdr.resource_id,
            );
            socket_server.send_packet(req_hdr.connection_id, Packet::new(resp_hdr, body_bytes), None);
        } else {
            let fail_pkt = Packet::empty(
                PacketType::SearchResponse,
                PacketProcessStatus::Failed,
                req_hdr.connection_id,
                req_hdr.resource_id,
            );
            socket_server.send_packet(req_hdr.connection_id, fail_pkt, None);
        }
    }

    pub fn run(&mut self) -> SptagResult<()> {
        self.start()?;
        let pair = Arc::clone(&self.shutdown_pair);
        {
            let (lock, cvar) = &*pair;
            let mut stopped = lock.lock();
            while !*stopped {
                cvar.wait(&mut stopped);
            }
        }
        self.shutdown();
        Ok(())
    }

    pub fn shutdown(&mut self) {
        if let Some(st) = &self.state {
            st.stopped.store(true, Ordering::Release);
        }
        if let Some(srv) = self.socket_server.take() {
            srv.shutdown();
        }
        if let Some(cli) = self.socket_client.take() {
            cli.shutdown();
        }
        let (lock, cvar) = &*self.shutdown_pair;
        let mut flag = lock.lock();
        *flag = true;
        cvar.notify_all();
    }
}

impl Drop for AggregatorService {
    fn drop(&mut self) {
        self.shutdown();
    }
}
