//! SPTAG `ClientOptions` and `ClientWrapper` (sync, async/future, callback, and CLI runner)
//! ported from `AnnService/inc/Client/{Options.h, ClientWrapper.h}` and `src/Client/*`.

use crate::Socket::packet::{
    ConnectionID, Packet, PacketHandler, PacketHandlerMap, PacketHeader, PacketProcessStatus,
    PacketType, ResourceID, ResourceManager, INVALID_CONNECTION_ID,
};
use crate::Socket::remote_search_query::{RemoteQuery, RemoteSearchResult, ResultStatus};
use crate::Socket::connection::SocketClient;
use dashmap::DashMap;
use parking_lot::{Condvar, Mutex};
use crate::Core::{ErrorCode, SptagResult, VectorElement};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;
use tokio::sync::oneshot;

/// Client connection & timeout options matching `SPTAG::Client::ClientOptions` (`Options.h/.cpp`).
#[derive(Debug, Clone)]
pub struct ClientOptions {
    pub server_addr: String,
    pub server_port: String,
    /// Search request timeout in milliseconds (default: `9000`).
    pub search_timeout_ms: u32,
    /// Number of pooled TCP connections (default: `1`).
    pub thread_num: u32,
    /// Number of socket IO worker threads (default: `2`).
    pub socket_thread_num: u32,
    /// Heartbeat interval in seconds (`0` disables heartbeats; default: `30`).
    pub heartbeat_interval_seconds: u32,
    /// Connect timeout in milliseconds (default: `3000`).
    pub connect_timeout_ms: u32,
    /// Optional batch query file path for `sptag-client` (`-i` / `--input`).
    pub input_file: Option<String>,
}

impl Default for ClientOptions {
    fn default() -> Self {
        Self {
            server_addr: "127.0.0.1".to_string(),
            server_port: "8000".to_string(),
            search_timeout_ms: 9000,
            thread_num: 1,
            socket_thread_num: 2,
            heartbeat_interval_seconds: 30,
            connect_timeout_ms: 3000,
            input_file: None,
        }
    }
}

impl ClientOptions {
    pub fn new(server_addr: impl Into<String>, server_port: impl Into<String>) -> Self {
        Self {
            server_addr: server_addr.into(),
            server_port: server_port.into(),
            ..Self::default()
        }
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u32) -> Self {
        self.search_timeout_ms = timeout_ms;
        self
    }

    pub fn with_threads(mut self, client_threads: u32, socket_threads: u32) -> Self {
        self.thread_num = client_threads.max(1);
        self.socket_thread_num = socket_threads.max(1);
        self
    }

    pub fn parse_args<I, S>(args: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut opts = Self::default();
        let mut has_server = false;
        let mut has_port = false;

        let mut iter = args.into_iter();
        while let Some(raw) = iter.next() {
            let arg = raw.as_ref();
            match arg {
                "-s" | "--server" => {
                    let v = iter
                        .next()
                        .ok_or_else(|| "Missing value for -s/--server".to_string())?;
                    opts.server_addr = v.as_ref().to_string();
                    has_server = true;
                }
                "-p" | "--port" => {
                    let v = iter
                        .next()
                        .ok_or_else(|| "Missing value for -p/--port".to_string())?;
                    opts.server_port = v.as_ref().to_string();
                    has_port = true;
                }
                "-t" | "--timeout" => {
                    let v = iter
                        .next()
                        .ok_or_else(|| "Missing value for -t/--timeout".to_string())?;
                    opts.search_timeout_ms = v
                        .as_ref()
                        .parse::<u32>()
                        .map_err(|_| "Invalid timeout value".to_string())?;
                }
                "-cth" | "--client-threads" => {
                    let v = iter
                        .next()
                        .ok_or_else(|| "Missing value for -cth".to_string())?;
                    opts.thread_num = v
                        .as_ref()
                        .parse::<u32>()
                        .map_err(|_| "Invalid -cth value".to_string())?
                        .max(1);
                }
                "-sth" | "--socket-threads" => {
                    let v = iter
                        .next()
                        .ok_or_else(|| "Missing value for -sth".to_string())?;
                    opts.socket_thread_num = v
                        .as_ref()
                        .parse::<u32>()
                        .map_err(|_| "Invalid -sth value".to_string())?
                        .max(1);
                }
                "-i" | "--input" => {
                    let v = iter
                        .next()
                        .ok_or_else(|| "Missing value for -i/--input".to_string())?;
                    opts.input_file = Some(v.as_ref().to_string());
                }
                "-h" | "--help" => {
                    return Err(
                        "Usage: sptag-client -s <addr> -p <port> [-t <timeout_ms>] [-cth <n>] [-sth <n>] [-i <batch_file>]"
                            .to_string(),
                    );
                }
                other => {
                    return Err(format!("Unknown argument: {}", other));
                }
            }
        }

        if !has_server || !has_port {
            return Err("Required options: -s <server_addr> -p <server_port>".to_string());
        }
        Ok(opts)
    }
}

pub type ClientCallback = Box<dyn FnOnce(RemoteSearchResult) + Send + 'static>;

#[derive(Debug, Clone, Copy)]
struct ConnectionPair {
    local_cid: ConnectionID,
    remote_cid: ConnectionID,
}

struct ClientSharedState {
    options: ClientOptions,
    connections: Vec<Mutex<ConnectionPair>>,
    spin_cursor: AtomicU32,
    unfinished_jobs: AtomicU32,
    wait_pair: (Mutex<()>, Condvar),
    in_flight_by_conn: DashMap<ConnectionID, Vec<ResourceID>>,
    callback_manager: ResourceManager<ClientCallback>,
    stopped: AtomicBool,
}

impl ClientSharedState {
    fn complete_job(&self) {
        let prev = self.unfinished_jobs.fetch_sub(1, Ordering::AcqRel);
        if prev <= 1 {
            let _guard = self.wait_pair.0.lock();
            self.wait_pair.1.notify_all();
        }
    }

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
}

/// Thread-safe client wrapper matching `SPTAG::Client::client_wrapper` (`ClientWrapper.h/.cpp`).
pub struct ClientWrapper {
    state: Arc<ClientSharedState>,
    socket_client: Arc<SocketClient>,
}

impl ClientWrapper {
    /// Connects to the target `Server` or `Aggregator` using `options`.
    pub fn connect(options: ClientOptions) -> SptagResult<Self> {
        let wrapper = Self::new(options)?;
        if !wrapper.is_available() {
            return Err(ErrorCode::SocketFailedConnectToEndPoint);
        }
        Ok(wrapper)
    }

    /// Constructs `ClientWrapper` matching C++ constructor semantics (check `is_available()`).
    pub fn new(options: ClientOptions) -> SptagResult<Self> {
        let pool_len = options.thread_num.max(1) as usize;
        let mut slots = Vec::with_capacity(pool_len);
        for _ in 0..pool_len {
            slots.push(Mutex::new(ConnectionPair {
                local_cid: INVALID_CONNECTION_ID,
                remote_cid: INVALID_CONNECTION_ID,
            }));
        }

        let state = Arc::new(ClientSharedState {
            options: options.clone(),
            connections: slots,
            spin_cursor: AtomicU32::new(0),
            unfinished_jobs: AtomicU32::new(0),
            wait_pair: (Mutex::new(()), Condvar::new()),
            in_flight_by_conn: DashMap::new(),
            callback_manager: ResourceManager::new(),
            stopped: AtomicBool::new(false),
        });

        let handler_map = Self::build_handler_map(&state);
        let socket_client = Arc::new(SocketClient::with_connect_timeout(
            handler_map,
            options.socket_thread_num.max(1) as usize,
            options.heartbeat_interval_seconds,
            Duration::from_millis(u64::from(options.connect_timeout_ms.max(100))),
        )?);

        let state_close = Arc::clone(&state);
        let client_weak = Arc::downgrade(&socket_client);
        socket_client.set_event_on_connection_close(move |dead_cid| {
            for slot in &state_close.connections {
                let mut g = slot.lock();
                if g.local_cid == dead_cid {
                    g.local_cid = INVALID_CONNECTION_ID;
                    g.remote_cid = INVALID_CONNECTION_ID;
                }
            }

            if let Some((_, rids)) = state_close.in_flight_by_conn.remove(&dead_cid) {
                for rid in rids {
                    if let Some(cb) = state_close.callback_manager.get_and_remove(rid) {
                        cb(RemoteSearchResult::new(ResultStatus::FailedNetwork));
                    }
                }
            }

            if !state_close.stopped.load(Ordering::Acquire) {
                if let Some(cli) = client_weak.upgrade() {
                    let st = Arc::clone(&state_close);
                    let cli_clone = Arc::clone(&cli);
                    cli.runtime_handle().spawn(async move {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        if st.stopped.load(Ordering::Acquire) {
                            return;
                        }
                        for slot in &st.connections {
                            if slot.lock().local_cid == INVALID_CONNECTION_ID {
                                if let Ok(new_cid) = cli_clone
                                    .connect_to_server(&st.options.server_addr, &st.options.server_port)
                                {
                                    let mut g = slot.lock();
                                    if g.local_cid == INVALID_CONNECTION_ID {
                                        g.local_cid = new_cid;
                                    } else {
                                        cli_clone
                                            .connection_manager()
                                            .remove_connection(new_cid);
                                    }
                                }
                            }
                        }
                    });
                }
            }
        });

        for slot in &state.connections {
            match socket_client.connect_to_server(&options.server_addr, &options.server_port) {
                Ok(cid) => {
                    slot.lock().local_cid = cid;
                }
                Err(ErrorCode::SocketFailedResolveEndPoint) => {
                    break;
                }
                Err(_) => {}
            }
        }

        Ok(Self {
            state,
            socket_client,
        })
    }

    fn build_handler_map(state: &Arc<ClientSharedState>) -> Arc<PacketHandlerMap> {
        let mut map = PacketHandlerMap::new();

        let state_reg = Arc::clone(state);
        let reg_handler: PacketHandler = Arc::new(move |local_cid: ConnectionID, packet: Packet| {
            for slot in &state_reg.connections {
                let mut g = slot.lock();
                if g.local_cid == local_cid {
                    g.remote_cid = packet.header.connection_id;
                    break;
                }
            }
        });
        map.insert(PacketType::RegisterResponse, reg_handler);

        let state_search = Arc::clone(state);
        let search_resp_handler: PacketHandler =
            Arc::new(move |local_cid: ConnectionID, packet: Packet| {
                let rid = packet.header.resource_id;
                state_search.untrack_in_flight(local_cid, rid);
                let Some(callback) = state_search.callback_manager.get_and_remove(rid) else {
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
        map.insert(PacketType::SearchResponse, search_resp_handler);

        Arc::new(map)
    }

    pub fn is_available(&self) -> bool {
        self.state
            .connections
            .iter()
            .any(|s| s.lock().local_cid != INVALID_CONNECTION_ID)
    }

    #[inline]
    pub fn options(&self) -> &ClientOptions {
        &self.state.options
    }

    fn acquire_connection(&self) -> ConnectionID {
        let n = self.state.connections.len();
        if n == 0 {
            return INVALID_CONNECTION_ID;
        }
        let start = self.state.spin_cursor.fetch_add(1, Ordering::Relaxed) as usize;
        for offset in 0..n {
            let idx = (start + offset) % n;
            let cid = self.state.connections[idx].lock().local_cid;
            if cid != INVALID_CONNECTION_ID {
                return cid;
            }
        }

        // Attempt a single non-spinning reconnect on slot 0 if all slots were disconnected.
        if !self.state.stopped.load(Ordering::Acquire) {
            if let Ok(new_cid) = self.socket_client.connect_to_server(
                &self.state.options.server_addr,
                &self.state.options.server_port,
            ) {
                let mut g = self.state.connections[start % n].lock();
                if g.local_cid == INVALID_CONNECTION_ID {
                    g.local_cid = new_cid;
                    return new_cid;
                } else {
                    let existing = g.local_cid;
                    drop(g);
                    self.socket_client
                        .connection_manager()
                        .remove_connection(new_cid);
                    return existing;
                }
            }
        }

        INVALID_CONNECTION_ID
    }

    /// Sends an asynchronous query using default `ClientOptions` from this wrapper.
    pub fn send_query_async<F>(&self, query: &RemoteQuery, callback: F)
    where
        F: FnOnce(RemoteSearchResult) + Send + 'static,
    {
        self.send_query_async_with_options(query, callback, &self.state.options.clone());
    }

    /// Exact C++ `ClientWrapper::SendQueryAsync` equivalent with per-request `ClientOptions`.
    pub fn send_query_async_with_options<F>(
        &self,
        query: &RemoteQuery,
        callback: F,
        options: &ClientOptions,
    ) where
        F: FnOnce(RemoteSearchResult) + Send + 'static,
    {
        let Ok(body) = query.to_bytes() else {
            callback(RemoteSearchResult::new(ResultStatus::FailedExecute));
            return;
        };

        let cid = self.acquire_connection();
        if cid == INVALID_CONNECTION_ID {
            callback(RemoteSearchResult::new(ResultStatus::FailedNetwork));
            return;
        }

        self.state.unfinished_jobs.fetch_add(1, Ordering::AcqRel);
        let state_for_done = Arc::clone(&self.state);
        let wrapped_cb: ClientCallback = Box::new(move |res: RemoteSearchResult| {
            callback(res);
            state_for_done.complete_job();
        });

        let state_for_timeout = Arc::clone(&self.state);
        let rid = self.state.callback_manager.add(
            wrapped_cb,
            options.search_timeout_ms,
            move |cb: ClientCallback| {
                state_for_timeout.untrack_in_flight(cid, INVALID_CONNECTION_ID);
                cb(RemoteSearchResult::new(ResultStatus::Timeout));
            },
        );
        self.state.track_in_flight(cid, rid);

        let header = PacketHeader::new(
            PacketType::SearchRequest,
            PacketProcessStatus::Ok,
            body.len() as u32,
            INVALID_CONNECTION_ID,
            rid,
        );
        let packet = Packet::new(header, body);

        let state_for_send = Arc::clone(&self.state);
        self.socket_client.send_packet(
            cid,
            packet,
            Some(Box::new(move |sent_ok: bool| {
                if !sent_ok {
                    state_for_send.untrack_in_flight(cid, rid);
                    if let Some(cb) = state_for_send.callback_manager.get_and_remove(rid) {
                        cb(RemoteSearchResult::new(ResultStatus::FailedNetwork));
                    }
                }
            })),
        );
    }

    /// Synchronous request-response call safe from any thread (including concurrent `std::thread` workers).
    pub fn send_query(&self, query: &RemoteQuery) -> RemoteSearchResult {
        let (tx, rx) = mpsc::sync_channel::<RemoteSearchResult>(1);
        self.send_query_async(query, move |res| {
            let _ = tx.send(res);
        });
        let grace = Duration::from_millis(u64::from(self.state.options.search_timeout_ms) + 2000);
        rx.recv_timeout(grace)
            .unwrap_or_else(|_| RemoteSearchResult::new(ResultStatus::Timeout))
    }

    /// Async/await request-response call for Tokio callers.
    pub async fn send_query_future(&self, query: &RemoteQuery) -> RemoteSearchResult {
        let (tx, rx) = oneshot::channel::<RemoteSearchResult>();
        self.send_query_async(query, move |res| {
            let _ = tx.send(res);
        });
        rx.await
            .unwrap_or_else(|_| RemoteSearchResult::new(ResultStatus::FailedNetwork))
    }

    /// Convenience synchronous search using raw binary vector payload (`QueryType::Binary`).
    pub fn search_vector<T: VectorElement>(
        &self,
        vector: &[T],
        k: usize,
        with_metadata: bool,
    ) -> RemoteSearchResult {
        let q = RemoteQuery::from_vector(vector, k, with_metadata);
        self.send_query(&q)
    }

    /// Convenience synchronous search using C++ `#<base64>` string payload (`QueryType::String`).
    pub fn search_base64_vector<T: VectorElement>(
        &self,
        vector: &[T],
        k: usize,
        with_metadata: bool,
        index_names: &[&str],
    ) -> RemoteSearchResult {
        let q = RemoteQuery::from_base64_vector(vector, k, with_metadata, index_names);
        self.send_query(&q)
    }

    /// Convenience synchronous search using text query string (`QueryType::String`).
    pub fn search_text(&self, query_string: impl Into<String>) -> RemoteSearchResult {
        let q = RemoteQuery::from_text(query_string);
        self.send_query(&q)
    }

    /// Blocks until all in-flight asynchronous queries have completed (`ClientWrapper::WaitAllFinished`).
    pub fn wait_all_finished(&self) {
        if self.state.unfinished_jobs.load(Ordering::Acquire) == 0 {
            return;
        }
        let (lock, cvar) = &self.state.wait_pair;
        let mut guard = lock.lock();
        while self.state.unfinished_jobs.load(Ordering::Acquire) > 0 {
            cvar.wait(&mut guard);
        }
    }

    /// Runs interactive stdin or batch-file client loop matching `AnnService/src/Client/main.cpp`.
    pub fn run_cli(&self, input_file: Option<&str>) -> SptagResult<()> {
        if let Some(path) = input_file {
            let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
            let reader = BufReader::new(file);
            for line_res in reader.lines() {
                let line = line_res?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let res = self.search_text(trimmed);
                Self::print_result(&res);
            }
            return Ok(());
        }

        let stdin = io::stdin();
        let mut stdout = io::stdout();
        print!("Query: ");
        let _ = stdout.flush();
        for line_res in stdin.lock().lines() {
            let line = line_res?;
            if line.is_empty() {
                break;
            }
            let res = self.search_text(line);
            Self::print_result(&res);
            print!("Query: ");
            let _ = stdout.flush();
        }
        Ok(())
    }

    pub fn print_result(result: &RemoteSearchResult) {
        println!("Status: {}", result.status as u32);
        for index_res in &result.all_index_results {
            println!("Index: {}", index_res.index_name);
            for res in &index_res.results.results {
                println!("------------------");
                print!("DocIndex: {} Distance: {}", res.vid, res.dist);
                if index_res.results.with_meta {
                    let meta_str = String::from_utf8_lossy(&res.meta);
                    print!(" MetaData: {}", meta_str);
                }
                println!();
            }
        }
    }

    pub fn shutdown(&self) {
        if self.state.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        self.socket_client.shutdown();
    }
}

impl Drop for ClientWrapper {
    fn drop(&mut self) {
        self.shutdown();
    }
}
