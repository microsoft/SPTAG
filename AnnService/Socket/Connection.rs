//! Framed async TCP `Connection`, `ConnectionManager`, `SocketServer`, and `SocketClient`
//! ported from `AnnService/inc/Socket/{Connection,ConnectionManager,Server,Client}.h` and `.cpp`.

use crate::Socket::packet::{
    ConnectionID, Packet, PacketHandlerMap, PacketHeader, PacketProcessStatus, PacketType,
    INVALID_CONNECTION_ID, MAX_PACKET_BODY_LENGTH, PACKET_HEADER_BUFFER_SIZE,
};
use dashmap::DashMap;
use parking_lot::Mutex;
use crate::Core::{ErrorCode, SptagResult};
use std::net::{SocketAddr, TcpStream as StdTcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::runtime::{Builder, Handle, Runtime};
use tokio::sync::{mpsc, watch};

/// Owns a dedicated multi-thread Tokio runtime for socket IO and shuts down safely
/// whether dropped from synchronous code or inside an outer `#[tokio::test]` runtime.
pub(crate) struct RuntimeOwner {
    runtime: Option<Runtime>,
}

impl RuntimeOwner {
    pub fn new(worker_threads: usize, thread_prefix: &str) -> SptagResult<Self> {
        let threads = worker_threads.max(1);
        let prefix = thread_prefix.to_string();
        let rt = Builder::new_multi_thread()
            .worker_threads(threads)
            .thread_name(prefix)
            .enable_all()
            .build()
            .map_err(|_| ErrorCode::Fail)?;
        Ok(Self { runtime: Some(rt) })
    }

    #[inline]
    pub fn handle(&self) -> &Handle {
        self.runtime.as_ref().expect("runtime alive").handle()
    }
}

impl Drop for RuntimeOwner {
    fn drop(&mut self) {
        if let Some(rt) = self.runtime.take() {
            if Handle::try_current().is_ok() {
                rt.shutdown_background();
            } else {
                rt.shutdown_timeout(Duration::from_millis(500));
            }
        }
    }
}

fn is_fenced_append_packet(body: &[u8]) -> bool {
    let id_sz = std::mem::size_of::<crate::Core::SizeType>();
    let hv_off = 4 + id_sz;
    if body.len() < hv_off + 4 {
        return false;
    }
    let hv_len = u32::from_le_bytes([
        body[hv_off],
        body[hv_off + 1],
        body[hv_off + 2],
        body[hv_off + 3],
    ]) as usize;
    let post_len_off = hv_off + 4 + hv_len + 4;
    if body.len() < post_len_off + 4 {
        return false;
    }
    let post_len = u32::from_le_bytes([
        body[post_len_off],
        body[post_len_off + 1],
        body[post_len_off + 2],
        body[post_len_off + 3],
    ]) as usize;
    let tok_off = post_len_off + 4 + post_len + 4;
    if body.len() < tok_off + 8 {
        return false;
    }
    let tok = u64::from_le_bytes([
        body[tok_off],
        body[tok_off + 1],
        body[tok_off + 2],
        body[tok_off + 3],
        body[tok_off + 4],
        body[tok_off + 5],
        body[tok_off + 6],
        body[tok_off + 7],
    ]);
    tok != 0
}

struct WriteCommand {
    bytes: Vec<u8>,
    callback: Option<Box<dyn FnOnce(bool) + Send + 'static>>,
}

/// Framed TCP connection matching `SPTAG::Socket::connection` (`Connection.h` / `Connection.cpp`).
pub struct Connection {
    connection_id: ConnectionID,
    remote_connection_id: AtomicU32,
    handler_map: Arc<PacketHandlerMap>,
    manager: Weak<ConnectionManager>,
    write_tx: mpsc::UnboundedSender<WriteCommand>,
    stop_tx: watch::Sender<bool>,
    stopped: AtomicBool,
    heartbeat_started: AtomicBool,
    rt_handle: Handle,
}

impl Connection {
    pub(crate) fn spawn_new(
        connection_id: ConnectionID,
        stream: TcpStream,
        handler_map: Arc<PacketHandlerMap>,
        manager: Weak<ConnectionManager>,
        rt_handle: Handle,
    ) -> Arc<Self> {
        let _ = stream.set_nodelay(true);
        let (read_half, write_half) = stream.into_split();
        let (write_tx, write_rx) = mpsc::unbounded_channel::<WriteCommand>();
        let (stop_tx, stop_rx) = watch::channel(false);

        let conn = Arc::new(Self {
            connection_id,
            remote_connection_id: AtomicU32::new(INVALID_CONNECTION_ID),
            handler_map,
            manager,
            write_tx,
            stop_tx,
            stopped: AtomicBool::new(true),
            heartbeat_started: AtomicBool::new(false),
            rt_handle: rt_handle.clone(),
        });

        let writer_conn = Arc::clone(&conn);
        let writer_stop = stop_rx.clone();
        rt_handle.spawn(async move {
            Self::writer_loop(writer_conn, write_half, write_rx, writer_stop).await;
        });

        let reader_conn = Arc::clone(&conn);
        rt_handle.spawn(async move {
            Self::reader_loop(reader_conn, read_half, stop_rx).await;
        });

        conn
    }

    pub fn start(self: &Arc<Self>) {
        if !self.stopped.swap(false, Ordering::AcqRel) {
            return;
        }
        self.send_register();
    }

    pub fn stop(&self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        self.heartbeat_started.store(false, Ordering::Release);
        let _ = self.stop_tx.send(true);
    }

    pub fn start_heartbeat(self: &Arc<Self>, interval_seconds: u32) {
        if interval_seconds == 0
            || self.stopped.load(Ordering::Acquire)
            || self.heartbeat_started.swap(true, Ordering::AcqRel)
        {
            return;
        }

        let conn = Arc::clone(self);
        let mut stop_rx = self.stop_tx.subscribe();
        let dur = Duration::from_secs(u64::from(interval_seconds));
        self.rt_handle.spawn(async move {
            loop {
                conn.send_heartbeat_once();
                tokio::select! {
                    _ = tokio::time::sleep(dur) => {
                        if conn.stopped.load(Ordering::Acquire) {
                            break;
                        }
                    }
                    _ = stop_rx.changed() => {
                        break;
                    }
                }
            }
        });
    }

    #[inline]
    pub fn connection_id(&self) -> ConnectionID {
        self.connection_id
    }

    #[inline]
    pub fn remote_connection_id(&self) -> ConnectionID {
        self.remote_connection_id.load(Ordering::Acquire)
    }

    pub fn async_send(
        &self,
        packet: Packet,
        callback: Option<Box<dyn FnOnce(bool) + Send + 'static>>,
    ) {
        if self.stopped.load(Ordering::Acquire) {
            if let Some(cb) = callback {
                cb(false);
            }
            return;
        }

        let bytes = packet.to_wire_bytes();
        if let Err(err) = self.write_tx.send(WriteCommand { bytes, callback }) {
            if let Some(cb) = err.0.callback {
                cb(false);
            }
        }
    }

    fn send_register(&self) {
        let pkt = Packet::empty(
            PacketType::RegisterRequest,
            PacketProcessStatus::Ok,
            INVALID_CONNECTION_ID,
            0,
        );
        self.async_send(pkt, None);
    }

    fn send_heartbeat_once(&self) {
        if self.stopped.load(Ordering::Acquire) {
            return;
        }
        let pkt = Packet::empty(
            PacketType::HeartbeatRequest,
            PacketProcessStatus::Ok,
            INVALID_CONNECTION_ID,
            0,
        );
        self.async_send(pkt, None);
    }

    fn handle_heartbeat_request(&self, incoming: &Packet) {
        let target_cid = incoming.header.connection_id;
        if target_cid == INVALID_CONNECTION_ID || target_cid == self.connection_id {
            let reply = Packet::empty(
                PacketType::HeartbeatResponse,
                PacketProcessStatus::Ok,
                INVALID_CONNECTION_ID,
                incoming.header.resource_id,
            );
            self.async_send(reply, None);
        } else if let Some(mgr) = self.manager.upgrade() {
            if let Some(other) = mgr.get_connection(target_cid) {
                let reply = Packet::empty(
                    PacketType::HeartbeatResponse,
                    PacketProcessStatus::Ok,
                    target_cid,
                    incoming.header.resource_id,
                );
                other.async_send(reply, None);
            }
        }
    }

    fn handle_register_request(&self, incoming: &Packet) {
        let reply = Packet::empty(
            PacketType::RegisterResponse,
            PacketProcessStatus::Ok,
            self.connection_id,
            incoming.header.resource_id,
        );
        self.async_send(reply, None);
    }

    fn handle_register_response(&self, incoming: &Packet) {
        self.remote_connection_id
            .store(incoming.header.connection_id, Ordering::Release);
    }

    fn handle_no_handler_response(&self, incoming: &Packet) {
        let pt = incoming.header.packet_type;
        if !pt.is_request_packet() {
            return;
        }
        let reply = Packet::empty(
            pt.corresponding_response_type(),
            PacketProcessStatus::Dropped,
            self.connection_id,
            incoming.header.resource_id,
        );
        self.async_send(reply, None);
    }

    fn on_connection_fail(&self) {
        if let Some(mgr) = self.manager.upgrade() {
            mgr.remove_connection(self.connection_id);
        }
    }

    async fn writer_loop(
        conn: Arc<Self>,
        mut write_half: tokio::net::tcp::OwnedWriteHalf,
        mut write_rx: mpsc::UnboundedReceiver<WriteCommand>,
        mut stop_rx: watch::Receiver<bool>,
    ) {
        loop {
            tokio::select! {
                biased;
                _ = stop_rx.changed() => {
                    if *stop_rx.borrow() {
                        break;
                    }
                }
                maybe_cmd = write_rx.recv() => {
                    let Some(cmd) = maybe_cmd else {
                        break;
                    };
                    let res = write_half.write_all(&cmd.bytes).await;
                    match res {
                        Ok(()) => {
                            if let Some(cb) = cmd.callback {
                                cb(true);
                            }
                        }
                        Err(_) => {
                            if let Some(cb) = cmd.callback {
                                cb(false);
                            }
                            conn.on_connection_fail();
                            break;
                        }
                    }
                }
            }
        }

        while let Ok(cmd) = write_rx.try_recv() {
            if let Some(cb) = cmd.callback {
                cb(false);
            }
        }
        let _ = write_half.shutdown().await;
    }

    async fn reader_loop(
        conn: Arc<Self>,
        mut read_half: tokio::net::tcp::OwnedReadHalf,
        mut stop_rx: watch::Receiver<bool>,
    ) {
        let mut header_buf = [0u8; PACKET_HEADER_BUFFER_SIZE];
        let req_sem = Arc::new(tokio::sync::Semaphore::new(256));
        let append_sem = Arc::new(tokio::sync::Semaphore::new(128));
        let mut headsync_tx: Option<mpsc::UnboundedSender<(Arc<dyn Fn(ConnectionID, Packet) + Send + Sync>, Packet)>> = None;

        loop {
            let read_hdr = tokio::select! {
                biased;
                _ = stop_rx.changed() => {
                    if *stop_rx.borrow() {
                        break;
                    }
                    continue;
                }
                res = read_half.read_exact(&mut header_buf) => res,
            };

            if read_hdr.is_err() {
                if !conn.stopped.load(Ordering::Acquire) {
                    conn.on_connection_fail();
                }
                break;
            }

            let Ok(header) = PacketHeader::read_buffer(&header_buf) else {
                conn.on_connection_fail();
                break;
            };

            if header.body_length > MAX_PACKET_BODY_LENGTH {
                conn.on_connection_fail();
                break;
            }

            let mut body = vec![0u8; header.body_length as usize];
            if header.body_length > 0 {
                let read_body = tokio::select! {
                    biased;
                    _ = stop_rx.changed() => {
                        if *stop_rx.borrow() {
                            break;
                        }
                        continue;
                    }
                    res = read_half.read_exact(&mut body) => res,
                };
                if read_body.is_err() {
                    if !conn.stopped.load(Ordering::Acquire) {
                        conn.on_connection_fail();
                    }
                    break;
                }
            }

            let packet = Packet { header, body };
            let pt = packet.header.packet_type;
            let mut found_handler = true;
            match pt {
                PacketType::HeartbeatRequest => conn.handle_heartbeat_request(&packet),
                PacketType::HeartbeatResponse => {}
                PacketType::RegisterRequest => conn.handle_register_request(&packet),
                PacketType::RegisterResponse => conn.handle_register_response(&packet),
                _ => {
                    found_handler = false;
                }
            }

            if let Some(handler) = conn.handler_map.get(&pt).cloned() {
                let cid = conn.connection_id;
                let run_inline = pt.is_response_packet()
                    || matches!(
                        pt,
                        PacketType::HeartbeatRequest
                            | PacketType::RegisterRequest
                            | PacketType::NodeRegisterRequest
                            | PacketType::RingUpdate
                            | PacketType::RingUpdateACK
                            | PacketType::RemoteLockRequest
                    );
                if run_inline {
                    handler(cid, packet);
                } else if pt == PacketType::HeadSyncRequest {
                    let tx = headsync_tx.get_or_insert_with(|| {
                        let (tx, mut rx) = mpsc::unbounded_channel::<(
                            Arc<dyn Fn(ConnectionID, Packet) + Send + Sync>,
                            Packet,
                        )>();
                        let rt = conn.rt_handle.clone();
                        conn.rt_handle.spawn(async move {
                            while let Some((h, pkt)) = rx.recv().await {
                                let _ = rt.spawn_blocking(move || h(cid, pkt)).await;
                            }
                        });
                        tx
                    });
                    let _ = tx.send((handler, packet));
                } else if pt == PacketType::AppendRequest && is_fenced_append_packet(&packet.body) {
                    conn.rt_handle.spawn_blocking(move || {
                        handler(cid, packet);
                    });
                } else {
                    let sem = if pt == PacketType::AppendRequest {
                        &append_sem
                    } else {
                        &req_sem
                    };
                    match Arc::clone(sem).try_acquire_owned() {
                        Ok(permit) => {
                            conn.rt_handle.spawn_blocking(move || {
                                let _p = permit;
                                handler(cid, packet);
                            });
                        }
                        Err(_) => {
                            let sem_c = Arc::clone(sem);
                            let rt = conn.rt_handle.clone();
                            conn.rt_handle.spawn(async move {
                                if let Ok(permit) = sem_c.acquire_owned().await {
                                    let _ = rt
                                        .spawn_blocking(move || {
                                            let _p = permit;
                                            handler(cid, packet);
                                        })
                                        .await;
                                }
                            });
                        }
                    }
                }
            } else if !found_handler {
                conn.handle_no_handler_response(&packet);
            }
        }
    }
}

/// Active connection registry matching `SPTAG::Socket::connectionManager`.
pub struct ConnectionManager {
    next_connection_id: AtomicU32,
    connections: DashMap<ConnectionID, Arc<Connection>>,
    event_on_removing: Mutex<Option<Arc<dyn Fn(ConnectionID) + Send + Sync + 'static>>>,
}

impl Default for ConnectionManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ConnectionManager {
    pub fn new() -> Self {
        Self {
            next_connection_id: AtomicU32::new(1),
            connections: DashMap::new(),
            event_on_removing: Mutex::new(None),
        }
    }

    fn alloc_connection_id(&self) -> ConnectionID {
        loop {
            let cid = self.next_connection_id.fetch_add(1, Ordering::Relaxed);
            if cid != INVALID_CONNECTION_ID && !self.connections.contains_key(&cid) {
                return cid;
            }
        }
    }

    pub fn add_connection(
        self: &Arc<Self>,
        stream: TcpStream,
        handler_map: Arc<PacketHandlerMap>,
        heartbeat_interval_seconds: u32,
        rt_handle: Handle,
    ) -> ConnectionID {
        let cid = self.alloc_connection_id();
        let conn = Connection::spawn_new(
            cid,
            stream,
            handler_map,
            Arc::downgrade(self),
            rt_handle,
        );
        self.connections.insert(cid, Arc::clone(&conn));
        conn.start();
        if heartbeat_interval_seconds > 0 {
            conn.start_heartbeat(heartbeat_interval_seconds);
        }
        cid
    }

    pub fn remove_connection(&self, connection_id: ConnectionID) {
        let Some((_, conn)) = self.connections.remove(&connection_id) else {
            return;
        };
        conn.stop();
        let cb_opt = self.event_on_removing.lock().clone();
        if let Some(cb) = cb_opt {
            cb(connection_id);
        }
    }

    pub fn get_connection(&self, connection_id: ConnectionID) -> Option<Arc<Connection>> {
        self.connections.get(&connection_id).map(|r| Arc::clone(&*r))
    }

    pub fn connection_count(&self) -> usize {
        self.connections.len()
    }

    pub fn set_event_on_removing<F>(&self, event: F)
    where
        F: Fn(ConnectionID) + Send + Sync + 'static,
    {
        *self.event_on_removing.lock() = Some(Arc::new(event));
    }

    pub fn stop_all(&self) {
        let keys: Vec<ConnectionID> = self.connections.iter().map(|e| *e.key()).collect();
        for cid in keys {
            if let Some((_, conn)) = self.connections.remove(&cid) {
                conn.stop();
            }
        }
    }
}

/// Framed TCP server listener matching `SPTAG::Socket::Server` (`Server.h` / `Server.cpp`).
pub struct SocketServer {
    local_addr: SocketAddr,
    connection_manager: Arc<ConnectionManager>,
    stop_tx: watch::Sender<bool>,
    stopped: AtomicBool,
    rt_owner: RuntimeOwner,
}

impl SocketServer {
    pub fn new(
        address: &str,
        port: &str,
        handler_map: Arc<PacketHandlerMap>,
        thread_num: usize,
    ) -> SptagResult<Self> {
        let addr_spec = format!("{}:{}", address, port);
        let mut addrs = addr_spec
            .to_socket_addrs()
            .map_err(|_| ErrorCode::SocketFailedResolveEndPoint)?;
        let bind_addr = addrs
            .next()
            .ok_or(ErrorCode::SocketFailedResolveEndPoint)?;

        let rt_owner = RuntimeOwner::new(thread_num.max(1), "sptag-srv-io")?;
        let handle = rt_owner.handle().clone();
        let (listener, local_addr) = {
            let _guard = handle.enter();
            let socket = if bind_addr.is_ipv4() {
                tokio::net::TcpSocket::new_v4().map_err(|_| ErrorCode::Fail)?
            } else {
                tokio::net::TcpSocket::new_v6().map_err(|_| ErrorCode::Fail)?
            };
            #[cfg(unix)]
            let _ = socket.set_reuseaddr(true);
            socket.bind(bind_addr).map_err(|_| ErrorCode::Fail)?;
            let lis = socket.listen(4096).map_err(|_| ErrorCode::Fail)?;
            let laddr = lis.local_addr().map_err(|_| ErrorCode::Fail)?;
            (lis, laddr)
        };

        let connection_manager = Arc::new(ConnectionManager::new());
        let (stop_tx, mut stop_rx) = watch::channel(false);

        let mgr_clone = Arc::clone(&connection_manager);
        let accept_handle = handle.clone();
        handle.spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = stop_rx.changed() => {
                        if *stop_rx.borrow() {
                            break;
                        }
                    }
                    accept_res = listener.accept() => {
                        match accept_res {
                            Ok((stream, _peer)) => {
                                mgr_clone.add_connection(
                                    stream,
                                    Arc::clone(&handler_map),
                                    0,
                                    accept_handle.clone(),
                                );
                            }
                            Err(_) => {
                                tokio::time::sleep(Duration::from_millis(5)).await;
                            }
                        }
                    }
                }
            }
        });

        Ok(Self {
            local_addr,
            connection_manager,
            stop_tx,
            stopped: AtomicBool::new(false),
            rt_owner,
        })
    }

    #[inline]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    #[inline]
    pub fn bound_port(&self) -> u16 {
        self.local_addr.port()
    }

    #[inline]
    pub fn runtime_handle(&self) -> &Handle {
        self.rt_owner.handle()
    }

    #[inline]
    pub fn connection_manager(&self) -> &Arc<ConnectionManager> {
        &self.connection_manager
    }

    pub fn send_packet(
        &self,
        connection_id: ConnectionID,
        packet: Packet,
        callback: Option<Box<dyn FnOnce(bool) + Send + 'static>>,
    ) {
        if let Some(conn) = self.connection_manager.get_connection(connection_id) {
            conn.async_send(packet, callback);
        } else if let Some(cb) = callback {
            cb(false);
        }
    }

    pub fn set_event_on_connection_close<F>(&self, event: F)
    where
        F: Fn(ConnectionID) + Send + Sync + 'static,
    {
        self.connection_manager.set_event_on_removing(event);
    }

    pub fn shutdown(&self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        let _ = self.stop_tx.send(true);
        self.connection_manager.stop_all();
    }
}

impl Drop for SocketServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Framed TCP client matching `SPTAG::Socket::Client` (`Client.h` / `Client.cpp`).
pub struct SocketClient {
    heartbeat_interval_seconds: u32,
    connect_timeout: Duration,
    connection_manager: Arc<ConnectionManager>,
    handler_map: Arc<PacketHandlerMap>,
    stopped: AtomicBool,
    rt_owner: RuntimeOwner,
}

impl SocketClient {
    pub fn new(
        handler_map: Arc<PacketHandlerMap>,
        thread_num: usize,
        heartbeat_interval_seconds: u32,
    ) -> SptagResult<Self> {
        Self::with_connect_timeout(
            handler_map,
            thread_num,
            heartbeat_interval_seconds,
            Duration::from_secs(3),
        )
    }

    pub fn with_connect_timeout(
        handler_map: Arc<PacketHandlerMap>,
        thread_num: usize,
        heartbeat_interval_seconds: u32,
        connect_timeout: Duration,
    ) -> SptagResult<Self> {
        let rt_owner = RuntimeOwner::new(thread_num.max(1), "sptag-cli-io")?;
        Ok(Self {
            heartbeat_interval_seconds,
            connect_timeout,
            connection_manager: Arc::new(ConnectionManager::new()),
            handler_map,
            stopped: AtomicBool::new(false),
            rt_owner,
        })
    }

    #[inline]
    pub fn runtime_handle(&self) -> &Handle {
        self.rt_owner.handle()
    }

    #[inline]
    pub fn connection_manager(&self) -> &Arc<ConnectionManager> {
        &self.connection_manager
    }

    pub fn connect_to_server(&self, address: &str, port: &str) -> SptagResult<ConnectionID> {
        if self.stopped.load(Ordering::Acquire) {
            return Err(ErrorCode::SocketFailedConnectToEndPoint);
        }

        let spec = format!("{}:{}", address, port);
        let endpoints: Vec<SocketAddr> = spec
            .to_socket_addrs()
            .map_err(|_| ErrorCode::SocketFailedResolveEndPoint)?
            .collect();
        if endpoints.is_empty() {
            return Err(ErrorCode::SocketFailedResolveEndPoint);
        }

        let mut connected: Option<StdTcpStream> = None;
        for ep in endpoints {
            if let Ok(stream) = StdTcpStream::connect_timeout(&ep, self.connect_timeout) {
                let _ = stream.set_nodelay(true);
                if stream.set_nonblocking(true).is_ok() {
                    connected = Some(stream);
                    break;
                }
            }
        }

        let Some(std_stream) = connected else {
            return Err(ErrorCode::SocketFailedConnectToEndPoint);
        };

        let handle = self.rt_owner.handle().clone();
        let tokio_stream = {
            let _guard = handle.enter();
            TcpStream::from_std(std_stream).map_err(|_| ErrorCode::SocketFailedConnectToEndPoint)?
        };

        let cid = self.connection_manager.add_connection(
            tokio_stream,
            Arc::clone(&self.handler_map),
            self.heartbeat_interval_seconds,
            handle,
        );
        Ok(cid)
    }

    pub fn async_connect_to_server<F>(self: &Arc<Self>, address: String, port: String, callback: F)
    where
        F: FnOnce(ConnectionID, ErrorCode) + Send + 'static,
    {
        let client = Arc::clone(self);
        self.rt_owner.handle().spawn_blocking(move || {
            match client.connect_to_server(&address, &port) {
                Ok(cid) => callback(cid, ErrorCode::Success),
                Err(ec) => callback(INVALID_CONNECTION_ID, ec),
            }
        });
    }

    pub fn send_packet(
        &self,
        connection_id: ConnectionID,
        packet: Packet,
        callback: Option<Box<dyn FnOnce(bool) + Send + 'static>>,
    ) {
        if let Some(conn) = self.connection_manager.get_connection(connection_id) {
            conn.async_send(packet, callback);
        } else if let Some(cb) = callback {
            cb(false);
        }
    }

    pub fn set_event_on_connection_close<F>(&self, event: F)
    where
        F: Fn(ConnectionID) + Send + Sync + 'static,
    {
        self.connection_manager.set_event_on_removing(event);
    }

    pub fn shutdown(&self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        self.connection_manager.stop_all();
    }
}

impl Drop for SocketClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}
