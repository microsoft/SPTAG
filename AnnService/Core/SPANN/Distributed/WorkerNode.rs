//! Shared networking core (`NetworkCore`), `DispatcherNode`, and `WorkerNode`
//! for distributed SPANN/SPFresh compute clusters.

use crate::Core::SPANN::Distributed::batch_append_wal::BatchAppendWAL;
use crate::Core::SPANN::Distributed::consistent_hash_ring::ConsistentHashRing;
use crate::Core::SPANN::Distributed::dispatch_coordinator::{
    DispatchCallback, DispatchCoordinator, DispatchSummary, PeerNetwork,
};
use crate::Core::SPANN::Distributed::distributed_protocol::{
    DispatchCommandType, HeadSyncEntry, NodeRegisterMsg, RemoteAppendRequest, RemoteMergeRequest,
    RingUpdateAckMsg, RingUpdateMsg, RouteTarget,
};
use crate::Core::SPANN::Distributed::insert_delivery::BatchRemoteSender;
use crate::Core::SPANN::Distributed::membership_lease::{
    LeaseGuardedPostingIO, MembershipLease,
};
use crate::Core::SPANN::Distributed::remote_lease_table::RemoteLockRouter;
use crate::Core::SPANN::Distributed::remote_posting_ops::{
    AppendCallback, BatchAppendCallback, FenceValidator, HeadSyncCallback, MergeCallback,
    RemoteLockCallback, RemotePostingOps,
};
use crate::Core::{ErrorCode, KeyValueIO, SizeType, SptagResult};
use crate::Socket::{
    ConnectionID, Packet, PacketHandlerMap, PacketHeader, PacketProcessStatus, PacketType,
    SocketClient, SocketServer, INVALID_CONNECTION_ID,
};
use parking_lot::{Mutex, RwLock};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

struct PeerTable {
    node_addrs: Vec<(String, String)>,
    peer_connections: Vec<ConnectionID>,
    peer_backoff_until: Vec<Option<Instant>>,
}

/// Shared networking infrastructure owned via `Arc<NetworkCore>` by `WorkerNode` and `DispatcherNode`.
pub struct NetworkCore {
    enabled: AtomicBool,
    local_node_index: i32,
    num_worker_nodes: AtomicI32,
    num_dispatch_nodes: i32,
    worker_node_index: i32,
    hash_ring: RwLock<Arc<ConsistentHashRing>>,
    peers: Mutex<PeerTable>,
    server: RwLock<Option<SocketServer>>,
    client: RwLock<Option<SocketClient>>,
}

impl NetworkCore {
    pub fn new(
        local_node_idx: i32,
        node_addrs: Vec<(String, String)>,
        vnode_count: i32,
        num_dispatch_nodes: i32,
        num_worker_nodes: i32,
        worker_node_index: i32,
    ) -> SptagResult<Arc<Self>> {
        if node_addrs.is_empty()
            || local_node_idx < 0
            || (local_node_idx as usize) >= node_addrs.len()
        {
            return Err(ErrorCode::LackOfInputs);
        }
        let n = node_addrs.len();
        Ok(Arc::new(Self {
            enabled: AtomicBool::new(true),
            local_node_index: local_node_idx,
            num_worker_nodes: AtomicI32::new(num_worker_nodes),
            num_dispatch_nodes,
            worker_node_index,
            hash_ring: RwLock::new(Arc::new(ConsistentHashRing::new(vnode_count))),
            peers: Mutex::new(PeerTable {
                node_addrs,
                peer_connections: vec![INVALID_CONNECTION_ID; n],
                peer_backoff_until: vec![None; n],
            }),
            server: RwLock::new(None),
            client: RwLock::new(None),
        }))
    }

    pub fn bind_sockets(
        &self,
        server_handlers: Arc<PacketHandlerMap>,
        client_handlers: Arc<PacketHandlerMap>,
    ) -> SptagResult<u16> {
        let io_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(4, 16))
            .unwrap_or(4);
        let client = SocketClient::with_connect_timeout(
            client_handlers,
            io_threads,
            30,
            Duration::from_millis(800),
        )?;
        let (host, port) = {
            let g = self.peers.lock();
            g.node_addrs[self.local_node_index as usize].clone()
        };
        let server = SocketServer::new(&host, &port, server_handlers, io_threads)?;
        let bound_port = server.bound_port();
        if port == "0" {
            let mut g = self.peers.lock();
            g.node_addrs[self.local_node_index as usize].1 = bound_port.to_string();
        }
        *self.client.write() = Some(client);
        *self.server.write() = Some(server);
        Ok(bound_port)
    }

    pub fn shutdown_sockets(&self) {
        self.enabled.store(false, Ordering::Release);
        if let Some(s) = self.server.write().take() {
            s.shutdown();
        }
        if let Some(c) = self.client.write().take() {
            c.shutdown();
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    #[inline]
    pub fn num_worker_nodes(&self) -> i32 {
        self.num_worker_nodes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn num_dispatch_nodes(&self) -> i32 {
        self.num_dispatch_nodes
    }

    #[inline]
    pub fn worker_node_index(&self) -> i32 {
        self.worker_node_index
    }

    #[inline]
    pub fn hash_ring(&self) -> Arc<ConsistentHashRing> {
        Arc::clone(&*self.hash_ring.read())
    }

    pub fn set_hash_ring(&self, ring: Arc<ConsistentHashRing>) {
        *self.hash_ring.write() = ring;
    }

    pub fn local_endpoint(&self) -> (String, String) {
        let g = self.peers.lock();
        g.node_addrs[self.local_node_index as usize].clone()
    }

    pub fn configured_worker_endpoints(&self) -> Vec<String> {
        let g = self.peers.lock();
        g.node_addrs
            .iter()
            .skip(1)
            .map(|(h, p)| MembershipLease::format_endpoint(h, p))
            .collect()
    }

    pub fn update_peer_address_table(&self, slot_endpoints: &[String]) {
        let mut g = self.peers.lock();
        let needed = 1 + slot_endpoints.len();
        if g.node_addrs.len() < needed {
            g.node_addrs.resize(needed, (String::new(), String::new()));
        }
        let addr_len = g.node_addrs.len();
        if g.peer_connections.len() < addr_len {
            g.peer_connections.resize(addr_len, INVALID_CONNECTION_ID);
        }
        if g.peer_backoff_until.len() < addr_len {
            g.peer_backoff_until.resize(addr_len, None);
        }
        for (i, ep) in slot_endpoints.iter().enumerate() {
            let node_idx = i + 1;
            if ep.is_empty() {
                g.node_addrs[node_idx] = (String::new(), String::new());
                g.peer_connections[node_idx] = INVALID_CONNECTION_ID;
                g.peer_backoff_until[node_idx] = None;
                continue;
            }
            if let Some(parsed) = MembershipLease::parse_endpoint(ep) {
                if g.node_addrs[node_idx] != parsed {
                    g.node_addrs[node_idx] = parsed;
                    g.peer_connections[node_idx] = INVALID_CONNECTION_ID;
                    g.peer_backoff_until[node_idx] = None;
                }
            }
        }
        self.num_worker_nodes
            .store(slot_endpoints.len() as i32, Ordering::Release);
    }

    pub fn connect_to_peer(&self, node_index: i32, max_retries: usize, initial_delay_ms: u64) -> bool {
        if node_index == self.local_node_index || node_index < 0 {
            return node_index == self.local_node_index;
        }
        let addr = {
            let g = self.peers.lock();
            let idx = node_index as usize;
            if idx >= g.node_addrs.len() {
                return false;
            }
            g.node_addrs[idx].clone()
        };
        if addr.0.is_empty() || addr.1.is_empty() {
            return false;
        }
        let mut delay = initial_delay_ms;
        for attempt in 0..max_retries.max(1) {
            let res = {
                let cli_guard = self.client.read();
                let Some(ref cli) = *cli_guard else {
                    return false;
                };
                cli.connect_to_server(&addr.0, &addr.1)
            };
            if let Ok(cid) = res {
                let mut g = self.peers.lock();
                if (node_index as usize) < g.peer_connections.len() {
                    g.peer_connections[node_index as usize] = cid;
                    g.peer_backoff_until[node_index as usize] = None;
                }
                return true;
            }
            if attempt + 1 < max_retries && delay > 0 {
                thread::sleep(Duration::from_millis(delay));
                delay = (delay * 2).min(1000);
            }
        }
        let mut g = self.peers.lock();
        if let Some(slot) = g.peer_backoff_until.get_mut(node_index as usize) {
            *slot = Some(Instant::now() + Duration::from_millis(250));
        }
        false
    }

    pub fn try_connect_missing_peers(&self) -> bool {
        let num_workers = self.num_worker_nodes();
        // Above 32 workers, workers maintain only the control link to Dispatcher (`node 0`)
        // proactively and open peer-to-peer data links lazily on demand, avoiding O(N^2)
        // (~1,000,000 at 1,000 nodes) idle full-mesh sockets and heartbeat tasks.
        if self.local_node_index > 0 && num_workers > 32 {
            if self.existing_peer_connection(0) != INVALID_CONNECTION_ID {
                return true;
            }
            return self.try_get_peer_connection(0) != INVALID_CONNECTION_ID;
        }

        let ring = self.hash_ring();
        let has_ring = !ring.is_empty();
        let n = self.num_nodes();
        let now = Instant::now();
        let mut to_dial = Vec::new();
        let mut cooling_down = false;

        {
            let g = self.peers.lock();
            for i in 0..n {
                if i == self.local_node_index {
                    continue;
                }
                if i > 0 && has_ring && !ring.has_node(i) {
                    continue;
                }
                let idx = i as usize;
                if idx >= g.node_addrs.len()
                    || g.node_addrs[idx].0.is_empty()
                    || g.node_addrs[idx].1.is_empty()
                {
                    continue;
                }
                let cid = g
                    .peer_connections
                    .get(idx)
                    .copied()
                    .unwrap_or(INVALID_CONNECTION_ID);
                if cid != INVALID_CONNECTION_ID {
                    if let Some(ref cli) = *self.client.read() {
                        if cli.connection_manager().get_connection(cid).is_some() {
                            continue;
                        }
                    }
                }
                if g.peer_backoff_until
                    .get(idx)
                    .and_then(|&t| t)
                    .is_some_and(|until| now < until)
                {
                    cooling_down = true;
                    continue;
                }
                to_dial.push(i);
            }
        }

        if to_dial.is_empty() {
            return !cooling_down;
        }
        if to_dial.len() == 1 {
            return self.connect_to_peer(to_dial[0], 1, 0) && !cooling_down;
        }

        let workers = to_dial.len().min(16);
        let q = Mutex::new(to_dial.into_iter().collect::< std::collections::VecDeque<_>>());
        let all_ok = AtomicBool::new(!cooling_down);
        thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| loop {
                    let Some(peer) = q.lock().pop_front() else {
                        break;
                    };
                    if !self.connect_to_peer(peer, 1, 0) {
                        all_ok.store(false, Ordering::Relaxed);
                    }
                });
            }
        });
        all_ok.load(Ordering::Relaxed)
    }
}

impl PeerNetwork for NetworkCore {
    fn existing_peer_connection(&self, node_index: i32) -> ConnectionID {
        if node_index < 0 {
            return INVALID_CONNECTION_ID;
        }
        let g = self.peers.lock();
        if let Some(&cid) = g.peer_connections.get(node_index as usize) {
            if cid != INVALID_CONNECTION_ID {
                if let Some(ref cli) = *self.client.read() {
                    if cli.connection_manager().get_connection(cid).is_some() {
                        return cid;
                    }
                }
            }
        }
        INVALID_CONNECTION_ID
    }

    fn try_get_peer_connection(&self, node_index: i32) -> ConnectionID {
        let existing = self.existing_peer_connection(node_index);
        if existing != INVALID_CONNECTION_ID {
            return existing;
        }
        if node_index < 0 {
            return INVALID_CONNECTION_ID;
        }
        {
            let g = self.peers.lock();
            if g.peer_backoff_until
                .get(node_index as usize)
                .and_then(|&t| t)
                .is_some_and(|until| Instant::now() < until)
            {
                return INVALID_CONNECTION_ID;
            }
        }
        if self.connect_to_peer(node_index, 1, 0) {
            let g = self.peers.lock();
            return g
                .peer_connections
                .get(node_index as usize)
                .copied()
                .unwrap_or(INVALID_CONNECTION_ID);
        }
        INVALID_CONNECTION_ID
    }

    fn get_peer_connection(&self, node_index: i32) -> ConnectionID {
        let existing = self.existing_peer_connection(node_index);
        if existing != INVALID_CONNECTION_ID {
            return existing;
        }
        if node_index < 0 {
            return INVALID_CONNECTION_ID;
        }
        if self.connect_to_peer(node_index, 3, 50) {
            let g = self.peers.lock();
            return g
                .peer_connections
                .get(node_index as usize)
                .copied()
                .unwrap_or(INVALID_CONNECTION_ID);
        }
        INVALID_CONNECTION_ID
    }

    fn invalidate_peer_connection(&self, node_index: i32) {
        if node_index < 0 {
            return;
        }
        let mut g = self.peers.lock();
        if let Some(slot) = g.peer_connections.get_mut(node_index as usize) {
            *slot = INVALID_CONNECTION_ID;
        }
        if let Some(bslot) = g.peer_backoff_until.get_mut(node_index as usize) {
            *bslot = None;
        }
    }

    fn num_nodes(&self) -> i32 {
        self.peers.lock().node_addrs.len() as i32
    }

    fn local_node_index(&self) -> i32 {
        self.local_node_index
    }

    fn send_packet(
        &self,
        conn_id: ConnectionID,
        pkt: Packet,
        callback: Option<Box<dyn FnOnce(bool) + Send + 'static>>,
    ) {
        if let Some(ref cli) = *self.client.read() {
            cli.send_packet(conn_id, pkt, callback);
        } else if let Some(cb) = callback {
            cb(false);
        }
    }

    fn send_server_packet(
        &self,
        conn_id: ConnectionID,
        pkt: Packet,
        callback: Option<Box<dyn FnOnce(bool) + Send + 'static>>,
    ) {
        if let Some(ref srv) = *self.server.read() {
            srv.send_packet(conn_id, pkt, callback);
        } else if let Some(cb) = callback {
            cb(false);
        }
    }
}

// ============================================================================
// DispatcherNode
// ============================================================================

struct DispatcherInner {
    core: Arc<NetworkCore>,
    dispatch: Arc<DispatchCoordinator>,
    current_ring_version: AtomicU32,
    worker_acked_version: Mutex<BTreeMap<i32, u32>>,
    authority: RwLock<Option<Arc<MembershipLease>>>,
    epoch_base: Instant,
    next_read_ns: AtomicU64,
    last_reconcile_ok: AtomicBool,
    control_mutex: Mutex<()>,
    reconcile_needed: AtomicBool,
}

impl DispatcherInner {
    #[inline]
    fn now_ns(&self) -> u64 {
        self.epoch_base.elapsed().as_nanos() as u64
    }

    #[inline]
    fn cached_authority_state(&self) -> Option<bool> {
        if self.authority.read().is_none() {
            return Some(true);
        }
        if !self.reconcile_needed.load(Ordering::Acquire)
            && self.now_ns() < self.next_read_ns.load(Ordering::Acquire)
        {
            return Some(self.last_reconcile_ok.load(Ordering::Acquire));
        }
        None
    }

    fn reconcile(&self, authority: &MembershipLease) -> bool {
        let _guard = self.control_mutex.lock();
        let now = self.now_ns();
        let forced = self.reconcile_needed.swap(false, Ordering::AcqRel);
        if !forced && now < self.next_read_ns.load(Ordering::Acquire) {
            return self.last_reconcile_ok.load(Ordering::Acquire);
        }
        let cur_ver = self.current_ring_version.load(Ordering::Acquire);
        if !forced
            && cur_ver > 0
            && self.last_reconcile_ok.load(Ordering::Acquire)
            && authority
                .peek_epoch_fence(0, Duration::from_secs(2))
                .ok()
                .flatten()
                == Some((cur_ver, true))
        {
            self.next_read_ns.store(
                self.now_ns()
                    .saturating_add(Duration::from_millis(250).as_nanos() as u64),
                Ordering::Release,
            );
            return true;
        }
        let Ok((r, _)) = authority.read() else {
            self.last_reconcile_ok.store(false, Ordering::Release);
            self.next_read_ns.store(0, Ordering::Release);
            return false;
        };
        if !r.active {
            // Control plane / operator owns staged epoch activation (`wait_and_activate_epoch`);
            // Dispatcher only adopts rosters once `r.active == true`.
            self.last_reconcile_ok.store(false, Ordering::Release);
            self.next_read_ns.store(0, Ordering::Release);
            return false;
        }
        self.core.update_peer_address_table(&r.slots);
        let ring = MembershipLease::build_ring(&r);
        let cur_ver = self.current_ring_version.load(Ordering::Acquire);
        if r.epoch != cur_ver || self.core.hash_ring().nodes() != ring.nodes() {
            self.core.set_hash_ring(ring);
            self.current_ring_version.store(r.epoch, Ordering::Release);
            if self.core.server.read().is_some() {
                self.broadcast_ring_update();
            }
        }
        self.last_reconcile_ok.store(true, Ordering::Release);
        self.next_read_ns.store(
            self.now_ns()
                .saturating_add(Duration::from_millis(250).as_nanos() as u64),
            Ordering::Release,
        );
        true
    }

    fn all_workers_acked(&self) -> bool {
        let ver = self.current_ring_version.load(Ordering::Acquire);
        if ver == 0 {
            return false;
        }
        let ring = self.core.hash_ring();
        let acks = self.worker_acked_version.lock();
        for &node_idx in ring.nodes() {
            if node_idx == self.core.local_node_index() {
                continue;
            }
            if acks.get(&node_idx).copied().unwrap_or(0) < ver {
                return false;
            }
        }
        true
    }

    fn send_ring_update_to(&self, targets: &[i32]) {
        if targets.is_empty() {
            return;
        }
        let ring = self.core.hash_ring();
        let ver = self.current_ring_version.load(Ordering::Acquire);
        if ver == 0 {
            return;
        }
        let msg = RingUpdateMsg {
            ring_version: ver,
            vnode_count: ring.vnode_count(),
            node_indices: ring.nodes().iter().copied().collect(),
        };
        let body = msg.encode();
        for &node_idx in targets {
            if node_idx == self.core.local_node_index() {
                continue;
            }
            let cid = self.core.try_get_peer_connection(node_idx);
            if cid == INVALID_CONNECTION_ID {
                continue;
            }
            let pkt = Packet {
                header: PacketHeader::new(
                    PacketType::RingUpdate,
                    PacketProcessStatus::Ok,
                    body.len() as u32,
                    INVALID_CONNECTION_ID,
                    0,
                ),
                body: body.clone(),
            };
            self.core.send_packet(cid, pkt, None);
        }
    }

    fn broadcast_ring_update(&self) {
        let targets: Vec<i32> = self.core.hash_ring().nodes().iter().copied().collect();
        self.send_ring_update_to(&targets);
    }

    fn retry_unacked_ring_updates(&self) {
        let ring = self.core.hash_ring();
        let ver = self.current_ring_version.load(Ordering::Acquire);
        if ver == 0 {
            return;
        }
        let unacked: Vec<i32> = {
            let acks = self.worker_acked_version.lock();
            ring.nodes()
                .iter()
                .copied()
                .filter(|&i| {
                    i != self.core.local_node_index() && acks.get(&i).copied().unwrap_or(0) < ver
                })
                .collect()
        };
        self.send_ring_update_to(&unacked);
    }

    fn handle_node_register(&self, msg: NodeRegisterMsg) {
        if let Some(auth) = self.authority.read().clone() {
            self.reconcile_needed.store(true, Ordering::Release);
            if !self.reconcile(&auth) {
                return;
            }
        }
        if msg.node_index <= 0 {
            return;
        }
        let matches_slot = {
            let g = self.core.peers.lock();
            g.node_addrs
                .get(msg.node_index as usize)
                .is_some_and(|(h, p)| h == &msg.host && p == &msg.port)
        };
        if !matches_slot {
            return;
        }
        self.worker_acked_version.lock().remove(&msg.node_index);
        self.core.invalidate_peer_connection(msg.node_index);
        if self.core.hash_ring().has_node(msg.node_index) {
            self.send_ring_update_to(&[msg.node_index]);
        }
    }

    fn handle_ring_update_ack(&self, msg: RingUpdateAckMsg) {
        let mut g = self.worker_acked_version.lock();
        let entry = g.entry(msg.node_index).or_insert(0);
        if msg.ring_version > *entry {
            *entry = msg.ring_version;
        }
    }
}

pub struct DispatcherNode {
    inner: Arc<DispatcherInner>,
    bg_stop: Arc<AtomicBool>,
    bg_thread: Mutex<Option<JoinHandle<()>>>,
    hb_stop: Arc<AtomicBool>,
    hb_thread: Mutex<Option<JoinHandle<()>>>,
}

impl DispatcherNode {
    pub fn initialize(
        dispatcher_addr: (String, String),
        worker_addrs: Vec<(String, String)>,
        vnode_count: i32,
    ) -> SptagResult<Self> {
        if dispatcher_addr.0.is_empty()
            || dispatcher_addr.1.is_empty()
            || worker_addrs.iter().all(|(h, p)| h.is_empty() || p.is_empty())
        {
            return Err(ErrorCode::LackOfInputs);
        }
        let num_workers = worker_addrs.len() as i32;
        let mut all_addrs = Vec::with_capacity(1 + worker_addrs.len());
        all_addrs.push(dispatcher_addr);
        all_addrs.extend(worker_addrs.iter().cloned());

        let core = NetworkCore::new(0, all_addrs, vnode_count, 1, num_workers, -1)?;
        let mut ring = ConsistentHashRing::new(vnode_count);
        for (i, (h, p)) in worker_addrs.iter().enumerate() {
            if !h.is_empty() && !p.is_empty() {
                ring.add_node((i + 1) as i32);
            }
        }
        core.set_hash_ring(Arc::new(ring));

        let dispatch = Arc::new(DispatchCoordinator::new());
        let net_arc: Arc<dyn PeerNetwork> = core.clone();
        dispatch.set_network(Arc::downgrade(&net_arc));

        Ok(Self {
            inner: Arc::new(DispatcherInner {
                core,
                dispatch,
                current_ring_version: AtomicU32::new(1),
                worker_acked_version: Mutex::new(BTreeMap::new()),
                authority: RwLock::new(None),
                epoch_base: Instant::now(),
                next_read_ns: AtomicU64::new(0),
                last_reconcile_ok: AtomicBool::new(false),
                control_mutex: Mutex::new(()),
                reconcile_needed: AtomicBool::new(true),
            }),
            bg_stop: Arc::new(AtomicBool::new(false)),
            bg_thread: Mutex::new(None),
            hb_stop: Arc::new(AtomicBool::new(false)),
            hb_thread: Mutex::new(None),
        })
    }

    pub fn start(&self) -> SptagResult<u16> {
        let mut server_handlers = PacketHandlerMap::new();
        let mut client_handlers = PacketHandlerMap::new();

        {
            let inner = Arc::clone(&self.inner);
            server_handlers.insert(
                PacketType::NodeRegisterRequest,
                Arc::new(move |_cid: ConnectionID, pkt: Packet| {
                    if let Some(msg) = NodeRegisterMsg::decode(&pkt.body) {
                        inner.handle_node_register(msg);
                    }
                }),
            );
        }
        {
            let inner = Arc::clone(&self.inner);
            server_handlers.insert(
                PacketType::RingUpdateACK,
                Arc::new(move |_cid: ConnectionID, pkt: Packet| {
                    if let Some(msg) = RingUpdateAckMsg::decode(&pkt.body) {
                        inner.handle_ring_update_ack(msg);
                    }
                }),
            );
        }
        {
            let dc = Arc::clone(&self.inner.dispatch);
            server_handlers.insert(
                PacketType::DispatchCommand,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    dc.handle_dispatch_command(cid, pkt);
                }),
            );
        }
        {
            let dc = Arc::clone(&self.inner.dispatch);
            server_handlers.insert(
                PacketType::DispatchResult,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    dc.handle_dispatch_result(cid, pkt);
                }),
            );
        }
        {
            let dc = Arc::clone(&self.inner.dispatch);
            client_handlers.insert(
                PacketType::DispatchResult,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    dc.handle_dispatch_result(cid, pkt);
                }),
            );
        }

        let bound_port = self
            .inner
            .core
            .bind_sockets(Arc::new(server_handlers), Arc::new(client_handlers))?;

        let inner = Arc::clone(&self.inner);
        let stop = Arc::clone(&self.bg_stop);
        stop.store(false, Ordering::Release);
        let handle = thread::Builder::new()
            .name("sptag-disp-bg".to_string())
            .spawn(move || {
                let mut delay_ms = 100u64;
                while !stop.load(Ordering::Acquire) {
                    let has_auth = if let Some(auth) = inner.authority.read().clone() {
                        inner.reconcile(&auth);
                        true
                    } else {
                        false
                    };
                    let all_conn = inner.core.try_connect_missing_peers();
                    if inner.current_ring_version.load(Ordering::Acquire) > 0 {
                        inner.retry_unacked_ring_updates();
                    }
                    if all_conn && inner.all_workers_acked() && !has_auth {
                        break;
                    }
                    thread::sleep(Duration::from_millis(delay_ms));
                    delay_ms = (delay_ms + 50).min(if has_auth { 200 } else { 1000 });
                }
            })
            .map_err(|_| ErrorCode::Fail)?;
        *self.bg_thread.lock() = Some(handle);
        Ok(bound_port)
    }

    pub fn local_endpoint(&self) -> (String, String) {
        self.inner.core.local_endpoint()
    }

    pub fn hash_ring(&self) -> Arc<ConsistentHashRing> {
        self.inner.core.hash_ring()
    }

    pub fn current_ring_version(&self) -> u32 {
        self.inner.current_ring_version.load(Ordering::Acquire)
    }

    pub fn set_authority(&self, authority: Option<Arc<MembershipLease>>) {
        *self.inner.authority.write() = authority;
        self.inner.next_read_ns.store(0, Ordering::Release);
        self.inner.reconcile_needed.store(true, Ordering::Release);
    }

    #[inline]
    pub fn cached_authority_state(&self) -> Option<bool> {
        self.inner.cached_authority_state()
    }

    #[inline]
    pub fn mark_reconcile_needed(&self) {
        self.inner.reconcile_needed.store(true, Ordering::Release);
    }

    pub fn ensure_authority(&self) -> bool {
        if let Some(ok) = self.inner.cached_authority_state() {
            return ok;
        }
        let Some(auth) = self.inner.authority.read().clone() else {
            return true;
        };
        self.inner.reconcile(&auth)
    }

    pub fn refresh_authority(&self) -> bool {
        let Some(auth) = self.inner.authority.read().clone() else {
            return true;
        };
        self.inner.reconcile_needed.store(true, Ordering::Release);
        self.inner.reconcile(&auth)
    }

    pub fn all_workers_acked(&self) -> bool {
        self.inner.all_workers_acked()
    }

    pub fn set_local_worker_index(&self, idx: i32) {
        self.inner.dispatch.set_local_worker_index(idx);
    }

    pub fn broadcast_dispatch_command(&self, cmd_type: DispatchCommandType, round: u32) -> u64 {
        if let Some(auth) = self.inner.authority.read().clone() {
            if !self.inner.reconcile(&auth) {
                return 0;
            }
            let ring = self.inner.core.hash_ring();
            return self
                .inner
                .dispatch
                .broadcast_dispatch_command(cmd_type, round, Some(ring.nodes()));
        }
        self.inner
            .dispatch
            .broadcast_dispatch_command(cmd_type, round, None)
    }

    pub fn wait_for_dispatch_result(&self, dispatch_id: u64, timeout: Duration) -> DispatchSummary {
        let res = self
            .inner
            .dispatch
            .wait_for_dispatch_result(dispatch_id, timeout);
        if res.timed_out || !res.unavailable_nodes.is_empty() {
            self.inner.reconcile_needed.store(true, Ordering::Release);
        }
        res
    }

    pub fn wait_for_all_results(&self, dispatch_id: u64, timeout: Duration) -> Vec<f64> {
        let res = self.wait_for_dispatch_result(dispatch_id, timeout);
        if res.timed_out {
            Vec::new()
        } else {
            res.wall_times
        }
    }

    pub fn start_heartbeat(&self, interval: Duration) {
        if interval.is_zero() || self.hb_thread.lock().is_some() {
            return;
        }
        self.hb_stop.store(false, Ordering::Release);
        let stop = Arc::clone(&self.hb_stop);
        let inner = Arc::clone(&self.inner);
        let h = thread::Builder::new()
            .name("sptag-disp-hb".to_string())
            .spawn(move || {
                let mut round = 0u32;
                let step = Duration::from_millis(50);
                let ticks = (interval.as_millis() / step.as_millis()).max(1);
                while !stop.load(Ordering::Acquire) {
                    let members = inner.core.hash_ring();
                    let _ = inner.dispatch.broadcast_dispatch_command(
                        DispatchCommandType::Heartbeat,
                        round,
                        Some(members.nodes()),
                    );
                    round = round.wrapping_add(1);
                    for _ in 0..ticks {
                        if stop.load(Ordering::Acquire) {
                            return;
                        }
                        thread::sleep(step);
                    }
                }
            })
            .ok();
        *self.hb_thread.lock() = h;
    }

    pub fn stop_heartbeat(&self) {
        self.hb_stop.store(true, Ordering::Release);
        if let Some(h) = self.hb_thread.lock().take() {
            let _ = h.join();
        }
    }

    pub fn shutdown(&self) {
        self.stop_heartbeat();
        self.bg_stop.store(true, Ordering::Release);
        if let Some(h) = self.bg_thread.lock().take() {
            let _ = h.join();
        }
        self.inner.dispatch.clear_dispatch_callback();
        self.inner.core.shutdown_sockets();
    }
}

impl Drop for DispatcherNode {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ============================================================================
// WorkerNode
// ============================================================================

#[derive(Default)]
pub struct RouteStats {
    pub local: AtomicUsize,
    pub remote: AtomicUsize,
    pub disabled: AtomicUsize,
}

struct WorkerInner {
    core: Arc<NetworkCore>,
    dispatch: Arc<DispatchCoordinator>,
    remote_ops: Arc<RemotePostingOps>,
    config_vnodes: i32,
    node_stores: Vec<String>,
    bound_epoch: AtomicU32,
    rebinding: AtomicBool,
    dispatcher_view_received: AtomicBool,
    authority: RwLock<Option<Arc<MembershipLease>>>,
    leased_io: RwLock<Option<Arc<LeaseGuardedPostingIO>>>,
    bind_mutex: Mutex<()>,

    append_queue: Mutex<HashMap<i32, Vec<RemoteAppendRequest>>>,
    merge_queue: Mutex<HashMap<i32, BTreeSet<(i32, SizeType)>>>,
    route_stats: RouteStats,
}

impl WorkerInner {
    fn send_node_register(&self) {
        let local_idx = self.core.local_node_index();
        let (host, port) = self.core.local_endpoint();
        let worker_idx = (local_idx - 1).max(0) as usize;
        let store = if self.node_stores.is_empty() {
            String::new()
        } else {
            self.node_stores[worker_idx % self.node_stores.len()].clone()
        };
        let msg = NodeRegisterMsg {
            node_index: local_idx,
            host,
            port,
            store,
        };
        let body = msg.encode();
        let cid = self.core.get_peer_connection(0);
        if cid != INVALID_CONNECTION_ID {
            let pkt = Packet {
                header: PacketHeader::new(
                    PacketType::NodeRegisterRequest,
                    PacketProcessStatus::Ok,
                    body.len() as u32,
                    INVALID_CONNECTION_ID,
                    0,
                ),
                body,
            };
            self.core.send_packet(cid, pkt, None);
        }
    }

    fn handle_ring_update(&self, msg: RingUpdateMsg) {
        let new_ring = ConsistentHashRing::from_nodes(msg.vnode_count, msg.node_indices);
        let pinned_epoch = self.bound_epoch.load(Ordering::Acquire);
        if pinned_epoch != 0 {
            let pinned = self.core.hash_ring();
            if msg.ring_version != pinned_epoch
                || pinned.nodes() != new_ring.nodes()
                || pinned.vnode_count() != new_ring.vnode_count()
            {
                return;
            }
        } else {
            self.core.set_hash_ring(Arc::new(new_ring));
        }

        let ack = RingUpdateAckMsg {
            node_index: self.core.local_node_index(),
            ring_version: msg.ring_version,
        };
        let body = ack.encode();
        let cid = self.core.get_peer_connection(0);
        if cid != INVALID_CONNECTION_ID {
            let pkt = Packet {
                header: PacketHeader::new(
                    PacketType::RingUpdateACK,
                    PacketProcessStatus::Ok,
                    body.len() as u32,
                    INVALID_CONNECTION_ID,
                    0,
                ),
                body,
            };
            self.core.send_packet(cid, pkt, None);
        }
        self.dispatcher_view_received.store(true, Ordering::Release);
    }
}

pub struct WorkerNode {
    inner: Arc<WorkerInner>,
    bg_stop: Arc<AtomicBool>,
    bg_thread: Mutex<Option<JoinHandle<()>>>,
}

impl WorkerNode {
    /// Initializes a distributed compute worker (`worker_index` is 0-based; internal network slot is `worker_index + 1`).
    pub fn initialize(
        worker_index: i32,
        dispatcher_addr: (String, String),
        worker_addrs: Vec<(String, String)>,
        store_addrs: Vec<String>,
        vnode_count: i32,
    ) -> SptagResult<Arc<Self>> {
        if store_addrs.is_empty()
            || dispatcher_addr.0.is_empty()
            || dispatcher_addr.1.is_empty()
            || worker_index < 0
            || (worker_index as usize) >= worker_addrs.len()
            || worker_addrs[worker_index as usize].0.is_empty()
            || worker_addrs[worker_index as usize].1.is_empty()
        {
            return Err(ErrorCode::LackOfInputs);
        }
        let num_workers = worker_addrs.len() as i32;
        let mut all_addrs = Vec::with_capacity(1 + worker_addrs.len());
        all_addrs.push(dispatcher_addr);
        all_addrs.extend(worker_addrs);

        let internal_idx = worker_index + 1;
        let core = NetworkCore::new(internal_idx, all_addrs, vnode_count, 1, num_workers, worker_index)?;

        let dispatch = Arc::new(DispatchCoordinator::new());
        let remote_ops = RemotePostingOps::new();
        let net_arc: Arc<dyn PeerNetwork> = core.clone();
        dispatch.set_network(Arc::downgrade(&net_arc));
        remote_ops.set_network(Arc::downgrade(&net_arc));

        Ok(Arc::new(Self {
            inner: Arc::new(WorkerInner {
                core,
                dispatch,
                remote_ops,
                config_vnodes: vnode_count.max(1),
                node_stores: store_addrs,
                bound_epoch: AtomicU32::new(0),
                rebinding: AtomicBool::new(false),
                dispatcher_view_received: AtomicBool::new(false),
                authority: RwLock::new(None),
                leased_io: RwLock::new(None),
                bind_mutex: Mutex::new(()),
                append_queue: Mutex::new(HashMap::new()),
                merge_queue: Mutex::new(HashMap::new()),
                route_stats: RouteStats::default(),
            }),
            bg_stop: Arc::new(AtomicBool::new(false)),
            bg_thread: Mutex::new(None),
        }))
    }

    pub fn start(&self) -> SptagResult<u16> {
        let mut server_handlers = PacketHandlerMap::new();
        let mut client_handlers = PacketHandlerMap::new();

        {
            let ops = Arc::clone(&self.inner.remote_ops);
            server_handlers.insert(
                PacketType::AppendRequest,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    ops.handle_append_request(cid, pkt);
                }),
            );
        }
        {
            let ops = Arc::clone(&self.inner.remote_ops);
            server_handlers.insert(
                PacketType::BatchAppendRequest,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    ops.handle_batch_append_request(cid, pkt);
                }),
            );
        }
        {
            let ops = Arc::clone(&self.inner.remote_ops);
            server_handlers.insert(
                PacketType::HeadSyncRequest,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    ops.handle_head_sync_request(cid, pkt);
                }),
            );
        }
        {
            let ops = Arc::clone(&self.inner.remote_ops);
            server_handlers.insert(
                PacketType::RemoteLockRequest,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    ops.handle_remote_lock_request(cid, pkt);
                }),
            );
        }
        {
            let ops = Arc::clone(&self.inner.remote_ops);
            server_handlers.insert(
                PacketType::MergeRequest,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    ops.handle_merge_request(cid, pkt);
                }),
            );
        }
        {
            let dc = Arc::clone(&self.inner.dispatch);
            server_handlers.insert(
                PacketType::DispatchCommand,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    dc.handle_dispatch_command(cid, pkt);
                }),
            );
        }
        {
            let dc = Arc::clone(&self.inner.dispatch);
            server_handlers.insert(
                PacketType::DispatchResult,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    dc.handle_dispatch_result(cid, pkt);
                }),
            );
        }
        {
            let inner = Arc::clone(&self.inner);
            server_handlers.insert(
                PacketType::RingUpdate,
                Arc::new(move |_cid: ConnectionID, pkt: Packet| {
                    if let Some(msg) = RingUpdateMsg::decode(&pkt.body) {
                        inner.handle_ring_update(msg);
                    }
                }),
            );
        }

        // Client response handlers
        {
            let ops = Arc::clone(&self.inner.remote_ops);
            client_handlers.insert(
                PacketType::AppendResponse,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    ops.handle_append_response(cid, pkt);
                }),
            );
        }
        {
            let ops = Arc::clone(&self.inner.remote_ops);
            client_handlers.insert(
                PacketType::BatchAppendResponse,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    ops.handle_batch_append_response(cid, pkt);
                }),
            );
        }
        {
            let ops = Arc::clone(&self.inner.remote_ops);
            client_handlers.insert(
                PacketType::RemoteLockResponse,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    ops.handle_remote_lock_response(cid, pkt);
                }),
            );
        }
        {
            let dc = Arc::clone(&self.inner.dispatch);
            client_handlers.insert(
                PacketType::DispatchResult,
                Arc::new(move |cid: ConnectionID, pkt: Packet| {
                    dc.handle_dispatch_result(cid, pkt);
                }),
            );
        }

        let bound_port = self
            .inner
            .core
            .bind_sockets(Arc::new(server_handlers), Arc::new(client_handlers))?;

        let inner = Arc::clone(&self.inner);
        let stop = Arc::clone(&self.bg_stop);
        stop.store(false, Ordering::Release);
        let handle = thread::Builder::new()
            .name(format!("sptag-wrk-bg-{}", inner.core.worker_node_index()))
            .spawn(move || {
                let mut delay_ms = 100u64;
                while !stop.load(Ordering::Acquire) {
                    let ring_ready = inner.dispatcher_view_received.load(Ordering::Acquire)
                        && inner.core.hash_ring().node_count() > 0;
                    if !ring_ready {
                        inner.send_node_register();
                    }
                    let all_conn = inner.core.try_connect_missing_peers();
                    if inner.remote_ops.headsync_backlog_len() > 0 {
                        inner.remote_ops.drain_headsync_backlog(64);
                    }

                    // Keep background self-healing loop alive across the process lifetime so
                    // restarted peers / transient TCP drops automatically reconnect and drain
                    // HeadSync fast-path backlogs!
                    let sleep_ms = if all_conn && ring_ready {
                        delay_ms = 250;
                        250
                    } else {
                        let cur = delay_ms;
                        delay_ms = (delay_ms + 100).min(1000);
                        cur
                    };
                    let step = 50u64;
                    let mut waited = 0u64;
                    while waited < sleep_ms && !stop.load(Ordering::Acquire) {
                        let chunk = (sleep_ms - waited).min(step);
                        thread::sleep(Duration::from_millis(chunk));
                        waited += chunk;
                    }
                }
            })
            .map_err(|_| ErrorCode::Fail)?;
        *self.bg_thread.lock() = Some(handle);
        Ok(bound_port)
    }

    pub fn bind_postings(
        &self,
        backing: Arc<dyn KeyValueIO>,
        base_key: SizeType,
    ) -> SptagResult<Arc<dyn KeyValueIO>> {
        self.bind_layer(backing, base_key, 0)
    }

    pub(crate) fn bind_layer(
        &self,
        backing: Arc<dyn KeyValueIO>,
        base_key: SizeType,
        layer: usize,
    ) -> SptagResult<Arc<dyn KeyValueIO>> {
        let _guard = self.inner.bind_mutex.lock();
        let authority = match self.inner.authority.read().clone() {
            Some(a) => a,
            None => Arc::new(MembershipLease::new(Arc::clone(&backing))),
        };
        let configured = self.inner.core.configured_worker_endpoints();
        let idx = self.inner.core.local_node_index() as u32;
        let self_endpoint = configured
            .get((idx - 1) as usize)
            .filter(|s| !s.is_empty())
            .cloned()
            .ok_or(ErrorCode::Fail)?;

        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            match authority.read() {
                Err(ErrorCode::KeyNotFound) if self.grant_epoch() == 0 => {
                    let legacy = backing.scan_prefix("wal/rappend/", 1, Duration::from_secs(5))?;
                    if !legacy.is_empty() {
                        return Err(ErrorCode::KeyConflict);
                    }
                    match authority.bootstrap(&configured, self.inner.config_vnodes as u32) {
                        Ok(()) | Err(ErrorCode::KeyConflict) => continue,
                        Err(e) => return Err(e),
                    }
                }
                Ok((r, _)) => {
                    let slot_i = (idx - 1) as usize;
                    if slot_i >= r.slots.len()
                        || r.slots[slot_i] != self_endpoint
                        || (self.grant_epoch() != 0 && self.grant_epoch() != r.epoch)
                    {
                        break;
                    }
                    if !r.active {
                        return Err(ErrorCode::KeyConflict);
                    }
                    self.inner.core.update_peer_address_table(&r.slots);
                    let io = Arc::new(LeaseGuardedPostingIO::for_layer(
                        Arc::clone(&backing),
                        Arc::clone(&authority),
                        &r,
                        idx,
                        base_key,
                        layer,
                        if layer == 0 { None } else { Some(self.inner.leased_io.read().clone().ok_or(ErrorCode::KeyConflict)?) },
                    )?);
                    self.inner.bound_epoch.store(r.epoch, Ordering::Release);
                    self.inner
                        .core
                        .set_hash_ring(MembershipLease::build_ring(&r));
                    self.inner.remote_ops.set_grant_epoch(r.epoch);
                    *self.inner.authority.write() = Some(Arc::clone(&authority));
                    if layer == 0 {
                        *self.inner.leased_io.write() = Some(Arc::clone(&io));
                    }
                    return Ok(io);
                }
                Err(_) => break,
            }
        }
        Err(ErrorCode::KeyConflict)
    }

    pub fn set_authority(&self, authority: Arc<MembershipLease>) {
        *self.inner.authority.write() = Some(authority);
    }

    pub fn authority(&self) -> Option<Arc<MembershipLease>> {
        self.inner.authority.read().clone()
    }

    #[inline]
    pub fn grant_epoch(&self) -> u32 {
        self.inner.bound_epoch.load(Ordering::Acquire)
    }

    /// Returns `true` when this worker holds an active, non-revoked slot lease (or is running
    /// in static non-leased mode without a bound `LeaseGuardedPostingIO`).
    pub fn has_healthy_grant(&self) -> bool {
        if !self.is_enabled() || self.inner.rebinding.load(Ordering::Acquire) {
            return false;
        }
        match self.inner.leased_io.read().as_ref() {
            Some(io) => io.has_write_grant(),
            None => self.authority().is_none(),
        }
    }

    /// Checks whether `MembershipLease` has activated a newer epoch `r.epoch > self.grant_epoch()`
    /// in which this worker's `(slot, endpoint)` is still an active member. If so, surrenders any
    /// old epoch lease, updates peer endpoints, and resets `bound_epoch` to `0` so the caller can
    /// immediately re-bind (`SpannIndex::set_worker`) onto `r.epoch` with zero process restart!
    pub fn prepare_rebind_if_epoch_advanced(&self) -> bool {
        if !self.is_enabled() {
            return false;
        }
        let Some(auth) = self.inner.authority.read().clone() else {
            return false;
        };
        let cur_ep = self.grant_epoch();
        let local_idx = self.inner.core.local_node_index();
        if cur_ep > 0 && local_idx > 0 {
            if let Ok(Some((fenced_ep, fenced_active))) =
                auth.peek_epoch_fence(local_idx as usize, Duration::from_secs(2))
            {
                if fenced_ep <= cur_ep || !fenced_active {
                    return false;
                }
            }
        }
        let Ok((r, _)) = auth.read() else {
            return false;
        };
        if !r.active || r.epoch <= cur_ep {
            return false;
        }
        if local_idx <= 0 {
            return false;
        }
        let slot_i = (local_idx - 1) as usize;
        let (h, p) = self.inner.core.local_endpoint();
        let self_ep = MembershipLease::format_endpoint(&h, &p);
        if slot_i >= r.slots.len() || r.slots[slot_i] != self_ep {
            return false;
        }

        let _guard = self.inner.bind_mutex.lock();
        if self.grant_epoch() >= r.epoch || self.inner.rebinding.swap(true, Ordering::AcqRel) {
            return false;
        }
        if let Some(old_io) = self.inner.leased_io.write().take() {
            old_io.shut_down();
        }
        self.inner.core.update_peer_address_table(&r.slots);
        self.inner.bound_epoch.store(0, Ordering::Release);
        self.inner
            .dispatcher_view_received
            .store(false, Ordering::Release);
        true
    }

    pub fn finish_rebind(&self, success: bool) {
        if !success {
            if let Some(io) = self.inner.leased_io.write().take() {
                io.shut_down();
            }
            self.inner.bound_epoch.store(0, Ordering::Release);
        }
        self.inner.rebinding.store(false, Ordering::Release);
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.inner.core.is_enabled()
    }

    #[inline]
    pub fn local_node_index(&self) -> i32 {
        self.inner.core.local_node_index()
    }

    #[inline]
    pub fn worker_node_index(&self) -> i32 {
        self.inner.core.worker_node_index()
    }

    #[inline]
    pub fn num_worker_nodes(&self) -> i32 {
        self.inner.core.num_worker_nodes()
    }

    #[inline]
    pub fn num_dispatch_nodes(&self) -> i32 {
        self.inner.core.num_dispatch_nodes()
    }

    #[inline]
    pub fn local_endpoint(&self) -> (String, String) {
        self.inner.core.local_endpoint()
    }

    #[inline]
    pub fn hash_ring(&self) -> Arc<ConsistentHashRing> {
        self.inner.core.hash_ring()
    }

    pub fn set_hash_ring(&self, ring: Arc<ConsistentHashRing>) {
        self.inner.core.set_hash_ring(ring);
    }

    pub fn wait_for_ring(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if self.hash_ring().node_count() > 0 {
                return true;
            }
            thread::sleep(Duration::from_millis(25));
        }
        false
    }

    pub fn get_owner(&self, head_id: SizeType) -> RouteTarget {
        if !self.is_enabled() {
            self.inner.route_stats.disabled.fetch_add(1, Ordering::Relaxed);
            return RouteTarget {
                node_index: self.local_node_index(),
                is_local: true,
            };
        }
        let ring = self.hash_ring();
        if ring.is_empty() {
            self.inner.route_stats.local.fetch_add(1, Ordering::Relaxed);
            return RouteTarget {
                node_index: self.local_node_index(),
                is_local: true,
            };
        }
        let owner = ring.get_owner(head_id);
        let is_local = owner == self.local_node_index();
        if is_local {
            self.inner.route_stats.local.fetch_add(1, Ordering::Relaxed);
        } else {
            self.inner.route_stats.remote.fetch_add(1, Ordering::Relaxed);
        }
        RouteTarget {
            node_index: owner,
            is_local,
        }
    }

    pub fn route_stats(&self) -> &RouteStats {
        &self.inner.route_stats
    }

    pub fn resolve_current_route(&self, head_id: SizeType) -> Option<(u32, String)> {
        let auth = self.authority()?;
        let (r, _) = auth.read().ok()?;
        if !r.active {
            return None;
        }
        let target = MembershipLease::build_ring(&r).get_owner(head_id);
        if target <= 0 {
            return None;
        }
        let ep = r.slots.get((target - 1) as usize)?.clone();
        Some((r.epoch, ep))
    }

    fn resolve_failed_route(&self, head_id: SizeType, res: SptagResult<()>) -> SptagResult<()> {
        if res.is_ok() {
            return res;
        }
        if let Some((cur_epoch, _)) = self.resolve_current_route(head_id) {
            if cur_epoch != self.grant_epoch() {
                return Err(ErrorCode::KeyConflict);
            }
        }
        res
    }

    // ---- Callback & WAL registration ----

    pub fn claim_callback_ownership(&self, layer: usize, owner_tag: usize) {
        self.inner.remote_ops.claim_callback_ownership(layer, owner_tag);
    }

    pub fn clear_callbacks_if_owner(&self, layer: usize, owner_tag: usize) -> bool {
        self.inner.remote_ops.clear_callbacks_if_owner(layer, owner_tag)
    }

    pub fn clear_callbacks(&self) {
        self.inner.remote_ops.clear_all_callbacks();
    }

    pub fn set_append_callback(&self, layer: usize, cb: AppendCallback) {
        self.inner.remote_ops.set_append_callback(layer, cb);
    }

    pub fn set_batch_append_callback(&self, layer: usize, cb: BatchAppendCallback) {
        self.inner.remote_ops.set_batch_append_callback(layer, cb);
    }

    pub fn set_head_sync_callback(&self, layer: usize, cb: HeadSyncCallback) {
        self.inner.remote_ops.set_head_sync_callback(layer, cb);
    }

    pub fn set_remote_lock_callback(&self, layer: usize, cb: RemoteLockCallback) {
        self.inner.remote_ops.set_remote_lock_callback(layer, cb);
    }

    pub fn set_fence_validator(&self, layer: usize, cb: FenceValidator) {
        self.inner.remote_ops.set_fence_validator(layer, cb);
    }

    pub fn set_merge_callback(&self, layer: usize, cb: MergeCallback) {
        self.inner.remote_ops.set_merge_callback(layer, cb);
    }

    pub fn set_dispatch_callback(&self, cb: DispatchCallback) {
        self.inner.dispatch.set_dispatch_callback(cb);
    }

    pub fn clear_dispatch_callback(&self) {
        self.inner.dispatch.clear_dispatch_callback();
    }

    pub fn set_batch_append_wal(&self, wal: Option<Arc<BatchAppendWAL>>) {
        self.inner.remote_ops.set_batch_append_wal(wal);
    }

    pub(crate) fn batch_append_wal(&self) -> Option<Arc<BatchAppendWAL>> {
        self.inner.remote_ops.batch_append_wal()
    }

    pub fn recover_pending_batch_append_wal(&self) -> SptagResult<()> {
        self.inner.remote_ops.recover_pending_batches()
    }

    pub fn has_pending_local_wal(&self) -> bool {
        self.inner.remote_ops.has_pending_local_wal()
    }

    pub fn set_rpc_timeout_sec(&self, sec: i32) {
        self.inner.remote_ops.set_rpc_timeout_sec(sec);
    }

    pub fn set_rpc_retry(&self, retries: i32) {
        self.inner.remote_ops.set_rpc_retry(retries);
    }

    pub fn set_rpc_chunk_size(&self, chunk: i32) {
        self.inner.remote_ops.set_rpc_chunk_size(chunk);
    }

    // ---- Remote operations & queues ----

    pub fn send_fenced_remote_append(
        &self,
        node_index: i32,
        layer: i32,
        head_id: SizeType,
        head_vec: Option<&[u8]>,
        append_num: i32,
        append_posting: &[u8],
        fencing_token: u64,
    ) -> SptagResult<()> {
        if !self.is_enabled() {
            return Err(ErrorCode::Fail);
        }
        let res = self.inner.remote_ops.send_remote_append(
            node_index,
            layer,
            head_id,
            head_vec,
            append_num,
            append_posting,
            fencing_token,
        );
        self.resolve_failed_route(head_id, res)
    }

    pub fn send_batch_remote_append(
        &self,
        target_node_index: i32,
        items: &mut Vec<RemoteAppendRequest>,
    ) -> SptagResult<()> {
        if items.is_empty() {
            return Ok(());
        }
        let sample_head = items[0].head_id;
        let res = self
            .inner
            .remote_ops
            .send_batch_remote_append(target_node_index, items);
        self.resolve_failed_route(sample_head, res)
    }

    pub fn queue_remote_append(&self, node_index: i32, mut req: RemoteAppendRequest) {
        if req.grant_epoch == 0 {
            req.grant_epoch = self.grant_epoch();
        }
        self.inner
            .append_queue
            .lock()
            .entry(node_index)
            .or_default()
            .push(req);
    }

    pub fn flush_remote_appends(&self) -> SptagResult<()> {
        let mut drained: HashMap<i32, Vec<RemoteAppendRequest>> = {
            let mut g = self.inner.append_queue.lock();
            std::mem::take(&mut *g)
        };
        if drained.is_empty() {
            return Ok(());
        }
        let mut first_err = Ok(());
        for (node_idx, mut items) in drained.drain() {
            if let Err(e) = self.send_batch_remote_append(node_idx, &mut items) {
                if first_err.is_ok() {
                    first_err = Err(e);
                }
                if !items.is_empty() {
                    self.inner
                        .append_queue
                        .lock()
                        .entry(node_idx)
                        .or_default()
                        .extend(items);
                }
            }
        }
        first_err
    }

    pub fn queue_remote_merge(&self, node_index: i32, layer: i32, head_id: SizeType) {
        self.inner
            .merge_queue
            .lock()
            .entry(node_index)
            .or_default()
            .insert((layer, head_id));
    }

    pub fn flush_remote_merges(&self) -> SptagResult<()> {
        let drained = {
            let mut g = self.inner.merge_queue.lock();
            std::mem::take(&mut *g)
        };
        for (node_idx, set) in drained {
            let items: Vec<RemoteMergeRequest> = set
                .into_iter()
                .map(|(layer, head_id)| RemoteMergeRequest { head_id, layer })
                .collect();
            if !items.is_empty() {
                self.inner.remote_ops.send_batch_remote_merge(node_idx, items);
            }
        }
        Ok(())
    }

    pub fn broadcast_head_sync(&self, entries: &[HeadSyncEntry]) {
        if self.is_enabled() {
            self.inner.remote_ops.broadcast_head_sync(entries);
        }
    }

    pub fn send_head_sync_to(&self, node_index: i32, entries: Vec<HeadSyncEntry>) {
        if self.is_enabled() && !entries.is_empty() {
            self.inner
                .remote_ops
                .send_one_head_sync(node_index, entries, false);
        }
    }

    pub fn send_remote_lock_op(
        &self,
        node_index: i32,
        layer: i32,
        head_id: SizeType,
        lock: bool,
        token: u64,
    ) -> u64 {
        if !self.is_enabled() {
            return 0;
        }
        self.inner
            .remote_ops
            .send_remote_lock(node_index, layer, head_id, lock, token)
    }

    pub fn shutdown(&self) {
        self.bg_stop.store(true, Ordering::Release);
        if let Some(h) = self.bg_thread.lock().take() {
            let _ = h.join();
        }
        self.inner.dispatch.clear_dispatch_callback();
        self.inner.remote_ops.shutdown();
        if let Some(io) = self.inner.leased_io.write().take() {
            io.shut_down();
        }
        self.inner.core.shutdown_sockets();
    }
}

impl RemoteLockRouter for WorkerNode {
    fn send_remote_lock(&self, node_index: i32, layer: i32, vid: SizeType, lock: bool, token: u64) -> u64 {
        self.send_remote_lock_op(node_index, layer, vid, lock, token)
    }
}

impl BatchRemoteSender for WorkerNode {
    fn send_batch_remote_append(
        &self,
        target_node_index: i32,
        items: &mut Vec<RemoteAppendRequest>,
    ) -> SptagResult<()> {
        WorkerNode::send_batch_remote_append(self, target_node_index, items)
    }

    fn send_multi_batch_remote_append(
        &self,
        targets: &mut BTreeMap<i32, Vec<RemoteAppendRequest>>,
    ) -> SptagResult<()> {
        let Some(sample_head) = targets
            .values()
            .find_map(|v| v.first().map(|r| r.head_id))
        else {
            return Ok(());
        };
        let res = self.inner.remote_ops.send_multi_batch_remote_append(targets);
        self.resolve_failed_route(sample_head, res)
    }
}

impl Drop for WorkerNode {
    fn drop(&mut self) {
        self.shutdown();
    }
}
