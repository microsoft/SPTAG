//! Driver <-> worker command broadcast and result collection (`DispatchCoordinator`).
//!
//! Collects per-worker wall times, error codes (`DispatchStatus::Failed`),
//! unavailable nodes, and timeout attribution (`DispatchSummary`), and replies
//! to `Insert` commands on the originating server socket so a replacement
//! dispatcher reusing an endpoint never loses replies to a cached reverse socket.

use crate::Core::SPANN::Distributed::distributed_protocol::{
    DispatchCommand, DispatchCommandType, DispatchResult, DispatchStatus,
};
use crate::Core::ErrorCode;
use crate::Socket::{
    ConnectionID, Packet, PacketHeader, PacketProcessStatus, PacketType, SocketServer,
    INVALID_CONNECTION_ID,
};
use parking_lot::{Condvar, Mutex, RwLock};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::thread;
use std::time::Duration;

pub trait PeerNetwork: Send + Sync {
    fn get_peer_connection(&self, node_index: i32) -> ConnectionID;
    fn try_get_peer_connection(&self, node_index: i32) -> ConnectionID {
        self.get_peer_connection(node_index)
    }
    fn existing_peer_connection(&self, node_index: i32) -> ConnectionID {
        self.try_get_peer_connection(node_index)
    }
    fn invalidate_peer_connection(&self, node_index: i32);
    fn num_nodes(&self) -> i32;
    fn local_node_index(&self) -> i32;
    fn send_packet(
        &self,
        conn_id: ConnectionID,
        pkt: Packet,
        callback: Option<Box<dyn FnOnce(bool) + Send + 'static>>,
    );
    fn send_server_packet(
        &self,
        conn_id: ConnectionID,
        pkt: Packet,
        callback: Option<Box<dyn FnOnce(bool) + Send + 'static>>,
    );
    fn server(&self) -> Option<&SocketServer> {
        None
    }
}

pub type DispatchCallback = Arc<dyn Fn(&DispatchCommand) -> DispatchResult + Send + Sync + 'static>;

#[derive(Debug, Clone, Default)]
pub struct DispatchSummary {
    pub known: bool,
    pub timed_out: bool,
    pub wall_times: Vec<f64>,
    pub worker_errors: BTreeMap<i32, i32>,
    pub unavailable_nodes: BTreeSet<i32>,
    pub missing_nodes: BTreeSet<i32>,
}

impl DispatchSummary {
    pub fn outcome(&self) -> &'static str {
        if !self.known {
            return "unknown";
        }
        if self.timed_out {
            return "timeout";
        }
        if !self.unavailable_nodes.is_empty() {
            return "unavailable";
        }
        if self.worker_errors.is_empty() {
            return "success";
        }
        let first_code = *self.worker_errors.values().next().unwrap();
        if self.worker_errors.values().any(|&c| c != first_code) {
            return "worker_error";
        }
        if first_code == ErrorCode::MemoryOverFlow as i32 {
            return "resource";
        }
        if first_code == ErrorCode::DiskIOFail as i32 {
            return "storage";
        }
        "worker_error"
    }

    pub fn succeeded(&self) -> bool {
        self.known
            && !self.timed_out
            && self.unavailable_nodes.is_empty()
            && self.worker_errors.is_empty()
    }
}

struct PendingDispatch {
    inner: Mutex<(BTreeSet<i32>, DispatchSummary)>,
    done: Condvar,
}

pub struct DispatchCoordinator {
    network: RwLock<Option<Weak<dyn PeerNetwork>>>,
    local_worker_index: AtomicI32,
    next_dispatch_id: AtomicU64,
    callback: RwLock<Option<DispatchCallback>>,
    active_dispatches: Mutex<usize>,
    active_cv: Condvar,
    pending: Mutex<HashMap<u64, Arc<PendingDispatch>>>,
}

impl Default for DispatchCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl DispatchCoordinator {
    pub fn new() -> Self {
        Self {
            network: RwLock::new(None),
            local_worker_index: AtomicI32::new(-1),
            next_dispatch_id: AtomicU64::new(1),
            callback: RwLock::new(None),
            active_dispatches: Mutex::new(0),
            active_cv: Condvar::new(),
            pending: Mutex::new(HashMap::new()),
        }
    }

    pub fn set_network(&self, net: Weak<dyn PeerNetwork>) {
        *self.network.write() = Some(net);
    }

    pub fn set_local_worker_index(&self, idx: i32) {
        self.local_worker_index.store(idx, Ordering::Release);
    }

    pub fn set_dispatch_callback(&self, cb: DispatchCallback) {
        *self.callback.write() = Some(cb);
    }

    pub fn clear_dispatch_callback(&self) {
        *self.callback.write() = None;
        let mut active = self.active_dispatches.lock();
        while *active > 0 {
            self.active_cv.wait(&mut active);
        }
    }

    #[inline]
    fn net(&self) -> Option<Arc<dyn PeerNetwork>> {
        self.network.read().as_ref().and_then(|w| w.upgrade())
    }

    pub fn broadcast_dispatch_command(
        &self,
        command_type: DispatchCommandType,
        round: u32,
        members: Option<&BTreeSet<i32>>,
    ) -> u64 {
        let Some(net) = self.net() else {
            return 0;
        };
        let dispatch_id = self.next_dispatch_id.fetch_add(1, Ordering::Relaxed);
        let cmd = DispatchCommand {
            command_type,
            dispatch_id,
            round,
        };

        let num_nodes = net.num_nodes();
        let local_idx = net.local_node_index();
        let local_worker = self.local_worker_index.load(Ordering::Acquire);

        let should_skip = |i: i32| -> bool {
            i == local_idx || i == local_worker || members.is_some_and(|m| !m.contains(&i))
        };

        let track_replies = !matches!(
            command_type,
            DispatchCommandType::Stop | DispatchCommandType::Heartbeat
        );

        if track_replies {
            let mut pending_nodes = BTreeSet::new();
            for i in 0..num_nodes {
                if !should_skip(i) {
                    pending_nodes.insert(i);
                }
            }
            let state = Arc::new(PendingDispatch {
                inner: Mutex::new((pending_nodes, DispatchSummary::default())),
                done: Condvar::new(),
            });
            self.pending.lock().insert(dispatch_id, state);
        }

        let body = cmd.encode();
        for i in 0..num_nodes {
            if should_skip(i) {
                continue;
            }
            let conn_id = if track_replies {
                net.get_peer_connection(i)
            } else {
                net.try_get_peer_connection(i)
            };
            if conn_id == INVALID_CONNECTION_ID {
                if track_replies {
                    if let Some(st) = self.pending.lock().get(&dispatch_id).cloned() {
                        let mut g = st.inner.lock();
                        g.0.remove(&i);
                        g.1.unavailable_nodes.insert(i);
                        if g.0.is_empty() {
                            st.done.notify_all();
                        }
                    }
                }
                continue;
            }

            let pkt = Packet {
                header: PacketHeader::new(
                    PacketType::DispatchCommand,
                    PacketProcessStatus::Ok,
                    body.len() as u32,
                    INVALID_CONNECTION_ID,
                    0,
                ),
                body: body.clone(),
            };
            net.send_packet(conn_id, pkt, None);
        }

        dispatch_id
    }

    pub fn wait_for_dispatch_result(&self, dispatch_id: u64, timeout: Duration) -> DispatchSummary {
        let Some(state) = self.pending.lock().get(&dispatch_id).cloned() else {
            return DispatchSummary::default();
        };

        let result = {
            let mut g = state.inner.lock();
            if !g.0.is_empty() {
                let _ = state.done.wait_for(&mut g, timeout);
            }
            let complete = g.0.is_empty();
            let mut summary = g.1.clone();
            summary.known = true;
            summary.timed_out = !complete;
            summary.missing_nodes = g.0.clone();
            summary
        };

        self.pending.lock().remove(&dispatch_id);
        result
    }

    pub fn wait_for_all_results(&self, dispatch_id: u64, timeout: Duration) -> Vec<f64> {
        let res = self.wait_for_dispatch_result(dispatch_id, timeout);
        if res.timed_out {
            Vec::new()
        } else {
            res.wall_times
        }
    }

    pub fn send_dispatch_result(
        &self,
        result: &DispatchResult,
        cmd_type: DispatchCommandType,
        request_conn: ConnectionID,
    ) {
        let Some(net) = self.net() else {
            return;
        };
        if net.local_node_index() == 0 {
            return;
        }
        let reply_to_req =
            cmd_type == DispatchCommandType::Insert && request_conn != INVALID_CONNECTION_ID;
        let conn_id = if reply_to_req {
            request_conn
        } else {
            net.get_peer_connection(0)
        };
        if conn_id == INVALID_CONNECTION_ID {
            return;
        }
        let body = result.encode();
        let pkt = Packet {
            header: PacketHeader::new(
                PacketType::DispatchResult,
                PacketProcessStatus::Ok,
                body.len() as u32,
                INVALID_CONNECTION_ID,
                0,
            ),
            body,
        };
        if reply_to_req {
            net.send_server_packet(conn_id, pkt, None);
        } else {
            net.send_packet(conn_id, pkt, None);
        }
    }

    pub fn handle_dispatch_command(self: &Arc<Self>, conn_id: ConnectionID, packet: Packet) {
        let Some(cmd) = DispatchCommand::decode(&packet.body) else {
            return;
        };
        let Some(cb) = self.callback.read().clone() else {
            return;
        };
        let Some(net) = self.net() else {
            return;
        };
        let local_idx = net.local_node_index();

        {
            *self.active_dispatches.lock() += 1;
        }
        let self_clone = Arc::clone(self);
        thread::spawn(move || {
            struct ActiveGuard<'a>(&'a DispatchCoordinator);
            impl Drop for ActiveGuard<'_> {
                fn drop(&mut self) {
                    let mut g = self.0.active_dispatches.lock();
                    *g = g.saturating_sub(1);
                    if *g == 0 {
                        self.0.active_cv.notify_all();
                    }
                }
            }
            let _guard = ActiveGuard(&self_clone);
            let mut result = cb(&cmd);
            result.dispatch_id = cmd.dispatch_id;
            result.round = cmd.round;
            result.node_index = local_idx;
            if !matches!(
                cmd.command_type,
                DispatchCommandType::Stop | DispatchCommandType::Heartbeat
            ) {
                self_clone.send_dispatch_result(&result, cmd.command_type, conn_id);
            }
        });
    }

    pub fn handle_dispatch_result(&self, _conn_id: ConnectionID, packet: Packet) {
        let Some(result) = DispatchResult::decode(&packet.body) else {
            return;
        };
        let Some(state) = self.pending.lock().get(&result.dispatch_id).cloned() else {
            return;
        };
        let mut g = state.inner.lock();
        if !g.0.remove(&result.node_index) {
            return;
        }
        if result.status == DispatchStatus::Success {
            g.1.wall_times.push(result.wall_time);
        } else {
            let code = if result.error_code != 0 {
                result.error_code
            } else {
                ErrorCode::Fail as i32
            };
            g.1.worker_errors.insert(result.node_index, code);
        }
        if g.0.is_empty() {
            st_notify(&state);
        }
    }
}

#[inline]
fn st_notify(state: &PendingDispatch) {
    state.done.notify_all();
}
