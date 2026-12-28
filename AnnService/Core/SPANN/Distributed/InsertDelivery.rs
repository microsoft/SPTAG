//! Per-`add_index` remote delivery tracker (`InsertDelivery`).
//!
//! Isolates caller-scoped remote append chunks from background maintenance flushes
//! and preserves unconfirmed chunks across retries.

use crate::Core::SPANN::Distributed::distributed_protocol::RemoteAppendRequest;
use crate::Core::SptagResult;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::thread;

pub trait BatchRemoteSender: Sync {
    fn send_batch_remote_append(
        &self,
        target_node_index: i32,
        items: &mut Vec<RemoteAppendRequest>,
    ) -> SptagResult<()>;

    fn send_multi_batch_remote_append(
        &self,
        targets: &mut BTreeMap<i32, Vec<RemoteAppendRequest>>,
    ) -> SptagResult<()> {
        let non_empty: Vec<i32> = targets
            .iter()
            .filter_map(|(&k, v)| (!v.is_empty()).then_some(k))
            .collect();
        if non_empty.is_empty() {
            return Ok(());
        }
        if non_empty.len() == 1 {
            let k = non_empty[0];
            return self.send_batch_remote_append(k, targets.get_mut(&k).unwrap());
        }
        let mut entries: Vec<(i32, &mut Vec<RemoteAppendRequest>)> = targets
            .iter_mut()
            .filter_map(|(&k, v)| (!v.is_empty()).then_some((k, v)))
            .collect();
        let max_workers = entries.len().min(16);
        let work_queue = Mutex::new(entries.drain(..).collect::<std::collections::VecDeque<_>>());
        let first_err: Mutex<SptagResult<()>> = Mutex::new(Ok(()));
        thread::scope(|s| {
            for _ in 0..max_workers {
                s.spawn(|| loop {
                    let Some((node_idx, items)) = work_queue.lock().pop_front() else {
                        break;
                    };
                    if let Err(e) = self.send_batch_remote_append(node_idx, items) {
                        let mut g = first_err.lock();
                        if g.is_ok() {
                            *g = Err(e);
                        }
                    }
                });
            }
        });
        first_err.into_inner()
    }
}

#[derive(Default)]
pub struct InsertDelivery {
    requests: Mutex<BTreeMap<i32, Vec<RemoteAppendRequest>>>,
}

impl InsertDelivery {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&self, owner_node: i32, req: RemoteAppendRequest) {
        self.requests.lock().entry(owner_node).or_default().push(req);
    }

    pub fn pending(&self) -> usize {
        self.requests.lock().values().map(|v| v.len()).sum()
    }

    /// Flushes all pending chunks to peers concurrently without spawning per-peer OS threads;
    /// confirmed chunks are removed while unconfirmed chunks remain for retry.
    pub fn flush<W: BatchRemoteSender>(&self, worker: &W) -> SptagResult<()> {
        let mut guard = self.requests.lock();
        if guard.values().all(|v| v.is_empty()) {
            return Ok(());
        }
        worker.send_multi_batch_remote_append(&mut guard)
    }
}
