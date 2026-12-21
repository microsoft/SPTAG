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

    /// Flushes all pending chunks to peers in parallel; confirmed chunks are removed
    /// by `send_batch_remote_append` while unconfirmed chunks remain for retry.
    pub fn flush<W: BatchRemoteSender>(&self, worker: &W) -> SptagResult<()> {
        let mut guard = self.requests.lock();
        if guard.values().all(|v| v.is_empty()) {
            return Ok(());
        }
        let mut first_err = Ok(());
        thread::scope(|s| {
            let mut handles = Vec::new();
            for (&node_idx, items) in guard.iter_mut() {
                if !items.is_empty() {
                    handles.push(s.spawn(move || worker.send_batch_remote_append(node_idx, items)));
                }
            }
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) if first_err.is_ok() => first_err = Err(e),
                    Err(_) if first_err.is_ok() => {
                        first_err = Err(crate::Core::ErrorCode::Fail);
                    }
                    _ => {}
                }
            }
        });
        first_err
    }
}
