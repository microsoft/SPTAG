//! Durable receiver-side Write-Ahead Log (`BatchAppendWAL`) for `BatchRemoteAppend`
//! requests, supporting grant-epoch isolation and cluster-wide recovery after scale-in.

use crate::Core::{KeyValueIO, SptagResult};
use std::sync::Arc;
use std::time::Duration;

const WAL_TIMEOUT: Duration = Duration::from_secs(5);

pub struct BatchAppendWAL {
    db: Arc<dyn KeyValueIO>,
    receiver_node: i32,
    epoch: u32,
}

impl BatchAppendWAL {
    pub fn new(db: Arc<dyn KeyValueIO>, receiver_node: i32, epoch: u32) -> Self {
        Self {
            db,
            receiver_node,
            epoch,
        }
    }

    #[inline]
    pub fn receiver_node(&self) -> i32 {
        self.receiver_node
    }

    #[inline]
    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    pub fn make_prefix(receiver_node: i32) -> String {
        format!("wal/rappend/{receiver_node}/")
    }

    pub fn prefix(&self) -> String {
        if self.epoch != 0 {
            format!("wal/rappend-grant/{}/{}/", self.epoch, self.receiver_node)
        } else {
            Self::make_prefix(self.receiver_node)
        }
    }

    pub fn put(&self, batch_id: u64, blob: &[u8]) -> bool {
        let key = format!("{}{}", self.prefix(), batch_id);
        match self.db.compare_and_swap(&key, blob, true, &[], WAL_TIMEOUT) {
            Ok(cas) => cas.swapped,
            Err(_) => false,
        }
    }

    pub fn delete(&self, batch_id: u64) -> bool {
        let key = format!("{}{}", self.prefix(), batch_id);
        self.db.multi_delete_str(&[key], WAL_TIMEOUT).is_ok()
    }

    pub fn delete_for_node(&self, receiver_node: i32, batch_id: u64) -> bool {
        let prefix = if self.epoch != 0 {
            format!("wal/rappend-grant/{}/{}/", self.epoch, receiver_node)
        } else {
            Self::make_prefix(receiver_node)
        };
        let key = format!("{prefix}{batch_id}");
        self.db.multi_delete_str(&[key], WAL_TIMEOUT).is_ok()
    }

    pub fn scan(&self) -> SptagResult<Vec<(u64, Vec<u8>)>> {
        let prefix = self.prefix();
        let kvs = self.db.scan_prefix(&prefix, 0, WAL_TIMEOUT)?;
        let mut out = Vec::with_capacity(kvs.len());
        for (k, v) in kvs {
            if let Some(pos) = k.rfind('/') {
                if let Ok(batch_id) = k[pos + 1..].parse::<u64>() {
                    out.push((batch_id, v));
                }
            }
        }
        Ok(out)
    }

    /// Scans all `(epoch, receiver_node, batch_id, blob)` entries across ALL past and current
    /// grant epochs (`epoch <= self.epoch`, plus legacy un-epoched `wal/rappend/`) so surviving
    /// owners can recover items routed to heads they now own even if a worker crashed during a
    /// previous epoch before scale-in/scale-out advanced the cluster epoch!
    pub fn scan_cluster_epoch(&self) -> SptagResult<Vec<(u32, i32, u64, Vec<u8>)>> {
        let mut out = Vec::new();
        let grant_kvs = self.db.scan_prefix("wal/rappend-grant/", 0, WAL_TIMEOUT)?;
        for (k, v) in grant_kvs {
            let Some(rest) = k.strip_prefix("wal/rappend-grant/") else {
                continue;
            };
            let mut parts = rest.splitn(3, '/');
            let Some(ep_str) = parts.next() else {
                continue;
            };
            let Some(node_str) = parts.next() else {
                continue;
            };
            let Some(id_str) = parts.next() else {
                continue;
            };
            let Ok(ep) = ep_str.parse::<u32>() else {
                continue;
            };
            if self.epoch != 0 && ep > self.epoch {
                continue;
            }
            let Ok(node) = node_str.parse::<i32>() else {
                continue;
            };
            let Ok(batch_id) = id_str.parse::<u64>() else {
                continue;
            };
            out.push((ep, node, batch_id, v));
        }

        let legacy_kvs = self.db.scan_prefix("wal/rappend/", 0, WAL_TIMEOUT)?;
        for (k, v) in legacy_kvs {
            let Some(rest) = k.strip_prefix("wal/rappend/") else {
                continue;
            };
            let Some(slash) = rest.find('/') else {
                continue;
            };
            let Ok(node) = rest[..slash].parse::<i32>() else {
                continue;
            };
            let Ok(batch_id) = rest[slash + 1..].parse::<u64>() else {
                continue;
            };
            out.push((0, node, batch_id, v));
        }
        Ok(out)
    }

    pub fn key_for_epoch_node(epoch: u32, receiver_node: i32, batch_id: u64) -> String {
        if epoch != 0 {
            format!("wal/rappend-grant/{epoch}/{receiver_node}/{batch_id}")
        } else {
            format!("wal/rappend/{receiver_node}/{batch_id}")
        }
    }

    pub fn delete_for_epoch_node(&self, epoch: u32, receiver_node: i32, batch_id: u64) -> bool {
        let key = Self::key_for_epoch_node(epoch, receiver_node, batch_id);
        self.db.multi_delete_str(&[key], WAL_TIMEOUT).is_ok()
    }

    /// Atomically shrinks a mixed-owner WAL entry via CAS so each surviving owner strips
    /// the subset of items it replayed, and the last owner deletes the drained WAL key!
    pub fn cas_update_for_epoch_node(
        &self,
        epoch: u32,
        receiver_node: i32,
        batch_id: u64,
        expected_blob: &[u8],
        remaining_blob: &[u8],
    ) -> SptagResult<crate::Core::CasResult> {
        let key = Self::key_for_epoch_node(epoch, receiver_node, batch_id);
        self.db
            .compare_and_swap(&key, remaining_blob, false, expected_blob, WAL_TIMEOUT)
    }
}
