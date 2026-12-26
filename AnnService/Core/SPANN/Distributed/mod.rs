//! Distributed SPANN/SPFresh coordination, Lease + Cooperative Handover + Guard-Band
//! membership, cross-node RPCs, HeadSync topology replication, and crash-safe journals.

#[path = "BatchAppendWAL.rs"]
pub mod batch_append_wal;
#[path = "ConsistentHashRing.rs"]
pub mod consistent_hash_ring;
#[path = "DispatchCoordinator.rs"]
pub mod dispatch_coordinator;
#[path = "DistributedProtocol.rs"]
pub mod distributed_protocol;
#[path = "FaultInjection.rs"]
pub mod fault_injection;
#[path = "HeadSyncLog.rs"]
pub mod head_sync_log;
#[path = "InsertDelivery.rs"]
pub mod insert_delivery;
#[path = "InsertIdentity.rs"]
pub mod insert_identity;
#[path = "MembershipLease.rs"]
pub mod membership_lease;
#[path = "RemoteLeaseTable.rs"]
pub mod remote_lease_table;
#[path = "RemotePostingOps.rs"]
pub mod remote_posting_ops;
#[path = "StructuralJournal.rs"]
pub mod structural_journal;
#[path = "WorkerNode.rs"]
pub mod worker_node;

pub use batch_append_wal::BatchAppendWAL;
pub use consistent_hash_ring::ConsistentHashRing;
pub use dispatch_coordinator::{
    DispatchCallback, DispatchCoordinator, DispatchSummary, PeerNetwork,
};
pub use distributed_protocol::{
    BatchRemoteAppendRequest, BatchRemoteAppendResponse, BatchRemoteMergeRequest, DispatchCommand,
    DispatchCommandType, DispatchResult, DispatchStatus, HeadSyncEntry, HeadSyncOp,
    NodeRegisterMsg, RemoteAppendRequest, RemoteAppendResponse, RemoteAppendStatus, RemoteLockOp,
    RemoteLockRequest, RemoteLockResponse, RemoteLockStatus, RemoteMergeRequest, RingUpdateAckMsg,
    RingUpdateMsg, RouteTarget,
};
pub use fault_injection::{
    global_faults, hit_fault, FaultAction, FaultController, FaultEvent, FaultRule,
    FaultRuleHandle, FaultStorage, FaultWaitResult,
};
pub use head_sync_log::{
    ApplyFn as HeadSyncApplyFn, HeadSyncCursors, HeadSyncLog, InstallFn as HeadSyncInstallFn,
    PersistFn as HeadSyncPersistFn, VersionedHeadSyncEntry,
};
pub use insert_delivery::{BatchRemoteSender, InsertDelivery};
pub use insert_identity::{
    delete_insert_receipts, insert_payload_digest, purge_insert_receipts_by_prefix,
    resolve_insert_vids, resolve_insert_vids_with_coalescer, VmReservationCoalescer,
};
pub use membership_lease::{
    fenced_posting::{
        encode_fenced_live_posting, fenced_posting_sharded_key, unified_posting_mode_key,
        UNIFIED_SHARDED_V1,
    },
    LeaseGuardedPostingIO, MembershipLease, MembershipLeaseConfig, Roster, SlotLease,
};
pub use remote_lease_table::{RemoteLeaseGuard, RemoteLeaseTable, RemoteLockRouter};
pub use remote_posting_ops::RemotePostingOps;
pub use structural_journal::{
    SplitWalHeader, StructuralChild, StructuralJournal, StructuralRecord, StructuralStage,
};
pub use worker_node::{DispatcherNode, NetworkCore, RouteStats, WorkerNode};
