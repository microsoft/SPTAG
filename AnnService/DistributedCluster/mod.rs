//! Production `distributed` cluster daemon, control-plane CLI, external HTTP/JSON
//! Search/Insert/Delete/Fault gateway, and standalone multi-region PD/TiKV RawKV gRPC server.

#[path = "ClusterDaemon.rs"]
pub mod cluster_daemon;
#[path = "KvServer.rs"]
pub mod kv_server;

pub use cluster_daemon::{
    run_distributed_cli, run_with_stop_signal, DistributedCli, LeaseAction, SubCommand,
};
pub use kv_server::{run_kv_server, KvFaultConfig, KvServerConfig, KvServerHandle};
