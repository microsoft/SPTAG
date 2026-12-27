//! Production `distributed` cluster daemon, control-plane CLI, external HTTP/JSON
//! Search/Insert/Delete/Fault gateway, and standalone multi-region PD/TiKV RawKV gRPC server.

#[path = "ClusterDaemon.rs"]
pub mod cluster_daemon;
#[path = "ImportFileIo.rs"]
pub mod import_fileio;
#[path = "KvServer.rs"]
pub mod kv_server;

pub use cluster_daemon::{
    decode_bin_insert_request, decode_bin_insert_response, decode_bin_search_request,
    decode_bin_search_response, encode_bin_insert_request, encode_bin_insert_response,
    encode_bin_search_request, encode_bin_search_response, run_distributed_cli,
    run_with_stop_signal, BinInsertRequest, BinInsertResponse, BinSearchRequest,
    BinSearchResponse, DistributedCli, LeaseAction, SubCommand,
};
pub use import_fileio::{run_import_fileio, ImportFileioConfig, ImportFileioReport};
pub use kv_server::{run_kv_server, KvFaultConfig, KvServerConfig, KvServerHandle};
