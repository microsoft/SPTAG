//! Implementation of the `distributed` production daemon, HTTP/JSON Search/Insert/Delete/Fault
//! cluster gateway, cold index publisher, and membership control-plane CLI.

use crate::Core::SPANN::Distributed::insert_identity::{
    with_insert_request, with_insert_request_flat,
};
use crate::Core::SPANN::Distributed::{
    global_faults, hit_fault, purge_insert_receipts_by_prefix,
    DispatcherNode, FaultAction, FaultRule, HeadSyncLog, MembershipLease, MembershipLeaseConfig,
    StructuralJournal, WorkerNode,
};
use crate::Core::SPANN::{
    open_distributed_base, publish_distributed_base, SpannIndex, TikvIo, TikvIoConfig,
};
use crate::Core::{
    DistCalcMethod, ErrorCode, IndexAlgoType, KeyValueIO, QueryResult, SizeType, Storage,
    VectorElement, VectorIndex, VectorValueType,
};
use crate::DistributedCluster::import_fileio::{run_import_fileio, ImportFileioConfig};
use crate::DistributedCluster::kv_server::{run_kv_server, KvServerConfig};
use crate::Server::search_service::{SearchService, ServiceContext, ServiceSettings};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

#[derive(Debug, Parser)]
#[command(
    name = "distributed",
    about = "SPTAG Distributed SPFresh Production Daemon, Gateway, KV Server & Control-Plane CLI"
)]
pub struct DistributedCli {
    #[command(subcommand)]
    pub command: SubCommand,
}

#[derive(Debug, Subcommand)]
pub enum SubCommand {
    /// Run a standalone PD + TiKV RawKV gRPC server (`kvproto`) with optional disk persistence
    /// and HTTP fault-injection API (`POST /v1/fault/configure`), ideal for hermetic container CI.
    KvServer {
        #[arg(long, default_value = "0.0.0.0:2379")]
        pd_listen: String,
        #[arg(long, default_value = "0.0.0.0:20160")]
        tikv_listen: String,
        #[arg(long)]
        advertise_pd: Option<String>,
        #[arg(long)]
        advertise_tikv: Option<String>,
        #[arg(long)]
        http_addr: Option<String>,
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },

    /// Build a synthetic or file-seeded cold `TIKVIO` SPANN base index and optionally publish `SPB1`.
    BuildCold {
        #[arg(long)]
        index_dir: PathBuf,
        #[arg(long)]
        pd: String,
        #[arg(long)]
        prefix: String,
        #[arg(long, default_value_t = 3)]
        shards: i32,
        #[arg(long, default_value_t = 240)]
        initial_vectors: usize,
        #[arg(long, default_value_t = 16)]
        dim: usize,
        #[arg(long, default_value_t = 24)]
        posting_vector_limit: i32,
        #[arg(long, default_value = "Float")]
        value_type: String,
        #[arg(long, default_value_t = true)]
        publish_spb1: bool,
    },

    /// Publish an immutable cold SPANN index directory to TiKV `hs/base/v1/*` (`SPB1`) for stateless empty-disk workers.
    PublishBase {
        #[arg(long)]
        index_dir: PathBuf,
        #[arg(long)]
        pd: String,
        #[arg(long)]
        prefix: String,
        #[arg(long, default_value_t = 1)]
        shards: i32,
        #[arg(long, default_value = "Float")]
        value_type: String,
    },

    /// Streamingly import a local `FILEIO` SPANN index into hash-sharded `UNIFIED_SHARDED_V1`
    /// TiKV postings (`s/<hex>/p/0/<head>`), pre-splitting & store-balancing RawKV regions,
    /// normalizing `LocalVersionMap` cold versions, verifying payloads, and optionally writing
    /// a ready-to-serve `TIKVIO` index directory + `SPB1` manifest.
    ImportFileio {
        #[arg(long)]
        source_dir: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
        #[arg(long)]
        pd: String,
        #[arg(long)]
        pd_http: Option<String>,
        #[arg(long)]
        prefix: String,
        #[arg(long, default_value_t = 0)]
        shard: usize,
        #[arg(long, default_value_t = 1)]
        num_shards: usize,
        #[arg(long, default_value_t = 16)]
        threads: usize,
        #[arg(long, default_value_t = 64)]
        pre_split_regions: usize,
        #[arg(long, default_value_t = true)]
        balance_stores: bool,
        #[arg(long, default_value_t = 64)]
        verify_samples: usize,
        #[arg(long, default_value_t = 0)]
        publish_spb1_shards: i32,
    },

    /// Inspect or transition cluster `MembershipLease` epochs, or purge expired `insert/item/*` receipts.
    Lease {
        #[arg(long)]
        pd: String,
        #[arg(long)]
        prefix: String,
        #[arg(long, default_value_t = 10_000)]
        lease_ttl_ms: u64,
        #[arg(long, default_value_t = 2_000)]
        guard_band_ms: u64,
        #[command(subcommand)]
        action: LeaseAction,
    },

    /// Run a `DispatcherNode` daemon with external HTTP/JSON Search/Insert/Delete/Reconfigure
    /// gateway, continuous `MembershipLease` reconciliation, `/healthz`, and `/metrics`.
    Dispatcher {
        #[arg(long, default_value = "0.0.0.0:19000")]
        listen: String,
        /// Comma-separated initial worker peer RPC endpoints (`host:port,host:port,...`).
        #[arg(long)]
        workers: String,
        /// Optional comma-separated worker HTTP gateway endpoints (`host:port,host:port,...`)
        /// used by Dispatcher's `/v1/search`, `/v1/insert`, and `/v1/delete` external gateway.
        #[arg(long)]
        worker_http_endpoints: Option<String>,
        #[arg(long)]
        pd: String,
        #[arg(long)]
        prefix: String,
        #[arg(long, default_value_t = 150)]
        vnodes: i32,
        #[arg(long, default_value_t = 10_000)]
        lease_ttl_ms: u64,
        #[arg(long, default_value_t = 2_000)]
        guard_band_ms: u64,
        #[arg(long, default_value_t = 500)]
        heartbeat_ms: u64,
        #[arg(long, default_value_t = 3_000)]
        request_timeout_ms: u64,
        /// Optional HTTP gateway & observability address (`0.0.0.0:9100`).
        #[arg(long)]
        http_addr: Option<String>,
        /// Run as a horizontally scalable stateless HTTP gateway (watching `MembershipLease`
        /// and shared worker HTTP endpoints in TiKV without binding the peer control socket).
        #[arg(long, default_value_t = false)]
        stateless_gateway: bool,
        /// Optional Tokio worker thread count for the HTTP/binary gateway runtime.
        #[arg(long)]
        http_threads: Option<usize>,
        /// Optional unhealthy-slot grace period in ms (`0` = disabled). When `> 0`, Dispatchers
        /// elect a single active watchdog leader via TiKV CAS lease (`membership/v2/controller_lease`)
        /// to auto-evict dead workers (`scale-in`) and auto-rejoin recovered workers (`scale-out`).
        #[arg(long, default_value_t = 0)]
        auto_failover_grace_ms: u64,
    },

    /// Run a production `WorkerNode` + `SpannIndex` (from local `--index-dir` OR stateless empty-disk `--open-base-dir`),
    /// with `/v1/search`, `/v1/insert`, `/v1/delete`, `/v1/fault/*`, `/healthz`, `/metrics`, and graceful `SIGTERM` lease surrender.
    Worker {
        /// 0-based worker slot index (`0..N-1`).
        #[arg(long)]
        worker_index: i32,
        /// Dispatcher endpoint (`host:port`).
        #[arg(long)]
        dispatcher: String,
        /// Comma-separated worker slot endpoints (`host:port,host:port,...`; use empty slot `""` for evacuated slots).
        #[arg(long)]
        workers: String,
        #[arg(long)]
        pd: String,
        #[arg(long)]
        prefix: String,
        #[arg(long, default_value = "Float")]
        value_type: String,
        /// Load from an existing local cold index directory (mutually exclusive with `--open-base-dir`).
        #[arg(long)]
        index_dir: Option<PathBuf>,
        /// Bootstrap statelessly onto an empty local directory directly from TiKV `hs/base/v1/root` (`OpenDistributedBase`).
        #[arg(long)]
        open_base_dir: Option<PathBuf>,
        /// Optional local `PersistentBufferPath` for sealed `HeadGeneration` cuts + `HSR1` redo logs.
        #[arg(long)]
        persistent_buffer_path: Option<PathBuf>,
        #[arg(long, default_value_t = 150)]
        vnodes: i32,
        #[arg(long, default_value_t = 10_000)]
        lease_ttl_ms: u64,
        #[arg(long, default_value_t = 2_000)]
        renew_interval_ms: u64,
        #[arg(long, default_value_t = 2_000)]
        guard_band_ms: u64,
        #[arg(long, default_value_t = 3_000)]
        max_write_rpc_ms: u64,
        /// Optional client `SearchService` TCP listen address (e.g. `0.0.0.0:8000`).
        #[arg(long)]
        query_listen: Option<String>,
        #[arg(long, default_value = "default")]
        index_name: String,
        #[arg(long, default_value_t = 8)]
        query_threads: usize,
        /// Maximum concurrent HTTP `/v1/search` requests admitted before returning `429 resource_exhausted` (`S1`).
        #[arg(long, default_value_t = 64)]
        max_concurrent_queries: usize,
        /// Optional HTTP gateway & observability address (`0.0.0.0:9101`).
        #[arg(long)]
        http_addr: Option<String>,
        /// Optional Tokio worker thread count for the HTTP/binary server runtime.
        #[arg(long)]
        http_threads: Option<usize>,
        /// Enable `/v1/fault/*` deterministic boundary fault injection endpoints on this worker.
        #[arg(long, default_value_t = false)]
        enable_fault_injection: bool,
        /// Optional automatic checkpoint interval in seconds (`0` = disabled, checkpoints on graceful shutdown).
        #[arg(long, default_value_t = 0)]
        checkpoint_interval_sec: u64,
    },
}

#[derive(Debug, Subcommand)]
pub enum LeaseAction {
    /// Print current authoritative `membership/v1/roster` and per-slot lease status as JSON.
    Status,
    /// Bootstrap Epoch 1 with comma-separated `slots` (`host1:port1,host2:port2,...`).
    Bootstrap {
        #[arg(long)]
        slots: String,
        #[arg(long, default_value_t = 150)]
        vnodes: u32,
    },
    /// Authorize transition from `expected_epoch` to `expected_epoch + 1` and wait until activated.
    Reconfigure {
        #[arg(long)]
        expected_epoch: u32,
        #[arg(long)]
        slots: String,
        #[arg(long, default_value_t = 150)]
        vnodes: u32,
        #[arg(long, default_value_t = 30)]
        timeout_sec: u64,
    },
    /// Purge expired idempotent insert receipts under `insert/item/<receipt_prefix>*`.
    PurgeReceipts {
        #[arg(long, default_value = "")]
        receipt_prefix: String,
        #[arg(long, default_value_t = 1024)]
        batch_size: usize,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHttpRequest {
    pub query: Vec<f32>,
    #[serde(default = "default_top_k")]
    pub k: usize,
    #[serde(default)]
    pub target_worker: Option<usize>,
    #[serde(default = "default_true")]
    pub allow_failover: bool,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

fn default_top_k() -> usize {
    10
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InsertHttpRequest {
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub item_keys: Option<Vec<String>>,
    pub vectors: Vec<Vec<f32>>,
    #[serde(default)]
    pub target_worker: Option<usize>,
    #[serde(default = "default_true")]
    pub allow_failover: bool,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

fn parse_insert_request(body: &[u8]) -> Result<InsertHttpRequest, String> {
    let req: InsertHttpRequest = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    if req.vectors.is_empty() || req.vectors.iter().flatten().any(|x| !x.is_finite()) {
        return Err("expected a nonempty batch of finite vectors".into());
    }
    let valid_key = |key: &str| !key.trim().is_empty() && !key.contains('\0');
    if let Some(id) = &req.request_id {
        if !valid_key(id) || req.item_keys.is_some() {
            return Err("provide a nonempty request_id or item_keys, never both".into());
        }
    }
    if let Some(keys) = &req.item_keys {
        let mut seen = HashSet::with_capacity(keys.len());
        if keys.len() != req.vectors.len() || keys.iter().any(|k| !valid_key(k) || !seen.insert(k)) {
            return Err("provide one distinct nonempty item key per vector".into());
        }
    }
    Ok(req)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeleteHttpRequest {
    pub vid: SizeType,
    #[serde(default)]
    pub target_worker: Option<usize>,
}

fn parse_delete_request(body: &[u8]) -> Result<DeleteHttpRequest, String> {
    let req: DeleteHttpRequest = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    if req.vid < 0 {
        return Err("expected a nonnegative VID".into());
    }
    Ok(req)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconfigureHttpRequest {
    pub expected_epoch: u32,
    pub slots: Vec<String>,
    #[serde(default)]
    pub worker_http_endpoints: Option<Vec<String>>,
    #[serde(default = "default_vnodes")]
    pub vnodes: u32,
    #[serde(default = "default_reconfig_timeout")]
    pub timeout_sec: u64,
}

fn default_vnodes() -> u32 {
    150
}
fn default_reconfig_timeout() -> u64 {
    30
}

fn parse_host_port(spec: &str) -> Result<(String, String), String> {
    let trimmed = spec.trim();
    let Some((h, p)) = trimmed.rsplit_once(':') else {
        return Err(format!("Invalid host:port endpoint '{trimmed}'"));
    };
    let host = h.trim();
    let port = p.trim();
    if host.is_empty()
        || port.is_empty()
        || host.contains(char::is_whitespace)
        || port.contains(char::is_whitespace)
    {
        return Err(format!("Invalid host:port endpoint '{trimmed}'"));
    }
    Ok((host.to_string(), port.to_string()))
}

fn parse_worker_slot_addr(spec: &str) -> Result<(String, String), String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed == "-" {
        return Ok((String::new(), String::new()));
    }
    parse_host_port(trimmed)
}

fn parse_worker_list(spec: &str) -> Result<Vec<(String, String)>, String> {
    spec.split(',').map(parse_worker_slot_addr).collect()
}

fn parse_encoded_slots<'a>(
    items: impl IntoIterator<Item = &'a str>,
) -> Result<Vec<String>, String> {
    items
        .into_iter()
        .map(|s| {
            let (h, p) = parse_worker_slot_addr(s)?;
            Ok(MembershipLease::format_endpoint(&h, &p))
        })
        .collect()
}

fn normalize_http_slot(spec: &str) -> String {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed == "-" {
        String::new()
    } else {
        trimmed.to_string()
    }
}

fn parse_value_type(s: &str) -> Result<VectorValueType, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "float" | "f32" => Ok(VectorValueType::Float),
        "int8" | "i8" => Ok(VectorValueType::Int8),
        "uint8" | "u8" => Ok(VectorValueType::UInt8),
        "int16" | "i16" => Ok(VectorValueType::Int16),
        other => Err(format!("Unsupported ValueType '{other}'")),
    }
}

fn connect_control_io(pd: &str, prefix: &str) -> Result<Arc<TikvIo>, String> {
    let root_io = TikvIo::from_config(TikvIoConfig {
        pd_addresses: pd.to_string(),
        key_prefix: prefix.to_string(),
        use_multi_chunk_posting: false,
        ..TikvIoConfig::default()
    })
    .map_err(|e| format!("Failed connecting to PD '{pd}': {e:?}"))?;
    Ok(Arc::new(root_io))
}

struct FramedHttpStream {
    stream: TcpStream,
    buf: Vec<u8>,
    pos: usize,
    keep_alive: bool,
    should_close: bool,
}

impl FramedHttpStream {
    fn new(stream: TcpStream) -> Self {
        let _ = stream.set_nodelay(true);
        Self {
            stream,
            buf: Vec::with_capacity(8192),
            pos: 0,
            keep_alive: true,
            should_close: false,
        }
    }

    async fn connect(endpoint: &str) -> Result<Self, &'static str> {
        let stream = TcpStream::connect(endpoint)
            .await
            .map_err(|_| "unavailable")?;
        Ok(Self::new(stream))
    }

    fn is_reusable_alive(&self) -> bool {
        if self.pos < self.buf.len() || self.should_close {
            return false;
        }
        matches!(
            self.stream.try_read(&mut [0u8; 1]),
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock
        )
    }

    fn compact_buffer(&mut self) {
        if self.pos > 0 {
            if self.pos >= self.buf.len() {
                self.buf.clear();
            } else {
                self.buf.drain(..self.pos);
            }
            self.pos = 0;
        }
    }

    async fn write_raw_frame(&mut self, head: &str, body: &[u8]) -> Result<(), ()> {
        let mut out = Vec::with_capacity(head.len() + body.len());
        out.extend_from_slice(head.as_bytes());
        out.extend_from_slice(body);
        self.stream.write_all(&out).await.map_err(|_| ())
    }

    async fn read_request(&mut self, stop: &AtomicBool) -> Option<(String, String, Vec<u8>)> {
        self.compact_buffer();
        let mut idle_ticks = 0u32;
        let hdr_end = loop {
            if let Some(p) = self.buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break p + 4;
            }
            if self.buf.len() >= 64 * 1024 || stop.load(Ordering::Acquire) {
                return None;
            }
            if self.buf.is_empty() {
                match tokio::time::timeout(
                    Duration::from_millis(200),
                    self.stream.read_buf(&mut self.buf),
                )
                .await
                {
                    Ok(Ok(0)) | Ok(Err(_)) => return None,
                    Ok(Ok(_)) => {}
                    Err(_) => {
                        idle_ticks += 1;
                        if idle_ticks >= 300 || stop.load(Ordering::Acquire) {
                            return None;
                        }
                    }
                }
            } else {
                let Ok(Ok(n)) = tokio::time::timeout(
                    Duration::from_secs(5),
                    self.stream.read_buf(&mut self.buf),
                )
                .await
                else {
                    return None;
                };
                if n == 0 {
                    return None;
                }
            }
        };

        let hdr_str = std::str::from_utf8(&self.buf[..hdr_end]).ok()?;
        let mut lines = hdr_str.split("\r\n");
        let req_line = lines.next()?;
        let mut parts = req_line.split_ascii_whitespace();
        let method = parts.next()?.to_ascii_uppercase();
        let path = parts.next()?.to_string();
        let version = parts.next().unwrap_or("HTTP/1.1");
        let mut keep_alive = version.eq_ignore_ascii_case("HTTP/1.1");
        let mut content_len: Option<usize> = None;

        for line in lines {
            if line.is_empty() {
                continue;
            }
            let (k, v) = line.split_once(':')?;
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                if content_len.is_some() {
                    return None;
                }
                content_len = Some(val.parse().ok()?);
            } else if key.eq_ignore_ascii_case("transfer-encoding") {
                return None;
            } else if key.eq_ignore_ascii_case("connection") {
                let lower = val.to_ascii_lowercase();
                if lower.contains("close") {
                    keep_alive = false;
                } else if lower.contains("keep-alive") {
                    keep_alive = true;
                }
            }
        }

        let body_len = content_len.unwrap_or(0);
        if body_len > 64 * 1024 * 1024 {
            return None;
        }
        let frame_end = hdr_end + body_len;
        if self.buf.len() < frame_end {
            self.buf.reserve(frame_end - self.buf.len());
            while self.buf.len() < frame_end {
                let Ok(Ok(n)) = tokio::time::timeout(
                    Duration::from_secs(30),
                    self.stream.read_buf(&mut self.buf),
                )
                .await
                else {
                    return None;
                };
                if n == 0 {
                    return None;
                }
            }
        }

        let body = self.buf[hdr_end..frame_end].to_vec();
        self.pos = frame_end;
        self.keep_alive = keep_alive;
        self.should_close = !keep_alive;
        Some((method, path, body))
    }

    async fn read_response(&mut self) -> Result<(u16, Vec<u8>, bool), &'static str> {
        self.compact_buffer();
        let hdr_end = loop {
            if let Some(p) = self.buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break p + 4;
            }
            if self.buf.len() >= 64 * 1024 {
                return Err("protocol_error");
            }
            let was_empty = self.buf.is_empty();
            let n = self
                .stream
                .read_buf(&mut self.buf)
                .await
                .map_err(|_| "unavailable")?;
            if n == 0 {
                return Err(if was_empty {
                    "unavailable"
                } else {
                    "protocol_error"
                });
            }
        };

        let hdr_str =
            std::str::from_utf8(&self.buf[..hdr_end - 4]).map_err(|_| "protocol_error")?;
        let mut lines = hdr_str.split("\r\n");
        let mut status_parts = lines
            .next()
            .ok_or("protocol_error")?
            .split_ascii_whitespace();
        let proto = status_parts.next().ok_or("protocol_error")?;
        if !matches!(proto, "HTTP/1.0" | "HTTP/1.1") {
            return Err("protocol_error");
        }
        let code_str = status_parts.next().ok_or("protocol_error")?;
        if code_str.len() != 3 || !code_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err("protocol_error");
        }
        let code: u16 = code_str.parse().map_err(|_| "protocol_error")?;
        let mut peer_ka = proto == "HTTP/1.1";
        let mut length: Option<usize> = None;

        for header in lines {
            let (name, value) = header.split_once(':').ok_or("protocol_error")?;
            if name.eq_ignore_ascii_case("content-length") {
                if length.is_some() {
                    return Err("protocol_error");
                }
                length = Some(value.trim().parse().map_err(|_| "protocol_error")?);
            } else if name.eq_ignore_ascii_case("transfer-encoding") {
                return Err("protocol_error");
            } else if name.eq_ignore_ascii_case("connection") {
                let lower = value.trim().to_ascii_lowercase();
                if lower.contains("close") {
                    peer_ka = false;
                } else if lower.contains("keep-alive") {
                    peer_ka = true;
                }
            }
        }

        let content_len = length.ok_or("protocol_error")?;
        if content_len > 64 * 1024 * 1024 {
            return Err("protocol_error");
        }
        let frame_end = hdr_end + content_len;
        if self.buf.len() < frame_end {
            self.buf.reserve(frame_end - self.buf.len());
            while self.buf.len() < frame_end {
                let n = self
                    .stream
                    .read_buf(&mut self.buf)
                    .await
                    .map_err(|_| "protocol_error")?;
                if n == 0 {
                    return Err("protocol_error");
                }
            }
        }

        let body = self.buf[hdr_end..frame_end].to_vec();
        self.pos = frame_end;
        Ok((code, body, peer_ka && self.pos == self.buf.len()))
    }
}

async fn write_http_bytes(
    conn: &mut FramedHttpStream,
    status_line: &str,
    content_type: &str,
    body: &[u8],
) {
    let conn_hdr = if conn.keep_alive {
        "keep-alive"
    } else {
        "close"
    };
    let head = format!(
        "{status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: {conn_hdr}\r\n\r\n",
        body.len()
    );
    if conn.write_raw_frame(&head, body).await.is_err() {
        conn.should_close = true;
        return;
    }
    if !conn.keep_alive {
        conn.should_close = true;
        let _ = conn.stream.shutdown().await;
    }
}

async fn write_http_response(
    conn: &mut FramedHttpStream,
    status_line: &str,
    content_type: &str,
    body: &str,
) {
    write_http_bytes(conn, status_line, content_type, body.as_bytes()).await;
}

async fn write_http_json<T: serde::Serialize + ?Sized>(
    conn: &mut FramedHttpStream,
    status_line: &str,
    val: &T,
) {
    let mut body = serde_json::to_vec(val).unwrap_or_else(|_| b"{}".to_vec());
    body.push(b'\n');
    write_http_bytes(conn, status_line, "application/json", &body).await;
}

#[derive(Default)]
struct EndpointIdleQueue {
    conns: crossbeam_queue::SegQueue<FramedHttpStream>,
    len: AtomicUsize,
}

#[derive(Default)]
struct UpstreamHttpPool {
    idle: dashmap::DashMap<String, Arc<EndpointIdleQueue>>,
    inflight: dashmap::DashMap<String, Arc<AtomicUsize>>,
}

#[derive(Clone, Copy)]
enum ReplyExpect {
    Search { k: u64 },
    Insert { count: usize },
    Delete { vid: i64 },
}

#[derive(serde::Serialize)]
struct ForwardDeletePayload {
    vid: SizeType,
}

#[derive(Clone)]
struct ActiveWorkerSlot {
    slot_idx: usize,
    endpoint: String,
    inflight: Arc<AtomicUsize>,
}

struct CachedActiveWorkers {
    ring_epoch: u32,
    http_gen: u64,
    slots: Arc<Vec<ActiveWorkerSlot>>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SearchHitWire {
    vid: SizeType,
    dist: f32,
}

#[derive(serde::Serialize)]
struct WorkerSearchOkWire<'a> {
    status: &'static str,
    worker: i32,
    results: &'a [SearchHitWire],
}

#[derive(serde::Serialize)]
struct DispatcherSearchOkWire {
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    worker: Option<i32>,
    results: Vec<SearchHitWire>,
    routed_worker: usize,
    epoch: u32,
    failover: bool,
}

#[derive(serde::Serialize)]
struct WorkerInsertOkWire<'a> {
    status: &'static str,
    outcome: &'static str,
    worker: i32,
    grant_epoch: u32,
    vids: &'a [SizeType],
}

#[derive(serde::Serialize)]
struct DispatcherInsertOkWire<'a> {
    status: &'static str,
    outcome: &'static str,
    worker: i32,
    grant_epoch: u32,
    vids: &'a [SizeType],
    routed_worker: usize,
    epoch: u32,
    retried: bool,
}

#[derive(serde::Serialize)]
struct WorkerDeleteOkWire {
    status: &'static str,
    outcome: &'static str,
    vid: SizeType,
}

pub const BIN_SEARCH_REQ_MAGIC: &[u8; 4] = b"SPBS";
pub const BIN_SEARCH_RESP_MAGIC: &[u8; 4] = b"SPBR";
pub const BIN_INSERT_REQ_MAGIC: &[u8; 4] = b"SPBI";
pub const BIN_INSERT_RESP_MAGIC: &[u8; 4] = b"SPBO";
const SHARED_HTTP_EPS_KEY: &str = "membership/v2/http_endpoints";

#[derive(Debug, Clone)]
pub struct BinSearchRequest {
    pub query: Vec<f32>,
    pub k: usize,
    pub target_worker: Option<usize>,
    pub allow_failover: bool,
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BinSearchResponse {
    pub worker: i32,
    pub epoch: u32,
    pub routed_worker: i32,
    pub failover: bool,
    pub results: Vec<(SizeType, f32)>,
}

#[derive(Debug, Clone)]
pub struct BinInsertRequest {
    pub request_id: Option<String>,
    pub item_keys: Option<Vec<String>>,
    pub flat_vectors: Vec<f32>,
    pub count: usize,
    pub dim: usize,
    pub target_worker: Option<usize>,
    pub allow_failover: bool,
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinInsertResponse {
    pub worker: i32,
    pub grant_epoch: u32,
    pub routed_worker: i32,
    pub epoch: u32,
    pub retried: bool,
    pub vids: Vec<SizeType>,
}

pub fn encode_bin_search_request(
    query: &[f32],
    k: usize,
    target_worker: Option<usize>,
    allow_failover: bool,
    timeout_ms: Option<u64>,
) -> Vec<u8> {
    let mut flags = 0u8;
    if allow_failover {
        flags |= 0x01;
    }
    if target_worker.is_some() {
        flags |= 0x02;
    }
    if timeout_ms.is_some() {
        flags |= 0x04;
    }
    let mut out = Vec::with_capacity(24 + query.len() * 4);
    out.extend_from_slice(BIN_SEARCH_REQ_MAGIC);
    out.push(flags);
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&(k as u32).to_le_bytes());
    out.extend_from_slice(&(query.len() as u32).to_le_bytes());
    out.extend_from_slice(&(target_worker.map(|w| w as i32).unwrap_or(-1)).to_le_bytes());
    out.extend_from_slice(&(timeout_ms.unwrap_or(0).min(u32::MAX as u64) as u32).to_le_bytes());
    #[cfg(target_endian = "little")]
    out.extend_from_slice(bytemuck::cast_slice::<f32, u8>(query));
    #[cfg(target_endian = "big")]
    for &v in query {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn decode_bin_search_request(body: &[u8]) -> Result<BinSearchRequest, String> {
    if body.len() < 24 || &body[0..4] != BIN_SEARCH_REQ_MAGIC || body[5..8] != [0, 0, 0] {
        return Err("invalid SPBS binary search header".into());
    }
    let flags = body[4];
    if flags & !0x07 != 0 {
        return Err("unsupported SPBS flags".into());
    }
    let k = u32::from_le_bytes(body[8..12].try_into().unwrap()) as usize;
    let dim = u32::from_le_bytes(body[12..16].try_into().unwrap()) as usize;
    let tw_raw = i32::from_le_bytes(body[16..20].try_into().unwrap());
    let tms_raw = u32::from_le_bytes(body[20..24].try_into().unwrap());
    let payload_bytes = dim.checked_mul(4).ok_or_else(|| "SPBS dim overflow".to_string())?;
    if body.len() != 24 + payload_bytes {
        return Err("SPBS body length mismatch".into());
    }
    let mut query = Vec::with_capacity(dim);
    for chunk in body[24..].chunks_exact(4) {
        let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !f.is_finite() {
            return Err("SPBS query contains non-finite float".into());
        }
        query.push(f);
    }
    let target_worker = if flags & 0x02 != 0 {
        if tw_raw < 0 {
            return Err("invalid negative target_worker".into());
        }
        Some(tw_raw as usize)
    } else {
        None
    };
    let timeout_ms = (flags & 0x04 != 0).then_some(tms_raw as u64);
    Ok(BinSearchRequest {
        query,
        k,
        target_worker,
        allow_failover: (flags & 0x01) != 0,
        timeout_ms,
    })
}

pub fn encode_bin_search_response(
    worker: i32,
    epoch: u32,
    routed_worker: i32,
    failover: bool,
    hits: &[(SizeType, f32)],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + hits.len() * 8);
    out.extend_from_slice(BIN_SEARCH_RESP_MAGIC);
    out.extend_from_slice(&worker.to_le_bytes());
    out.extend_from_slice(&epoch.to_le_bytes());
    out.extend_from_slice(&routed_worker.to_le_bytes());
    out.push(u8::from(failover));
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&(hits.len() as u32).to_le_bytes());
    for &(vid, dist) in hits {
        out.extend_from_slice(&vid.to_le_bytes());
        out.extend_from_slice(&dist.to_le_bytes());
    }
    out
}

pub fn patch_bin_search_response_meta(
    resp: &mut [u8],
    epoch: u32,
    routed_worker: i32,
    failover: bool,
) {
    if resp.len() >= 24 && &resp[0..4] == BIN_SEARCH_RESP_MAGIC {
        resp[8..12].copy_from_slice(&epoch.to_le_bytes());
        resp[12..16].copy_from_slice(&routed_worker.to_le_bytes());
        resp[16] = u8::from(failover);
    }
}

pub fn decode_bin_search_response(body: &[u8]) -> Result<BinSearchResponse, String> {
    if body.len() < 24 || &body[0..4] != BIN_SEARCH_RESP_MAGIC || body[17..20] != [0, 0, 0] {
        return Err("invalid SPBR binary search response".into());
    }
    let worker = i32::from_le_bytes(body[4..8].try_into().unwrap());
    let epoch = u32::from_le_bytes(body[8..12].try_into().unwrap());
    let routed_worker = i32::from_le_bytes(body[12..16].try_into().unwrap());
    let failover = (body[16] & 0x01) != 0;
    let count = u32::from_le_bytes(body[20..24].try_into().unwrap()) as usize;
    let hits_bytes = count.checked_mul(8).ok_or_else(|| "SPBR count overflow".to_string())?;
    if body.len() != 24 + hits_bytes {
        return Err("SPBR length mismatch".into());
    }
    let mut results = Vec::with_capacity(count);
    for chunk in body[24..].chunks_exact(8) {
        let vid = SizeType::from_le_bytes(chunk[0..4].try_into().unwrap());
        let dist = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
        if vid < 0 || !dist.is_finite() {
            return Err("SPBR invalid hit".into());
        }
        results.push((vid, dist));
    }
    Ok(BinSearchResponse {
        worker,
        epoch,
        routed_worker,
        failover,
        results,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn encode_bin_insert_request(
    flat_f32: &[f32],
    count: usize,
    dim: usize,
    request_id: Option<&str>,
    item_keys: Option<&[String]>,
    target_worker: Option<usize>,
    allow_failover: bool,
    timeout_ms: Option<u64>,
) -> Vec<u8> {
    let mut flags = 0u8;
    if allow_failover {
        flags |= 0x01;
    }
    if target_worker.is_some() {
        flags |= 0x02;
    }
    if request_id.is_some() {
        flags |= 0x04;
    }
    if item_keys.is_some() {
        flags |= 0x08;
    }
    if timeout_ms.is_some() {
        flags |= 0x10;
    }
    let extra_meta = request_id.map_or(0, |s| 4 + s.len())
        + item_keys.map_or(0, |ks| ks.iter().map(|k| 4 + k.len()).sum());
    let mut out = Vec::with_capacity(24 + extra_meta + flat_f32.len() * 4);
    out.extend_from_slice(BIN_INSERT_REQ_MAGIC);
    out.push(flags);
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.extend_from_slice(&(dim as u32).to_le_bytes());
    out.extend_from_slice(&(target_worker.map(|w| w as i32).unwrap_or(-1)).to_le_bytes());
    out.extend_from_slice(&(timeout_ms.unwrap_or(0).min(u32::MAX as u64) as u32).to_le_bytes());
    if let Some(id) = request_id {
        out.extend_from_slice(&(id.len() as u32).to_le_bytes());
        out.extend_from_slice(id.as_bytes());
    }
    if let Some(ks) = item_keys {
        for k in ks {
            out.extend_from_slice(&(k.len() as u32).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
        }
    }
    #[cfg(target_endian = "little")]
    out.extend_from_slice(bytemuck::cast_slice::<f32, u8>(flat_f32));
    #[cfg(target_endian = "big")]
    for &v in flat_f32 {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn decode_bin_insert_request(body: &[u8]) -> Result<BinInsertRequest, String> {
    if body.len() < 24 || &body[0..4] != BIN_INSERT_REQ_MAGIC || body[5..8] != [0, 0, 0] {
        return Err("invalid SPBI binary insert header".into());
    }
    let flags = body[4];
    if flags & !0x1f != 0 {
        return Err("unsupported SPBI flags".into());
    }
    let count = u32::from_le_bytes(body[8..12].try_into().unwrap()) as usize;
    let dim = u32::from_le_bytes(body[12..16].try_into().unwrap()) as usize;
    if count == 0 || dim == 0 {
        return Err("expected a nonempty batch of finite vectors".into());
    }
    let tw_raw = i32::from_le_bytes(body[16..20].try_into().unwrap());
    let tms_raw = u32::from_le_bytes(body[20..24].try_into().unwrap());
    let target_worker = if flags & 0x02 != 0 {
        if tw_raw < 0 {
            return Err("invalid negative target_worker".into());
        }
        Some(tw_raw as usize)
    } else {
        None
    };
    let timeout_ms = (flags & 0x10 != 0).then_some(tms_raw as u64);

    let has_req_id = (flags & 0x04) != 0;
    let has_item_keys = (flags & 0x08) != 0;
    if has_req_id && has_item_keys {
        return Err("provide a nonempty request_id or item_keys, never both".into());
    }
    let valid_key = |key: &str| !key.trim().is_empty() && !key.contains('\0');
    let mut pos = 24usize;

    let request_id = if has_req_id {
        if pos + 4 > body.len() {
            return Err("truncated SPBI request_id".into());
        }
        let slen = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + slen > body.len() {
            return Err("truncated SPBI request_id bytes".into());
        }
        let s = std::str::from_utf8(&body[pos..pos + slen])
            .map_err(|_| "invalid UTF-8 request_id".to_string())?
            .to_string();
        pos += slen;
        if !valid_key(&s) {
            return Err("provide a nonempty request_id or item_keys, never both".into());
        }
        Some(s)
    } else {
        None
    };

    let item_keys = if has_item_keys {
        let mut ks = Vec::with_capacity(count);
        let mut seen = HashSet::with_capacity(count);
        for _ in 0..count {
            if pos + 4 > body.len() {
                return Err("truncated SPBI item_key length".into());
            }
            let slen = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + slen > body.len() {
                return Err("truncated SPBI item_key bytes".into());
            }
            let s = std::str::from_utf8(&body[pos..pos + slen])
                .map_err(|_| "invalid UTF-8 item_key".to_string())?
                .to_string();
            pos += slen;
            if !valid_key(&s) || !seen.insert(s.clone()) {
                return Err("provide one distinct nonempty item key per vector".into());
            }
            ks.push(s);
        }
        Some(ks)
    } else {
        None
    };

    let total_floats = count
        .checked_mul(dim)
        .ok_or_else(|| "SPBI vector count*dim overflow".to_string())?;
    let float_bytes = total_floats
        .checked_mul(4)
        .ok_or_else(|| "SPBI byte overflow".to_string())?;
    if body.len() != pos + float_bytes {
        return Err("SPBI payload byte length mismatch".into());
    }
    let mut flat_vectors = Vec::with_capacity(total_floats);
    for chunk in body[pos..].chunks_exact(4) {
        let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !f.is_finite() {
            return Err("expected a nonempty batch of finite vectors".into());
        }
        flat_vectors.push(f);
    }

    Ok(BinInsertRequest {
        request_id,
        item_keys,
        flat_vectors,
        count,
        dim,
        target_worker,
        allow_failover: (flags & 0x01) != 0,
        timeout_ms,
    })
}

pub fn encode_bin_insert_response(
    worker: i32,
    grant_epoch: u32,
    routed_worker: i32,
    epoch: u32,
    retried: bool,
    vids: &[SizeType],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(28 + vids.len() * 4);
    out.extend_from_slice(BIN_INSERT_RESP_MAGIC);
    out.extend_from_slice(&worker.to_le_bytes());
    out.extend_from_slice(&grant_epoch.to_le_bytes());
    out.extend_from_slice(&routed_worker.to_le_bytes());
    out.extend_from_slice(&epoch.to_le_bytes());
    out.push(u8::from(retried));
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&(vids.len() as u32).to_le_bytes());
    for &vid in vids {
        out.extend_from_slice(&vid.to_le_bytes());
    }
    out
}

pub fn patch_bin_insert_response_meta(
    resp: &mut [u8],
    routed_worker: i32,
    epoch: u32,
    retried: bool,
) {
    if resp.len() >= 28 && &resp[0..4] == BIN_INSERT_RESP_MAGIC {
        resp[12..16].copy_from_slice(&routed_worker.to_le_bytes());
        resp[16..20].copy_from_slice(&epoch.to_le_bytes());
        resp[20] = u8::from(retried);
    }
}

pub fn decode_bin_insert_response(body: &[u8]) -> Result<BinInsertResponse, String> {
    if body.len() < 28 || &body[0..4] != BIN_INSERT_RESP_MAGIC || body[21..24] != [0, 0, 0] {
        return Err("invalid SPBO binary insert response".into());
    }
    let worker = i32::from_le_bytes(body[4..8].try_into().unwrap());
    let grant_epoch = u32::from_le_bytes(body[8..12].try_into().unwrap());
    let routed_worker = i32::from_le_bytes(body[12..16].try_into().unwrap());
    let epoch = u32::from_le_bytes(body[16..20].try_into().unwrap());
    let retried = (body[20] & 0x01) != 0;
    let count = u32::from_le_bytes(body[24..28].try_into().unwrap()) as usize;
    let vids_bytes = count.checked_mul(4).ok_or_else(|| "SPBO count overflow".to_string())?;
    if body.len() != 28 + vids_bytes {
        return Err("SPBO length mismatch".into());
    }
    let mut vids = Vec::with_capacity(count);
    let mut seen = HashSet::with_capacity(count);
    for chunk in body[28..].chunks_exact(4) {
        let vid = SizeType::from_le_bytes(chunk.try_into().unwrap());
        if vid < 0 || !seen.insert(vid) {
            return Err("SPBO invalid or duplicate VID".into());
        }
        vids.push(vid);
    }
    Ok(BinInsertResponse {
        worker,
        grant_epoch,
        routed_worker,
        epoch,
        retried,
        vids,
    })
}

fn save_shared_http_endpoints_for_epoch(
    db: &dyn KeyValueIO,
    epoch: u32,
    eps: &[String],
    overwrite_default: bool,
) {
    if eps.is_empty() {
        return;
    }
    let payload = eps.join(",");
    let timeout = Duration::from_secs(2);
    if epoch > 0 {
        let ep_key = format!("{SHARED_HTTP_EPS_KEY}/{epoch}");
        if overwrite_default {
            let _ = db.put_str(&ep_key, payload.as_bytes(), timeout);
        } else {
            let _ = db.compare_and_swap(&ep_key, payload.as_bytes(), true, &[], timeout);
        }
    }
    if overwrite_default {
        let _ = db.put_str(SHARED_HTTP_EPS_KEY, payload.as_bytes(), timeout);
    } else {
        let _ = db.compare_and_swap(SHARED_HTTP_EPS_KEY, payload.as_bytes(), true, &[], timeout);
    }
}

fn stage_shared_http_endpoints_for_epoch(db: &dyn KeyValueIO, epoch: u32, eps: &[String]) {
    if epoch == 0 || eps.is_empty() {
        return;
    }
    let payload = eps.join(",");
    let ep_key = format!("{SHARED_HTTP_EPS_KEY}/{epoch}");
    let _ = db.put_str(&ep_key, payload.as_bytes(), Duration::from_secs(2));
}

fn load_shared_http_endpoints_for_epoch(db: &dyn KeyValueIO, epoch: u32) -> Option<(Vec<String>, bool)> {
    let timeout = Duration::from_secs(2);
    if epoch > 0 {
        let ep_key = format!("{SHARED_HTTP_EPS_KEY}/{epoch}");
        if let Ok(Some(raw)) = db.get_str(&ep_key, timeout) {
            if let Ok(text) = std::str::from_utf8(&raw) {
                let parsed: Vec<String> = text.split(',').map(normalize_http_slot).collect();
                if !parsed.is_empty() {
                    return Some((parsed, true));
                }
            }
        }
    }
    let raw = db.get_str(SHARED_HTTP_EPS_KEY, timeout).ok()??;
    let text = std::str::from_utf8(&raw).ok()?;
    let parsed: Vec<String> = text.split(',').map(normalize_http_slot).collect();
    (!parsed.is_empty()).then_some((parsed, false))
}

fn sync_http_table_for_epoch(
    db: &dyn KeyValueIO,
    cur_ep: u32,
    whttp: &parking_lot::RwLock<Vec<String>>,
    wgen: &std::sync::atomic::AtomicU64,
    synced_ep: &std::sync::atomic::AtomicU32,
) {
    if cur_ep == 0 {
        return;
    }
    if synced_ep.load(Ordering::Acquire) == cur_ep && !whttp.read().is_empty() {
        return;
    }
    if let Some((eps, exact_epoch)) = load_shared_http_endpoints_for_epoch(db, cur_ep) {
        if exact_epoch || whttp.read().is_empty() {
            let mut wg = whttp.write();
            if *wg != eps {
                *wg = eps;
                wgen.fetch_add(1, Ordering::AcqRel);
            }
        }
        if exact_epoch {
            synced_ep.store(cur_ep, Ordering::Release);
        }
    }
}

const CONTROLLER_LEASE_KEY: &str = "membership/v2/controller_lease";
const DESIRED_TOPOLOGY_KEY: &str = "membership/v2/desired_topology";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DesiredTopology {
    vnodes: u32,
    rpc_slots: Vec<String>,
    http_slots: Vec<String>,
}

fn save_desired_topology(db: &dyn KeyValueIO, topo: &DesiredTopology, overwrite: bool) {
    let Ok(bytes) = serde_json::to_vec(topo) else {
        return;
    };
    let timeout = Duration::from_secs(2);
    if overwrite {
        let _ = db.put_str(DESIRED_TOPOLOGY_KEY, &bytes, timeout);
    } else {
        let cas = db.compare_and_swap(DESIRED_TOPOLOGY_KEY, &bytes, true, &[], timeout);
        if let Ok(c) = cas {
            if !c.swapped && !topo.http_slots.is_empty() {
                if let Ok(mut existing) = serde_json::from_slice::<DesiredTopology>(&c.actual_value) {
                    if existing.http_slots.is_empty() && existing.rpc_slots == topo.rpc_slots {
                        existing.http_slots = topo.http_slots.clone();
                        if let Ok(updated) = serde_json::to_vec(&existing) {
                            let _ = db.compare_and_swap(
                                DESIRED_TOPOLOGY_KEY,
                                &updated,
                                false,
                                &c.actual_value,
                                timeout,
                            );
                        }
                    }
                }
            }
        }
    }
}

fn load_desired_topology(db: &dyn KeyValueIO) -> Option<DesiredTopology> {
    let raw = db.get_str(DESIRED_TOPOLOGY_KEY, Duration::from_secs(2)).ok()??;
    serde_json::from_slice(&raw).ok()
}

struct ControllerElection {
    my_id: String,
    leader_until: Option<Instant>,
    watched_other: Option<(String, u64, u64, Instant)>,
}

impl ControllerElection {
    fn new(my_id: String) -> Self {
        Self {
            my_id,
            leader_until: None,
            watched_other: None,
        }
    }

    fn decode_record(raw: &[u8]) -> Option<(u64, u64, String)> {
        let s = std::str::from_utf8(raw).ok()?;
        let mut it = s.split_ascii_whitespace();
        if it.next()? != "SPTAG-CTRL1" {
            return None;
        }
        let term: u64 = it.next()?.parse().ok()?;
        let seq: u64 = it.next()?.parse().ok()?;
        let holder = it.next()?.to_string();
        (term > 0 && !holder.is_empty()).then_some((term, seq, holder))
    }

    fn step(&mut self, db: &dyn KeyValueIO, lease_cfg: MembershipLeaseConfig) -> bool {
        let ttl = lease_cfg.lease_ttl.max(Duration::from_millis(800));
        let guard = lease_cfg.guard_band.max(Duration::from_millis(100));
        let grant_window = ttl
            .saturating_sub(guard)
            .max(Duration::from_millis(300));
        let takeover_wait = ttl + guard;
        let timeout = Duration::from_secs(2);
        let now = Instant::now();

        match db.get_str(CONTROLLER_LEASE_KEY, timeout) {
            Ok(None) => {
                let proposal = format!("SPTAG-CTRL1 1 1 {}", self.my_id);
                if let Ok(cas) =
                    db.compare_and_swap(CONTROLLER_LEASE_KEY, proposal.as_bytes(), true, &[], timeout)
                {
                    if cas.swapped || cas.actual_value == proposal.as_bytes() {
                        self.leader_until = Some(Instant::now() + grant_window);
                        self.watched_other = None;
                    }
                }
            }
            Ok(Some(raw)) => {
                if let Some((term, seq, holder)) = Self::decode_record(&raw) {
                    if holder == self.my_id {
                        let next_rec =
                            format!("SPTAG-CTRL1 {} {} {}", term, seq.saturating_add(1), self.my_id);
                        if let Ok(cas) = db.compare_and_swap(
                            CONTROLLER_LEASE_KEY,
                            next_rec.as_bytes(),
                            false,
                            &raw,
                            timeout,
                        ) {
                            if cas.swapped || cas.actual_value == next_rec.as_bytes() {
                                self.leader_until = Some(Instant::now() + grant_window);
                                self.watched_other = None;
                            } else {
                                self.leader_until = None;
                            }
                        }
                    } else {
                        self.leader_until = None;
                        let expired = match &self.watched_other {
                            Some((oh, ot, os, since))
                                if oh == &holder && *ot == term && *os == seq =>
                            {
                                now.duration_since(*since) >= takeover_wait
                            }
                            _ => {
                                self.watched_other = Some((holder, term, seq, now));
                                false
                            }
                        };
                        if expired {
                            let takeover =
                                format!("SPTAG-CTRL1 {} 1 {}", term.saturating_add(1), self.my_id);
                            if let Ok(cas) = db.compare_and_swap(
                                CONTROLLER_LEASE_KEY,
                                takeover.as_bytes(),
                                false,
                                &raw,
                                timeout,
                            ) {
                                if cas.swapped || cas.actual_value == takeover.as_bytes() {
                                    self.leader_until = Some(Instant::now() + grant_window);
                                    self.watched_other = None;
                                }
                            }
                        }
                    }
                }
            }
            Err(_) => {}
        }

        self.leader_until.is_some_and(|dl| Instant::now() < dl)
    }
}

async fn ensure_worker_epoch_ready(
    w: &Arc<WorkerNode>,
    h: &Arc<Box<dyn TypedWorkerHandle>>,
) {
    if w.has_healthy_grant() {
        return;
    }
    let w_chk = Arc::clone(w);
    let h_chk = Arc::clone(h);
    let _ = tokio::task::spawn_blocking(move || {
        let wait_dl = Instant::now() + Duration::from_millis(800);
        while w_chk.is_rebinding() && Instant::now() < wait_dl {
            std::thread::sleep(Duration::from_millis(5));
        }
        if !w_chk.has_healthy_grant() && w_chk.prepare_rebind_if_epoch_advanced() {
            if let Err(e) = h_chk.rebind_worker(&w_chk) {
                tracing::error!(%e, "worker rebind failed");
            }
        }
    })
    .await;
}

async fn verify_active_workers_http_ready(
    eps_snap: &[String],
    target_ep: u32,
    deadline: Instant,
) -> Result<(), Option<usize>> {
    let probe_sem = Arc::new(tokio::sync::Semaphore::new(128));
    let mut probe_set = tokio::task::JoinSet::new();
    for (slot, ep) in eps_snap
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.is_empty())
        .map(|(i, s)| (i, s.clone()))
    {
        let sem_c = Arc::clone(&probe_sem);
        probe_set.spawn(async move {
            loop {
                if Instant::now() >= deadline {
                    return Err(slot);
                }
                let _permit = sem_c.acquire().await.ok();
                let ok = matches!(
                    http_get_json(&ep, "/healthz", Duration::from_millis(400)).await,
                    Ok((200, ref j))
                        if j.get("grant_epoch").and_then(|v| v.as_u64()) == Some(target_ep as u64)
                            && j["worker_index"].as_u64() == Some(slot as u64)
                );
                drop(_permit);
                if ok {
                    return Ok(());
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        });
    }
    while let Some(joined) = probe_set.join_next().await {
        match joined {
            Ok(Ok(())) => {}
            Ok(Err(failed_slot)) => {
                probe_set.abort_all();
                return Err(Some(failed_slot));
            }
            Err(_) => {
                probe_set.abort_all();
                return Err(None);
            }
        }
    }
    Ok(())
}

impl UpstreamHttpPool {
    fn counter_for(&self, endpoint: &str) -> Arc<AtomicUsize> {
        if let Some(c) = self.inflight.get(endpoint) {
            return Arc::clone(c.value());
        }
        Arc::clone(
            self.inflight
                .entry(endpoint.to_string())
                .or_insert_with(|| Arc::new(AtomicUsize::new(0)))
                .value(),
        )
    }

    fn enter_inflight(&self, endpoint: &str) -> Arc<AtomicUsize> {
        let arc = self.counter_for(endpoint);
        arc.fetch_add(1, Ordering::Relaxed);
        arc
    }

    /// O(1) bounded Power-of-K least-inflight selection scaling cleanly from 2 to 10,000+ workers.
    fn select_least_loaded_slots(
        &self,
        active: &[ActiveWorkerSlot],
        rr_cursor: &AtomicUsize,
        count: usize,
    ) -> Vec<(usize, String)> {
        if active.is_empty() || count == 0 {
            return Vec::new();
        }
        let n = active.len();
        let take_n = count.min(n);
        let start = rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
        if n == 1 {
            return vec![(active[0].slot_idx, active[0].endpoint.clone())];
        }
        let sample_k = if n <= 16 {
            n
        } else {
            (take_n.saturating_mul(2)).max(8).min(n)
        };
        if take_n == 1 {
            let mut best_idx = start;
            let mut best_load = active[start].inflight.load(Ordering::Relaxed);
            if best_load > 0 {
                for i in 1..sample_k {
                    let idx = (start + i) % n;
                    let load = active[idx].inflight.load(Ordering::Relaxed);
                    if load < best_load {
                        best_load = load;
                        best_idx = idx;
                        if load == 0 {
                            break;
                        }
                    }
                }
            }
            return vec![(active[best_idx].slot_idx, active[best_idx].endpoint.clone())];
        }
        let mut ranked: Vec<(usize, usize, usize)> = (0..sample_k)
            .map(|i| {
                let idx = (start + i) % n;
                (active[idx].inflight.load(Ordering::Relaxed), i, idx)
            })
            .collect();
        ranked.sort_unstable_by_key(|&(load, rr_order, _)| (load, rr_order));
        ranked
            .into_iter()
            .take(take_n)
            .map(|(_, _, idx)| (active[idx].slot_idx, active[idx].endpoint.clone()))
            .collect()
    }

    fn checkout(&self, endpoint: &str) -> Option<FramedHttpStream> {
        let q = self.idle.get(endpoint).map(|e| Arc::clone(e.value()))?;
        while let Some(conn) = q.conns.pop() {
            q.len.fetch_sub(1, Ordering::Relaxed);
            if conn.is_reusable_alive() {
                return Some(conn);
            }
        }
        None
    }

    fn checkin(&self, endpoint: &str, mut conn: FramedHttpStream) {
        conn.compact_buffer();
        if !conn.buf.is_empty() || conn.should_close {
            return;
        }
        let q = match self.idle.get(endpoint) {
            Some(e) => Arc::clone(e.value()),
            None => Arc::clone(
                self.idle
                    .entry(endpoint.to_string())
                    .or_insert_with(|| Arc::new(EndpointIdleQueue::default()))
                    .value(),
            ),
        };
        if q.len.load(Ordering::Relaxed) < 128 {
            q.len.fetch_add(1, Ordering::Relaxed);
            q.conns.push(conn);
        }
    }

    async fn post_raw_json(
        &self,
        endpoint: &str,
        path: &str,
        body: &[u8],
        expect: ReplyExpect,
        timeout: Duration,
    ) -> Result<(u16, serde_json::Value), &'static str> {
        let req_head = format!(
            "POST {path} HTTP/1.1\r\nHost: {endpoint}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
            body.len()
        );

        let counter = self.enter_inflight(endpoint);
        struct InflightGuard(Arc<AtomicUsize>);
        impl Drop for InflightGuard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let _ig = InflightGuard(counter);

        let fut = async {
            let mut conn = match self.checkout(endpoint) {
                Some(c) => c,
                None => FramedHttpStream::connect(endpoint).await?,
            };
            conn.write_raw_frame(&req_head, body)
                .await
                .map_err(|_| "unavailable")?;
            let (code, resp_body, peer_ka) = conn.read_response().await?;
            let reply: serde_json::Value =
                serde_json::from_slice(&resp_body).map_err(|_| "protocol_error")?;
            if !valid_worker_reply_expect(path, expect, code, &reply) {
                return Err("protocol_error");
            }
            if peer_ka {
                self.checkin(endpoint, conn);
            }
            Ok((code, reply))
        };

        match tokio::time::timeout(timeout, fut).await {
            Ok(res) => res,
            Err(_) => Err("timeout"),
        }
    }

    async fn post_bin_search(
        &self,
        endpoint: &str,
        bin_req: &[u8],
        k: usize,
        timeout: Duration,
    ) -> Result<Result<Vec<u8>, (u16, serde_json::Value)>, &'static str> {
        let req_head = format!(
            "POST /v1/bin/search HTTP/1.1\r\nHost: {endpoint}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
            bin_req.len()
        );
        let counter = self.enter_inflight(endpoint);
        struct InflightGuard(Arc<AtomicUsize>);
        impl Drop for InflightGuard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let _ig = InflightGuard(counter);

        let fut = async {
            let mut conn = match self.checkout(endpoint) {
                Some(c) => c,
                None => FramedHttpStream::connect(endpoint).await?,
            };
            conn.write_raw_frame(&req_head, bin_req)
                .await
                .map_err(|_| "unavailable")?;
            let (code, resp_body, peer_ka) = conn.read_response().await?;
            if code == 200 {
                if resp_body.len() < 24
                    || &resp_body[0..4] != BIN_SEARCH_RESP_MAGIC
                    || resp_body[17..20] != [0, 0, 0]
                {
                    return Err("protocol_error");
                }
                let hit_count =
                    u32::from_le_bytes(resp_body[20..24].try_into().unwrap()) as usize;
                if hit_count > k
                    || hit_count.checked_mul(8).map(|b| 24 + b) != Some(resp_body.len())
                {
                    return Err("protocol_error");
                }
                for chunk in resp_body[24..].chunks_exact(8) {
                    let vid = SizeType::from_le_bytes(chunk[0..4].try_into().unwrap());
                    let dist = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
                    if vid < 0 || !dist.is_finite() {
                        return Err("protocol_error");
                    }
                }
                if peer_ka {
                    self.checkin(endpoint, conn);
                }
                Ok(Ok(resp_body))
            } else {
                let reply: serde_json::Value =
                    serde_json::from_slice(&resp_body).map_err(|_| "protocol_error")?;
                if !valid_worker_reply_expect(
                    "/v1/search",
                    ReplyExpect::Search { k: k as u64 },
                    code,
                    &reply,
                ) {
                    return Err("protocol_error");
                }
                if peer_ka {
                    self.checkin(endpoint, conn);
                }
                Ok(Err((code, reply)))
            }
        };

        match tokio::time::timeout(timeout, fut).await {
            Ok(res) => res,
            Err(_) => Err("timeout"),
        }
    }

    async fn post_bin_insert(
        &self,
        endpoint: &str,
        bin_req: &[u8],
        count: usize,
        timeout: Duration,
    ) -> Result<Result<Vec<u8>, (u16, serde_json::Value)>, &'static str> {
        let req_head = format!(
            "POST /v1/bin/insert HTTP/1.1\r\nHost: {endpoint}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
            bin_req.len()
        );
        let counter = self.enter_inflight(endpoint);
        struct InflightGuard(Arc<AtomicUsize>);
        impl Drop for InflightGuard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let _ig = InflightGuard(counter);

        let fut = async {
            let mut conn = match self.checkout(endpoint) {
                Some(c) => c,
                None => FramedHttpStream::connect(endpoint).await?,
            };
            conn.write_raw_frame(&req_head, bin_req)
                .await
                .map_err(|_| "unavailable")?;
            let (code, resp_body, peer_ka) = conn.read_response().await?;
            if code == 200 {
                if decode_bin_insert_response(&resp_body)
                    .map(|r| r.vids.len() == count)
                    .unwrap_or(false)
                {
                    if peer_ka {
                        self.checkin(endpoint, conn);
                    }
                    Ok(Ok(resp_body))
                } else {
                    Err("protocol_error")
                }
            } else {
                let reply: serde_json::Value =
                    serde_json::from_slice(&resp_body).map_err(|_| "protocol_error")?;
                if !valid_worker_reply_expect(
                    "/v1/insert",
                    ReplyExpect::Insert { count },
                    code,
                    &reply,
                ) {
                    return Err("protocol_error");
                }
                if peer_ka {
                    self.checkin(endpoint, conn);
                }
                Ok(Err((code, reply)))
            }
        };

        match tokio::time::timeout(timeout, fut).await {
            Ok(res) => res,
            Err(_) => Err("timeout"),
        }
    }
}

fn http_worker_threads(override_threads: Option<usize>) -> usize {
    if let Some(n) = override_threads.filter(|&n| n > 0) {
        return n.min(256);
    }
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(4, 32))
        .unwrap_or(8)
}

fn worker_status(code: u16) -> &'static str {
    match code {
        200 => "HTTP/1.1 200 OK",
        400 => "HTTP/1.1 400 Bad Request",
        404 => "HTTP/1.1 404 Not Found",
        409 => "HTTP/1.1 409 Conflict",
        429 => "HTTP/1.1 429 Too Many Requests",
        500 => "HTTP/1.1 500 Internal Server Error",
        502 => "HTTP/1.1 502 Bad Gateway",
        504 => "HTTP/1.1 504 Gateway Timeout",
        _ => "HTTP/1.1 503 Service Unavailable",
    }
}

fn gateway_status(error: &str) -> &'static str {
    worker_status(match error {
        "protocol_error" => 502,
        "timeout" => 504,
        _ => 503,
    })
}

fn valid_worker_reply_expect(
    path: &str,
    expect: ReplyExpect,
    status: u16,
    reply: &serde_json::Value,
) -> bool {
    if status != 200 {
        if reply["status"] != "error" || !reply["code"].as_str().is_some_and(|s| !s.is_empty()) {
            return false;
        }
        if path == "/v1/search" {
            return true;
        }
        return match (status, reply["code"].as_str()) {
            (404, Some("vector_not_found")) => {
                path == "/v1/delete" && reply["outcome"] == "not_found"
            }
            (409, Some("idempotency_conflict")) => {
                path == "/v1/insert" && reply["outcome"] == "conflict"
            }
            (409, Some("lease_fenced")) => {
                matches!(reply["outcome"].as_str(), Some("rejected" | "unknown"))
            }
            (400, _) => reply["outcome"] == "rejected",
            (429 | 500 | 502 | 503 | 504, _) => reply["outcome"] == "unknown",
            _ => false,
        };
    }
    if reply["status"] != "ok" || reply.get("code").is_some() {
        return false;
    }
    let valid_vid = |v: &serde_json::Value| v.as_u64().is_some_and(|id| id <= SizeType::MAX as u64);
    match (path, expect) {
        ("/v1/search", ReplyExpect::Search { k }) => reply["results"].as_array().is_some_and(|hits| {
            hits.len() as u64 <= k
                && hits.iter().all(|hit| {
                    valid_vid(&hit["vid"])
                        && hit["dist"].as_f64().is_some_and(|d| (d as f32).is_finite())
                })
        }),
        ("/v1/insert", ReplyExpect::Insert { count }) => {
            reply["outcome"] == "committed"
                && reply["vids"].as_array().is_some_and(|ids| {
                    let mut seen = HashSet::with_capacity(ids.len());
                    ids.len() == count && ids.iter().all(|v| valid_vid(v) && seen.insert(v.as_u64()))
                })
        }
        ("/v1/delete", ReplyExpect::Delete { vid }) => {
            reply["outcome"] == "committed"
                && valid_vid(&reply["vid"])
                && reply["vid"].as_i64() == Some(vid)
        }
        _ => false,
    }
}

#[cfg(test)]
fn valid_worker_reply(
    path: &str,
    payload: &serde_json::Value,
    status: u16,
    reply: &serde_json::Value,
) -> bool {
    let expect = match path {
        "/v1/search" => ReplyExpect::Search {
            k: payload["k"].as_u64().unwrap_or(0),
        },
        "/v1/insert" => {
            let Some(count) = payload["vectors"].as_array().map(Vec::len) else {
                return status != 200
                    && valid_worker_reply_expect(path, ReplyExpect::Insert { count: 0 }, status, reply);
            };
            ReplyExpect::Insert { count }
        }
        "/v1/delete" => {
            let Some(vid) = payload["vid"].as_i64() else {
                return status != 200
                    && valid_worker_reply_expect(path, ReplyExpect::Delete { vid: -1 }, status, reply);
            };
            ReplyExpect::Delete { vid }
        }
        _ => return false,
    };
    valid_worker_reply_expect(path, expect, status, reply)
}

#[cfg(test)]
fn decode_worker_reply(
    bytes: &[u8],
    path: &str,
    payload: &serde_json::Value,
) -> Option<(u16, serde_json::Value)> {
    let end = bytes.windows(4).position(|w| w == b"\r\n\r\n")?;
    let mut headers = std::str::from_utf8(&bytes[..end]).ok()?.split("\r\n");
    let mut status = headers.next()?.split_ascii_whitespace();
    if !matches!(status.next()?, "HTTP/1.0" | "HTTP/1.1") {
        return None;
    }
    let code = status.next()?;
    if code.len() != 3 || !code.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let code = code.parse().ok()?;
    let body = &bytes[end + 4..];
    let mut length: Option<usize> = None;
    for header in headers {
        let (name, value) = header.split_once(':')?;
        if name.eq_ignore_ascii_case("content-length") {
            if length.is_some() {
                return None;
            }
            length = Some(value.trim().parse().ok()?);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            return None;
        }
    }
    if length != Some(body.len()) {
        return None;
    }
    let reply = serde_json::from_slice(body).ok()?;
    valid_worker_reply(path, payload, code, &reply).then_some((code, reply))
}

async fn http_get_json(
    endpoint: &str,
    path: &str,
    timeout: Duration,
) -> Result<(u16, serde_json::Value), &'static str> {
    let req_bytes = format!(
        "GET {path} HTTP/1.1\r\nHost: {endpoint}\r\nConnection: close\r\n\r\n"
    );
    let fut = async {
        let mut stream = TcpStream::connect(endpoint)
            .await
            .map_err(|_| "unavailable")?;
        let _ = stream.set_nodelay(true);
        stream
            .write_all(req_bytes.as_bytes())
            .await
            .map_err(|_| "unavailable")?;
        let mut resp_buf = Vec::with_capacity(2048);
        stream
            .read_to_end(&mut resp_buf)
            .await
            .map_err(|_| "unavailable")?;
        let Some(hdr_end) = resp_buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|p| p + 4)
        else {
            return Err("protocol_error");
        };
        let hdr = std::str::from_utf8(&resp_buf[..hdr_end]).map_err(|_| "protocol_error")?;
        let status_code: u16 = hdr
            .lines()
            .next()
            .and_then(|l| l.split_ascii_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .ok_or("protocol_error")?;
        let json_val: serde_json::Value =
            serde_json::from_slice(&resp_buf[hdr_end..]).unwrap_or_else(|_| serde_json::json!({}));
        Ok((status_code, json_val))
    };
    match tokio::time::timeout(timeout, fut).await {
        Ok(res) => res,
        Err(_) => Err("timeout"),
    }
}

async fn wait_for_os_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm = signal(SignalKind::terminate()).expect("register SIGTERM");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = sigterm.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

trait TypedWorkerHandle: Send + Sync {
    fn vector_index(&self) -> Arc<dyn VectorIndex>;
    fn feature_dim(&self) -> usize;
    fn num_heads(&self) -> usize;
    fn search_f32(&self, query: &[f32], k: usize) -> Result<Vec<(SizeType, f32)>, ErrorCode>;
    fn insert_f32(
        &self,
        vectors: &[Vec<f32>],
        request_id: Option<&str>,
        item_keys: Option<&[String]>,
    ) -> Result<Vec<SizeType>, ErrorCode>;
    fn insert_f32_flat(
        &self,
        flat_f32: &[f32],
        count: usize,
        dim: usize,
        request_id: Option<&str>,
        item_keys: Option<&[String]>,
    ) -> Result<Vec<SizeType>, ErrorCode>;
    fn delete_vid(&self, vid: SizeType) -> Result<(), ErrorCode>;
    fn force_split(&self, head_id: SizeType) -> Result<(), ErrorCode>;
    fn force_merge(&self, head_id: SizeType) -> Result<(), ErrorCode>;
    fn checkpoint(&self) -> Result<(), String>;
    fn all_finished(&self) -> bool;
    fn rebind_worker(&self, worker: &Arc<WorkerNode>) -> Result<(), String>;
    fn prepare_epoch(&self, worker: &WorkerNode) -> Result<bool, ErrorCode>;
    fn detach_and_surrender(&self);
}

struct TypedSpannHandle<T: VectorElement> {
    idx: Arc<SpannIndex<T>>,
}

fn f32_row_to_elem_bytes<T: VectorElement>(row: &[f32]) -> Vec<u8> {
    match T::VALUE_TYPE {
        VectorValueType::Float => bytemuck::cast_slice(row).to_vec(),
        VectorValueType::Int8 => {
            let v: Vec<i8> = row
                .iter()
                .map(|&x| x.round().clamp(-128.0, 127.0) as i8)
                .collect();
            bytemuck::cast_slice(&v).to_vec()
        }
        VectorValueType::UInt8 => row
            .iter()
            .map(|&x| x.round().clamp(0.0, 255.0) as u8)
            .collect(),
        VectorValueType::Int16 => {
            let v: Vec<i16> = row
                .iter()
                .map(|&x| x.round().clamp(-32768.0, 32767.0) as i16)
                .collect();
            bytemuck::cast_slice(&v).to_vec()
        }
        VectorValueType::Undefined => Vec::new(),
    }
}

impl<T: VectorElement> TypedWorkerHandle for TypedSpannHandle<T> {
    fn vector_index(&self) -> Arc<dyn VectorIndex> {
        Arc::clone(&self.idx) as Arc<dyn VectorIndex>
    }

    fn feature_dim(&self) -> usize {
        self.idx.get_feature_dim().max(1) as usize
    }

    fn num_heads(&self) -> usize {
        self.idx
            .shared_state()
            .top_index
            .load()
            .as_ref()
            .map(|t| (t.get_num_samples() - t.get_num_deleted()).max(0) as usize)
            .unwrap_or(0)
    }

    fn search_f32(&self, query: &[f32], k: usize) -> Result<Vec<(SizeType, f32)>, ErrorCode> {
        if query.len() != self.feature_dim() || k == 0 {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let mut qbytes = if self.idx.get_dist_calc_method() == DistCalcMethod::Cosine
            && self.idx.get_quantizer().is_some()
        {
            let mut fnorm = query.to_vec();
            crate::Core::normalize_vector_slice::<f32>(&mut fnorm);
            f32_row_to_elem_bytes::<T>(&fnorm)
        } else {
            f32_row_to_elem_bytes::<T>(query)
        };
        if self.idx.get_dist_calc_method() == DistCalcMethod::Cosine
            && self.idx.get_quantizer().is_none()
        {
            let typed_slice: &mut [T] = bytemuck::cast_slice_mut(&mut qbytes);
            crate::Core::normalize_vector_slice::<T>(typed_slice);
        }
        let mut qr = QueryResult::new(&qbytes, k, false);
        self.idx.search_index(&mut qr, false)?;
        let mut out = Vec::with_capacity(k);
        for r in &qr.results {
            if r.vid >= 0 {
                if !r.dist.is_finite() {
                    return Err(ErrorCode::Fail);
                }
                out.push((r.vid, r.dist));
            }
        }
        Ok(out)
    }

    fn insert_f32(
        &self,
        vectors: &[Vec<f32>],
        request_id: Option<&str>,
        item_keys: Option<&[String]>,
    ) -> Result<Vec<SizeType>, ErrorCode> {
        if vectors.is_empty() {
            return Err(ErrorCode::EmptyData);
        }
        let dim = self.feature_dim();
        let elem_sz = std::mem::size_of::<T>();
        let mut flat = Vec::with_capacity(vectors.len() * dim * elem_sz);
        for row in vectors {
            if row.len() != dim {
                return Err(ErrorCode::DimensionSizeMismatch);
            }
            flat.extend_from_slice(&f32_row_to_elem_bytes::<T>(row));
        }
        let insert = |keys: Option<&[String]>| {
            self.idx.add_index_distributed(
                &flat,
                vectors.len() as SizeType,
                dim as i32,
                None,
                false,
                false,
                keys,
                None,
            )
        };
        let Some(id) = request_id else {
            return insert(item_keys);
        };
        let ds = self.idx.dynamic_searcher(0).ok_or(ErrorCode::Fail)?;
        with_insert_request(ds.baseline_db().as_ref(), id, vectors, T::VALUE_TYPE, |keys| {
            insert(Some(keys))
        })
    }

    fn insert_f32_flat(
        &self,
        flat_f32: &[f32],
        count: usize,
        dim: usize,
        request_id: Option<&str>,
        item_keys: Option<&[String]>,
    ) -> Result<Vec<SizeType>, ErrorCode> {
        if count == 0 {
            return Err(ErrorCode::EmptyData);
        }
        if dim != self.feature_dim() || count.checked_mul(dim) != Some(flat_f32.len()) {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let converted: Vec<u8>;
        let raw_bytes: &[u8] = if T::VALUE_TYPE == VectorValueType::Float {
            bytemuck::cast_slice::<f32, u8>(flat_f32)
        } else {
            converted = f32_row_to_elem_bytes::<T>(flat_f32);
            &converted
        };
        let insert = |keys: Option<&[String]>| {
            self.idx.add_index_distributed(
                raw_bytes,
                count as SizeType,
                dim as i32,
                None,
                false,
                false,
                keys,
                None,
            )
        };
        let Some(id) = request_id else {
            return insert(item_keys);
        };
        let ds = self.idx.dynamic_searcher(0).ok_or(ErrorCode::Fail)?;
        with_insert_request_flat(
            ds.baseline_db().as_ref(),
            id,
            flat_f32,
            count,
            dim,
            T::VALUE_TYPE,
            |keys| insert(Some(keys)),
        )
    }

    fn delete_vid(&self, vid: SizeType) -> Result<(), ErrorCode> {
        self.idx.delete_index_by_id(vid)
    }

    fn force_split(&self, head_id: SizeType) -> Result<(), ErrorCode> {
        let Some(ds) = self.idx.dynamic_searcher(0) else {
            return Err(ErrorCode::Fail);
        };
        let mut ws = self.idx.shared_state().rent_extra_workspace();
        let res = ds.split(&mut ws, head_id, true);
        self.idx.shared_state().return_extra_workspace(ws);
        res
    }

    fn force_merge(&self, head_id: SizeType) -> Result<(), ErrorCode> {
        let Some(ds) = self.idx.dynamic_searcher(0) else {
            return Err(ErrorCode::Fail);
        };
        ds.merge_async(head_id);
        let deadline = Instant::now() + Duration::from_secs(10);
        while !self.idx.all_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        if !self.idx.all_finished() {
            return Err(ErrorCode::SocketFailedConnectToEndPoint);
        }
        ds.maintenance_result()
    }

    fn checkpoint(&self) -> Result<(), String> {
        self.idx
            .checkpoint()
            .map_err(|e| format!("Checkpoint failed: {e:?}"))
    }

    fn all_finished(&self) -> bool {
        self.idx.all_finished()
    }

    fn rebind_worker(&self, worker: &Arc<WorkerNode>) -> Result<(), String> {
        let num_layers = self.idx.shared_state().extra_searchers.read().len().max(1);
        for l in 0..num_layers {
            if let Some(ds) = self.idx.dynamic_searcher(l) {
                let _ = ds.refresh_distributed_metadata();
            }
        }
        let samples = self.idx.get_num_samples();
        if samples > 0 {
            self.idx
                .shared_state()
                .allocator
                .bump_vector_size_at_least(samples);
        }
        let result = self.idx.set_worker(Some(Arc::clone(worker)));
        worker.finish_rebind(result.is_ok());
        result.map_err(|e| format!("rebind_worker failed: {e:?}"))
    }

    fn prepare_epoch(&self, worker: &WorkerNode) -> Result<bool, ErrorCode> {
        let auth = worker.authority().ok_or(ErrorCode::KeyConflict)?;
        let slot = worker.worker_node_index() as usize;
        let cur_ep = worker.grant_epoch();
        if cur_ep > 0 && worker.has_healthy_grant() {
            if let Ok(Some((fenced_ep, true))) =
                auth.peek_epoch_fence(slot + 1, Duration::from_secs(2))
            {
                if fenced_ep == cur_ep {
                    return Ok(true);
                }
            }
        }
        let (r, _) = auth.read()?;
        let (host, port) = worker.local_endpoint();
        let ep = MembershipLease::format_endpoint(&host, &port);
        if r.slots.get(slot) != Some(&ep) {
            return Ok(false);
        }
        if r.active {
            return Ok(true);
        }
        auth.confirm_ready(&r, slot, &ep, || {
            let num_layers = self.idx.shared_state().extra_searchers.read().len().max(1);
            let ds0 = self.idx.dynamic_searcher(0).ok_or(ErrorCode::EmptyIndex)?;
            let timeout = Duration::from_secs(2);
            for l in 0..num_layers {
                let dsl = self.idx.dynamic_searcher(l).ok_or(ErrorCode::EmptyIndex)?;
                let dbl = dsl.baseline_db();
                for key in [format!("vi:{l}"), format!("vc:{l}"), format!("vm:{l}")] {
                    if dbl
                        .get_str(&key, timeout)?
                        .is_none_or(|v| v.len() != std::mem::size_of::<SizeType>())
                    {
                        return Err(ErrorCode::DiskIOFail);
                    }
                }
                dsl.refresh_distributed_metadata()?;
                let records = StructuralJournal::new(dbl.clone(), l)
                    .list()
                    .ok_or(ErrorCode::DiskIOFail)?;
                if records
                    .iter()
                    .any(|(_, val)| crate::Core::SPANN::Distributed::StructuralRecord::decode(val).is_none())
                {
                    return Err(ErrorCode::DiskIOFail);
                }
            }
            let top_ds = self
                .idx
                .dynamic_searcher(num_layers - 1)
                .ok_or(ErrorCode::EmptyIndex)?;
            let shards = r.prev_slots.len().max(r.slots.len()) as i32;
            let log = HeadSyncLog::new(top_ds.baseline_db().clone(), slot as i32, 500);
            top_ds.prepare_head_cut(&log, shards)?;
            ds0.baseline_db()
                .scan_prefix("wal/rappend-grant/", 1, timeout)?;
            Ok(())
        })?;
        Ok(false)
    }

    fn detach_and_surrender(&self) {
        let _ = self.idx.set_worker(None);
    }
}

#[allow(clippy::too_many_arguments)]
fn open_typed_worker<T: VectorElement>(
    index_dir: Option<&PathBuf>,
    open_base_dir: Option<&PathBuf>,
    pb_path: Option<&PathBuf>,
    pd: &str,
    prefix: &str,
    worker: &Arc<WorkerNode>,
) -> Result<Box<dyn TypedWorkerHandle>, String> {
    let idx: Arc<SpannIndex<T>> = match (index_dir, open_base_dir) {
        (Some(dir), None) => {
            let s = Arc::new(SpannIndex::<T>::new());
            s.update_options(|o| {
                o.tikv_pd_addresses = pd.to_string();
                o.tikv_key_prefix = prefix.to_string();
                if let Some(pb) = pb_path {
                    o.persistent_buffer_path = pb.to_string_lossy().into_owned();
                    o.recovery = true;
                }
            });
            s.load_from_folder(dir)
                .map_err(|e| format!("Failed loading SPANN index from '{}': {e:?}", dir.display()))?;
            s
        }
        (None, Some(base_root)) => open_distributed_base::<T>(base_root, pd, prefix).ok_or_else(
            || {
                format!(
                    "OpenDistributedBase failed for root='{}', pd='{pd}', prefix='{prefix}'",
                    base_root.display()
                )
            },
        )?,
        _ => {
            return Err(
                "Specify exactly one of `--index-dir <PATH>` or `--open-base-dir <PATH>`"
                    .to_string(),
            );
        }
    };

    let handle = TypedSpannHandle { idx };
    let slot = worker.worker_node_index() as usize;
    let (host, port) = worker.local_endpoint();
    let self_ep = MembershipLease::format_endpoint(&host, &port);
    let deadline = Instant::now() + Duration::from_secs(300);
    loop {
        let in_roster = worker
            .authority()
            .and_then(|a| a.read().ok())
            .is_some_and(|(r, _)| r.slots.get(slot) == Some(&self_ep));
        if !in_roster {
            break;
        }
        match handle.prepare_epoch(worker) {
            Ok(true) => match handle.rebind_worker(worker) {
                Ok(()) => break,
                Err(_) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
                Err(e) => return Err(e),
            },
            Ok(false) => {}
            Err(ErrorCode::KeyConflict | ErrorCode::DiskIOFail) if Instant::now() < deadline => {}
            Err(e) => return Err(format!("worker preparation failed: {e:?}")),
        }
        if Instant::now() >= deadline {
            return Err("worker did not receive an active grant".into());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(Box::new(handle))
}

fn build_cold_base_index<T: VectorElement>(
    index_dir: &PathBuf,
    pd: &str,
    prefix: &str,
    shards: i32,
    initial_vectors: usize,
    dim: usize,
    posting_vector_limit: i32,
    publish_spb1: bool,
) -> Result<(), String> {
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    std::fs::create_dir_all(index_dir).map_err(|e| e.to_string())?;
    let mut rng = ChaCha8Rng::seed_from_u64(0x51A7_2026);
    let elem_sz = std::mem::size_of::<T>();
    let mut raw = Vec::with_capacity(initial_vectors * dim * elem_sz);
    for i in 0..initial_vectors {
        let cluster = (i % 12) as f32 * 10.0;
        let mut row = Vec::with_capacity(dim);
        for d in 0..dim {
            let v = if d == (i % dim) {
                cluster + rng.gen_range(-0.5..0.5)
            } else {
                rng.gen_range(-1.0..1.0)
            };
            row.push(v);
        }
        raw.extend_from_slice(&f32_row_to_elem_bytes::<T>(&row));
    }

    let builder = SpannIndex::<T>::new();
    builder.update_options(|o| {
        o.value_type = T::VALUE_TYPE;
        o.dist_calc_method = DistCalcMethod::L2;
        o.index_algo_type = IndexAlgoType::BKT;
        o.dim = dim as i32;
        o.index_directory = index_dir.to_string_lossy().into_owned();
        o.head_id_file = "head_ids.bin".to_string();
        o.head_vector_file = "head_vecs.bin".to_string();
        o.head_index_folder = "HeadIndex".to_string();
        o.ssd_mapping_file = "posting.bin".to_string();
        o.delete_id_file = "version.map".to_string();
        o.select_dynamically = true;
        o.select_threshold = 8;
        o.split_factor = 4;
        o.split_threshold = 16;
        o.ratio = 0.15;
        o.replica_count = 2;
        o.posting_page_limit = 2;
        o.posting_vector_limit = posting_vector_limit.max(8);
        o.merge_threshold = 4;
        o.internal_result_num = 16;
        o.search_internal_result_num = 16;
        o.storage = Storage::TIKVIO;
        o.tikv_pd_addresses = pd.to_string();
        o.tikv_key_prefix = prefix.to_string();
        o.distributed_version_map = true;
        o.update = true;
        o.in_place = false;
        o.disable_reassign = false;
        o.reassign_k = 8;
        o.ssd_number_of_threads = 2;
        o.append_thread_num = 2;
        o.insert_thread_num = 2;
        o.max_id = 1_000_000;
    });

    builder
        .build_index(&raw, initial_vectors as SizeType, dim as i32, false)
        .map_err(|e| format!("build_index failed: {e:?}"))?;
    builder
        .save_index_to_folder(index_dir)
        .map_err(|e| format!("save_index_to_folder failed: {e:?}"))?;
    drop(builder);

    if publish_spb1 && !publish_distributed_base::<T>(index_dir, pd, prefix, shards) {
        return Err("publish_distributed_base (SPB1) failed after build-cold".to_string());
    }
    Ok(())
}

fn classify_error_code(err: ErrorCode) -> (&'static str, &'static str) {
    match err {
        ErrorCode::MemoryOverFlow => ("HTTP/1.1 429 Too Many Requests", "resource_exhausted"),
        ErrorCode::SocketFailedConnectToEndPoint => ("HTTP/1.1 503 Service Unavailable", "unavailable"),
        ErrorCode::IdempotencyConflict => ("HTTP/1.1 409 Conflict", "idempotency_conflict"),
        ErrorCode::KeyConflict => ("HTTP/1.1 409 Conflict", "lease_fenced"),
        ErrorCode::DiskIOFail | ErrorCode::EmptyDiskIO => {
            ("HTTP/1.1 503 Service Unavailable", "storage_error")
        }
        ErrorCode::VectorNotFound => ("HTTP/1.1 404 Not Found", "vector_not_found"),
        ErrorCode::DimensionSizeMismatch => ("HTTP/1.1 400 Bad Request", "dimension_mismatch"),
        _ => ("HTTP/1.1 500 Internal Server Error", "worker_error"),
    }
}

fn write_error_outcome(err: ErrorCode) -> &'static str {
    match err {
        ErrorCode::IdempotencyConflict => "conflict",
        ErrorCode::DimensionSizeMismatch => "rejected",
        ErrorCode::VectorNotFound => "not_found",
        // Delivery may have begun before the error (including a mid-write fence).
        _ => "unknown",
    }
}

#[cfg(test)]
mod client_http_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn insert_rejects_ambiguous_or_invalid_keys() {
        for request in [
            json!({"vectors":[[1]], "request_id":"r", "item_keys":["x"]}),
            json!({"vectors":[[1]], "request_id":" "}),
            json!({"vectors":[[1]], "item_keys":["r\0x"]}),
            json!({"vectors":[[1]], "item_keys":["x","y"]}),
            json!({"vectors":[[1],[2]], "item_keys":["x","x"]}),
        ] {
            assert!(parse_insert_request(request.to_string().as_bytes()).is_err());
        }
    }

    #[test]
    fn forwarding_requires_an_intact_operation_specific_ack() {
        let payload = json!({"vectors":[[1],[2]]});
        let response = |body: &str, length: usize| {
            let bytes = format!("HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\n{body}");
            decode_worker_reply(bytes.as_bytes(), "/v1/insert", &payload)
        };
        let ack = r#"{"status":"ok","outcome":"committed","vids":[1,2]}"#;
        assert!(response(ack, ack.len()).is_some());
        assert!(response(ack, ack.len() + 1).is_none());
        for body in ["{", "null", "{}", r#"{"status":"ok","outcome":"committed","vids":[1]}"#] {
            assert!(response(body, body.len()).is_none());
        }
        assert!(!valid_worker_reply(
            "/v1/search", &json!({"k":1}), 200,
            &json!({"status":"ok","results":[{"vid":2,"dist":null}]})
        ));
        assert!(!valid_worker_reply(
            "/v1/delete", &json!({"vid":2}), 200,
            &json!({"status":"ok","outcome":"committed","vid":1})
        ));
        assert!(valid_worker_reply(
            "/v1/delete", &json!({"vid":2}), 404,
            &json!({"status":"error","outcome":"not_found","code":"vector_not_found"})
        ));
    }
}

pub fn run_distributed_cli<I, S>(args: I) -> Result<(), String>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString> + Clone,
{
    let cli = DistributedCli::try_parse_from(args).map_err(|e| e.to_string())?;
    run_with_stop_signal(cli, None)
}

/// Programmable entrypoint used by both `main()` (OS `SIGINT`/`SIGTERM`) and integration tests.
pub fn run_with_stop_signal(
    cli: DistributedCli,
    external_stop: Option<Arc<AtomicBool>>,
) -> Result<(), String> {
    match cli.command {
        SubCommand::KvServer {
            pd_listen,
            tikv_listen,
            advertise_pd,
            advertise_tikv,
            http_addr,
            data_dir,
        } => run_kv_server(
            KvServerConfig {
                pd_listen,
                tikv_listen,
                advertise_pd,
                advertise_tikv,
                http_listen: http_addr,
                data_dir,
            },
            external_stop,
        ),

        SubCommand::BuildCold {
            index_dir,
            pd,
            prefix,
            shards,
            initial_vectors,
            dim,
            posting_vector_limit,
            value_type,
            publish_spb1,
        } => {
            let vt = parse_value_type(&value_type)?;
            match vt {
                VectorValueType::Float => build_cold_base_index::<f32>(
                    &index_dir,
                    &pd,
                    &prefix,
                    shards,
                    initial_vectors,
                    dim,
                    posting_vector_limit,
                    publish_spb1,
                )?,
                VectorValueType::Int8 => build_cold_base_index::<i8>(
                    &index_dir,
                    &pd,
                    &prefix,
                    shards,
                    initial_vectors,
                    dim,
                    posting_vector_limit,
                    publish_spb1,
                )?,
                VectorValueType::UInt8 => build_cold_base_index::<u8>(
                    &index_dir,
                    &pd,
                    &prefix,
                    shards,
                    initial_vectors,
                    dim,
                    posting_vector_limit,
                    publish_spb1,
                )?,
                VectorValueType::Int16 => build_cold_base_index::<i16>(
                    &index_dir,
                    &pd,
                    &prefix,
                    shards,
                    initial_vectors,
                    dim,
                    posting_vector_limit,
                    publish_spb1,
                )?,
                VectorValueType::Undefined => return Err("Invalid ValueType".to_string()),
            }
            println!(
                "{{\"status\":\"ok\",\"action\":\"build-cold\",\"prefix\":\"{prefix}\",\"vectors\":{initial_vectors},\"spb1\":{publish_spb1}}}"
            );
            Ok(())
        }

        SubCommand::PublishBase {
            index_dir,
            pd,
            prefix,
            shards,
            value_type,
        } => {
            let vt = parse_value_type(&value_type)?;
            let ok = match vt {
                VectorValueType::Float => {
                    publish_distributed_base::<f32>(&index_dir, &pd, &prefix, shards)
                }
                VectorValueType::Int8 => {
                    publish_distributed_base::<i8>(&index_dir, &pd, &prefix, shards)
                }
                VectorValueType::UInt8 => {
                    publish_distributed_base::<u8>(&index_dir, &pd, &prefix, shards)
                }
                VectorValueType::Int16 => {
                    publish_distributed_base::<i16>(&index_dir, &pd, &prefix, shards)
                }
                VectorValueType::Undefined => false,
            };
            if !ok {
                return Err(format!(
                    "PublishDistributedBase failed for dir='{}', prefix='{prefix}', shards={shards}",
                    index_dir.display()
                ));
            }
            println!(
                "{{\"status\":\"ok\",\"action\":\"publish-base\",\"prefix\":\"{prefix}\",\"shards\":{shards}}}"
            );
            Ok(())
        }

        SubCommand::ImportFileio {
            source_dir,
            output_dir,
            pd,
            pd_http,
            prefix,
            shard,
            num_shards,
            threads,
            pre_split_regions,
            balance_stores,
            verify_samples,
            publish_spb1_shards,
        } => {
            let report = run_import_fileio(ImportFileioConfig {
                source_dir,
                output_dir,
                pd,
                pd_http,
                prefix,
                shard,
                num_shards,
                threads,
                pre_split_regions,
                balance_stores,
                verify_samples,
                publish_spb1_shards,
            })?;
            println!("{}", serde_json::to_string(&report).unwrap());
            Ok(())
        }

        SubCommand::Lease {
            pd,
            prefix,
            lease_ttl_ms,
            guard_band_ms,
            action,
        } => {
            let db = connect_control_io(&pd, &prefix)?;
            let cfg = MembershipLeaseConfig {
                lease_ttl: Duration::from_millis(lease_ttl_ms.max(200)),
                renew_interval: Duration::from_millis((lease_ttl_ms / 4).max(50)),
                guard_band: Duration::from_millis(guard_band_ms.max(50)),
                max_write_rpc_deadline: Duration::from_millis((lease_ttl_ms / 3).max(100)),
            };
            let auth = MembershipLease::with_config(Arc::clone(&db) as Arc<dyn KeyValueIO>, cfg);

            match action {
                LeaseAction::Status => {
                    let (r, _) = auth
                        .read()
                        .map_err(|e| format!("Failed reading roster: {e:?}"))?;
                    let non_empty_slots: Vec<u32> = r
                        .slots
                        .iter()
                        .enumerate()
                        .filter_map(|(i, ep)| (!ep.is_empty()).then_some((i + 1) as u32))
                        .collect();
                    let batch_leases = auth
                        .read_slot_leases_batch(r.epoch, &non_empty_slots)
                        .unwrap_or_else(|_| vec![None; non_empty_slots.len()]);
                    let mut lease_iter = batch_leases.into_iter();
                    let mut slot_json = Vec::with_capacity(r.slots.len());
                    for (i, ep) in r.slots.iter().enumerate() {
                        let slot_no = (i + 1) as u32;
                        let lease_info = if ep.is_empty() {
                            serde_json::json!({
                                "slot": slot_no,
                                "endpoint": ep,
                                "lease": null,
                            })
                        } else {
                            match lease_iter.next().flatten() {
                                Some(l) => serde_json::json!({
                                    "slot": slot_no,
                                    "endpoint": ep,
                                    "seq": l.seq,
                                    "surrendered": l.surrendered,
                                }),
                                None => serde_json::json!({
                                    "slot": slot_no,
                                    "endpoint": ep,
                                    "lease": null,
                                }),
                            }
                        };
                        slot_json.push(lease_info);
                    }
                    let out = serde_json::json!({
                        "epoch": r.epoch,
                        "revision": r.revision,
                        "vnodes": r.vnodes,
                        "active": r.active,
                        "slots": slot_json,
                    });
                    println!("{}", serde_json::to_string_pretty(&out).unwrap());
                    Ok(())
                }
                LeaseAction::Bootstrap { slots, vnodes } => {
                    let parsed = parse_encoded_slots(slots.split(','))?;
                    let active_nodes = parsed.iter().filter(|s| !s.is_empty()).count();
                    auth.bootstrap(&parsed, vnodes)
                        .map_err(|e| format!("Bootstrap failed: {e:?}"))?;
                    println!(
                        "{{\"status\":\"ok\",\"action\":\"bootstrap\",\"epoch\":1,\"slots\":{},\"active_nodes\":{active_nodes}}}",
                        parsed.len()
                    );
                    Ok(())
                }
                LeaseAction::Reconfigure {
                    expected_epoch,
                    slots,
                    vnodes,
                    timeout_sec,
                } => {
                    let parsed = parse_encoded_slots(slots.split(','))?;
                    auth.authorize(expected_epoch, &parsed, vnodes)
                        .map_err(|e| format!("Authorize failed: {e:?}"))?;
                    auth.wait_for_ready_epoch(
                        expected_epoch + 1,
                        Instant::now() + Duration::from_secs(timeout_sec.max(1)),
                    )
                    .map_err(|e| format!("WaitAndActivateEpoch failed: {e:?}"))?;
                    println!(
                        "{{\"status\":\"ok\",\"action\":\"reconfigure\",\"epoch\":{}}}",
                        expected_epoch + 1
                    );
                    Ok(())
                }
                LeaseAction::PurgeReceipts {
                    receipt_prefix,
                    batch_size,
                } => {
                    let mut deleted =
                        purge_insert_receipts_by_prefix(db.as_ref(), &receipt_prefix, batch_size)
                            .map_err(|e| format!("PurgeReceipts failed: {e:?}"))?;
                    if let Ok(l0_io) = TikvIo::from_config(TikvIoConfig {
                        pd_addresses: pd.clone(),
                        key_prefix: format!("{prefix}_0"),
                        use_multi_chunk_posting: false,
                        ..TikvIoConfig::default()
                    }) {
                        deleted += purge_insert_receipts_by_prefix(
                            &l0_io,
                            &receipt_prefix,
                            batch_size,
                        )
                        .unwrap_or(0);
                    }
                    println!(
                        "{{\"status\":\"ok\",\"action\":\"purge-receipts\",\"deleted\":{deleted}}}"
                    );
                    Ok(())
                }
            }
        }

        SubCommand::Dispatcher {
            listen,
            workers,
            worker_http_endpoints,
            pd,
            prefix,
            vnodes,
            lease_ttl_ms,
            guard_band_ms,
            heartbeat_ms,
            request_timeout_ms,
            http_addr,
            stateless_gateway,
            http_threads,
            auto_failover_grace_ms,
        } => {
            let disp_addr = if stateless_gateway && listen.trim().is_empty() {
                ("127.0.0.1".to_string(), "19000".to_string())
            } else {
                parse_host_port(&listen)?
            };
            let worker_addrs = parse_worker_list(&workers)?;
            let init_encoded_slots: Vec<String> = worker_addrs
                .iter()
                .map(|(h, p)| MembershipLease::format_endpoint(h, p))
                .collect();
            let db = connect_control_io(&pd, &prefix)?;
            let cfg = MembershipLeaseConfig {
                lease_ttl: Duration::from_millis(lease_ttl_ms.max(200)),
                renew_interval: Duration::from_millis((lease_ttl_ms / 4).max(50)),
                guard_band: Duration::from_millis(guard_band_ms.max(50)),
                max_write_rpc_deadline: Duration::from_millis((lease_ttl_ms / 3).max(100)),
            };
            let auth = Arc::new(MembershipLease::with_config(
                Arc::clone(&db) as Arc<dyn KeyValueIO>,
                cfg,
            ));
            let init_ep = auth.read().map(|(r, _)| r.epoch).unwrap_or(1);
            let initial_http_eps: Vec<String> = match worker_http_endpoints {
                Some(ref spec) => {
                    let parsed: Vec<String> = spec.split(',').map(normalize_http_slot).collect();
                    save_shared_http_endpoints_for_epoch(db.as_ref(), init_ep, &parsed, false);
                    parsed
                }
                None => load_shared_http_endpoints_for_epoch(db.as_ref(), init_ep)
                    .map(|(eps, _)| eps)
                    .unwrap_or_default(),
            };
            if init_encoded_slots.iter().any(|s| !s.is_empty()) {
                save_desired_topology(
                    db.as_ref(),
                    &DesiredTopology {
                        vnodes: vnodes.max(1) as u32,
                        rpc_slots: init_encoded_slots,
                        http_slots: initial_http_eps.clone(),
                    },
                    false,
                );
            }
            let synced_http_epoch = Arc::new(std::sync::atomic::AtomicU32::new(
                if initial_http_eps.is_empty() { 0 } else { init_ep },
            ));
            let worker_http_table = Arc::new(parking_lot::RwLock::new(initial_http_eps));
            let worker_http_gen = Arc::new(std::sync::atomic::AtomicU64::new(1));
            let active_cache = Arc::new(parking_lot::RwLock::new(CachedActiveWorkers {
                ring_epoch: 0,
                http_gen: 0,
                slots: Arc::new(Vec::new()),
            }));
            let watchdog_leader = Arc::new(AtomicBool::new(false));
            let auto_failovers_total = Arc::new(std::sync::atomic::AtomicU64::new(0));

            let disp = Arc::new(
                DispatcherNode::initialize(disp_addr.clone(), worker_addrs, vnodes)
                    .map_err(|e| format!("DispatcherNode::initialize failed: {e:?}"))?,
            );
            disp.set_authority(Some(Arc::clone(&auth)));
            if stateless_gateway {
                let _ = disp.refresh_authority();
            } else {
                disp.start()
                    .map_err(|e| format!("DispatcherNode::start failed: {e:?}"))?;
                if heartbeat_ms > 0 {
                    disp.start_heartbeat(Duration::from_millis(heartbeat_ms));
                }
            }

            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(http_worker_threads(http_threads))
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?;
            let http_stop = Arc::new(AtomicBool::new(false));
            let rr_cursor = Arc::new(AtomicUsize::new(0));
            let upstream_pool = Arc::new(UpstreamHttpPool::default());
            let default_timeout = Duration::from_millis(request_timeout_ms.max(100));

            // Multi-active gateway watcher: keeps stateless and secondary Dispatchers synchronized
            // with `MembershipLease` epoch cuts and per-epoch `membership/v2/http_endpoints/<ep>` in TiKV.
            {
                let d_watch = Arc::clone(&disp);
                let db_watch = Arc::clone(&db);
                let whttp_watch = Arc::clone(&worker_http_table);
                let wgen_watch = Arc::clone(&worker_http_gen);
                let hsync_watch = Arc::clone(&synced_http_epoch);
                let stop_watch = Arc::clone(&http_stop);
                rt.spawn(async move {
                    while !stop_watch.load(Ordering::Acquire) {
                        let d_c = Arc::clone(&d_watch);
                        let db_c = Arc::clone(&db_watch);
                        let whttp_c = Arc::clone(&whttp_watch);
                        let wgen_c = Arc::clone(&wgen_watch);
                        let hsync_c = Arc::clone(&hsync_watch);
                        let _ = tokio::task::spawn_blocking(move || {
                            let _ = d_c.ensure_authority();
                            let cur_ep = d_c.current_ring_version();
                            sync_http_table_for_epoch(
                                db_c.as_ref(),
                                cur_ep,
                                &whttp_c,
                                &wgen_c,
                                &hsync_c,
                            );
                        })
                        .await;
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                });
            }

            // Leader-elected Auto-Failover & Auto-Rejoin Watchdog (`--auto-failover-grace-ms > 0`)
            if auto_failover_grace_ms > 0 {
                let d_wd = Arc::clone(&disp);
                let auth_wd = Arc::clone(&auth);
                let db_wd = Arc::clone(&db);
                let whttp_wd = Arc::clone(&worker_http_table);
                let wgen_wd = Arc::clone(&worker_http_gen);
                let hsync_wd = Arc::clone(&synced_http_epoch);
                let leader_flag = Arc::clone(&watchdog_leader);
                let failovers_cnt = Arc::clone(&auto_failovers_total);
                let stop_wd = Arc::clone(&http_stop);
                let ctrl_id = format!(
                    "{}:{}:{}:{:016x}",
                    disp_addr.0,
                    http_addr.as_deref().unwrap_or(&disp_addr.1),
                    std::process::id(),
                    rand::random::<u64>()
                );
                let grace_dur = Duration::from_millis(auto_failover_grace_ms.max(100));

                rt.spawn(async move {
                    let mut election = ControllerElection::new(ctrl_id);
                    let mut unhealthy_since: BTreeMap<usize, Instant> = BTreeMap::new();
                    let mut rejoin_streaks: BTreeMap<usize, u32> = BTreeMap::new();
                    let mut rpc_lease_watch: BTreeMap<usize, (u64, Instant)> = BTreeMap::new();
                    let mut staged_stuck: Option<(u32, Instant)> = None;
                    let mut tracked_epoch = 0u32;

                    while !stop_wd.load(Ordering::Acquire) {
                        let db_step = Arc::clone(&db_wd);
                        let lcfg = auth_wd.config();
                        let (elect_out, is_leader) = tokio::task::spawn_blocking(move || {
                            let ok = election.step(db_step.as_ref(), lcfg);
                            (election, ok)
                        })
                        .await
                        .unwrap_or_else(|_| (ControllerElection::new("err".into()), false));
                        election = elect_out;
                        leader_flag.store(is_leader, Ordering::Release);

                        if is_leader {
                            let auth_r = Arc::clone(&auth_wd);
                            let db_r = Arc::clone(&db_wd);
                            let state_snap = tokio::task::spawn_blocking(move || {
                                let (r, _) = auth_r.read().ok()?;
                                let desired = load_desired_topology(db_r.as_ref());
                                let active_slots: Vec<u32> = r
                                    .slots
                                    .iter()
                                    .enumerate()
                                    .filter_map(|(i, s)| (!s.is_empty()).then_some((i + 1) as u32))
                                    .collect();
                                let leases = auth_r
                                    .read_slot_leases_batch(r.epoch, &active_slots)
                                    .unwrap_or_default();
                                Some((r, desired, active_slots, leases))
                            })
                            .await
                            .ok()
                            .flatten();

                            if let Some((r, desired_opt, active_slot_nos, slot_leases)) = state_snap {
                                if !r.active {
                                    // Recover interrupted staged transition if previous leader died mid-handover (`E2`).
                                    let stuck = match staged_stuck {
                                        Some((ep, since)) if ep == r.epoch => {
                                            since.elapsed() >= Duration::from_secs(3)
                                        }
                                        _ => {
                                            staged_stuck = Some((r.epoch, Instant::now()));
                                            false
                                        }
                                    };
                                    if stuck {
                                        let auth_act = Arc::clone(&auth_wd);
                                        let d_act = Arc::clone(&d_wd);
                                        let target_ep = r.epoch;
                                        let _ = tokio::task::spawn_blocking(move || {
                                            if auth_act
                                                .wait_for_ready_epoch(
                                                    target_ep,
                                                    Instant::now() + Duration::from_secs(15),
                                                )
                                                .is_ok()
                                            {
                                                let _ = d_act.refresh_authority();
                                            }
                                        })
                                        .await;
                                        staged_stuck = None;
                                    }
                                } else {
                                    staged_stuck = None;
                                    if r.epoch != tracked_epoch {
                                        tracked_epoch = r.epoch;
                                        unhealthy_since.clear();
                                        rejoin_streaks.clear();
                                        rpc_lease_watch.clear();
                                    }

                                    let cur_http = whttp_wd.read().clone();
                                    let desired = desired_opt.unwrap_or_else(|| DesiredTopology {
                                        vnodes: r.vnodes,
                                        rpc_slots: r.slots.clone(),
                                        http_slots: cur_http.clone(),
                                    });
                                    let max_len = r.slots.len().max(desired.rpc_slots.len());

                                    let mut lease_map: BTreeMap<usize, Option<crate::Core::SPANN::Distributed::SlotLease>> = BTreeMap::new();
                                    for (s_no, l_opt) in active_slot_nos.into_iter().zip(slot_leases) {
                                        lease_map.insert((s_no - 1) as usize, l_opt);
                                    }

                                    let sem = Arc::new(tokio::sync::Semaphore::new(128));
                                    let mut probes = tokio::task::JoinSet::new();
                                    for i in 0..max_len {
                                        let is_active =
                                            r.slots.get(i).is_some_and(|s| !s.is_empty());
                                        let want_desired = desired
                                            .rpc_slots
                                            .get(i)
                                            .is_some_and(|s| !s.is_empty());
                                        if is_active {
                                            let ep = cur_http
                                                .get(i)
                                                .filter(|s| !s.is_empty())
                                                .or_else(|| {
                                                    desired.http_slots.get(i).filter(|s| !s.is_empty())
                                                })
                                                .cloned();
                                            if let Some(http_ep) = ep {
                                                let sem_c = Arc::clone(&sem);
                                                let exp_ep = r.epoch as u64;
                                                probes.spawn(async move {
                                                    let _p = sem_c.acquire().await.ok();
                                                    let ok = matches!(
                                                        http_get_json(
                                                            &http_ep,
                                                            "/healthz",
                                                            Duration::from_millis(450),
                                                        )
                                                        .await,
                                                        Ok((200, ref j))
                                                            if j.get("healthy").and_then(|v| v.as_bool()) == Some(true)
                                                                && j.get("grant_epoch").and_then(|v| v.as_u64()) == Some(exp_ep)
                                                                && j["worker_index"].as_u64() == Some(i as u64)
                                                    );
                                                    (i, true, ok)
                                                });
                                            }
                                        } else if want_desired {
                                            if let Some(http_ep) = desired
                                                .http_slots
                                                .get(i)
                                                .filter(|s| !s.is_empty())
                                                .cloned()
                                            {
                                                let sem_c = Arc::clone(&sem);
                                                probes.spawn(async move {
                                                    let _p = sem_c.acquire().await.ok();
                                                    // Evacuated/restarted worker must respond as this slot's worker
                                                    // AND have already revoked/cleared any prior stale grant (`healthy == false`).
                                                    let ready_rejoin = matches!(
                                                        http_get_json(
                                                            &http_ep,
                                                            "/healthz",
                                                            Duration::from_millis(450),
                                                        )
                                                        .await,
                                                        Ok((200 | 503, ref j))
                                                            if j.get("role").and_then(|v| v.as_str()) == Some("worker")
                                                                && j["worker_index"].as_u64() == Some(i as u64)
                                                                && j.get("healthy").and_then(|v| v.as_bool()) == Some(false)
                                                    );
                                                    (i, false, ready_rejoin)
                                                });
                                            }
                                        }
                                    }

                                    let mut active_http_results: BTreeMap<usize, bool> = BTreeMap::new();
                                    let mut rejoin_http_results: BTreeMap<usize, bool> = BTreeMap::new();
                                    while let Some(Ok((slot_i, was_active, ok))) = probes.join_next().await {
                                        if was_active {
                                            active_http_results.insert(slot_i, ok);
                                        } else {
                                            rejoin_http_results.insert(slot_i, ok);
                                        }
                                    }

                                    let now = Instant::now();
                                    let mut evict_slots: HashSet<usize> = HashSet::new();
                                    let mut healthy_active_count = 0usize;

                                    for i in 0..r.slots.len() {
                                        if r.slots[i].is_empty() {
                                            continue;
                                        }
                                        let slot_ok = if let Some(&http_ok) = active_http_results.get(&i) {
                                            http_ok
                                        } else {
                                            // RPC-only fallback using SlotLease monotonic seq advancement
                                            match lease_map.get(&i).and_then(|x| x.as_ref()) {
                                                Some(l) if !l.surrendered => {
                                                    match rpc_lease_watch.get(&i) {
                                                        Some(&(prev_seq, quiet_since))
                                                            if prev_seq == l.seq =>
                                                        {
                                                            now.duration_since(quiet_since)
                                                                < auth_wd.config().lease_ttl
                                                        }
                                                        _ => {
                                                            rpc_lease_watch
                                                                .insert(i, (l.seq, now));
                                                            true
                                                        }
                                                    }
                                                }
                                                _ => false,
                                            }
                                        };
                                        if slot_ok {
                                            unhealthy_since.remove(&i);
                                            healthy_active_count += 1;
                                        } else {
                                            let since = *unhealthy_since.entry(i).or_insert(now);
                                            if now.duration_since(since) >= grace_dur {
                                                evict_slots.insert(i);
                                            } else {
                                                healthy_active_count += 1;
                                            }
                                        }
                                    }

                                    let mut rejoin_slots: Vec<usize> = Vec::new();
                                    for (slot_i, ready) in rejoin_http_results {
                                        if ready {
                                            let cnt = rejoin_streaks.entry(slot_i).or_insert(0);
                                            *cnt += 1;
                                            if *cnt >= 2 {
                                                rejoin_slots.push(slot_i);
                                            }
                                        } else {
                                            rejoin_streaks.remove(&slot_i);
                                        }
                                    }

                                    if (!evict_slots.is_empty() && healthy_active_count + rejoin_slots.len() >= 1)
                                        || !rejoin_slots.is_empty()
                                    {
                                        let mut next_rpc = vec![String::new(); max_len];
                                        let mut next_http = vec![String::new(); max_len];
                                        for i in 0..r.slots.len() {
                                            next_rpc[i] = r.slots[i].clone();
                                            if let Some(ep) = cur_http.get(i) {
                                                next_http[i] = ep.clone();
                                            }
                                        }
                                        if healthy_active_count + rejoin_slots.len() >= 1 {
                                            for &ev in &evict_slots {
                                                next_rpc[ev].clear();
                                                next_http[ev].clear();
                                            }
                                        }
                                        for &rj in &rejoin_slots {
                                            if let Some(rpc_ep) = desired.rpc_slots.get(rj) {
                                                next_rpc[rj] = rpc_ep.clone();
                                            }
                                            if let Some(http_ep) = desired.http_slots.get(rj) {
                                                next_http[rj] = http_ep.clone();
                                            }
                                        }

                                        let has_http_cfg = next_http.iter().any(|s| !s.is_empty())
                                            || cur_http.iter().any(|s| !s.is_empty());
                                        let valid_pair = !has_http_cfg
                                            || next_http
                                                .iter()
                                                .zip(&next_rpc)
                                                .all(|(h, rp)| h.is_empty() == rp.is_empty());

                                        if next_rpc != r.slots
                                            && valid_pair
                                            && MembershipLease::valid_slots(&next_rpc, r.vnodes)
                                        {
                                            let target_ep = r.epoch + 1;
                                            let dl = Instant::now() + Duration::from_secs(20);
                                            let auth_tx = Arc::clone(&auth_wd);
                                            let db_tx = Arc::clone(&db_wd);
                                            let next_rpc_c = next_rpc.clone();
                                            let next_http_c = next_http.clone();
                                            let vnodes_u = r.vnodes;
                                            let expected_ep = r.epoch;

                                            let activated = tokio::task::spawn_blocking(move || {
                                                auth_tx.authorize(expected_ep, &next_rpc_c, vnodes_u)?;
                                                if has_http_cfg {
                                                    stage_shared_http_endpoints_for_epoch(
                                                        db_tx.as_ref(),
                                                        target_ep,
                                                        &next_http_c,
                                                    );
                                                }
                                                auth_tx.wait_for_ready_epoch(target_ep, dl)
                                            })
                                            .await
                                            .ok()
                                            .and_then(|res| res.ok())
                                            .is_some();

                                            if activated {
                                                let http_ready = if has_http_cfg {
                                                    verify_active_workers_http_ready(
                                                        &next_http, target_ep, dl,
                                                    )
                                                    .await
                                                    .is_ok()
                                                } else {
                                                    true
                                                };
                                                if http_ready {
                                                    let db_fin = Arc::clone(&db_wd);
                                                    let d_fin = Arc::clone(&d_wd);
                                                    let next_http_fin = next_http.clone();
                                                    let _ = tokio::task::spawn_blocking(move || {
                                                        if has_http_cfg {
                                                            save_shared_http_endpoints_for_epoch(
                                                                db_fin.as_ref(),
                                                                target_ep,
                                                                &next_http_fin,
                                                                true,
                                                            );
                                                        }
                                                        let _ = d_fin.refresh_authority();
                                                    })
                                                    .await;
                                                    if has_http_cfg {
                                                        *whttp_wd.write() = next_http;
                                                        hsync_wd.store(target_ep, Ordering::Release);
                                                        wgen_wd.fetch_add(1, Ordering::AcqRel);
                                                    }
                                                    failovers_cnt.fetch_add(1, Ordering::Relaxed);
                                                    unhealthy_since.clear();
                                                    rejoin_streaks.clear();
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        tokio::time::sleep(Duration::from_millis(150)).await;
                    }
                });
            }

            if let Some(ref haddr) = http_addr {
                let listener = rt
                    .block_on(tokio::net::TcpListener::bind(haddr))
                    .map_err(|e| format!("Failed binding Dispatcher HTTP '{haddr}': {e}"))?;
                let d_ref = Arc::clone(&disp);
                let auth_ref = Arc::clone(&auth);
                let db_ref = Arc::clone(&db);
                let whttp_ref = Arc::clone(&worker_http_table);
                let wgen_ref = Arc::clone(&worker_http_gen);
                let hsync_ref = Arc::clone(&synced_http_epoch);
                let wd_leader_ref = Arc::clone(&watchdog_leader);
                let wd_cnt_ref = Arc::clone(&auto_failovers_total);
                let acache_ref = Arc::clone(&active_cache);
                let rr_ref = Arc::clone(&rr_cursor);
                let pool_ref = Arc::clone(&upstream_pool);
                let stop_ref = Arc::clone(&http_stop);

                rt.spawn(async move {
                    while !stop_ref.load(Ordering::Acquire) {
                        let Ok(Ok((raw_stream, _))) =
                            tokio::time::timeout(Duration::from_millis(100), listener.accept())
                                .await
                        else {
                            continue;
                        };
                        let d = Arc::clone(&d_ref);
                        let auth_c = Arc::clone(&auth_ref);
                        let db_c = Arc::clone(&db_ref);
                        let whttp = Arc::clone(&whttp_ref);
                        let wgen = Arc::clone(&wgen_ref);
                        let hsync = Arc::clone(&hsync_ref);
                        let wd_leader = Arc::clone(&wd_leader_ref);
                        let wd_cnt = Arc::clone(&wd_cnt_ref);
                        let acache = Arc::clone(&acache_ref);
                        let rr = Arc::clone(&rr_ref);
                        let pool = Arc::clone(&pool_ref);
                        let conn_stop = Arc::clone(&stop_ref);

                        tokio::spawn(async move {
                            let mut stream = FramedHttpStream::new(raw_stream);
                            while !conn_stop.load(Ordering::Acquire) && !stream.should_close {
                                let Some((method, path, body)) =
                                    stream.read_request(&conn_stop).await
                                else {
                                    break;
                                };

                                async {
                                    let authoritative = if matches!(
                                        path.as_str(),
                                        "/healthz" | "/" | "/v1/status"
                                    ) {
                                        let d_chk = Arc::clone(&d);
                                        let db_chk = Arc::clone(&db_c);
                                        let whttp_chk = Arc::clone(&whttp);
                                        let wgen_chk = Arc::clone(&wgen);
                                        let hsync_chk = Arc::clone(&hsync);
                                        tokio::task::spawn_blocking(move || {
                                            let ok = d_chk.refresh_authority();
                                            sync_http_table_for_epoch(
                                                db_chk.as_ref(),
                                                d_chk.current_ring_version(),
                                                &whttp_chk,
                                                &wgen_chk,
                                                &hsync_chk,
                                            );
                                            ok
                                        })
                                        .await
                                        .unwrap_or(false)
                                    } else if let Some(ok) = d.cached_authority_state() {
                                        ok
                                    } else {
                                        let d_chk = Arc::clone(&d);
                                        let db_chk = Arc::clone(&db_c);
                                        let whttp_chk = Arc::clone(&whttp);
                                        let wgen_chk = Arc::clone(&wgen);
                                        let hsync_chk = Arc::clone(&hsync);
                                        tokio::task::spawn_blocking(move || {
                                            let ok = d_chk.ensure_authority();
                                            sync_http_table_for_epoch(
                                                db_chk.as_ref(),
                                                d_chk.current_ring_version(),
                                                &whttp_chk,
                                                &wgen_chk,
                                                &hsync_chk,
                                            );
                                            ok
                                        })
                                        .await
                                        .unwrap_or(false)
                                    };
                                    if !authoritative
                                        && matches!(
                                            path.as_str(),
                                            "/v1/insert" | "/v1/bin/insert" | "/v1/delete"
                                        )
                                    {
                                        write_http_json(&mut stream, "HTTP/1.1 503 Service Unavailable",
                                            &serde_json::json!({"status":"error","code":"storage_error","outcome":"rejected"})).await;
                                        return;
                                    }

                            let active_worker_slots = || -> Arc<Vec<ActiveWorkerSlot>> {
                                let cur_ep = d.current_ring_version();
                                let cur_gen = wgen.load(Ordering::Acquire);
                                {
                                    let cg = acache.read();
                                    if cg.ring_epoch == cur_ep && cg.http_gen == cur_gen && cur_gen != 0 {
                                        return Arc::clone(&cg.slots);
                                    }
                                }
                                let eps = whttp.read();
                                let ring = d.hash_ring();
                                let mut built = Vec::with_capacity(eps.len());
                                for (idx, ep) in eps.iter().enumerate() {
                                    if !ep.is_empty() && ring.has_node((idx + 1) as i32) {
                                        built.push(ActiveWorkerSlot {
                                            slot_idx: idx,
                                            endpoint: ep.clone(),
                                            inflight: pool.counter_for(ep),
                                        });
                                    }
                                }
                                drop(eps);
                                let arc_slots = Arc::new(built);
                                let mut wg = acache.write();
                                wg.ring_epoch = cur_ep;
                                wg.http_gen = cur_gen;
                                wg.slots = Arc::clone(&arc_slots);
                                arc_slots
                            };

                            match (method.as_str(), path.as_str()) {
                                ("GET", "/healthz") | ("GET", "/") => {
                                    let healthy = authoritative && d.hash_ring().node_count() > 0;
                                    let status = if healthy {
                                        "HTTP/1.1 200 OK"
                                    } else {
                                        "HTTP/1.1 503 Service Unavailable"
                                    };
                                    write_http_json(
                                        &mut stream,
                                        status,
                                        &serde_json::json!({
                                            "role": "dispatcher",
                                            "stateless_gateway": stateless_gateway,
                                            "healthy": healthy,
                                            "epoch": d.current_ring_version(),
                                            "active_nodes": d.hash_ring().node_count(),
                                        }),
                                    )
                                    .await;
                                }
                                ("GET", "/metrics") => {
                                    let m = format!(
                                        "sptag_dispatcher_ring_epoch {}\nsptag_dispatcher_active_nodes {}\nsptag_dispatcher_all_acked {}\nsptag_dispatcher_watchdog_leader {}\nsptag_dispatcher_auto_failovers_total {}\n",
                                        d.current_ring_version(),
                                        d.hash_ring().node_count(),
                                        u8::from(d.all_workers_acked()),
                                        u8::from(wd_leader.load(Ordering::Acquire)),
                                        wd_cnt.load(Ordering::Relaxed),
                                    );
                                    write_http_response(
                                        &mut stream,
                                        "HTTP/1.1 200 OK",
                                        "text/plain; version=0.0.4",
                                        &m,
                                    )
                                    .await;
                                }
                                ("GET", "/v1/status") => {
                                    let roster_info = match auth_c.read() {
                                        Ok((r, _)) => serde_json::json!({
                                            "epoch": r.epoch,
                                            "revision": r.revision,
                                            "active": r.active,
                                            "vnodes": r.vnodes,
                                            "slots": r.slots,
                                        }),
                                        Err(e) => serde_json::json!({
                                            "error": format!("{e:?}"),
                                        }),
                                    };
                                    write_http_json(
                                        &mut stream,
                                        "HTTP/1.1 200 OK",
                                        &serde_json::json!({
                                            "status": "ok",
                                            "dispatcher_epoch": d.current_ring_version(),
                                            "active_ring_nodes": d.hash_ring().node_count(),
                                            "watchdog_leader": wd_leader.load(Ordering::Acquire),
                                            "auto_failovers_total": wd_cnt.load(Ordering::Relaxed),
                                            "worker_http_endpoints": *whttp.read(),
                                            "roster": roster_info,
                                        }),
                                    )
                                    .await;
                                }
                                ("POST", "/v1/admin/reconfigure") => {
                                    let req: ReconfigureHttpRequest =
                                        match serde_json::from_slice(&body) {
                                            Ok(r) => r,
                                            Err(e) => {
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 400 Bad Request",
                                                    &serde_json::json!({"status": "error", "code": "bad_request", "message": e.to_string()}),
                                                )
                                                .await;
                                                return;
                                            }
                                        };
                                    let encoded_slots =
                                        match parse_encoded_slots(req.slots.iter().map(String::as_str)) {
                                            Ok(slots) => slots,
                                            Err(e) => {
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 400 Bad Request",
                                                    &serde_json::json!({"status": "error", "code": "bad_request", "message": e}),
                                                )
                                                .await;
                                                return;
                                            }
                                        };
                                    let eps_snap: Vec<String> = req
                                        .worker_http_endpoints
                                        .as_ref()
                                        .map(|eps| eps.iter().map(|s| normalize_http_slot(s)).collect())
                                        .unwrap_or_else(|| whttp.read().clone());
                                    if eps_snap.len() != encoded_slots.len()
                                        || eps_snap.iter().zip(&encoded_slots).any(|(http, rpc)| http.is_empty() != rpc.is_empty())
                                    {
                                        write_http_json(&mut stream, "HTTP/1.1 400 Bad Request",
                                            &serde_json::json!({"status":"error","code":"invalid_endpoints"})).await;
                                        return;
                                    }
                                    let target_ep = req.expected_epoch + 1;
                                    if let Err(e) = auth_c.authorize(
                                        req.expected_epoch,
                                        &encoded_slots,
                                        req.vnodes,
                                    ) {
                                        let (st, code) = classify_error_code(e);
                                        write_http_json(
                                            &mut stream,
                                            st,
                                            &serde_json::json!({"status": "error", "code": code, "detail": format!("{e:?}")}),
                                        )
                                        .await;
                                        return;
                                    }
                                    // Stage per-epoch HTTP endpoints BEFORE `wait_for_ready_epoch` activates
                                    // `target_ep` so secondary/stateless gateways observe zero lag on activation!
                                    stage_shared_http_endpoints_for_epoch(
                                        db_c.as_ref(),
                                        target_ep,
                                        &eps_snap,
                                    );
                                    save_desired_topology(
                                        db_c.as_ref(),
                                        &DesiredTopology {
                                            vnodes: req.vnodes,
                                            rpc_slots: encoded_slots.clone(),
                                            http_slots: eps_snap.clone(),
                                        },
                                        true,
                                    );
                                    let deadline =
                                        Instant::now() + Duration::from_secs(req.timeout_sec.max(1));
                                    if let Err(e) = auth_c
                                        .wait_for_ready_epoch(target_ep, deadline)
                                    {
                                        let (st, code) = classify_error_code(e);
                                        write_http_json(
                                            &mut stream,
                                            st,
                                            &serde_json::json!({"status": "error", "code": code, "detail": format!("{e:?}")}),
                                        )
                                        .await;
                                        return;
                                    }
                                    // Probe all active target workers concurrently (bounded at 128 in-flight)
                                    // so 1,000-worker epoch reconfigurations converge in a single parallel wave.
                                    if let Err(opt_slot) =
                                        verify_active_workers_http_ready(&eps_snap, target_ep, deadline)
                                            .await
                                    {
                                        let err_json = match opt_slot {
                                            Some(failed_slot) => serde_json::json!({"status":"error","code":"unavailable","epoch":target_ep,"slot":failed_slot}),
                                            None => serde_json::json!({"status":"error","code":"unavailable","epoch":target_ep}),
                                        };
                                        write_http_json(
                                            &mut stream,
                                            "HTTP/1.1 503 Service Unavailable",
                                            &err_json,
                                        )
                                        .await;
                                        return;
                                    }
                                    if !d.refresh_authority() || d.current_ring_version() != target_ep {
                                        write_http_json(&mut stream, "HTTP/1.1 503 Service Unavailable",
                                            &serde_json::json!({"status":"error","code":"unavailable","epoch":target_ep})).await;
                                        return;
                                    }
                                    save_shared_http_endpoints_for_epoch(
                                        db_c.as_ref(),
                                        target_ep,
                                        &eps_snap,
                                        true,
                                    );
                                    *whttp.write() = eps_snap;
                                    hsync.store(target_ep, Ordering::Release);
                                    wgen.fetch_add(1, Ordering::AcqRel);
                                    write_http_json(
                                        &mut stream,
                                        "HTTP/1.1 200 OK",
                                        &serde_json::json!({
                                            "status": "ok",
                                            "epoch": req.expected_epoch + 1,
                                            "active_nodes": d.hash_ring().node_count(),
                                        }),
                                    )
                                    .await;
                                }
                                ("POST", "/v1/search") | ("POST", "/v1/bin/search") => {
                                    let is_bin = path == "/v1/bin/search";
                                    let (k, target_worker, allow_failover, timeout_ms, forward_bin) =
                                        if is_bin {
                                            let parsed = match decode_bin_search_request(&body) {
                                                Ok(r) => r,
                                                Err(e) => {
                                                    write_http_json(
                                                        &mut stream,
                                                        "HTTP/1.1 400 Bad Request",
                                                        &serde_json::json!({"status": "error", "code": "bad_request", "message": e}),
                                                    )
                                                    .await;
                                                    return;
                                                }
                                            };
                                            (
                                                parsed.k,
                                                parsed.target_worker,
                                                parsed.allow_failover,
                                                parsed.timeout_ms,
                                                body,
                                            )
                                        } else {
                                            let req: SearchHttpRequest =
                                                match serde_json::from_slice(&body) {
                                                    Ok(r) => r,
                                                    Err(e) => {
                                                        write_http_json(
                                                            &mut stream,
                                                            "HTTP/1.1 400 Bad Request",
                                                            &serde_json::json!({"status": "error", "code": "bad_request", "message": e.to_string()}),
                                                        )
                                                        .await;
                                                        return;
                                                    }
                                                };
                                            if req.query.iter().any(|x| !x.is_finite()) {
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 400 Bad Request",
                                                    &serde_json::json!({"status": "error", "code": "bad_request", "message": "non-finite query float"}),
                                                )
                                                .await;
                                                return;
                                            }
                                            let bin = encode_bin_search_request(
                                                &req.query,
                                                req.k,
                                                None,
                                                false,
                                                None,
                                            );
                                            (
                                                req.k,
                                                req.target_worker,
                                                req.allow_failover,
                                                req.timeout_ms,
                                                bin,
                                            )
                                        };

                                    let per_try_timeout = timeout_ms
                                        .map(Duration::from_millis)
                                        .unwrap_or(default_timeout);

                                    let candidates: Vec<(usize, String)> =
                                        if let Some(tw) = target_worker {
                                            let eps = whttp.read();
                                            match eps.get(tw).filter(|s| !s.is_empty()) {
                                                Some(ep) => vec![(tw, ep.clone())],
                                                None => Vec::new(),
                                            }
                                        } else {
                                            let active = active_worker_slots();
                                            let count = if allow_failover {
                                                active.len().min(4)
                                            } else {
                                                1
                                            };
                                            pool.select_least_loaded_slots(&active, &rr, count)
                                        };

                                    if candidates.is_empty() {
                                        write_http_json(
                                            &mut stream,
                                            "HTTP/1.1 503 Service Unavailable",
                                            &serde_json::json!({"status": "error", "code": "unavailable", "message": "no active worker endpoints"}),
                                        )
                                        .await;
                                        return;
                                    }

                                    let mut last_status = "HTTP/1.1 503 Service Unavailable";
                                    let mut last_body = serde_json::json!({"status": "error", "code": "unavailable"});
                                    let mut degraded_failover = false;

                                    for (attempt_idx, (widx, ep)) in candidates.iter().enumerate() {
                                        if attempt_idx > 0 {
                                            degraded_failover = true;
                                        }
                                        match pool
                                            .post_bin_search(
                                                ep,
                                                &forward_bin,
                                                k,
                                                per_try_timeout,
                                            )
                                            .await
                                        {
                                            Ok(Ok(mut resp_bin)) => {
                                                let cur_ep = d.current_ring_version();
                                                if is_bin {
                                                    patch_bin_search_response_meta(
                                                        &mut resp_bin,
                                                        cur_ep,
                                                        *widx as i32,
                                                        degraded_failover,
                                                    );
                                                    write_http_bytes(
                                                        &mut stream,
                                                        "HTTP/1.1 200 OK",
                                                        "application/octet-stream",
                                                        &resp_bin,
                                                    )
                                                    .await;
                                                } else {
                                                    let Ok(decoded) =
                                                        decode_bin_search_response(&resp_bin)
                                                    else {
                                                        last_status = "HTTP/1.1 502 Bad Gateway";
                                                        last_body = serde_json::json!({"status":"error","code":"protocol_error","routed_worker":widx});
                                                        if !allow_failover {
                                                            break;
                                                        }
                                                        continue;
                                                    };
                                                    let hits: Vec<SearchHitWire> = decoded
                                                        .results
                                                        .into_iter()
                                                        .map(|(vid, dist)| SearchHitWire {
                                                            vid,
                                                            dist,
                                                        })
                                                        .collect();
                                                    let out = DispatcherSearchOkWire {
                                                        status: "ok",
                                                        worker: Some(decoded.worker),
                                                        results: hits,
                                                        routed_worker: *widx,
                                                        epoch: cur_ep,
                                                        failover: degraded_failover,
                                                    };
                                                    write_http_json(
                                                        &mut stream,
                                                        "HTTP/1.1 200 OK",
                                                        &out,
                                                    )
                                                    .await;
                                                }
                                                return;
                                            }
                                            Ok(Err((code, mut val))) => {
                                                val["routed_worker"] = serde_json::json!(widx);
                                                // Storage / dimension errors affect shared backend or caller input; do not mask them!
                                                let err_code = val
                                                    .get("code")
                                                    .and_then(|c| c.as_str())
                                                    .unwrap_or("")
                                                    .to_string();
                                                if err_code == "lease_fenced" {
                                                    d.mark_reconcile_needed();
                                                }
                                                last_status = worker_status(code);
                                                last_body = val;
                                                if code == 400
                                                    || err_code == "storage_error"
                                                    || err_code == "dimension_mismatch"
                                                    || !allow_failover
                                                {
                                                    break;
                                                }
                                            }
                                            Err(net_code) => {
                                                d.mark_reconcile_needed();
                                                last_status = gateway_status(net_code);
                                                last_body = serde_json::json!({
                                                    "status": "error",
                                                    "code": net_code,
                                                    "routed_worker": widx,
                                                });
                                                if !allow_failover {
                                                    break;
                                                }
                                            }
                                        }
                                    }

                                    write_http_json(&mut stream, last_status, &last_body).await;
                                }
                                ("POST", "/v1/insert") | ("POST", "/v1/bin/insert") => {
                                    let is_bin = path == "/v1/bin/insert";
                                    let (
                                        vec_count,
                                        idempotent_safe,
                                        target_worker,
                                        allow_failover,
                                        timeout_ms,
                                        forward_bin,
                                    ) = if is_bin {
                                        let parsed = match decode_bin_insert_request(&body) {
                                            Ok(r) => r,
                                            Err(e) => {
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 400 Bad Request",
                                                    &serde_json::json!({"status": "error", "code": "bad_request", "outcome": "rejected", "message": e}),
                                                )
                                                .await;
                                                return;
                                            }
                                        };
                                        let idem = parsed.request_id.is_some()
                                            || parsed.item_keys.is_some();
                                        (
                                            parsed.count,
                                            idem,
                                            parsed.target_worker,
                                            parsed.allow_failover,
                                            parsed.timeout_ms,
                                            body,
                                        )
                                    } else {
                                        let req = match parse_insert_request(&body) {
                                            Ok(r) => r,
                                            Err(e) => {
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 400 Bad Request",
                                                    &serde_json::json!({"status": "error", "code": "bad_request", "outcome": "rejected", "message": e}),
                                                )
                                                .await;
                                                return;
                                            }
                                        };
                                        let dim = req.vectors[0].len();
                                        if dim == 0 || req.vectors.iter().any(|r| r.len() != dim) {
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 400 Bad Request",
                                                &serde_json::json!({"status": "error", "code": "dimension_mismatch", "outcome": "rejected"}),
                                            )
                                            .await;
                                            return;
                                        }
                                        let count = req.vectors.len();
                                        let mut flat = Vec::with_capacity(count * dim);
                                        for row in &req.vectors {
                                            flat.extend_from_slice(row);
                                        }
                                        let idem =
                                            req.request_id.is_some() || req.item_keys.is_some();
                                        let bin = encode_bin_insert_request(
                                            &flat,
                                            count,
                                            dim,
                                            req.request_id.as_deref(),
                                            req.item_keys.as_deref(),
                                            None,
                                            false,
                                            None,
                                        );
                                        (
                                            count,
                                            idem,
                                            req.target_worker,
                                            req.allow_failover,
                                            req.timeout_ms,
                                            bin,
                                        )
                                    };

                                    let per_try_timeout = timeout_ms
                                        .map(Duration::from_millis)
                                        .unwrap_or(default_timeout.max(Duration::from_secs(5)));

                                    let candidates: Vec<(usize, String)> =
                                        if let Some(tw) = target_worker {
                                            let eps = whttp.read();
                                            match eps.get(tw).filter(|s| !s.is_empty()) {
                                                Some(ep) => vec![(tw, ep.clone())],
                                                None => Vec::new(),
                                            }
                                        } else {
                                            let active = active_worker_slots();
                                            // Unkeyed inserts must never be automatically replayed.
                                            let count = if allow_failover && idempotent_safe {
                                                active.len().min(4)
                                            } else {
                                                1
                                            };
                                            pool.select_least_loaded_slots(&active, &rr, count)
                                        };

                                    if candidates.is_empty() {
                                        write_http_json(
                                            &mut stream,
                                            "HTTP/1.1 503 Service Unavailable",
                                            &serde_json::json!({"status": "error", "code": "unavailable", "outcome": "rejected"}),
                                        )
                                        .await;
                                        return;
                                    }

                                    let mut last_status = "HTTP/1.1 503 Service Unavailable";
                                    let mut last_body = serde_json::json!({"status": "error", "code": "unavailable", "outcome": "rejected"});
                                    let mut uncertain = false;

                                    for (attempt_idx, (widx, ep)) in candidates.iter().enumerate() {
                                        match pool
                                            .post_bin_insert(
                                                ep,
                                                &forward_bin,
                                                vec_count,
                                                per_try_timeout,
                                            )
                                            .await
                                        {
                                            Ok(Ok(mut resp_bin)) => {
                                                let cur_ep = d.current_ring_version();
                                                let retried = attempt_idx > 0;
                                                if is_bin {
                                                    patch_bin_insert_response_meta(
                                                        &mut resp_bin,
                                                        *widx as i32,
                                                        cur_ep,
                                                        retried,
                                                    );
                                                    write_http_bytes(
                                                        &mut stream,
                                                        "HTTP/1.1 200 OK",
                                                        "application/octet-stream",
                                                        &resp_bin,
                                                    )
                                                    .await;
                                                } else {
                                                    let Ok(decoded) =
                                                        decode_bin_insert_response(&resp_bin)
                                                    else {
                                                        uncertain = true;
                                                        last_status = "HTTP/1.1 502 Bad Gateway";
                                                        last_body = serde_json::json!({"status":"error","code":"protocol_error","outcome":"unknown","routed_worker":widx});
                                                        if !allow_failover || !idempotent_safe {
                                                            break;
                                                        }
                                                        continue;
                                                    };
                                                    let out = DispatcherInsertOkWire {
                                                        status: "ok",
                                                        outcome: "committed",
                                                        worker: decoded.worker,
                                                        grant_epoch: decoded.grant_epoch,
                                                        vids: &decoded.vids,
                                                        routed_worker: *widx,
                                                        epoch: cur_ep,
                                                        retried,
                                                    };
                                                    write_http_json(
                                                        &mut stream,
                                                        "HTTP/1.1 200 OK",
                                                        &out,
                                                    )
                                                    .await;
                                                }
                                                return;
                                            }
                                            Ok(Err((code, mut val))) => {
                                                val["routed_worker"] = serde_json::json!(widx);
                                                if val["code"] == "lease_fenced" {
                                                    d.mark_reconcile_needed();
                                                }
                                                // A later preflight rejection cannot resolve a lost ACK.
                                                uncertain |= val["outcome"] == "unknown";
                                                if uncertain && val["outcome"] == "rejected" {
                                                    continue;
                                                }
                                                last_status = worker_status(code);
                                                last_body = val;
                                                if last_body["code"] == "idempotency_conflict"
                                                    || code == 400
                                                    || !allow_failover
                                                    || !idempotent_safe
                                                {
                                                    break;
                                                }
                                            }
                                            Err(net_code) => {
                                                d.mark_reconcile_needed();
                                                uncertain = true;
                                                last_status = gateway_status(net_code);
                                                last_body = serde_json::json!({
                                                    "status": "error",
                                                    "code": net_code,
                                                    "outcome": "unknown",
                                                    "routed_worker": widx,
                                                });
                                                if !allow_failover || !idempotent_safe {
                                                    break;
                                                }
                                            }
                                        }
                                    }

                                    write_http_json(&mut stream, last_status, &last_body).await;
                                }
                                ("POST", "/v1/delete") => {
                                    let req = match parse_delete_request(&body) {
                                        Ok(r) => r,
                                        Err(e) => {
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 400 Bad Request",
                                                &serde_json::json!({"status": "error", "code": "bad_request", "outcome": "rejected", "message": e}),
                                            )
                                            .await;
                                            return;
                                        }
                                    };
                                    let endpoint = if let Some(target) = req.target_worker {
                                        whttp.read().get(target).filter(|s| !s.is_empty()).cloned()
                                    } else {
                                        let active = active_worker_slots();
                                        pool.select_least_loaded_slots(&active, &rr, 1)
                                            .into_iter()
                                            .next()
                                            .map(|(_, ep)| ep)
                                    };
                                    let Some(ep) = endpoint else {
                                        write_http_json(
                                            &mut stream,
                                            "HTTP/1.1 503 Service Unavailable",
                                            &serde_json::json!({"status": "error", "code": "unavailable", "outcome": "rejected"}),
                                        )
                                        .await;
                                        return;
                                    };
                                    let Ok(forward_bytes) =
                                        serde_json::to_vec(&ForwardDeletePayload { vid: req.vid })
                                    else {
                                        write_http_json(
                                            &mut stream,
                                            "HTTP/1.1 500 Internal Server Error",
                                            &serde_json::json!({"status": "error", "code": "encode_error", "outcome": "rejected"}),
                                        )
                                        .await;
                                        return;
                                    };
                                    let expect = ReplyExpect::Delete {
                                        vid: req.vid as i64,
                                    };
                                    match pool
                                        .post_raw_json(
                                            &ep,
                                            "/v1/delete",
                                            &forward_bytes,
                                            expect,
                                            default_timeout,
                                        )
                                        .await
                                    {
                                        Ok((code, val)) => {
                                            if val["code"] == "lease_fenced" {
                                                d.mark_reconcile_needed();
                                            }
                                            write_http_json(&mut stream, worker_status(code), &val)
                                                .await;
                                        }
                                        Err(c) => {
                                            d.mark_reconcile_needed();
                                            write_http_json(
                                                &mut stream,
                                                gateway_status(c),
                                                &serde_json::json!({"status": "error", "code": c, "outcome": "unknown"}),
                                            )
                                            .await;
                                        }
                                    }
                                }
                                _ => {
                                    write_http_json(
                                        &mut stream,
                                        "HTTP/1.1 404 Not Found",
                                        &serde_json::json!({"status": "error", "code": "not_found"}),
                                    )
                                    .await;
                                }
                            }
                                }
                                .await;
                            }
                        });
                    }
                });
            }

            rt.block_on(async {
                if let Some(ext) = external_stop {
                    while !ext.load(Ordering::Acquire) {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                } else {
                    wait_for_os_shutdown_signal().await;
                }
            });

            http_stop.store(true, Ordering::Release);
            disp.shutdown();
            Ok(())
        }

        SubCommand::Worker {
            worker_index,
            dispatcher,
            workers,
            pd,
            prefix,
            value_type,
            index_dir,
            open_base_dir,
            persistent_buffer_path,
            vnodes,
            lease_ttl_ms,
            renew_interval_ms,
            guard_band_ms,
            max_write_rpc_ms,
            query_listen,
            index_name,
            query_threads,
            max_concurrent_queries,
            http_addr,
            http_threads,
            enable_fault_injection,
            checkpoint_interval_sec,
        } => {
            let disp_addr = parse_host_port(&dispatcher)?;
            let worker_addrs = parse_worker_list(&workers)?;
            let vt = parse_value_type(&value_type)?;
            let db = connect_control_io(&pd, &prefix)?;
            let cfg = MembershipLeaseConfig {
                lease_ttl: Duration::from_millis(lease_ttl_ms.max(200)),
                renew_interval: Duration::from_millis(renew_interval_ms.max(50)),
                guard_band: Duration::from_millis(guard_band_ms.max(50)),
                max_write_rpc_deadline: Duration::from_millis(max_write_rpc_ms.max(100)),
            };
            let auth = Arc::new(MembershipLease::with_config(db as Arc<dyn KeyValueIO>, cfg));

            let worker = WorkerNode::initialize(
                worker_index,
                disp_addr,
                worker_addrs,
                vec![pd.clone()],
                vnodes,
            )
            .map_err(|e| format!("WorkerNode::initialize failed: {e:?}"))?;
            worker.set_authority(auth);

            let effective_pb = persistent_buffer_path.clone();
            let typed_handle: Arc<Box<dyn TypedWorkerHandle>> = Arc::new(match vt {
                VectorValueType::Float => open_typed_worker::<f32>(
                    index_dir.as_ref(),
                    open_base_dir.as_ref(),
                    effective_pb.as_ref(),
                    &pd,
                    &prefix,
                    &worker,
                )?,
                VectorValueType::Int8 => open_typed_worker::<i8>(
                    index_dir.as_ref(),
                    open_base_dir.as_ref(),
                    effective_pb.as_ref(),
                    &pd,
                    &prefix,
                    &worker,
                )?,
                VectorValueType::UInt8 => open_typed_worker::<u8>(
                    index_dir.as_ref(),
                    open_base_dir.as_ref(),
                    effective_pb.as_ref(),
                    &pd,
                    &prefix,
                    &worker,
                )?,
                VectorValueType::Int16 => open_typed_worker::<i16>(
                    index_dir.as_ref(),
                    open_base_dir.as_ref(),
                    effective_pb.as_ref(),
                    &pd,
                    &prefix,
                    &worker,
                )?,
                VectorValueType::Undefined => return Err("Invalid ValueType".to_string()),
            });

            worker
                .start()
                .map_err(|e| format!("WorkerNode::start failed: {e:?}"))?;

            let mut search_srv_opt = None;
            if let Some(ref q_spec) = query_listen {
                let (qh, qp) = parse_host_port(q_spec)?;
                let mut map = BTreeMap::new();
                map.insert(index_name, typed_handle.vector_index());
                let settings = ServiceSettings {
                    listen_addr: qh,
                    listen_port: qp,
                    thread_num: query_threads.max(1),
                    socket_thread_num: query_threads.clamp(1, 8),
                    ..ServiceSettings::default()
                };
                let mut srv = SearchService::from_context(Arc::new(ServiceContext::from_parts(
                    settings,
                    map,
                )));
                srv.start_listen()
                    .map_err(|e| format!("SearchService::start_listen failed: {e:?}"))?;
                search_srv_opt = Some(srv);
            }

            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(http_worker_threads(http_threads))
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?;
            let http_stop = Arc::new(AtomicBool::new(false));
            let inflight_queries = Arc::new(AtomicUsize::new(0));
            let query_cap = max_concurrent_queries.max(1);

            // Background epoch reconciler: when control plane activates Epoch E+1 and this worker
            // slot remains in the active roster, seamlessly re-bind LeaseGuardedPostingIO,
            // BatchAppendWAL, HeadSyncLog shards, and evacuated journal adoption without restart!
            {
                let w_rebind = Arc::clone(&worker);
                let h_rebind = Arc::clone(&typed_handle);
                let stop_rebind = Arc::clone(&http_stop);
                rt.spawn(async move {
                    while !stop_rebind.load(Ordering::Acquire) {
                        let healthy_now = w_rebind.has_healthy_grant();
                        let w_chk = Arc::clone(&w_rebind);
                        let h_chk = Arc::clone(&h_rebind);
                        let _ = tokio::task::spawn_blocking(move || {
                            match h_chk.prepare_epoch(&w_chk) {
                                Ok(true) if w_chk.prepare_rebind_if_epoch_advanced() => {
                                    if let Err(e) = h_chk.rebind_worker(&w_chk) {
                                        tracing::error!(%e, "worker rebind failed");
                                    }
                                }
                                Err(e) => tracing::warn!(?e, "worker readiness probe failed"),
                                _ => {}
                            }
                        })
                        .await;
                        tokio::time::sleep(Duration::from_millis(if healthy_now { 100 } else { 40 }))
                            .await;
                    }
                });
            }

            if let Some(ref haddr) = http_addr {
                let listener = rt
                    .block_on(tokio::net::TcpListener::bind(haddr))
                    .map_err(|e| format!("Failed binding Worker HTTP '{haddr}': {e}"))?;
                let w_ref = Arc::clone(&worker);
                let h_ref = Arc::clone(&typed_handle);
                let stop_ref = Arc::clone(&http_stop);
                let inflight_ref = Arc::clone(&inflight_queries);
                let exec_sem_ref = Arc::new(tokio::sync::Semaphore::new(
                    (query_threads.max(1) * 4).clamp(16, 256),
                ));

                rt.spawn(async move {
                    while !stop_ref.load(Ordering::Acquire) {
                        let Ok(Ok((raw_stream, _))) =
                            tokio::time::timeout(Duration::from_millis(100), listener.accept())
                                .await
                        else {
                            continue;
                        };
                        let w = Arc::clone(&w_ref);
                        let h = Arc::clone(&h_ref);
                        let inflight = Arc::clone(&inflight_ref);
                        let exec_sem = Arc::clone(&exec_sem_ref);
                        let conn_stop = Arc::clone(&stop_ref);

                        tokio::spawn(async move {
                            let mut stream = FramedHttpStream::new(raw_stream);
                            while !conn_stop.load(Ordering::Acquire) && !stream.should_close {
                                let Some((method, path, body)) =
                                    stream.read_request(&conn_stop).await
                                else {
                                    break;
                                };

                                async {
                                    match (method.as_str(), path.as_str()) {
                                ("GET", "/healthz") | ("GET", "/") => {
                                    ensure_worker_epoch_ready(&w, &h).await;
                                    let healthy = w.has_healthy_grant();
                                    let status = if healthy {
                                        "HTTP/1.1 200 OK"
                                    } else {
                                        "HTTP/1.1 503 Service Unavailable"
                                    };
                                    write_http_json(
                                        &mut stream,
                                        status,
                                        &serde_json::json!({
                                            "role": "worker",
                                            "worker_index": worker_index,
                                            "healthy": healthy,
                                            "grant_epoch": w.grant_epoch(),
                                            "samples": h.vector_index().get_num_samples(),
                                            "heads": h.num_heads(),
                                        }),
                                    )
                                    .await;
                                }
                                ("GET", "/metrics") => {
                                    let rs = w.route_stats();
                                    let m = format!(
                                        "sptag_worker_grant_epoch {}\nsptag_worker_healthy_grant {}\nsptag_worker_num_samples {}\nsptag_worker_num_heads {}\nsptag_worker_route_local_total {}\nsptag_worker_route_remote_total {}\n",
                                        w.grant_epoch(),
                                        u8::from(w.has_healthy_grant()),
                                        h.vector_index().get_num_samples(),
                                        h.num_heads(),
                                        rs.local.load(Ordering::Relaxed),
                                        rs.remote.load(Ordering::Relaxed),
                                    );
                                    write_http_response(
                                        &mut stream,
                                        "HTTP/1.1 200 OK",
                                        "text/plain; version=0.0.4",
                                        &m,
                                    )
                                    .await;
                                }
                                ("POST", "/v1/search") | ("POST", "/v1/bin/search") => {
                                    let is_bin = path == "/v1/bin/search";
                                    if w.authority().is_some() && w.grant_epoch() == 0 {
                                        ensure_worker_epoch_ready(&w, &h).await;
                                        if w.grant_epoch() == 0 {
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 503 Service Unavailable",
                                                &serde_json::json!({"status": "error", "code": "unavailable", "worker": worker_index}),
                                            )
                                            .await;
                                            return;
                                        }
                                    }
                                    if let Some(act) =
                                        hit_fault("worker.search.admission", worker_index as i64)
                                    {
                                        match act {
                                            FaultAction::ResourceExhausted => {
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 429 Too Many Requests",
                                                    &serde_json::json!({"status": "error", "code": "resource_exhausted", "worker": worker_index}),
                                                )
                                                .await;
                                                return;
                                            }
                                            FaultAction::Timeout => {
                                                tokio::time::sleep(Duration::from_secs(10)).await;
                                                stream.should_close = true;
                                                return;
                                            }
                                            _ => {
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 503 Service Unavailable",
                                                    &serde_json::json!({"status": "error", "code": "storage_error", "worker": worker_index}),
                                                )
                                                .await;
                                                return;
                                            }
                                        }
                                    }

                                    let cur_in = inflight.fetch_add(1, Ordering::AcqRel);
                                    struct DecGuard(Arc<AtomicUsize>);
                                    impl Drop for DecGuard {
                                        fn drop(&mut self) {
                                            self.0.fetch_sub(1, Ordering::AcqRel);
                                        }
                                    }
                                    let _dg = DecGuard(Arc::clone(&inflight));
                                    if cur_in >= query_cap {
                                        write_http_json(
                                            &mut stream,
                                            "HTTP/1.1 429 Too Many Requests",
                                            &serde_json::json!({"status": "error", "code": "resource_exhausted", "worker": worker_index}),
                                        )
                                        .await;
                                        return;
                                    }

                                    let (q_vec, k) = if is_bin {
                                        match decode_bin_search_request(&body) {
                                            Ok(r) => (r.query, r.k),
                                            Err(e) => {
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 400 Bad Request",
                                                    &serde_json::json!({"status": "error", "code": "bad_request", "message": e}),
                                                )
                                                .await;
                                                return;
                                            }
                                        }
                                    } else {
                                        match serde_json::from_slice::<SearchHttpRequest>(&body) {
                                            Ok(r) => (r.query, r.k),
                                            Err(e) => {
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 400 Bad Request",
                                                    &serde_json::json!({"status": "error", "code": "bad_request", "message": e.to_string()}),
                                                )
                                                .await;
                                                return;
                                            }
                                        }
                                    };

                                    let _exec_permit = exec_sem.acquire().await.ok();
                                    let h_blocking = Arc::clone(&h);
                                    let res = tokio::task::spawn_blocking(move || {
                                        h_blocking.search_f32(&q_vec, k)
                                    })
                                    .await
                                    .unwrap_or(Err(ErrorCode::Fail));
                                    drop(_exec_permit);

                                    if hit_fault("worker.search.drop_reply", worker_index as i64)
                                        .is_some()
                                    {
                                        tokio::time::sleep(Duration::from_secs(10)).await;
                                        stream.should_close = true;
                                        return;
                                    }

                                    match res {
                                        Ok(hits) => {
                                            if is_bin {
                                                let resp_bin = encode_bin_search_response(
                                                    worker_index,
                                                    w.grant_epoch(),
                                                    worker_index,
                                                    false,
                                                    &hits,
                                                );
                                                write_http_bytes(
                                                    &mut stream,
                                                    "HTTP/1.1 200 OK",
                                                    "application/octet-stream",
                                                    &resp_bin,
                                                )
                                                .await;
                                            } else {
                                                let items: Vec<SearchHitWire> = hits
                                                    .into_iter()
                                                    .map(|(vid, dist)| SearchHitWire { vid, dist })
                                                    .collect();
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 200 OK",
                                                    &WorkerSearchOkWire {
                                                        status: "ok",
                                                        worker: worker_index,
                                                        results: &items,
                                                    },
                                                )
                                                .await;
                                            }
                                        }
                                        Err(e) => {
                                            let (st, code) = classify_error_code(e);
                                            write_http_json(
                                                &mut stream,
                                                st,
                                                &serde_json::json!({
                                                    "status": "error",
                                                    "code": code,
                                                    "worker": worker_index,
                                                    "detail": format!("{e:?}"),
                                                }),
                                            )
                                            .await;
                                        }
                                    }
                                }
                                ("POST", "/v1/insert") | ("POST", "/v1/bin/insert") => {
                                    let is_bin = path == "/v1/bin/insert";
                                    ensure_worker_epoch_ready(&w, &h).await;
                                    if !w.has_healthy_grant() {
                                        write_http_json(
                                            &mut stream,
                                            "HTTP/1.1 409 Conflict",
                                            &serde_json::json!({
                                                "status": "error",
                                                "code": "lease_fenced",
                                                "outcome": "rejected",
                                                "worker": worker_index,
                                                "grant_epoch": w.grant_epoch(),
                                            }),
                                        )
                                        .await;
                                        return;
                                    }

                                    let res = if is_bin {
                                        let req = match decode_bin_insert_request(&body) {
                                            Ok(r) => r,
                                            Err(e) => {
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 400 Bad Request",
                                                    &serde_json::json!({"status": "error", "code": "bad_request", "outcome": "rejected", "message": e}),
                                                )
                                                .await;
                                                return;
                                            }
                                        };
                                        let h_blocking = Arc::clone(&h);
                                        tokio::task::spawn_blocking(move || {
                                            h_blocking.insert_f32_flat(
                                                &req.flat_vectors,
                                                req.count,
                                                req.dim,
                                                req.request_id.as_deref(),
                                                req.item_keys.as_deref(),
                                            )
                                        })
                                        .await
                                        .unwrap_or(Err(ErrorCode::Fail))
                                    } else {
                                        let req = match parse_insert_request(&body) {
                                            Ok(r) => r,
                                            Err(e) => {
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 400 Bad Request",
                                                    &serde_json::json!({"status": "error", "code": "bad_request", "outcome": "rejected", "message": e}),
                                                )
                                                .await;
                                                return;
                                            }
                                        };
                                        let h_blocking = Arc::clone(&h);
                                        tokio::task::spawn_blocking(move || {
                                            h_blocking.insert_f32(
                                                &req.vectors,
                                                req.request_id.as_deref(),
                                                req.item_keys.as_deref(),
                                            )
                                        })
                                        .await
                                        .unwrap_or(Err(ErrorCode::Fail))
                                    };

                                    if hit_fault("worker.insert.drop_reply", worker_index as i64)
                                        .is_some()
                                    {
                                        tokio::time::sleep(Duration::from_secs(15)).await;
                                        stream.should_close = true;
                                        return;
                                    }

                                    match res {
                                        Ok(vids) => {
                                            let gep = w.grant_epoch();
                                            if is_bin {
                                                let resp_bin = encode_bin_insert_response(
                                                    worker_index,
                                                    gep,
                                                    worker_index,
                                                    gep,
                                                    false,
                                                    &vids,
                                                );
                                                write_http_bytes(
                                                    &mut stream,
                                                    "HTTP/1.1 200 OK",
                                                    "application/octet-stream",
                                                    &resp_bin,
                                                )
                                                .await;
                                            } else {
                                                write_http_json(
                                                    &mut stream,
                                                    "HTTP/1.1 200 OK",
                                                    &WorkerInsertOkWire {
                                                        status: "ok",
                                                        outcome: "committed",
                                                        worker: worker_index,
                                                        grant_epoch: gep,
                                                        vids: &vids,
                                                    },
                                                )
                                                .await;
                                            }
                                        }
                                        Err(e) => {
                                            let (st, code) = classify_error_code(e);
                                            write_http_json(
                                                &mut stream,
                                                st,
                                                &serde_json::json!({
                                                    "status": "error",
                                                    "code": code,
                                                    "outcome": write_error_outcome(e),
                                                    "worker": worker_index,
                                                    "detail": format!("{e:?}"),
                                                }),
                                            )
                                            .await;
                                        }
                                    }
                                }
                                ("POST", "/v1/delete") => {
                                    ensure_worker_epoch_ready(&w, &h).await;
                                    if !w.has_healthy_grant() {
                                        write_http_json(
                                            &mut stream,
                                            "HTTP/1.1 409 Conflict",
                                            &serde_json::json!({"status": "error", "code": "lease_fenced", "outcome": "rejected"}),
                                        )
                                        .await;
                                        return;
                                    }
                                    let req = match parse_delete_request(&body) {
                                        Ok(r) => r,
                                        Err(e) => {
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 400 Bad Request",
                                                &serde_json::json!({"status": "error", "code": "bad_request", "outcome": "rejected", "message": e}),
                                            )
                                            .await;
                                            return;
                                        }
                                    };
                                    let h_blocking = Arc::clone(&h);
                                    let vid = req.vid;
                                    let res = tokio::task::spawn_blocking(move || {
                                        h_blocking.delete_vid(vid)
                                    })
                                    .await
                                    .unwrap_or(Err(ErrorCode::Fail));
                                    match res {
                                        Ok(()) => {
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 200 OK",
                                                &WorkerDeleteOkWire {
                                                    status: "ok",
                                                    outcome: "committed",
                                                    vid,
                                                },
                                            )
                                            .await;
                                        }
                                        Err(e) => {
                                            let (st, code) = classify_error_code(e);
                                            write_http_json(
                                                &mut stream,
                                                st,
                                                &serde_json::json!({"status": "error", "code": code, "outcome": write_error_outcome(e)}),
                                            )
                                            .await;
                                        }
                                    }
                                }
                                ("POST", "/v1/admin/split") => {
                                    #[derive(Deserialize)]
                                    struct HeadOp {
                                        head_id: SizeType,
                                    }
                                    let Ok(op) = serde_json::from_slice::<HeadOp>(&body) else {
                                        write_http_json(
                                            &mut stream,
                                            "HTTP/1.1 400 Bad Request",
                                            &serde_json::json!({"status": "error", "code": "bad_request"}),
                                        )
                                        .await;
                                        return;
                                    };
                                    let h_blocking = Arc::clone(&h);
                                    let res = tokio::task::spawn_blocking(move || {
                                        h_blocking.force_split(op.head_id)
                                    })
                                    .await
                                    .unwrap_or(Err(ErrorCode::Fail));
                                    match res {
                                        Ok(()) => {
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 200 OK",
                                                &serde_json::json!({"status": "ok", "head_id": op.head_id}),
                                            )
                                            .await;
                                        }
                                        Err(e) => {
                                            let (st, code) = classify_error_code(e);
                                            write_http_json(
                                                &mut stream,
                                                st,
                                                &serde_json::json!({"status": "error", "code": code, "detail": format!("{e:?}")}),
                                            )
                                            .await;
                                        }
                                    }
                                }
                                ("POST", "/v1/admin/merge") => {
                                    #[derive(Deserialize)]
                                    struct HeadOp {
                                        head_id: SizeType,
                                    }
                                    let Ok(op) = serde_json::from_slice::<HeadOp>(&body) else {
                                        write_http_json(
                                            &mut stream,
                                            "HTTP/1.1 400 Bad Request",
                                            &serde_json::json!({"status": "error", "code": "bad_request"}),
                                        )
                                        .await;
                                        return;
                                    };
                                    let h_blocking = Arc::clone(&h);
                                    let res = tokio::task::spawn_blocking(move || {
                                        h_blocking.force_merge(op.head_id)
                                    })
                                    .await
                                    .unwrap_or(Err(ErrorCode::Fail));
                                    match res {
                                        Ok(()) => {
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 200 OK",
                                                &serde_json::json!({"status": "ok", "head_id": op.head_id}),
                                            )
                                            .await;
                                        }
                                        Err(e) => {
                                            let (st, code) = classify_error_code(e);
                                            write_http_json(
                                                &mut stream,
                                                st,
                                                &serde_json::json!({"status": "error", "code": code, "detail": format!("{e:?}")}),
                                            )
                                            .await;
                                        }
                                    }
                                }
                                ("POST", "/v1/admin/checkpoint") => {
                                    let h_blocking = Arc::clone(&h);
                                    let res = tokio::task::spawn_blocking(move || {
                                        let dl = Instant::now() + Duration::from_secs(10);
                                        while !h_blocking.all_finished() && Instant::now() < dl {
                                            std::thread::sleep(Duration::from_millis(10));
                                        }
                                        h_blocking.checkpoint()
                                    })
                                    .await
                                    .unwrap_or_else(|e| Err(e.to_string()));
                                    match res {
                                        Ok(()) => {
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 200 OK",
                                                &serde_json::json!({"status": "ok"}),
                                            )
                                            .await;
                                        }
                                        Err(msg) => {
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 500 Internal Server Error",
                                                &serde_json::json!({"status": "error", "message": msg}),
                                            )
                                            .await;
                                        }
                                    }
                                }
                                ("POST", "/v1/fault/arm") if enable_fault_injection => {
                                    match serde_json::from_slice::<FaultRule>(&body) {
                                        Ok(rule) => {
                                            let id = global_faults().arm(rule);
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 200 OK",
                                                &serde_json::json!({"status": "ok", "rule_id": id}),
                                            )
                                            .await;
                                        }
                                        Err(e) => {
                                            write_http_json(
                                                &mut stream,
                                                "HTTP/1.1 400 Bad Request",
                                                &serde_json::json!({"status": "error", "message": e.to_string()}),
                                            )
                                            .await;
                                        }
                                    }
                                }
                                ("POST", "/v1/fault/resume") if enable_fault_injection => {
                                    global_faults().resume_all();
                                    write_http_json(
                                        &mut stream,
                                        "HTTP/1.1 200 OK",
                                        &serde_json::json!({"status": "ok"}),
                                    )
                                    .await;
                                }
                                ("POST", "/v1/fault/clear") if enable_fault_injection => {
                                    global_faults().clear();
                                    write_http_json(
                                        &mut stream,
                                        "HTTP/1.1 200 OK",
                                        &serde_json::json!({"status": "ok"}),
                                    )
                                    .await;
                                }
                                ("GET", "/v1/fault/snapshot") if enable_fault_injection => {
                                    write_http_json(
                                        &mut stream,
                                        "HTTP/1.1 200 OK",
                                        &global_faults().snapshot_json(),
                                    )
                                    .await;
                                }
                                _ => {
                                    let _ = (&h, &w);
                                    write_http_json(
                                        &mut stream,
                                        "HTTP/1.1 404 Not Found",
                                        &serde_json::json!({"status": "error", "code": "not_found"}),
                                    )
                                    .await;
                                }
                                    }
                                }
                                .await;
                            }
                        });
                    }
                });
            }

            rt.block_on(async {
                let mut next_ckpt = if checkpoint_interval_sec > 0 {
                    Some(Instant::now() + Duration::from_secs(checkpoint_interval_sec))
                } else {
                    None
                };
                if let Some(ext) = external_stop {
                    while !ext.load(Ordering::Acquire) {
                        if let Some(deadline) = next_ckpt {
                            if Instant::now() >= deadline {
                                if let Err(e) = typed_handle.checkpoint() {
                                    tracing::error!(%e, "periodic checkpoint failed");
                                }
                                next_ckpt = Some(
                                    Instant::now() + Duration::from_secs(checkpoint_interval_sec),
                                );
                            }
                        }
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                } else {
                    wait_for_os_shutdown_signal().await;
                }
            });

            // Graceful production shutdown sequence:
            http_stop.store(true, Ordering::Release);
            if enable_fault_injection {
                global_faults().clear();
            }
            if let Some(mut srv) = search_srv_opt {
                srv.shutdown();
            }
            let drain_deadline = Instant::now() + Duration::from_secs(15);
            while !typed_handle.all_finished() && Instant::now() < drain_deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
            let checkpoint = if effective_pb.is_some() || open_base_dir.is_some() {
                typed_handle.checkpoint()
            } else {
                Ok(())
            };
            let appends = worker.flush_remote_appends();
            let merges = worker.flush_remote_merges();
            typed_handle.detach_and_surrender();
            worker.shutdown();
            checkpoint?;
            appends.map_err(|e| format!("shutdown append flush failed: {e:?}"))?;
            merges.map_err(|e| format!("shutdown merge flush failed: {e:?}"))
        }
    }
}
