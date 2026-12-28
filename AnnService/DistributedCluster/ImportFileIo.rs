//! Production streaming importer (`distributed import-fileio`) converting a local `FILEIO`
//! SPANN index into hash-sharded `UNIFIED_SHARDED_V1` TiKV postings (`s/<hex>/p/0/<head>`),
//! with RawKV `SplitRegion(is_raw_kv = true)` pre-splitting, multi-store PD region pinning,
//! `LocalVersionMap` (`DeletedIDs.bin_0`) normalization, spot verification, ready-to-serve
//! `TIKVIO` worker directory generation, and optional `SPB1` stateless base publication.

use byteorder::{LittleEndian, ReadBytesExt};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::Core::Common::tikv_version_map::tikv_shard_bucket;
use crate::Core::SPANN::Distributed::{
    encode_fenced_live_posting, fenced_posting_sharded_key, unified_posting_mode_key,
    UNIFIED_SHARDED_V1,
};
use crate::Core::SPANN::{
    publish_distributed_base, Compressor, Options, TikvIo, TikvIoConfig, TikvVersionMap,
};
use crate::Core::{
    IndexAlgoType, IniReader, KeyValueIO, SizeType, Storage, VectorValueType, PAGE_SIZE,
    VERSION_DELETED, VERSION_MASK, VERSION_UNINIT,
};
use crate::Quantizer::load_quantizer_from_file;

const VID_BYTES: usize = std::mem::size_of::<SizeType>();
const META_BYTES: usize = VID_BYTES + 1;

#[derive(Debug, Clone)]
pub struct ImportFileioConfig {
    pub source_dir: PathBuf,
    pub output_dir: Option<PathBuf>,
    pub pd: String,
    pub pd_http: Option<String>,
    pub prefix: String,
    pub shard: usize,
    pub num_shards: usize,
    pub threads: usize,
    pub pre_split_regions: usize,
    pub balance_stores: bool,
    pub verify_samples: usize,
    pub publish_spb1_shards: i32,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ImportFileioReport {
    pub status: &'static str,
    pub action: &'static str,
    pub prefix: String,
    pub shard: usize,
    pub num_shards: usize,
    pub total_mapping_rows: usize,
    pub imported_postings: u64,
    pub imported_elements: u64,
    pub imported_bytes: u64,
    pub pre_split_regions: usize,
    pub balanced_stores: usize,
    pub synced_nondefault_versions: usize,
    pub verified_postings: usize,
    pub published_spb1: bool,
    pub elapsed_sec: f64,
}

#[allow(unused_mut)]
fn read_exact_positioned(file: &File, mut dst: &mut [u8], mut offset: u64) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, offset)
            .map_err(|e| format!("pread failed at offset {offset}: {e}"))
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !dst.is_empty() {
            let n = file
                .seek_read(dst, offset)
                .map_err(|e| format!("seek_read failed at offset {offset}: {e}"))?;
            if n == 0 {
                return Err(format!("unexpected EOF at offset {offset}"));
            }
            offset += n as u64;
            dst = &mut dst[n..];
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Seek, SeekFrom};
        let mut cloned = file.try_clone().map_err(|e| e.to_string())?;
        cloned
            .seek(SeekFrom::Start(offset))
            .map_err(|e| e.to_string())?;
        cloned.read_exact(dst).map_err(|e| e.to_string())
    }
}

fn read_size_type_le(r: &mut impl Read) -> Result<SizeType, String> {
    #[cfg(feature = "large-vid")]
    {
        r.read_i64::<LittleEndian>().map_err(|e| e.to_string())
    }
    #[cfg(not(feature = "large-vid"))]
    {
        r.read_i32::<LittleEndian>().map_err(|e| e.to_string())
    }
}

fn value_type_bytes(vt: VectorValueType) -> Result<usize, String> {
    match vt {
        VectorValueType::Float => Ok(4),
        VectorValueType::Int16 => Ok(2),
        VectorValueType::Int8 | VectorValueType::UInt8 => Ok(1),
        VectorValueType::Undefined => Err("Undefined ValueType in source indexloader.ini".into()),
    }
}

fn read_raw_posting_from_files(
    map_file: &File,
    post_file: &File,
    cols: usize,
    row: usize,
    enable_checksum: bool,
    enable_compression: bool,
    use_dict: bool,
    compressor: Option<&Compressor>,
) -> Result<Option<(SizeType, Vec<u8>)>, String> {
    let row_bytes = cols * 8;
    let mut hdr = vec![0u8; row_bytes];
    read_exact_positioned(map_file, &mut hdr, 8 + (row as u64) * (row_bytes as u64))?;
    let key_i64 = i64::from_le_bytes(hdr[0..8].try_into().unwrap());
    if key_i64 < 0 {
        return Ok(None);
    }
    let key = SizeType::try_from(key_i64)
        .map_err(|_| format!("mapping key {key_i64} overflows SizeType"))?;
    let meta = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    let stored_size = (meta & 0xffff_ffff) as usize;
    let expected_crc = (meta >> 32) as u32;
    let blocks_needed = stored_size.div_ceil(PAGE_SIZE);
    if 2 + blocks_needed > cols {
        return Err(format!(
            "row {row} key {key}: blocks_needed {blocks_needed} exceeds mapping cols {cols}"
        ));
    }

    let mut stored = vec![0u8; stored_size];
    for bi in 0..blocks_needed {
        let off = 16 + bi * 8;
        let blk = i64::from_le_bytes(hdr[off..off + 8].try_into().unwrap());
        if blk < 0 {
            return Err(format!("row {row} key {key}: negative block address at slot {bi}"));
        }
        let chunk_off = bi * PAGE_SIZE;
        let chunk_len = (stored_size - chunk_off).min(PAGE_SIZE);
        read_exact_positioned(
            post_file,
            &mut stored[chunk_off..chunk_off + chunk_len],
            (blk as u64) * (PAGE_SIZE as u64),
        )?;
    }

    if enable_checksum && crc32fast::hash(&stored) != expected_crc {
        return Err(format!("CRC32 mismatch on row {row} key {key}"));
    }

    let logical = if enable_compression {
        if stored.len() < 4 {
            return Err(format!("compressed posting too short on row {row} key {key}"));
        }
        let raw_len = u32::from_le_bytes(stored[0..4].try_into().unwrap()) as usize;
        let comp = compressor.ok_or_else(|| "missing Compressor for compressed FileIO".to_string())?;
        comp.decompress(&stored[4..], raw_len, use_dict)
            .map_err(|e| format!("decompress failed on row {row} key {key}: {e:?}"))?
    } else {
        stored
    };

    Ok(Some((key, logical)))
}

fn normalize_posting_versions(
    logical: &mut [u8],
    elem_bytes: usize,
    layer: usize,
    explicit_versions: &HashMap<SizeType, u8>,
) -> Result<usize, String> {
    if elem_bytes <= META_BYTES || logical.len() % elem_bytes != 0 {
        return Err(format!(
            "posting byte length {} is not a multiple of entry stride {elem_bytes}",
            logical.len()
        ));
    }
    let mut kept_elems = 0usize;
    let total_elems = logical.len() / elem_bytes;
    let mut write_off = 0usize;
    for ei in 0..total_elems {
        let src_off = ei * elem_bytes;
        let vid = {
            let mut vb = [0u8; VID_BYTES];
            vb.copy_from_slice(&logical[src_off..src_off + VID_BYTES]);
            SizeType::from_le_bytes(vb)
        };
        let mut ver = logical[src_off + VID_BYTES];
        if layer == 0 {
            if let Some(&override_v) = explicit_versions.get(&vid) {
                if override_v == VERSION_DELETED || (ver != override_v && ver != 0x00) {
                    continue;
                }
                ver = override_v;
            } else if ver == 0x00 {
                // Standard `FILEIO` cold build initializes `LocalVersionMap` to `0x00`;
                // normalize unmodified cold entries to `VERSION_UNINIT` (`0xff`) so they
                // match `TikvVersionMap`'s zero-key cold default without 213M per-VID keys!
                ver = VERSION_UNINIT;
            }
        } else {
            // Non-leaf layers (`layer > 0`) in `TikvVersionMap` default missing keys to `0xfe` (`VERSION_DELETED`).
            // Keep only live upper-layer heads recorded in `explicit_versions`.
            let Some(&live_v) = explicit_versions.get(&vid) else {
                continue;
            };
            if live_v == VERSION_DELETED || (ver != live_v && ver != 0x00) {
                continue;
            }
            ver = live_v;
        }
        if write_off != src_off {
            logical.copy_within(src_off..src_off + elem_bytes, write_off);
        }
        logical[write_off + VID_BYTES] = ver;
        write_off += elem_bytes;
        kept_elems += 1;
    }
    Ok(kept_elems)
}

/// Scans `{delete_id_file}_{layer}` (`LocalVersionMap` binary file) in streaming fashion:
/// - For `layer == 0`, collects ONLY non-default VID versions (deletions or post-split version bumps > 0).
/// - For `layer > 0` (where `TikvVersionMap` defaults absent keys to `0xfe`), collects every live head version `!= 0xfe`.
fn scan_nondefault_local_versions(
    del_path: &Path,
    layer: usize,
    vector_size: SizeType,
) -> Result<HashMap<SizeType, u8>, String> {
    if !del_path.is_file() || vector_size <= 0 {
        return Ok(HashMap::new());
    }
    let f = File::open(del_path).map_err(|e| format!("open '{}': {e}", del_path.display()))?;
    let file_len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let mut r = BufReader::with_capacity(4 << 20, f);
    let saved_count = read_size_type_le(&mut r)?;
    if saved_count < 0 {
        return Err("negative entry count in DeletedIDs file".into());
    }
    let expected_bytes = (VID_BYTES as u64) + (saved_count as u64) * ((VID_BYTES + 1) as u64);
    if file_len < expected_bytes {
        return Err(format!(
            "truncated DeletedIDs file '{}': len={file_len} < expected={expected_bytes}",
            del_path.display()
        ));
    }

    if layer > 0 {
        let mut live_upper: HashMap<SizeType, u8> = HashMap::new();
        for _ in 0..saved_count {
            let vid = read_size_type_le(&mut r)?;
            let ver = r.read_u8().map_err(|e| e.to_string())?;
            if vid >= 0 && ver != VERSION_DELETED && (ver <= VERSION_MASK || ver == VERSION_UNINIT) {
                live_upper.insert(vid, ver);
            }
        }
        return Ok(live_upper);
    }

    let all_present = saved_count == vector_size;
    let mut explicit: HashMap<SizeType, u8> = HashMap::new();
    let mut present_bitset = if !all_present {
        vec![0u64; (vector_size as usize).div_ceil(64)]
    } else {
        Vec::new()
    };

    for _ in 0..saved_count {
        let vid = read_size_type_le(&mut r)?;
        let ver = r.read_u8().map_err(|e| e.to_string())?;
        if vid < 0 {
            continue;
        }
        if !all_present && vid < vector_size {
            let u = vid as usize;
            present_bitset[u >> 6] |= 1u64 << (u & 63);
        }
        if ver == VERSION_DELETED || (ver != 0x00 && ver != VERSION_UNINIT && ver <= VERSION_MASK) {
            explicit.insert(vid, ver);
        }
    }

    if !all_present {
        for vid in 0..vector_size {
            let u = vid as usize;
            if (present_bitset[u >> 6] & (1u64 << (u & 63))) == 0 {
                explicit.insert(vid, VERSION_DELETED);
            }
        }
    }

    Ok(explicit)
}

fn flush_kv_batch(tikv: &TikvIo, keys: &mut Vec<String>, vals: &mut Vec<Vec<u8>>) -> Result<usize, String> {
    if keys.is_empty() {
        return Ok(0);
    }
    let bytes: usize = vals.iter().map(|v| v.len()).sum();
    for attempt in 0..8 {
        match tikv.multi_put_str(keys, vals, Duration::from_secs(60)) {
            Ok(flags) if flags.len() == keys.len() && flags.iter().all(|&ok| ok) => {
                keys.clear();
                vals.clear();
                return Ok(bytes);
            }
            other => {
                if attempt == 7 {
                    return Err(format!("TiKV multi_put_str failed after 8 attempts: {other:?}"));
                }
                thread::sleep(Duration::from_millis(50 * (1 << attempt.min(5))));
            }
        }
    }
    unreachable!()
}

// Minimal HTTP/1.1 JSON helper for PD REST API (`/pd/api/v1/*`) with zero external crate deps.
fn pd_http_json(
    host_port: &str,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> Option<(u16, Value)> {
    let hp = host_port
        .trim()
        .strip_prefix("http://")
        .or_else(|| host_port.trim().strip_prefix("https://"))
        .unwrap_or(host_port.trim())
        .trim_end_matches('/');
    let addr: std::net::SocketAddr = {
        use std::net::ToSocketAddrs;
        hp.to_socket_addrs().ok()?.next()?
    };
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let payload = body.map(|v| serde_json::to_vec(v).unwrap_or_default()).unwrap_or_default();
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.0\r\nHost: {hp}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.0\r\nHost: {hp}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).ok()?;
    if !payload.is_empty() {
        stream.write_all(&payload).ok()?;
    }
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).ok()?;
    let hdr_end = raw.windows(4).position(|w| w == b"\r\n\r\n")? + 4;
    let hdr = std::str::from_utf8(&raw[..hdr_end]).ok()?;
    let code: u16 = hdr.lines().next()?.split_ascii_whitespace().nth(1)?.parse().ok()?;
    let is_chunked = hdr.lines().any(|l| {
        l.split_once(':').is_some_and(|(k, v)| {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        })
    });
    let body_bytes: std::borrow::Cow<'_, [u8]> = if is_chunked {
        let mut out = Vec::with_capacity(raw.len().saturating_sub(hdr_end));
        let mut pos = hdr_end;
        while pos < raw.len() {
            let Some(rel_crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
                break;
            };
            let sz_str = std::str::from_utf8(&raw[pos..pos + rel_crlf])
                .ok()?
                .split(';')
                .next()?
                .trim();
            let chunk_len = usize::from_str_radix(sz_str, 16).ok()?;
            pos += rel_crlf + 2;
            if chunk_len == 0 || pos + chunk_len > raw.len() {
                break;
            }
            out.extend_from_slice(&raw[pos..pos + chunk_len]);
            pos += chunk_len + 2;
        }
        std::borrow::Cow::Owned(out)
    } else {
        std::borrow::Cow::Borrowed(&raw[hdr_end..])
    };
    let val = serde_json::from_slice(&body_bytes).unwrap_or(Value::Null);
    Some((code, val))
}

fn hex_encode_upper(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02X}");
    }
    s
}

/// Freezes PD background region auto-migration and pins pre-split `{prefix}_s/<hex>/` RawKV
/// regions evenly across all `Up` TiKV stores. Silently no-ops if PD HTTP REST API is absent
/// (e.g. standalone `distributed kv-server`) or if the cluster has only 1 store.
fn try_balance_presplit_regions_via_pd(
    pd_http_ep: &str,
    prefix: &str,
    expected_regions: usize,
) -> usize {
    let Some((200, stores_json)) = pd_http_json(pd_http_ep, "GET", "/pd/api/v1/stores", None) else {
        return 0;
    };
    let mut up_stores: Vec<u64> = stores_json
        .get("stores")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|item| {
                    let st = item.get("store")?;
                    let state_name = st.get("state_name").and_then(|s| s.as_str()).unwrap_or("");
                    if state_name.eq_ignore_ascii_case("Up") {
                        st.get("id").and_then(|id| id.as_u64())
                    } else {
                        None
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    up_stores.sort_unstable();
    if up_stores.len() < 2 {
        return up_stores.len();
    }

    // Freeze PD background hot-region / leader auto-schedulers so bulk import doesn't trigger mid-load snapshot storms.
    let _ = pd_http_json(
        pd_http_ep,
        "POST",
        "/pd/api/v1/config",
        Some(&serde_json::json!({
            "schedule.region-schedule-limit": 0,
            "schedule.hot-region-schedule-limit": 0,
            "schedule.leader-schedule-limit": 0,
            "schedule.max-snapshot-count": 64,
            "schedule.max-pending-peer-count": 128
        })),
    );

    let shard_prefix_hex = hex_encode_upper(format!("{prefix}_s/").as_bytes());
    let sentinel_hex = hex_encode_upper(format!("{prefix}_s/fg/").as_bytes());
    let parse_data_regions = |regs_json: &Value| -> Vec<(String, u64, Vec<u64>, Option<u64>)> {
        let Some(regs) = regs_json.get("regions").and_then(|v| v.as_array()) else {
            return Vec::new();
        };
        let mut out: Vec<(String, u64, Vec<u64>, Option<u64>)> = regs
            .iter()
            .filter_map(|r| {
                let sk = r.get("start_key").and_then(|s| s.as_str())?.to_ascii_uppercase();
                if !sk.starts_with(&shard_prefix_hex) || sk >= sentinel_hex {
                    return None;
                }
                let rid = r.get("id").and_then(|i| i.as_u64())?;
                let peers: Vec<u64> = r
                    .get("peers")
                    .and_then(|p| p.as_array())
                    .map(|pa| {
                        pa.iter()
                            .filter_map(|x| x.get("store_id").and_then(|s| s.as_u64()))
                            .collect()
                    })
                    .unwrap_or_default();
                let leader_store = r
                    .get("leader")
                    .and_then(|l| l.get("store_id"))
                    .and_then(|s| s.as_u64());
                Some((sk, rid, peers, leader_store))
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    };

    // Wait up to 4s for TiKV stores to heartbeat all newly pre-split regions to PD.
    let hb_deadline = Instant::now() + Duration::from_secs(4);
    let mut sharded_regs = loop {
        let Some((200, regs_json)) = pd_http_json(pd_http_ep, "GET", "/pd/api/v1/regions", None) else {
            return up_stores.len();
        };
        let parsed = parse_data_regions(&regs_json);
        if parsed.len() >= expected_regions || Instant::now() >= hb_deadline {
            break parsed;
        }
        thread::sleep(Duration::from_millis(200));
    };

    let n_stores = up_stores.len();
    let deadline = Instant::now() + Duration::from_secs(12);
    loop {
        let total_regs = sharded_regs.len().max(1);
        let mut misplaced = 0usize;
        for (idx, (_sk, rid, cur_peers, leader_store)) in sharded_regs.iter().enumerate() {
            let target_store = up_stores[(idx * n_stores) / total_regs];
            let settled = cur_peers.contains(&target_store)
                && *leader_store == Some(target_store)
                && (cur_peers.len() == 1 || cur_peers.len() <= n_stores);
            if !settled {
                misplaced += 1;
                if cur_peers.len() == 1 {
                    if cur_peers[0] != target_store {
                        let _ = pd_http_json(
                            pd_http_ep,
                            "POST",
                            "/pd/api/v1/operators",
                            Some(&serde_json::json!({
                                "name": "transfer-region",
                                "region_id": rid,
                                "to_store_ids": [target_store],
                                "peer_roles": ["voter"]
                            })),
                        );
                    }
                } else if cur_peers.contains(&target_store) {
                    if *leader_store != Some(target_store) {
                        let _ = pd_http_json(
                            pd_http_ep,
                            "POST",
                            "/pd/api/v1/operators",
                            Some(&serde_json::json!({
                                "name": "transfer-leader",
                                "region_id": rid,
                                "to_store_id": target_store
                            })),
                        );
                    }
                } else {
                    let mut next_peers = cur_peers.clone();
                    if let Some(slot) = next_peers.iter_mut().find(|&&mut s| Some(s) != *leader_store) {
                        *slot = target_store;
                    } else if !next_peers.is_empty() {
                        next_peers[0] = target_store;
                    }
                    let roles = vec!["voter"; next_peers.len()];
                    let _ = pd_http_json(
                        pd_http_ep,
                        "POST",
                        "/pd/api/v1/operators",
                        Some(&serde_json::json!({
                            "name": "transfer-region",
                            "region_id": rid,
                            "to_store_ids": next_peers,
                            "peer_roles": roles
                        })),
                    );
                }
            }
        }
        if misplaced == 0 || Instant::now() >= deadline {
            break;
        }
        thread::sleep(Duration::from_millis(250));
        let Some((200, poll_json)) = pd_http_json(pd_http_ep, "GET", "/pd/api/v1/regions", None) else {
            break;
        };
        sharded_regs = parse_data_regions(&poll_json);
    }

    n_stores
}

fn link_or_copy_entry(src: &Path, dst: &Path) -> Result<(), String> {
    if dst.exists() || dst.symlink_metadata().is_ok() {
        if dst.is_dir() && !dst.symlink_metadata().map(|m| m.file_type().is_symlink()).unwrap_or(false) {
            fs::remove_dir_all(dst).map_err(|e| e.to_string())?;
        } else {
            fs::remove_file(dst).map_err(|e| e.to_string())?;
        }
    }
    #[cfg(unix)]
    {
        let canon = fs::canonicalize(src).map_err(|e| e.to_string())?;
        std::os::unix::fs::symlink(&canon, dst).map_err(|e| e.to_string())
    }
    #[cfg(not(unix))]
    {
        copy_recursive(src, dst)
    }
}

fn copy_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    let meta = fs::metadata(src).map_err(|e| e.to_string())?;
    if meta.is_dir() {
        fs::create_dir_all(dst).map_err(|e| e.to_string())?;
        for entry in fs::read_dir(src).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            copy_recursive(&entry.path(), &dst.join(entry.file_name()))?;
        }
        Ok(())
    } else {
        fs::copy(src, dst).map(|_| ()).map_err(|e| e.to_string())
    }
}

fn materialize_tikvio_index_dir(
    source_dir: &Path,
    output_dir: &Path,
    src_opts: &Options,
    top_params: &[(String, String)],
    pd: &str,
    prefix: &str,
    copy_files_for_spb1: bool,
) -> Result<(), String> {
    fs::create_dir_all(output_dir).map_err(|e| e.to_string())?;
    let head_src = source_dir.join(&src_opts.head_index_folder);
    if !head_src.is_dir() {
        return Err(format!("missing HeadIndex folder '{}'", head_src.display()));
    }
    let head_dst = output_dir.join(&src_opts.head_index_folder);
    if copy_files_for_spb1 {
        copy_recursive(&head_src, &head_dst)?;
    } else {
        link_or_copy_entry(&head_src, &head_dst)?;
    }

    let hid_src = source_dir.join(&src_opts.head_id_file);
    if !hid_src.is_file() {
        return Err(format!("missing HeadVectorIDs file '{}'", hid_src.display()));
    }
    let hid_dst = output_dir.join(&src_opts.head_id_file);
    if copy_files_for_spb1 {
        fs::copy(&hid_src, &hid_dst).map_err(|e| e.to_string())?;
    } else {
        link_or_copy_entry(&hid_src, &hid_dst)?;
    }

    let mut q_rel_name = String::new();
    if !src_opts.quantizer_file_path.is_empty() {
        let q_candidate = Path::new(&src_opts.quantizer_file_path);
        let q_src = if q_candidate.is_file() {
            q_candidate.to_path_buf()
        } else {
            let fname = q_candidate
                .file_name()
                .ok_or_else(|| "invalid QuantizerFilePath".to_string())?;
            source_dir.join(fname)
        };
        if !q_src.is_file() {
            return Err(format!("missing quantizer file '{}'", q_src.display()));
        }
        let fname = q_src.file_name().unwrap().to_string_lossy().into_owned();
        let q_dst = output_dir.join(&fname);
        if copy_files_for_spb1 {
            fs::copy(&q_src, &q_dst).map_err(|e| e.to_string())?;
        } else {
            link_or_copy_entry(&q_src, &q_dst)?;
        }
        q_rel_name = fname;
    }

    let mut tikv_opts = src_opts.clone();
    tikv_opts.index_directory = output_dir.to_string_lossy().into_owned();
    if !q_rel_name.is_empty() {
        tikv_opts.quantizer_file_path = q_rel_name;
    }
    tikv_opts.select_head = false;
    tikv_opts.build_head = false;
    tikv_opts.enable_ssd = true;
    tikv_opts.build_ssd_index = true;
    tikv_opts.storage = Storage::TIKVIO;
    tikv_opts.tikv_pd_addresses = pd.to_string();
    tikv_opts.tikv_key_prefix = prefix.to_string();
    tikv_opts.use_multi_chunk_posting = false;
    tikv_opts.enable_data_compression = false;
    tikv_opts.enable_dict_training = false;
    tikv_opts.distributed_version_map = true;
    tikv_opts.share_db = true;
    tikv_opts.tikv_hash_shard_keys = true;
    tikv_opts.enable_wal = false;
    tikv_opts.recovery = false;
    tikv_opts.persistent_buffer_path.clear();
    tikv_opts.disable_checkpoint = true;
    tikv_opts.update = true;
    tikv_opts.in_place = false;

    let mut ini_buf = Vec::with_capacity(2048);
    let m_src = source_dir.join("metadata.bin");
    let mi_src = source_dir.join("metadataIndex.bin");
    if m_src.is_file() && mi_src.is_file() {
        let m_dst = output_dir.join("metadata.bin");
        let mi_dst = output_dir.join("metadataIndex.bin");
        if copy_files_for_spb1 {
            fs::copy(&m_src, &m_dst).map_err(|e| e.to_string())?;
            fs::copy(&mi_src, &mi_dst).map_err(|e| e.to_string())?;
        } else {
            link_or_copy_entry(&m_src, &m_dst)?;
            link_or_copy_entry(&mi_src, &mi_dst)?;
        }
        ini_buf.extend_from_slice(
            b"[MetaData]\nMetaDataFilePath=metadata.bin\nMetaDataIndexPath=metadataIndex.bin\n\n",
        );
    }
    tikv_opts
        .save_config(&mut ini_buf, top_params)
        .map_err(|e| format!("save_config failed: {e:?}"))?;
    fs::write(output_dir.join("indexloader.ini"), ini_buf).map_err(|e| e.to_string())?;
    Ok(())
}

#[inline]
fn owner_shard_for_key(key: SizeType, num_shards: usize) -> usize {
    ((tikv_shard_bucket(key) as usize) * num_shards) / 256
}

pub fn run_import_fileio(cfg: ImportFileioConfig) -> Result<ImportFileioReport, String> {
    if cfg.num_shards == 0 || cfg.num_shards > 256 || cfg.shard >= cfg.num_shards {
        return Err(format!(
            "Invalid shard={}/num_shards={} (expected 0 <= shard < num_shards <= 256)",
            cfg.shard, cfg.num_shards
        ));
    }
    if cfg.pre_split_regions == 1
        || cfg.pre_split_regions > 256
        || (cfg.pre_split_regions != 0 && !cfg.pre_split_regions.is_power_of_two())
    {
        return Err("--pre-split-regions must be 0 or a power of two in 2..=256".into());
    }
    let t0 = Instant::now();

    let ini_path = cfg.source_dir.join("indexloader.ini");
    let mut ini = IniReader::new();
    ini.load_ini_file(&ini_path)
        .map_err(|e| format!("Failed loading '{}': {e:?}", ini_path.display()))?;
    if ini.get_parameter("Index", "IndexAlgoType", IndexAlgoType::Undefined) != IndexAlgoType::SPANN
    {
        return Err(format!("'{}' is not a SPANN index", ini_path.display()));
    }
    let mut opts = Options::default();
    opts.load_from_ini(&ini)
        .map_err(|e| format!("Failed parsing Options from '{}': {e:?}", ini_path.display()))?;
    if opts.vector_size <= 0 || opts.dim <= 0 {
        return Err("Source indexloader.ini must specify positive VectorSize and Dim".into());
    }

    let vec_data_bytes = if !opts.quantizer_file_path.is_empty() {
        let q_cand = Path::new(&opts.quantizer_file_path);
        let q_path = if q_cand.is_file() {
            q_cand.to_path_buf()
        } else {
            cfg.source_dir.join(
                q_cand
                    .file_name()
                    .ok_or_else(|| "Invalid QuantizerFilePath".to_string())?,
            )
        };
        let q = load_quantizer_from_file(&q_path)
            .map_err(|e| format!("Failed loading quantizer '{}': {e:?}", q_path.display()))?
            .ok_or_else(|| format!("Empty quantizer in '{}'", q_path.display()))?;
        q.num_subvectors().max(1) as usize
    } else {
        (opts.dim as usize) * value_type_bytes(opts.value_type)?
    };
    let elem_bytes = META_BYTES + vec_data_bytes;
    let num_layers = opts.layers.max(1) as usize;
    let worker_threads = cfg.threads.max(1);
    let tikv = Arc::new(
        TikvIo::from_config(TikvIoConfig {
            pd_addresses: cfg.pd.clone(),
            key_prefix: cfg.prefix.clone(),
            use_multi_chunk_posting: false,
            channels_per_store: 32,
            worker_threads: Some(worker_threads.clamp(4, 32)),
            max_retries: 16,
            ..TikvIoConfig::default()
        })
        .map_err(|e| format!("TikvIo connect failed for pd='{}': {e:?}", cfg.pd))?,
    );

    let mut balanced_stores = 0usize;
    if cfg.shard == 0 && cfg.pre_split_regions >= 2 {
        let pd_http_ep = cfg
            .pd_http
            .clone()
            .unwrap_or_else(|| cfg.pd.split(',').next().unwrap_or(&cfg.pd).to_string());
        tikv.split_sharded_regions(cfg.pre_split_regions, Duration::from_secs(60))
            .map_err(|e| format!("split_sharded_regions({}) failed: {e:?}", cfg.pre_split_regions))?;
        if cfg.balance_stores {
            balanced_stores =
                try_balance_presplit_regions_via_pd(&pd_http_ep, &cfg.prefix, cfg.pre_split_regions);
        }
    }

    let num_region_groups = if cfg.pre_split_regions >= 2 {
        cfg.pre_split_regions
    } else {
        64
    };
    let bucket_div = 256 / num_region_groups;

    let done_postings = Arc::new(AtomicU64::new(0));
    let done_bytes = Arc::new(AtomicU64::new(0));
    let done_elems = Arc::new(AtomicU64::new(0));
    let mut total_rows_all = 0usize;
    let mut synced_nondefault_versions = 0usize;
    let mut verified_postings = 0usize;
    const CHUNK_ROWS: usize = 4096;

    let enable_crc = opts.checksum_check;
    let enable_comp = opts.enable_data_compression;
    let use_dict = opts.enable_dict_training;

    let layers_cap = (num_layers as i64).max(1);
    let max_id_safe = (opts.max_id.max(1) as i64).min((SizeType::MAX as i64) / layers_cap);

    let mut explicit_by_layer: Vec<HashMap<SizeType, u8>> = Vec::with_capacity(num_layers);
    for layer in 0..num_layers {
        let del_path = cfg.source_dir.join(format!("{}_{layer}", opts.delete_id_file));
        explicit_by_layer.push(scan_nondefault_local_versions(
            &del_path,
            layer,
            opts.vector_size,
        )?);
    }
    let explicit_by_layer = Arc::new(explicit_by_layer);

    let file_layers = if opts.share_db { 1 } else { num_layers };
    for file_layer in 0..file_layers {
        let mapping_stem = format!("{}_{file_layer}", opts.ssd_mapping_file);
        let map_path = cfg.source_dir.join(&mapping_stem);
        let post_path = cfg.source_dir.join(format!("{mapping_stem}_postings"));
        let map_file = Arc::new(
            File::open(&map_path)
                .map_err(|e| format!("Failed opening '{}': {e}", map_path.display()))?,
        );
        let post_file = Arc::new(
            File::open(&post_path)
                .map_err(|e| format!("Failed opening '{}': {e}", post_path.display()))?,
        );

        let mut top_hdr = [0u8; 8];
        read_exact_positioned(&map_file, &mut top_hdr, 0)?;
        let total_rows = i32::from_le_bytes(top_hdr[0..4].try_into().unwrap()).max(0) as usize;
        let cols = i32::from_le_bytes(top_hdr[4..8].try_into().unwrap()).max(0) as usize;
        if cols < 2 {
            return Err(format!("Invalid {mapping_stem} cols={cols}"));
        }
        total_rows_all += total_rows;

        let compressor_opt: Option<Arc<Compressor>> = if enable_comp {
            let comp = Compressor::new(opts.zstd_compress_level, 4096);
            if use_dict {
                let dict_path = cfg.source_dir.join(format!("{mapping_stem}_dict"));
                let dict_bytes = fs::read(&dict_path)
                    .map_err(|e| format!("Failed reading dictionary '{}': {e}", dict_path.display()))?;
                comp.set_dict_buffer(&dict_bytes)
                    .map_err(|e| format!("Failed loading zstd dict: {e:?}"))?;
            }
            Some(Arc::new(comp))
        } else {
            None
        };

        let src_share_db = opts.share_db;
        let next_chunk = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::with_capacity(worker_threads);
        for _ in 0..worker_threads {
            let mf = Arc::clone(&map_file);
            let pf = Arc::clone(&post_file);
            let kv = Arc::clone(&tikv);
            let nc = Arc::clone(&next_chunk);
            let dp = Arc::clone(&done_postings);
            let db = Arc::clone(&done_bytes);
            let de = Arc::clone(&done_elems);
            let comp_c = compressor_opt.clone();
            let exp_all = Arc::clone(&explicit_by_layer);
            let shard = cfg.shard;
            let num_shards = cfg.num_shards;

            handles.push(thread::spawn(move || -> Result<(), String> {
                let mut bk_keys: Vec<Vec<String>> =
                    (0..num_region_groups).map(|_| Vec::with_capacity(256)).collect();
                let mut bk_vals: Vec<Vec<Vec<u8>>> =
                    (0..num_region_groups).map(|_| Vec::with_capacity(256)).collect();
                let mut bk_bytes: Vec<usize> = vec![0; num_region_groups];

                loop {
                    let start = nc.fetch_add(CHUNK_ROWS, Ordering::Relaxed);
                    if start >= total_rows {
                        break;
                    }
                    let end = (start + CHUNK_ROWS).min(total_rows);
                    let mut local_p = 0u64;
                    let mut local_b = 0u64;
                    let mut local_e = 0u64;

                    for row in start..end {
                        let row_bytes = cols * 8;
                        let mut key_buf = [0u8; 8];
                        read_exact_positioned(&mf, &mut key_buf, 8 + (row as u64) * (row_bytes as u64))?;
                        let key_i64 = i64::from_le_bytes(key_buf);
                        if key_i64 < 0 {
                            continue;
                        }
                        let raw_key = key_i64 as SizeType;
                        let (logical_layer, target_db_key) = if src_share_db {
                            let l = ((raw_key as i64) / max_id_safe) as usize;
                            if l >= num_layers {
                                continue;
                            }
                            (l, raw_key)
                        } else {
                            let tk = ((max_id_safe * (file_layer as i64)) + (raw_key as i64)) as SizeType;
                            (file_layer, tk)
                        };

                        if num_shards > 1 && owner_shard_for_key(target_db_key, num_shards) != shard {
                            continue;
                        }
                        let region_idx = (tikv_shard_bucket(target_db_key) as usize) / bucket_div;
                        let Some((_, mut val)) = read_raw_posting_from_files(
                            &mf,
                            &pf,
                            cols,
                            row,
                            enable_crc,
                            enable_comp,
                            use_dict,
                            comp_c.as_deref(),
                        )?
                        else {
                            continue;
                        };
                        let kept = normalize_posting_versions(
                            &mut val,
                            elem_bytes,
                            logical_layer,
                            &exp_all[logical_layer],
                        )?;
                        val.truncate(kept * elem_bytes);
                        let vlen = val.len();
                        local_p += 1;
                        local_b += vlen as u64;
                        local_e += kept as u64;

                        let skey = fenced_posting_sharded_key(logical_layer, target_db_key);
                        let fval = encode_fenced_live_posting(&val);
                        bk_keys[region_idx].push(skey);
                        bk_vals[region_idx].push(fval);
                        bk_bytes[region_idx] += vlen;

                        if bk_bytes[region_idx] >= 1024 * 1024 || bk_keys[region_idx].len() >= 256 {
                            flush_kv_batch(&kv, &mut bk_keys[region_idx], &mut bk_vals[region_idx])?;
                            bk_bytes[region_idx] = 0;
                        }
                    }

                    dp.fetch_add(local_p, Ordering::Relaxed);
                    db.fetch_add(local_b, Ordering::Relaxed);
                    de.fetch_add(local_e, Ordering::Relaxed);
                }

                for r in 0..num_region_groups {
                    if !bk_keys[r].is_empty() {
                        flush_kv_batch(&kv, &mut bk_keys[r], &mut bk_vals[r])?;
                        bk_bytes[r] = 0;
                    }
                }
                Ok(())
            }));
        }

        for h in handles {
            h.join()
                .map_err(|_| "import-fileio worker thread panicked".to_string())??;
        }

        if cfg.verify_samples > 0 && total_rows > 0 {
            let step = (total_rows / cfg.verify_samples.max(1)).max(1);
            for row in (0..total_rows).step_by(step) {
                let Some((raw_key, mut expected)) = read_raw_posting_from_files(
                    &map_file,
                    &post_file,
                    cols,
                    row,
                    enable_crc,
                    enable_comp,
                    use_dict,
                    compressor_opt.as_deref(),
                )?
                else {
                    continue;
                };
                let (logical_layer, target_db_key) = if src_share_db {
                    let l = ((raw_key as i64) / max_id_safe) as usize;
                    if l >= num_layers {
                        continue;
                    }
                    (l, raw_key)
                } else {
                    let tk = ((max_id_safe * (file_layer as i64)) + (raw_key as i64)) as SizeType;
                    (file_layer, tk)
                };
                if cfg.num_shards > 1 && owner_shard_for_key(target_db_key, cfg.num_shards) != cfg.shard {
                    continue;
                }
                let kept = normalize_posting_versions(
                    &mut expected,
                    elem_bytes,
                    logical_layer,
                    &explicit_by_layer[logical_layer],
                )?;
                expected.truncate(kept * elem_bytes);
                let skey = fenced_posting_sharded_key(logical_layer, target_db_key);
                let got = tikv
                    .get_str(&skey, Duration::from_secs(30))
                    .map_err(|e| format!("verify get_str({skey}) failed: {e:?}"))?
                    .ok_or_else(|| format!("missing imported posting key '{skey}'"))?;
                if got.len() < 17 || got[0] != 1 {
                    return Err(format!("invalid fenced LIVE header on '{skey}'"));
                }
                if &got[17..] != expected.as_slice() {
                    return Err(format!("payload byte mismatch on '{skey}'"));
                }
                verified_postings += 1;
            }
        }
    }

    if cfg.shard == 0 {
        let timeout = Duration::from_secs(30);
        let vec_sz = opts.vector_size;
        for layer in 0..num_layers {
            tikv.put_str(&unified_posting_mode_key(layer), UNIFIED_SHARDED_V1, timeout)
                .map_err(|e| format!("Failed writing unified_posting_mode_key({layer}): {e:?}"))?;
            tikv.put_str(&format!("vi:{layer}"), &vec_sz.to_le_bytes(), timeout)
                .map_err(|e| format!("Failed writing vi:{layer}: {e:?}"))?;
            tikv.put_str(&format!("vc:{layer}"), &vec_sz.to_le_bytes(), timeout)
                .map_err(|e| format!("Failed writing vc:{layer}: {e:?}"))?;
            tikv.put_str(&format!("vm:{layer}"), &(vec_sz - 1).to_le_bytes(), timeout)
                .map_err(|e| format!("Failed writing vm:{layer}: {e:?}"))?;

            let exp_map = &explicit_by_layer[layer];
            if !exp_map.is_empty() {
                let tvm = TikvVersionMap::with_sharding(
                    Arc::clone(&tikv) as Arc<dyn KeyValueIO>,
                    layer as i32,
                    true,
                );
                let mut pairs: Vec<(String, Vec<u8>)> = exp_map
                    .iter()
                    .map(|(&vid, &ver)| (tvm.version_key(vid), vec![ver]))
                    .collect();
                pairs.sort_by(|a, b| a.0.cmp(&b.0));
                for chunk in pairs.chunks(2048) {
                    let mut ks: Vec<String> = chunk.iter().map(|(k, _)| k.clone()).collect();
                    let mut vs: Vec<Vec<u8>> = chunk.iter().map(|(_, v)| v.clone()).collect();
                    flush_kv_batch(&tikv, &mut ks, &mut vs)?;
                }
                synced_nondefault_versions += exp_map.len();
            }
        }
    }
    let total_rows = total_rows_all;

    let top_params: Vec<(String, String)> = ini
        .get_parameters("BuildHead")
        .into_iter()
        .filter(|(k, _)| !k.eq_ignore_ascii_case("isExecute"))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();

    if let Some(ref out_dir) = cfg.output_dir {
        materialize_tikvio_index_dir(
            &cfg.source_dir,
            out_dir,
            &opts,
            &top_params,
            &cfg.pd,
            &cfg.prefix,
            cfg.publish_spb1_shards > 0,
        )?;
    }

    let mut published_spb1 = false;
    if cfg.shard == 0 && cfg.publish_spb1_shards > 0 {
        let mut temp_spb1_dir: Option<PathBuf> = None;
        let spb1_dir = match cfg.output_dir {
            Some(ref d) => d.clone(),
            None => {
                let tmp = std::env::temp_dir().join(format!(
                    "sptag_import_spb1_{}_{:016x}",
                    std::process::id(),
                    rand::random::<u64>()
                ));
                materialize_tikvio_index_dir(
                    &cfg.source_dir,
                    &tmp,
                    &opts,
                    &top_params,
                    &cfg.pd,
                    &cfg.prefix,
                    true,
                )?;
                temp_spb1_dir = Some(tmp.clone());
                tmp
            }
        };
        let ok = match opts.value_type {
            VectorValueType::Float => {
                publish_distributed_base::<f32>(&spb1_dir, &cfg.pd, &cfg.prefix, cfg.publish_spb1_shards)
            }
            VectorValueType::Int8 => {
                publish_distributed_base::<i8>(&spb1_dir, &cfg.pd, &cfg.prefix, cfg.publish_spb1_shards)
            }
            VectorValueType::UInt8 => {
                publish_distributed_base::<u8>(&spb1_dir, &cfg.pd, &cfg.prefix, cfg.publish_spb1_shards)
            }
            VectorValueType::Int16 => {
                publish_distributed_base::<i16>(&spb1_dir, &cfg.pd, &cfg.prefix, cfg.publish_spb1_shards)
            }
            VectorValueType::Undefined => false,
        };
        if let Some(tmp) = temp_spb1_dir {
            let _ = fs::remove_dir_all(tmp);
        }
        if !ok {
            return Err(format!(
                "publish_distributed_base (SPB1) failed for prefix='{}', shards={}",
                cfg.prefix, cfg.publish_spb1_shards
            ));
        }
        published_spb1 = true;
    }

    Ok(ImportFileioReport {
        status: "ok",
        action: "import-fileio",
        prefix: cfg.prefix,
        shard: cfg.shard,
        num_shards: cfg.num_shards,
        total_mapping_rows: total_rows,
        imported_postings: done_postings.load(Ordering::Relaxed),
        imported_elements: done_elems.load(Ordering::Relaxed),
        imported_bytes: done_bytes.load(Ordering::Relaxed),
        pre_split_regions: cfg.pre_split_regions,
        balanced_stores,
        synced_nondefault_versions,
        verified_postings,
        published_spb1,
        elapsed_sec: (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
    })
}
