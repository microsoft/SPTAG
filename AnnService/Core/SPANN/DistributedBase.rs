//! Pure-Rust port of `AnnService/src/Core/SPANN/DistributedBase.inc` (`SPB1` manifest &
//! 256 KB SHA-256 paged blob store in TiKV `hs/base/v1/*`), enabling 100% stateless
//! empty-disk worker Pod/VM provisioning directly from TiKV RawKV.
//!
//! Wire & Key Layout (1:1 compatible with C++ `DistributedBase.inc`):
//! - Root manifest key: `hs/base/v1/root`
//! - Blob page key:     `hs/base/v1/blob/<sha256_hex>/<page_idx>` (256 KiB pages)
//! - Manifest format:
//!   ```text
//!   <64-char sha256_hex(body)>\n
//!   SPB1 <prefix> <shards> <initial_count> <file_count>\n
//!   <rel_path_0> <byte_len_0> <sha256_hex_0>\n
//!   ...
//!   ```

use crate::Core::SPANN::Distributed::HeadSyncLog;
use crate::Core::SPANN::{Options, SpannIndex, TikvIo, TikvIoConfig};
use crate::Core::{
    IndexAlgoType, IniReader, KeyValueIO, SizeType, Storage, VectorElement, VectorIndex,
};
use sha2::{Digest as _, Sha256};
use std::fs;
use std::path::{Component, Path};
use std::sync::Arc;
use std::time::Duration;

const ROOT_KEY: &str = "hs/base/v1/root";
const PAGE_BYTES: usize = 256 * 1024;
const BASE_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_BLOB_BYTES: u64 = 16 * 1024 * 1024 * 1024;

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn is_valid_identity(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 255
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-'))
}

fn is_safe_rel_filename(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let p = Path::new(name);
    if p.is_absolute() {
        return false;
    }
    for comp in p.components() {
        match comp {
            Component::Normal(os) => {
                let Some(s) = os.to_str() else {
                    return false;
                };
                if !is_valid_identity(s) || s == "." || s == ".." {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

fn page_key(hash: &str, page_idx: usize) -> String {
    format!("hs/base/v1/blob/{hash}/{page_idx}")
}

fn read_layer_version_metadata(db: &dyn KeyValueIO, layer: usize) -> Option<SizeType> {
    let get_sz = |key: &str| -> Option<SizeType> {
        let raw = db.get_str(key, BASE_TIMEOUT).ok()??;
        if raw.len() != std::mem::size_of::<SizeType>() {
            return None;
        }
        let mut b = [0u8; std::mem::size_of::<SizeType>()];
        b.copy_from_slice(&raw);
        Some(SizeType::from_le_bytes(b))
    };
    let initial = get_sz(&format!("vi:{layer}"))?;
    let count = get_sz(&format!("vc:{layer}"))?;
    let max_id = get_sz(&format!("vm:{layer}"))?;
    if layer == 0 {
        (initial > 0 && count >= initial && max_id >= initial - 1).then_some(initial)
    } else {
        (initial >= 0 && count >= initial && max_id >= initial - 1).then_some(initial)
    }
}

fn read_version_metadata(db: &dyn KeyValueIO) -> Option<SizeType> {
    read_layer_version_metadata(db, 0)
}

fn connect_layer_tikv(pd: &str, prefix: &str, layer: usize, share_db: bool) -> Option<Arc<TikvIo>> {
    let key_prefix = if share_db {
        prefix.to_string()
    } else {
        format!("{prefix}_{layer}")
    };
    let io = TikvIo::from_config(TikvIoConfig {
        pd_addresses: pd.to_string(),
        key_prefix,
        use_multi_chunk_posting: false,
        ..TikvIoConfig::default()
    })
    .ok()?;
    (io.available() && read_layer_version_metadata(&io, layer).is_some()).then(|| Arc::new(io))
}

fn connect_base_tikv(pd: &str, prefix: &str) -> Option<Arc<TikvIo>> {
    // Match `SharedIndexState::prepare_db` prefix convention (`{prefix}_0` when `share_db = false`,
    // or `{prefix}` when `share_db = true`; probe `vi:0` on both so C++ and Rust configs both work).
    for candidate_prefix in [prefix.to_string(), format!("{prefix}_0")] {
        let Ok(io) = TikvIo::from_config(TikvIoConfig {
            pd_addresses: pd.to_string(),
            key_prefix: candidate_prefix,
            use_multi_chunk_posting: false,
            ..TikvIoConfig::default()
        }) else {
            continue;
        };
        if io.available() && read_version_metadata(&io).is_some() {
            return Some(Arc::new(io));
        }
    }
    None
}

fn head_index_files(folder: &Path, head_folder: &str) -> Option<Vec<String>> {
    let hdir = folder.join(head_folder);
    let mut ini = IniReader::new();
    ini.load_ini_file(&hdir.join("indexloader.ini")).ok()?;
    let algo = ini.get_parameter("Index", "IndexAlgoType", IndexAlgoType::Undefined);
    let mut files = vec![format!("{head_folder}/indexloader.ini")];
    let vec_f = ini.get_parameter("Index", "VectorFilePath", "vectors.bin".to_string());
    let tree_f = match algo {
        IndexAlgoType::BKT => ini.get_parameter("Index", "TreeFilePath", "tree.bin".to_string()),
        IndexAlgoType::KDT => ini.get_parameter("Index", "TreeFilePath", "tree.bin".to_string()),
        _ => return None,
    };
    let graph_f = ini.get_parameter("Index", "GraphFilePath", "graph.bin".to_string());
    let del_f = ini.get_parameter(
        "Index",
        "DeleteVectorFilePath",
        "deletevectors.bin".to_string(),
    );

    for f in [vec_f, tree_f, graph_f, del_f] {
        let rel = format!("{head_folder}/{f}");
        if folder.join(&rel).is_file() {
            files.push(rel);
        }
    }
    Some(files)
}

fn validate_ini_schema<T: VectorElement>(
    ini_text: &str,
    expected_prefix: &str,
) -> Option<Options> {
    if ini_text.is_empty() || ini_text.len() > 1024 * 1024 {
        return None;
    }
    let mut ini = IniReader::new();
    ini.load_ini_str(ini_text).ok()?;
    if ini.get_parameter("Index", "IndexAlgoType", IndexAlgoType::Undefined)
        != IndexAlgoType::SPANN
    {
        return None;
    }
    let mut opts = Options::default();
    opts.load_from_ini(&ini).ok()?;
    if opts.value_type != T::VALUE_TYPE
        || opts.storage != Storage::TIKVIO
        || opts.tikv_key_prefix != expected_prefix
        || !(1..=8).contains(&opts.layers)
        || !opts.distributed_version_map
        || opts.enable_wal
        || opts.recovery
        || opts.dim <= 0
    {
        return None;
    }
    Some(opts)
}

pub fn publish_distributed_base<T: VectorElement>(
    dir: &Path,
    pd: &str,
    prefix: &str,
    shards: i32,
) -> bool {
    if pd.trim().is_empty() || !is_valid_identity(prefix) || !(1..=65536).contains(&shards) {
        return false;
    }
    let Ok(folder) = fs::canonicalize(dir) else {
        return false;
    };
    let Ok(ini_bytes) = fs::read(folder.join("indexloader.ini")) else {
        return false;
    };
    let Ok(ini_text) = std::str::from_utf8(&ini_bytes) else {
        return false;
    };
    let Some(opts) = validate_ini_schema::<T>(ini_text, prefix) else {
        return false;
    };

    let Some(db) = connect_base_tikv(pd, prefix) else {
        return false;
    };
    let Some(initial) = read_version_metadata(db.as_ref()) else {
        return false;
    };
    let num_layers = opts.layers.max(1) as usize;
    for l in 1..num_layers {
        if connect_layer_tikv(pd, prefix, l, opts.share_db).is_none() {
            return false;
        }
    }
    let Some(top_db) = (if num_layers == 1 || opts.share_db {
        Some(Arc::clone(&db))
    } else {
        connect_layer_tikv(pd, prefix, num_layers - 1, false)
    }) else {
        return false;
    };

    let mut files = vec!["indexloader.ini".to_string()];
    let Some(head_files) = head_index_files(&folder, &opts.head_index_folder) else {
        return false;
    };
    files.extend(head_files);
    files.push(opts.head_id_file.clone());
    if !opts.quantizer_file_path.is_empty() {
        if let Some(qname) = Path::new(&opts.quantizer_file_path)
            .file_name()
            .and_then(|s| s.to_str())
        {
            if folder.join(qname).is_file() {
                files.push(qname.to_string());
            }
        }
    }

    let mut body = format!(
        "SPB1 {} {} {} {}\n",
        prefix,
        shards,
        initial,
        files.len()
    );

    for rel in &files {
        if !is_safe_rel_filename(rel) {
            return false;
        }
        let fpath = folder.join(rel);
        let Ok(canon_f) = fs::canonicalize(&fpath) else {
            return false;
        };
        if !canon_f.starts_with(&folder) {
            return false;
        }
        let Ok(data) = fs::read(&canon_f) else {
            return false;
        };
        if data.is_empty() || (data.len() as u64) > MAX_BLOB_BYTES {
            return false;
        }
        let hash = sha256_hex(&data);
        let mut pos = 0usize;
        while pos < data.len() {
            let end = (pos + PAGE_BYTES).min(data.len());
            if db
                .put_str(
                    &page_key(&hash, pos / PAGE_BYTES),
                    &data[pos..end],
                    BASE_TIMEOUT,
                )
                .is_err()
            {
                return false;
            }
            pos = end;
        }
        body.push_str(&format!("{} {} {}\n", rel, data.len(), hash));
    }

    // Ensure HeadSync shards are quiescent (`hs/v/<s>` absent) before initial base publication.
    for s in 0..shards {
        match top_db.get_str(&format!("hs/v/{s}"), BASE_TIMEOUT) {
            Ok(None) => {}
            _ => return false,
        }
    }

    let manifest = format!("{}\n{}", sha256_hex(body.as_bytes()), body);
    match db.compare_and_swap(ROOT_KEY, manifest.as_bytes(), true, &[], BASE_TIMEOUT) {
        Ok(cas) => cas.swapped || cas.actual_value == manifest.as_bytes(),
        Err(_) => false,
    }
}

pub fn open_distributed_base<T: VectorElement>(
    local_root: &Path,
    pd: &str,
    prefix: &str,
) -> Option<Arc<SpannIndex<T>>> {
    if local_root.as_os_str().is_empty() || pd.trim().is_empty() || !is_valid_identity(prefix) {
        return None;
    }
    let db = connect_base_tikv(pd, prefix)?;
    let raw = db.get_str(ROOT_KEY, BASE_TIMEOUT).ok()??;
    if raw.len() < 66 || raw.len() > 65536 || raw[64] != b'\n' {
        return None;
    }
    let recorded_digest = std::str::from_utf8(&raw[..64]).ok()?;
    let body_bytes = &raw[65..];
    if sha256_hex(body_bytes) != recorded_digest {
        return None;
    }

    let body_str = std::str::from_utf8(body_bytes).ok()?;
    let mut lines = body_str.lines();
    let header_line = lines.next()?;
    let mut hdr_it = header_line.split_ascii_whitespace();
    let magic = hdr_it.next()?;
    let manifest_prefix = hdr_it.next()?;
    let shards: i32 = hdr_it.next()?.parse().ok()?;
    let initial: SizeType = hdr_it.next()?.parse().ok()?;
    let file_count: usize = hdr_it.next()?.parse().ok()?;
    if magic != "SPB1"
        || manifest_prefix != prefix
        || !(1..=65536).contains(&shards)
        || !(3..=128).contains(&file_count)
    {
        return None;
    }
    let observed = read_version_metadata(db.as_ref())?;
    if observed != initial {
        return None;
    }

    fs::create_dir_all(local_root).ok()?;
    let cold_staging = local_root.join("cold_base");
    fs::create_dir_all(&cold_staging).ok()?;

    for i in 0..file_count {
        let line = lines.next()?;
        let mut parts = line.split_ascii_whitespace();
        let rel = parts.next()?;
        let byte_len: u64 = parts.next()?.parse().ok()?;
        let hash = parts.next()?;
        if !is_safe_rel_filename(rel)
            || byte_len == 0
            || byte_len > MAX_BLOB_BYTES
            || (i == 0 && ( rel != "indexloader.ini" || byte_len > 1024 * 1024 ))
            || hash.len() != 64
            || !hash.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            return None;
        }

        let mut blob = Vec::with_capacity(byte_len as usize);
        let mut pos = 0u64;
        let mut page_no = 0usize;
        while pos < byte_len {
            let expected_page = (PAGE_BYTES as u64).min(byte_len - pos) as usize;
            let page = db.get_str(&page_key(hash, page_no), BASE_TIMEOUT).ok()??;
            if page.len() != expected_page {
                return None;
            }
            blob.extend_from_slice(&page);
            pos += expected_page as u64;
            page_no += 1;
        }
        if sha256_hex(&blob) != hash {
            return None;
        }
        if i == 0 {
            let ini_str = std::str::from_utf8(&blob).ok()?;
            validate_ini_schema::<T>(ini_str, prefix)?;
        }

        let out_file = cold_staging.join(rel);
        if let Some(parent) = out_file.parent() {
            fs::create_dir_all(parent).ok()?;
        }
        fs::write(&out_file, &blob).ok()?;
    }

    if lines.any(|l| !l.trim().is_empty()) {
        return None;
    }

    let pb_dir = local_root.join("pb");
    fs::create_dir_all(&pb_dir).ok()?;

    let idx = Arc::new(SpannIndex::<T>::new());
    idx.shared_state().head_gen.lock().distributed_base_digest = recorded_digest.to_string();
    idx.update_options(|o| {
        o.persistent_buffer_path = pb_dir.to_string_lossy().into_owned();
        o.tikv_pd_addresses = pd.to_string();
        o.recovery = true;
    });
    // Rewrite `TiKVPDAddresses` in staged `indexloader.ini` so `load_from_folder` connects to `pd`!
    {
        let staged_ini_path = cold_staging.join("indexloader.ini");
        let mut ini = IniReader::new();
        ini.load_ini_file(&staged_ini_path).ok()?;
        ini.set_parameter("BuildSSDIndex", "TiKVPDAddresses", pd);
        let mut buf = Vec::new();
        let mut opts = Options::default();
        opts.load_from_ini(&ini).ok()?;
        let mut top_params = Vec::new();
        for (k, v) in ini.get_parameters("BuildHead") {
            if !k.eq_ignore_ascii_case("isExecute") {
                top_params.push((k.to_string(), v.to_string()));
            }
        }
        opts.save_config(&mut buf, &top_params).ok()?;
        fs::write(&staged_ini_path, buf).ok()?;
    }

    idx.load_from_folder(&cold_staging).ok()?;
    if idx.get_num_samples() < initial {
        return None;
    }

    // If no sealed `headsync/CURRENT` existed yet in `pb_dir`, materialize the initial sealed
    // generation from `HeadSyncLog::read_base_cut` (1:1 with `DistributedBase.inc:174-184`)!
    let has_active_gen = idx.shared_state().head_gen.lock().active_dir.is_some();
    if !has_active_gen {
        let num_layers = idx.shared_state().options.read().layers.max(1) as usize;
        let share_db = idx.shared_state().options.read().share_db;
        let top_db: Arc<dyn KeyValueIO> = if num_layers == 1 || share_db {
            db as Arc<dyn KeyValueIO>
        } else {
            connect_layer_tikv(pd, prefix, num_layers - 1, false)? as Arc<dyn KeyValueIO>
        };
        let log = HeadSyncLog::new(top_db, 0, 5000);
        let (cut, entries) = log.read_base_cut(shards)?;
        let latest = cut.values().copied().max().unwrap_or(0);
        if !crate::Core::SPANN::iextra_searcher::SpannParentOps::install_head_snapshot(
            idx.shared_state().as_ref(),
            &entries,
            &cut,
            latest,
            false,
        ) {
            return None;
        }
    }

    {
        let hg = idx.shared_state().head_gen.lock();
        // A scale-out can add logical shards after this base was sealed.
        for s in 0..shards {
            if !hg.loaded_cut.contains_key(&s) {
                return None;
            }
        }
    }
    Some(idx)
}
