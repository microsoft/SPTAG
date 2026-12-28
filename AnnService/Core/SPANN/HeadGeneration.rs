//! Crash-atomic sealed local HeadSync generation & redo log (`HeadGeneration`),
//! ported from `AnnService/src/Core/SPANN/HeadGeneration.inc`.
//!
//! Covers fault boundaries `H3`, `H4`, and `H6`:
//! - Pairs every local in-memory head index (`BKT` / `KDT`) + `head.ids` mapping
//!   with its exact per-shard `HeadSyncCursors` cut (`cut` + CRC32 `seal`),
//!   published atomically via `CURRENT` rename (`gen-<id>.next` -> `CURRENT`).
//! - Appends fast redo suffix files (`redo-1`, `redo-2`, ... via `suffix.pending`
//!   atomic rename) as contiguous `HeadSyncLog` entries are applied.
//! - Prevents cursor-ahead-of-heads mismatch (`H3` / `H6`): if a checkpoint or
//!   snapshot install is interrupted mid-write, `CURRENT` still points to the
//!   previous sealed generation (or none, falling back to cold index + log replay).

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use crate::Core::Graph::load_index_from_folder as load_mem_index_from_folder;
use crate::Core::SPANN::Distributed::{
    HeadSyncCursors, HeadSyncEntry, HeadSyncLog, HeadSyncOp, VersionedHeadSyncEntry,
};
use crate::Core::SPANN::Options;
use crate::Core::{
    Dataset, DimensionType, ErrorCode, IQuantizer, SizeType, SptagResult, Storage, VectorIndex,
    VectorValueType,
};
use dashmap::DashMap;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

static GEN_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Default, Clone)]
pub struct HeadGenTracker {
    pub active_dir: Option<PathBuf>,
    pub checkpoint_only: bool,
    pub loaded_cut: HeadSyncCursors,
    pub redo_seq: u64,
    pub distributed_base_digest: String,
}

fn file_seal(path: &Path) -> Option<String> {
    let meta = fs::metadata(path).ok()?;
    let mut f = BufReader::new(File::open(path).ok()?);
    let mut hasher = crc32fast::Hasher::new();
    let mut buf = [0u8; 32768];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(format!("{}:{}", meta.len(), hasher.finalize()))
}

fn collect_relative_files(base: &Path, dir: &Path, out: &mut BTreeMap<String, String>) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for e in entries {
        let Ok(e) = e else {
            return false;
        };
        let Ok(ft) = e.file_type() else {
            return false;
        };
        if ft.is_symlink() {
            return false;
        }
        let p = e.path();
        if ft.is_dir() {
            if !collect_relative_files(base, &p, out) {
                return false;
            }
        } else if ft.is_file() {
            let Ok(rel) = p.strip_prefix(base) else {
                return false;
            };
            let name = rel.to_string_lossy().replace('\\', "/");
            if name != "seal" && name != "suffix.pending" && !name.starts_with("redo-") {
                let Some(seal) = file_seal(&p) else {
                    return false;
                };
                out.insert(name, seal);
            }
        }
    }
    true
}

pub fn compute_generation_seal(dir: &Path) -> Option<String> {
    let mut files = BTreeMap::new();
    if !collect_relative_files(dir, dir, &mut files) {
        return None;
    }
    let mut out = String::new();
    for (k, v) in files {
        out.push_str(&k);
        out.push(' ');
        out.push_str(&v);
        out.push('\n');
    }
    Some(out)
}

fn project_entry_on_staged(
    top: &Arc<dyn VectorIndex>,
    ids: &Dataset<SizeType>,
    reverse: &DashMap<SizeType, SizeType>,
    entry: &HeadSyncEntry,
    stored_dim: DimensionType,
    stored_vec_bytes: usize,
    quantizer: Option<&Arc<dyn IQuantizer>>,
) -> bool {
    match entry.op {
        HeadSyncOp::Add => {
            let converted_buf: Vec<u8>;
            let (head_bytes, head_dim): (&[u8], DimensionType) = if top.get_quantizer().is_some() {
                if entry.head_vector.len() != stored_vec_bytes {
                    return false;
                }
                (&entry.head_vector, stored_dim)
            } else {
                let feat_dim = top.get_feature_dim().max(1);
                let elem_sz = match top.get_vector_value_type() {
                    VectorValueType::Float => 4usize,
                    VectorValueType::Int16 => 2usize,
                    VectorValueType::Int8 | VectorValueType::UInt8 => 1usize,
                    VectorValueType::Undefined => return false,
                };
                let expected_raw_bytes = (feat_dim as usize) * elem_sz;
                if entry.head_vector.len() == expected_raw_bytes {
                    (&entry.head_vector, feat_dim)
                } else if let Some(q) = quantizer {
                    if entry.head_vector.len() != q.num_subvectors().max(1) as usize {
                        return false;
                    }
                    let mut rec_f32 = vec![0.0_f32; feat_dim as usize];
                    q.reconstruct_vector(&entry.head_vector, bytemuck::cast_slice_mut(&mut rec_f32));
                    converted_buf = match top.get_vector_value_type() {
                        VectorValueType::Int8 => {
                            let v: Vec<i8> = rec_f32
                                .iter()
                                .map(|&x| (x * 127.0).round().clamp(-128.0, 127.0) as i8)
                                .collect();
                            bytemuck::cast_slice(&v).to_vec()
                        }
                        VectorValueType::Int16 => {
                            let v: Vec<i16> = rec_f32
                                .iter()
                                .map(|&x| x.round().clamp(-32768.0, 32767.0) as i16)
                                .collect();
                            bytemuck::cast_slice(&v).to_vec()
                        }
                        VectorValueType::UInt8 => rec_f32
                            .iter()
                            .map(|&x| x.round().clamp(0.0, 255.0) as u8)
                            .collect(),
                        _ => bytemuck::cast_slice(&rec_f32).to_vec(),
                    };
                    (&converted_buf, feat_dim)
                } else {
                    return false;
                }
            };
            if let Some(local_id) = reverse.get(&entry.head_vid).map(|v| *v) {
                if top.contain_sample(local_id) {
                    return true;
                }
                return top.reset_index_by_id(local_id).is_ok();
            }
            let Ok((begin, end)) = top.add_index_id(head_bytes, 1, head_dim) else {
                return false;
            };
            let cur_rows = ids.rows();
            if begin >= cur_rows {
                if ids.add_batch(begin - cur_rows + 1, None).is_err() {
                    return false;
                }
            }
            if ids.set_row(begin, &[entry.head_vid]).is_err() {
                return false;
            }
            reverse.insert(entry.head_vid, begin);
            top.add_index_idx(begin, end).is_ok()
        }
        HeadSyncOp::Delete => {
            let Some(local_id) = reverse.get(&entry.head_vid).map(|v| *v) else {
                return true;
            };
            if !top.contain_sample(local_id) {
                return true;
            }
            top.delete_index_by_id(local_id).is_ok()
        }
    }
}

fn read_head_generation(
    dir: &Path,
    opts: &Options,
    quantizer: Option<&Arc<dyn IQuantizer>>,
) -> Option<(Arc<dyn VectorIndex>, Dataset<SizeType>, DashMap<SizeType, SizeType>)> {
    let top = load_mem_index_from_folder(dir).ok()?;
    if top.get_vector_value_type() == VectorValueType::UInt8 {
        if let Some(q) = quantizer {
            top.set_quantizer(Some(Arc::clone(q)));
            top.set_quantizer_adc(opts.enable_adc);
        }
    }
    let _ = top.set_parameter("RebuildThreads", "1", None);
    let ids = Dataset::<SizeType>::new();
    ids.set_name("TopLocalToGlobalID");
    ids.load_from_file(
        &dir.join("head.ids"),
        opts.dataset_rows_in_block.max(1024),
        opts.dataset_capacity,
    )
    .ok()?;
    if ids.cols() != 1 || ids.rows() != top.get_num_samples() {
        return None;
    }
    let reverse = DashMap::new();
    for i in 0..ids.rows() {
        let vid = ids.with_row(i, |r| r[0])?;
        if vid < 0 || reverse.insert(vid, i).is_some() {
            return None;
        }
    }
    Some((top, ids, reverse))
}

fn restore_head_redo(
    dir: &Path,
    top: &Arc<dyn VectorIndex>,
    ids: &Dataset<SizeType>,
    reverse: &DashMap<SizeType, SizeType>,
    cut: &mut HeadSyncCursors,
    stored_dim: DimensionType,
    stored_vec_bytes: usize,
    quantizer: Option<&Arc<dyn IQuantizer>>,
) -> Option<u64> {
    let mut redo_count = 0u64;
    for entry in fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        let fname = entry.file_name();
        if fname.to_string_lossy().starts_with("redo-") {
            redo_count += 1;
        }
    }

    for seq in 1..=redo_count {
        let file_path = dir.join(format!("redo-{seq}"));
        let raw = fs::read(&file_path).ok()?;
        if raw.len() < 12 || &raw[..4] != b"HSR1" {
            return None;
        }
        let payload_end = raw.len() - 4;
        let expected_crc = u32::from_le_bytes(raw[payload_end..].try_into().ok()?);
        if crc32fast::hash(&raw[..payload_end]) != expected_crc {
            return None;
        }
        let mut cur = Cursor::new(&raw[4..payload_end]);
        let count = cur.read_u32::<LittleEndian>().ok()?;
        if count == 0 || count > 256 {
            return None;
        }
        for _ in 0..count {
            let ver = cur.read_u64::<LittleEndian>().ok()?;
            let len = cur.read_u64::<LittleEndian>().ok()? as usize;
            let pos = cur.position() as usize;
            let slice = cur.get_ref();
            if len == 0 || pos + len > slice.len() {
                return None;
            }
            let entry = HeadSyncLog::decode_entry(&slice[pos..pos + len])?;
            cur.set_position((pos + len) as u64);
            if entry.shard < 0 {
                return None;
            }
            let cur_shard_ver = cut.entry(entry.shard).or_insert(0);
            if ver != *cur_shard_ver + 1 {
                return None;
            }
            if !project_entry_on_staged(
                top,
                ids,
                reverse,
                &entry,
                stored_dim,
                stored_vec_bytes,
                quantizer,
            ) {
                return None;
            }
            *cur_shard_ver = ver;
        }
        if (cur.position() as usize) != payload_end - 4 {
            return None;
        }
    }
    Some(redo_count)
}

pub struct LoadedHeadGeneration {
    pub top_index: Arc<dyn VectorIndex>,
    pub local_to_global: Vec<SizeType>,
    pub tracker: HeadGenTracker,
}

/// Attempts to load an installed sealed HeadSync generation from `<persistent_buffer_path>/headsync/CURRENT`.
/// Returns:
/// - `Ok(Some(loaded))` if a valid sealed generation was found and restored;
/// - `Ok(None)` if no `CURRENT` marker exists yet (cold start);
/// - `Err(ErrorCode::Fail)` if `CURRENT` exists but its seal, prefix, or redo log is corrupted.
pub fn try_load_installed_heads(
    opts: &Options,
    stored_dim: DimensionType,
    stored_vec_bytes: usize,
    expected_base_digest: &str,
    quantizer: Option<&Arc<dyn IQuantizer>>,
) -> SptagResult<Option<LoadedHeadGeneration>> {
    if opts.storage != Storage::TIKVIO
        || opts.persistent_buffer_path.is_empty()
        || opts.persistent_buffer_path == ":memory:"
    {
        return Ok(None);
    }
    let root = Path::new(&opts.persistent_buffer_path).join("headsync");
    let current_path = root.join("CURRENT");
    if !current_path.exists() {
        return Ok(None);
    }

    let gen_name = fs::read_to_string(&current_path)
        .map_err(|_| ErrorCode::Fail)?
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    if !gen_name.starts_with("gen-")
        || gen_name.len() <= 4
        || !gen_name[4..].chars().all(|c| c.is_ascii_digit())
    {
        return Err(ErrorCode::Fail);
    }

    let dir = root.join(&gen_name);
    let checkpoint_only = dir.join("checkpoint").exists();
    let seal_path = dir.join("seal");
    if !seal_path.exists() {
        return Err(ErrorCode::Fail);
    }
    let recorded_seal = fs::read_to_string(&seal_path).map_err(|_| ErrorCode::Fail)?;
    let actual_seal = compute_generation_seal(&dir).ok_or(ErrorCode::Fail)?;
    if recorded_seal != actual_seal {
        return Err(ErrorCode::Fail);
    }

    let cut_text = fs::read_to_string(dir.join("cut")).map_err(|_| ErrorCode::Fail)?;
    let mut lines = cut_text.lines();
    let recorded_prefix = lines.next().ok_or(ErrorCode::Fail)?.trim();
    if recorded_prefix != opts.tikv_key_prefix {
        return Err(ErrorCode::Fail);
    }
    let count: usize = lines
        .next()
        .ok_or(ErrorCode::Fail)?
        .trim()
        .parse()
        .map_err(|_| ErrorCode::Fail)?;
    if count == 0 || count > 65536 {
        return Err(ErrorCode::Fail);
    }

    let mut cut = BTreeMap::new();
    for _ in 0..count {
        let row = lines.next().ok_or(ErrorCode::Fail)?;
        let mut parts = row.split_ascii_whitespace();
        let shard: i32 = parts
            .next()
            .ok_or(ErrorCode::Fail)?
            .parse()
            .map_err(|_| ErrorCode::Fail)?;
        let ver: u64 = parts
            .next()
            .ok_or(ErrorCode::Fail)?
            .parse()
            .map_err(|_| ErrorCode::Fail)?;
        if shard < 0 || cut.insert(shard, ver).is_some() {
            return Err(ErrorCode::Fail);
        }
    }
    if !expected_base_digest.is_empty() {
        let recorded_digest = lines.next().ok_or(ErrorCode::Fail)?.trim();
        if recorded_digest != expected_base_digest {
            return Err(ErrorCode::Fail);
        }
    }

    let (top_index, ids, reverse) =
        read_head_generation(&dir, opts, quantizer).ok_or(ErrorCode::Fail)?;
    let mut restored_cut = cut;
    let redo_seq = restore_head_redo(
        &dir,
        &top_index,
        &ids,
        &reverse,
        &mut restored_cut,
        stored_dim,
        stored_vec_bytes,
        quantizer,
    )
    .ok_or(ErrorCode::Fail)?;

    let mut l2g = Vec::with_capacity(ids.rows().max(0) as usize);
    for i in 0..ids.rows() {
        l2g.push(ids.with_row(i, |r| r[0]).unwrap_or(-1));
    }

    Ok(Some(LoadedHeadGeneration {
        top_index,
        local_to_global: l2g,
        tracker: HeadGenTracker {
            active_dir: Some(dir),
            checkpoint_only,
            loaded_cut: restored_cut,
            redo_seq,
            distributed_base_digest: expected_base_digest.to_string(),
        },
    }))
}

pub fn persist_head_suffix(
    tracker: &mut HeadGenTracker,
    entries: &[VersionedHeadSyncEntry],
    n: usize,
) -> bool {
    let Some(ref dir) = tracker.active_dir else {
        return true;
    };
    if tracker.checkpoint_only {
        return true;
    }
    if n == 0 || n > 256 || n > entries.len() {
        return false;
    }

    let mut next_cut = tracker.loaded_cut.clone();
    let mut buf = Vec::with_capacity(12 + n * 64);
    buf.extend_from_slice(b"HSR1");
    let _ = buf.write_u32::<LittleEndian>(n as u32);

    for ve in entries.iter().take(n) {
        let cur_v = next_cut.entry(ve.entry.shard).or_insert(0);
        if ve.version != *cur_v + 1 {
            return false;
        }
        *cur_v = ve.version;
        let enc = HeadSyncLog::encode_entry(&ve.entry);
        let _ = buf.write_u64::<LittleEndian>(ve.version);
        let _ = buf.write_u64::<LittleEndian>(enc.len() as u64);
        buf.extend_from_slice(&enc);
    }

    let crc = crc32fast::hash(&buf);
    let _ = buf.write_u32::<LittleEndian>(crc);

    let pending_path = dir.join("suffix.pending");
    {
        let Ok(f) = File::create(&pending_path) else {
            return false;
        };
        let mut w = BufWriter::new(f);
        if w.write_all(&buf).is_err() || w.flush().is_err() {
            return false;
        }
        let _ = w.get_ref().sync_all();
    }

    let final_path = dir.join(format!("redo-{}", tracker.redo_seq + 1));
    if fs::rename(&pending_path, &final_path).is_err() {
        return false;
    }
    tracker.loaded_cut = next_cut;
    tracker.redo_seq += 1;
    true
}

#[allow(clippy::too_many_arguments)]
pub fn install_head_snapshot(
    opts: &Options,
    current_top: &Arc<dyn VectorIndex>,
    current_l2g: &[SizeType],
    tracker: &mut HeadGenTracker,
    entries: &[VersionedHeadSyncEntry],
    cut: &HeadSyncCursors,
    stored_dim: DimensionType,
    stored_vec_bytes: usize,
    checkpoint_only: bool,
    quantizer: Option<&Arc<dyn IQuantizer>>,
) -> Option<(Arc<dyn VectorIndex>, Vec<SizeType>)> {
    if opts.storage != Storage::TIKVIO
        || !(1..=8).contains(&opts.layers)
        || opts.persistent_buffer_path.is_empty()
        || opts.persistent_buffer_path == ":memory:"
    {
        return None;
    }

    let root = Path::new(&opts.persistent_buffer_path).join("headsync");
    fs::create_dir_all(&root).ok()?;

    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    let seq = GEN_SEQ.fetch_add(1, Ordering::Relaxed);
    let gen_name = format!("gen-{}{}", now_ns, seq);
    let dir = root.join(&gen_name);
    fs::create_dir_all(&dir).ok()?;

    // Seed staged directory from the immutable cold head base when present (since `entries` from
    // `HeadSyncLog` is always a base-to-cut delta), or from compacted `current_top` otherwise.
    let cold_head_dir = Path::new(&opts.index_directory).join(&opts.head_index_folder);
    let cold_id_file = Path::new(&opts.index_directory).join(&opts.head_id_file);

    let (staged_top, staged_ids, staged_rev) = if cold_head_dir.is_dir() && cold_id_file.is_file() {
        for item in fs::read_dir(&cold_head_dir).ok()? {
            let item = item.ok()?;
            if item.file_type().ok()?.is_file() {
                fs::copy(item.path(), dir.join(item.file_name())).ok()?;
            }
        }
        fs::copy(&cold_id_file, dir.join("head.ids")).ok()?;
        read_head_generation(&dir, opts, quantizer)?
    } else {
        let mut init_map: Vec<SizeType> = Vec::new();
        current_top
            .save_index_to_folder_with_mapping(&dir, Some(&mut init_map))
            .ok()?;
        let compacted_init: Vec<SizeType> = if !init_map.is_empty() {
            let new_len =
                (current_top.get_num_samples() - current_top.get_num_deleted()).max(0) as usize;
            let mut remapped = vec![-1 as SizeType; new_len];
            for (old_i, &gid) in current_l2g.iter().enumerate() {
                if let Some(&new_i) = init_map.get(old_i) {
                    if new_i >= 0 && (new_i as usize) < remapped.len() {
                        remapped[new_i as usize] = gid;
                    }
                }
            }
            remapped
        } else {
            current_l2g.to_vec()
        };
        let ds = Dataset::<SizeType>::with_shape(
            compacted_init.len() as SizeType,
            1,
            opts.dataset_rows_in_block.max(1024),
            opts.dataset_capacity,
            Some(&compacted_init),
        );
        ds.save_to_file(&dir.join("head.ids")).ok()?;
        read_head_generation(&dir, opts, quantizer)?
    };

    if crate::Core::SPANN::Distributed::hit_fault("worker.headsync.snapshot_install.mid", -1)
        .is_some()
    {
        return None;
    }

    for ve in entries {
        if !project_entry_on_staged(
            &staged_top,
            &staged_ids,
            &staged_rev,
            &ve.entry,
            stored_dim,
            stored_vec_bytes,
            quantizer,
        ) {
            return None;
        }
    }

    let pre_save_l2g: Vec<SizeType> = (0..staged_ids.rows())
        .map(|i| staged_ids.with_row(i, |r| r[0]).unwrap_or(-1))
        .collect();
    let mut final_map: Vec<SizeType> = Vec::new();
    staged_top
        .save_index_to_folder_with_mapping(&dir, Some(&mut final_map))
        .ok()?;
    let new_l2g: Vec<SizeType> = if !final_map.is_empty() {
        let new_len = (staged_top.get_num_samples() - staged_top.get_num_deleted()).max(0) as usize;
        let mut remapped = vec![-1 as SizeType; new_len];
        for (old_i, &gid) in pre_save_l2g.iter().enumerate() {
            if let Some(&new_i) = final_map.get(old_i) {
                if new_i >= 0 && (new_i as usize) < remapped.len() {
                    remapped[new_i as usize] = gid;
                }
            }
        }
        remapped
    } else {
        pre_save_l2g
    };
    let final_ds = Dataset::<SizeType>::with_shape(
        new_l2g.len() as SizeType,
        1,
        opts.dataset_rows_in_block.max(1024),
        opts.dataset_capacity,
        Some(&new_l2g),
    );
    final_ds.save_to_file(&dir.join("head.ids")).ok()?;
    let (reloaded_top, _, _) = read_head_generation(&dir, opts, quantizer)?;

    let mut cut_content = format!("{}\n{}\n", opts.tikv_key_prefix, cut.len());
    for (&shard, &ver) in cut {
        cut_content.push_str(&format!("{shard} {ver}\n"));
    }
    if !tracker.distributed_base_digest.is_empty() {
        cut_content.push_str(&format!("{}\n", tracker.distributed_base_digest));
    }
    fs::write(dir.join("cut"), cut_content).ok()?;

    if checkpoint_only {
        fs::write(dir.join("checkpoint"), "HSC1\n").ok()?;
    }

    let seal = compute_generation_seal(&dir)?;
    fs::write(dir.join("seal"), seal).ok()?;

    let next_ptr = root.join(format!("{gen_name}.next"));
    {
        let mut f = File::create(&next_ptr).ok()?;
        f.write_all(format!("{gen_name}\n").as_bytes()).ok()?;
        let _ = f.sync_all();
    }
    fs::rename(&next_ptr, root.join("CURRENT")).ok()?;

    tracker.active_dir = Some(dir);
    tracker.checkpoint_only = checkpoint_only;
    tracker.loaded_cut = cut.clone();
    tracker.redo_seq = 0;

    Some((reloaded_top, new_l2g))
}
