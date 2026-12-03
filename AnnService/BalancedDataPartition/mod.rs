//! Port of `AnnService/src/BalancedDataPartition/main.cpp` (`balanced_data_partition`).
//!
//! Partitions a dataset across `N` balanced clusters with configurable RNG / closure
//! boundary replication (`rng_factor`, `replica_count`, `closure_factor`, `vector_factor`),
//! writing per-partition vector files (`vectors.bin.<i>`), global ID mappings (`vid.bin.<i>`),
//! metadata shards (`meta.bin.<i>`, `metaindex.bin.<i>`), `centers.bin`, and `labels.bin`.

use crate::Helper::arguments_parser::{
    parse_bool_token, preprocess_sptag_args, read_size_type_le, write_size_type_le, SplitMix64,
};
use clap::Parser;
use crate::Core::{
    create_vector_reader, BasicVectorSet, Dataset, DimensionType, DistCalcMethod, ErrorCode,
    MetadataSet, NodeDistPair, ReaderOptions, SizeType, SptagResult, VectorElement, VectorFileType,
    VectorValueType, MAX_DIST,
};
use crate::Core::Graph::{dynamic_factor_select, kmeans_assign, refine_centers, KmeansArgs};
use crate::Core::Common::compute_distance;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex};

pub type LabelType = i16;
pub const UNASSIGNED_LABEL: LabelType = LabelType::MAX;

const LEGACY_PARTITION_FLAGS: &[(&str, &str)] = &[
    ("-dl", "--delimiter"),
    ("-norm", "--normalized"),
    ("-df", "--diff"),
    ("-gid", "--gid"),
    ("-lw", "--wlambda"),
    ("-vf", "--vectorscale"),
    ("-cf", "--closurescale"),
    ("-ct", "--centers"),
    ("-lb", "--labels"),
    ("-st", "--status"),
    ("-tp", "--parts"),
    ("-ss", "--script"),
    ("-ri", "--recover"),
    ("-np", "--newpenalty"),
    ("-hc", "--hard"),
    ("-rf", "--rng-factor"),
];

const BOOLEAN_PARTITION_FLAGS: &[&str] = &["--normalized"];

#[derive(Debug, Parser)]
#[command(
    name = "balanced_data_partition",
    about = "Partition vectors into N balanced shards with boundary replication & global ID mappings"
)]
struct PartitionCliArgs {
    #[arg(short = 'd', long = "dimension", default_value_t = 0)]
    dimension: DimensionType,

    #[arg(
        short = 'v',
        long = "valuetype",
        visible_alias = "vectortype",
        default_value = "Float"
    )]
    value_type: String,

    #[arg(
        short = 'f',
        long = "inputformat",
        visible_alias = "filetype",
        default_value = "TXT"
    )]
    input_format: String,

    #[arg(long = "delimiter", default_value = "|")]
    delimiter: String,

    #[arg(
        short = 't',
        long = "threads",
        visible_alias = "thread",
        default_value_t = 32
    )]
    threads: u32,

    #[arg(
        long = "normalized",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value = "false",
        value_parser = parse_bool_token
    )]
    normalized: bool,

    #[arg(short = 'i', long = "input")]
    input_files: String,

    #[arg(short = 'c', long = "numclusters", visible_alias = "partitions")]
    num_clusters: usize,

    #[arg(long = "diff", default_value_t = 1e-6)]
    stop_difference: f32,

    #[arg(short = 'r', long = "iters", default_value_t = 100)]
    max_iter: usize,

    #[arg(short = 's', long = "samples", default_value_t = 1000)]
    local_samples: usize,

    #[arg(short = 'l', long = "lambda", default_value_t = -1.0)]
    lambda: f32,

    #[arg(short = 'm', long = "dist", default_value = "L2")]
    dist_method: String,

    #[arg(short = 'o', long = "outdir", default_value = "-")]
    outdir: String,

    #[arg(long = "outfile", default_value = "vectors.bin")]
    outfile: String,

    #[arg(long = "outmetafile", default_value = "meta.bin")]
    outmetafile: String,

    #[arg(long = "outmetaindexfile", default_value = "metaindex.bin")]
    outmetaindexfile: String,

    #[arg(long = "outgidfile", default_value = "vid.bin")]
    outgidfile: String,

    #[arg(short = 'w', long = "weight", default_value = "-")]
    weight_file: String,

    #[arg(long = "gid", default_value = "-")]
    gid_file: String,

    #[arg(long = "wlambda", default_value_t = 0.0)]
    wlambda: f32,

    #[arg(short = 'e', long = "seed", default_value_t = -1)]
    seed: i64,

    #[arg(short = 'x', long = "init", default_value_t = 3)]
    init_iter: usize,

    #[arg(
        short = 'a',
        long = "assign",
        visible_aliases = ["replicas", "replica-count"],
        default_value_t = 1
    )]
    replica_count: usize,

    #[arg(long = "rng-factor", default_value_t = 1.0)]
    rng_factor: f32,

    #[arg(long = "vectorscale", default_value_t = 2.0)]
    vector_factor: f32,

    #[arg(long = "closurescale", default_value_t = 0.0)]
    closure_factor: f32,

    #[arg(short = 'g', long = "stage", default_value = "Clustering")]
    stage: String,

    #[arg(long = "centers", default_value = "centers.bin")]
    centers_file: String,

    #[arg(long = "labels", default_value = "labels.bin")]
    labels_file: String,

    #[arg(long = "status", default_value = ".")]
    status_dir: String,

    #[arg(long = "parts", default_value_t = 1)]
    total_parts: usize,

    #[arg(long = "script", default_value = "")]
    sync_script: String,

    #[arg(long = "recover", default_value_t = -1)]
    recover_iter: i32,

    #[arg(long = "newpenalty", default_value_t = 0)]
    new_penalty: i32,

    #[arg(long = "hard", default_value_t = 0)]
    hard_cut: i32,
}

/// Programmatic & CLI configuration for `balanced_data_partition`.
#[derive(Debug, Clone)]
pub struct PartitionOptions {
    pub input_value_type: VectorValueType,
    pub dimension: DimensionType,
    pub input_file_type: VectorFileType,
    pub vector_delimiter: String,
    pub thread_num: u32,
    pub normalized: bool,
    pub input_files: String,
    pub num_clusters: usize,
    pub stop_difference: f32,
    pub max_iter: usize,
    pub local_samples: usize,
    pub lambda: f32,
    pub wlambda: f32,
    pub seed: i64,
    pub init_iter: usize,
    pub replica_count: usize,
    pub rng_factor: f32,
    pub vector_factor: f32,
    pub closure_factor: f32,
    pub new_penalty: i32,
    pub hard_cut: i32,
    pub dist_method: DistCalcMethod,
    pub outdir: String,
    pub outfile: String,
    pub outmetafile: String,
    pub outmetaindexfile: String,
    pub outgidfile: String,
    pub gid_file: String,
    pub weight_file: String,
    pub stage: String,
    pub centers_file: String,
    pub labels_file: String,
    pub status_dir: String,
    pub total_parts: usize,
    pub sync_script: String,
    pub recover_iter: i32,
}

impl Default for PartitionOptions {
    fn default() -> Self {
        Self {
            input_value_type: VectorValueType::Float,
            dimension: 0,
            input_file_type: VectorFileType::TXT,
            vector_delimiter: "|".to_string(),
            thread_num: 32,
            normalized: false,
            input_files: String::new(),
            num_clusters: 2,
            stop_difference: 1e-6,
            max_iter: 100,
            local_samples: 1000,
            lambda: -1.0,
            wlambda: 0.0,
            seed: -1,
            init_iter: 3,
            replica_count: 1,
            rng_factor: 1.0,
            vector_factor: 2.0,
            closure_factor: 0.0,
            new_penalty: 0,
            hard_cut: 0,
            dist_method: DistCalcMethod::L2,
            outdir: "-".to_string(),
            outfile: "vectors.bin".to_string(),
            outmetafile: "meta.bin".to_string(),
            outmetaindexfile: "metaindex.bin".to_string(),
            outgidfile: "vid.bin".to_string(),
            gid_file: "-".to_string(),
            weight_file: "-".to_string(),
            stage: "Clustering".to_string(),
            centers_file: "centers.bin".to_string(),
            labels_file: "labels.bin".to_string(),
            status_dir: ".".to_string(),
            total_parts: 1,
            sync_script: String::new(),
            recover_iter: -1,
        }
    }
}

impl PartitionOptions {
    pub fn parse_from_iter<I, S>(args: I) -> SptagResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        let (norm_args, _overrides) =
            preprocess_sptag_args(args, LEGACY_PARTITION_FLAGS, BOOLEAN_PARTITION_FLAGS);
        let parsed =
            PartitionCliArgs::try_parse_from(norm_args).map_err(|_| ErrorCode::FailedParseValue)?;

        let input_value_type = VectorValueType::from_str(&parsed.value_type)
            .map_err(|_| ErrorCode::FailedParseValue)?;
        let input_file_type = VectorFileType::from_str(&parsed.input_format)
            .map_err(|_| ErrorCode::FailedParseValue)?;
        let dist_method = DistCalcMethod::from_str(&parsed.dist_method)
            .map_err(|_| ErrorCode::FailedParseValue)?;

        Ok(Self {
            input_value_type,
            dimension: parsed.dimension,
            input_file_type,
            vector_delimiter: parsed.delimiter,
            thread_num: parsed.threads.max(1),
            normalized: parsed.normalized,
            input_files: parsed.input_files,
            num_clusters: parsed.num_clusters.max(1),
            stop_difference: parsed.stop_difference,
            max_iter: parsed.max_iter,
            local_samples: parsed.local_samples.max(1),
            lambda: parsed.lambda,
            wlambda: parsed.wlambda,
            seed: parsed.seed,
            init_iter: parsed.init_iter.max(1),
            replica_count: parsed.replica_count.max(1),
            rng_factor: parsed.rng_factor,
            vector_factor: parsed.vector_factor,
            closure_factor: parsed.closure_factor,
            new_penalty: parsed.new_penalty,
            hard_cut: parsed.hard_cut,
            dist_method,
            outdir: parsed.outdir,
            outfile: parsed.outfile,
            outmetafile: parsed.outmetafile,
            outmetaindexfile: parsed.outmetaindexfile,
            outgidfile: parsed.outgidfile,
            gid_file: parsed.gid_file,
            weight_file: parsed.weight_file,
            stage: parsed.stage,
            centers_file: parsed.centers_file,
            labels_file: parsed.labels_file,
            status_dir: parsed.status_dir,
            total_parts: parsed.total_parts.max(1),
            sync_script: parsed.sync_script,
            recover_iter: parsed.recover_iter,
        })
    }
}

/// Summary report returned by `partition::run`.
#[derive(Debug, Clone)]
pub struct PartitionReport {
    pub num_input_vectors: SizeType,
    pub num_clusters: usize,
    pub cluster_counts: Vec<SizeType>,
    pub total_assignments: usize,
    pub final_distance: f32,
    pub lambda: f32,
    pub vector_shard_files: Vec<PathBuf>,
    pub gid_shard_files: Vec<PathBuf>,
    pub centers_path: Option<PathBuf>,
    pub labels_path: Option<PathBuf>,
}

fn resolve_artifact_path(outdir: &str, artifact: &str) -> PathBuf {
    let p = Path::new(artifact);
    if p.is_absolute() || p.parent().is_some_and(|par| !par.as_os_str().is_empty()) || outdir == "-" {
        p.to_path_buf()
    } else {
        Path::new(outdir).join(p)
    }
}

fn load_weights_file(path: &Path, expected_rows: SizeType) -> SptagResult<Vec<f32>> {
    let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
    let mut reader = BufReader::new(file);
    let rows = read_size_type_le(&mut reader)?;
    if rows != expected_rows {
        return Err(ErrorCode::DimensionSizeMismatch);
    }
    let mut weights = vec![0.0_f32; rows.max(0) as usize];
    let mut buf = [0u8; 4];
    for slot in &mut weights {
        reader.read_exact(&mut buf)?;
        *slot = f32::from_le_bytes(buf);
    }
    Ok(weights)
}

fn load_global_ids_file(path: &Path, expected_rows: SizeType) -> SptagResult<Vec<SizeType>> {
    let ds = Dataset::<SizeType>::new();
    ds.load_from_file(path, 1024 * 1024, expected_rows.saturating_add(1))?;
    if ds.rows() != expected_rows || ds.cols() <= 0 {
        return Err(ErrorCode::DimensionSizeMismatch);
    }
    let mut gids = Vec::with_capacity(expected_rows.max(0) as usize);
    for r in 0..expected_rows {
        let row = ds.get_row(r).ok_or(ErrorCode::LackOfInputs)?;
        gids.push(row[0]);
    }
    Ok(gids)
}

/// Saves cluster centers in exact C++ `BalancedDataPartition::SaveCenters` binary layout:
/// `[K: SizeType][D: DimensionType][K * D elements of T][lambda: f32][diff: f32][mindist: f32][noimprovement: i32]`.
#[allow(clippy::too_many_arguments)]
pub fn save_centers_file<T: VectorElement>(
    centers: &[T],
    rows: SizeType,
    cols: DimensionType,
    path: &Path,
    lambda: f32,
    diff: f32,
    min_dist: f32,
    no_improvement: i32,
) -> SptagResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
        }
    }
    let vs = BasicVectorSet::from_slice(centers, cols)?;
    if vs.count() != rows {
        return Err(ErrorCode::DimensionSizeMismatch);
    }
    let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
    let mut writer = BufWriter::new(file);
    write_size_type_le(&mut writer, rows)?;
    writer.write_all(&cols.to_le_bytes())?;
    writer.write_all(vs.data())?;
    writer.write_all(&lambda.to_le_bytes())?;
    writer.write_all(&diff.to_le_bytes())?;
    writer.write_all(&min_dist.to_le_bytes())?;
    writer.write_all(&no_improvement.to_le_bytes())?;
    writer.flush()?;
    Ok(())
}

/// Loads cluster centers saved by `save_centers_file` if `path` exists and matches `(rows, cols)`.
pub fn try_load_centers_file<T: VectorElement>(
    rows: SizeType,
    cols: DimensionType,
    path: &Path,
) -> Option<(Vec<T>, f32, f32, f32, i32)> {
    if !path.exists() {
        return None;
    }
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let r = read_size_type_le(&mut reader).ok()?;
    let mut col_buf = [0u8; 4];
    reader.read_exact(&mut col_buf).ok()?;
    let c = i32::from_le_bytes(col_buf);
    if r != rows || c != cols {
        return None;
    }
    let byte_len = (rows.max(0) as usize) * (cols.max(0) as usize) * T::VALUE_TYPE.element_size();
    let mut raw = vec![0u8; byte_len];
    reader.read_exact(&mut raw).ok()?;
    let vs = BasicVectorSet::from_bytes(raw, T::VALUE_TYPE, cols, rows).ok()?;
    let centers = vs.as_slice::<T>()?.to_vec();

    let read_f32_opt = |rdr: &mut BufReader<File>| -> Option<f32> {
        let mut b = [0u8; 4];
        rdr.read_exact(&mut b).ok()?;
        Some(f32::from_le_bytes(b))
    };
    let lambda = read_f32_opt(&mut reader).unwrap_or(0.0);
    let diff = read_f32_opt(&mut reader).unwrap_or(0.0);
    let min_dist = read_f32_opt(&mut reader).unwrap_or(MAX_DIST);
    let no_imp = {
        let mut b = [0u8; 4];
        if reader.read_exact(&mut b).is_ok() {
            i32::from_le_bytes(b)
        } else {
            0
        }
    };
    Some((centers, lambda, diff, min_dist, no_imp))
}

#[allow(clippy::too_many_arguments)]
fn balanced_primary_kmeans_assign<T: VectorElement>(
    data: &Dataset<T>,
    indices: &[SizeType],
    args: &mut KmeansArgs<T>,
    weights: &[f32],
    lambda: f32,
    wlambda: f32,
    new_penalty: i32,
) -> f32 {
    let total = indices.len();
    if total == 0 {
        return 0.0;
    }
    let k = args.k;
    let d = args.dim as usize;
    let th = args.thread_num.max(1).min(total);
    let subsize = total.div_ceil(th);

    let avg_count: f32 = (args.counts.iter().map(|&c| c as f64).sum::<f64>() / (k as f64)) as f32;
    let centers_ref = &args.centers;
    let counts_ref = &args.counts;
    let wcounts_ref = &args.weighted_counts;
    let dist_method = args.dist_method;

    #[derive(Clone)]
    struct WorkerPartial {
        counts: Vec<SizeType>,
        wcounts: Vec<f32>,
        centers: Vec<f32>,
        cluster_idx: Vec<SizeType>,
        cluster_dist: Vec<f32>,
        total_dist: f32,
    }

    let workers: Vec<Mutex<WorkerPartial>> = (0..th)
        .map(|_| {
            Mutex::new(WorkerPartial {
                counts: vec![0; k],
                wcounts: vec![0.0; k],
                centers: vec![0.0; k * d],
                cluster_idx: vec![-1; k],
                cluster_dist: vec![-MAX_DIST; k],
                total_dist: 0.0,
            })
        })
        .collect();

    std::thread::scope(|s| {
        for (tid, slot) in workers.iter().enumerate() {
            let istart = tid * subsize;
            let iend = (istart + subsize).min(total);
            let idx_slice = &indices[istart..iend];
            s.spawn(move || {
                let mut local = slot.lock().unwrap();
                for &vid in idx_slice {
                    data.with_row(vid, |vec_row| {
                        let mut best_k = 0usize;
                        let mut best_dist = MAX_DIST;
                        for c in 0..k {
                            let c_slice = &centers_ref[c * d..(c + 1) * d];
                            let cnt_for_pen =
                                if new_penalty == 1 && (counts_ref[c] as f32) < avg_count {
                                    avg_count
                                } else {
                                    counts_ref[c] as f32
                                };
                            let penalty = lambda * cnt_for_pen + wlambda * wcounts_ref[c];
                            let dist = compute_distance(vec_row, c_slice, dist_method) + penalty;
                            if dist < best_dist {
                                best_dist = dist;
                                best_k = c;
                            }
                        }

                        local.counts[best_k] += 1;
                        local.wcounts[best_k] += weights.get(vid as usize).copied().unwrap_or(0.0);
                        local.total_dist += best_dist;

                        let c_acc = &mut local.centers[best_k * d..(best_k + 1) * d];
                        for j in 0..d {
                            c_acc[j] += vec_row[j].to_f32();
                        }
                        if best_dist > local.cluster_dist[best_k] {
                            local.cluster_dist[best_k] = best_dist;
                            local.cluster_idx[best_k] = vid;
                        }
                    });
                }
            });
        }
    });

    args.clear_centers();
    args.clear_counts();
    args.clear_dists(-MAX_DIST);

    let mut total_dist = 0.0_f32;
    for slot in workers {
        let local = slot.into_inner().unwrap();
        total_dist += local.total_dist;
        for c in 0..k {
            args.new_counts[c] += local.counts[c];
            args.new_weighted_counts[c] += local.wcounts[c];
            if local.cluster_idx[c] != -1 && local.cluster_dist[c] > args.cluster_dist[c] {
                args.cluster_dist[c] = local.cluster_dist[c];
                args.cluster_idx[c] = local.cluster_idx[c];
            }
            for j in 0..d {
                args.new_centers[c * d + j] += local.centers[c * d + j];
            }
        }
    }
    args.counts.copy_from_slice(&args.new_counts[..k]);
    args.weighted_counts
        .copy_from_slice(&args.new_weighted_counts[..k]);
    total_dist
}

/// Assigns up to `replica_count` balanced partitions per vector using SPTAG's RNG boundary rule
/// (`rng_factor`) and optional closure ratio (`closure_factor`), respecting `max_per_partition`.
#[allow(clippy::too_many_arguments)]
fn assign_balanced_replicas<T: VectorElement>(
    data: &Dataset<T>,
    centers: &[T],
    num_clusters: usize,
    dim: DimensionType,
    dist_method: DistCalcMethod,
    replica_count: usize,
    rng_factor: f32,
    closure_factor: f32,
    vector_factor: f32,
    hard_cut: i32,
    lambda: f32,
    final_counts: &[SizeType],
) -> (Vec<LabelType>, Vec<SizeType>, f32) {
    let n = data.rows().max(0) as usize;
    let d = dim.max(0) as usize;
    let eff_replicas = replica_count.max(1).min(num_clusters.max(1));
    let mut flat_labels = vec![UNASSIGNED_LABEL; n * eff_replicas];
    let mut counts = vec![0 as SizeType; num_clusters];
    if n == 0 || num_clusters == 0 {
        return (flat_labels, counts, 0.0);
    }

    let max_per_partition: SizeType = if vector_factor > 0.0 {
        (((n as f64) / (num_clusters as f64) * (vector_factor as f64)).ceil() as SizeType).max(1)
    } else {
        n as SizeType
    };

    // Precompute pairwise distances between cluster centers for RNG boundary pruning.
    let mut center_dists = vec![0.0_f32; num_clusters * num_clusters];
    for a in 0..num_clusters {
        for b in (a + 1)..num_clusters {
            let dist = compute_distance(
                &centers[a * d..(a + 1) * d],
                &centers[b * d..(b + 1) * d],
                dist_method,
            );
            center_dists[a * num_clusters + b] = dist;
            center_dists[b * num_clusters + a] = dist;
        }
    }

    // Compute per-vector sorted candidate centers.
    let mut all_candidates: Vec<Vec<NodeDistPair>> = Vec::with_capacity(n);
    for vid in 0..n {
        let mut cands = vec![NodeDistPair::default(); num_clusters];
        data.with_row(vid as SizeType, |row| {
            for c in 0..num_clusters {
                let raw_d = compute_distance(row, &centers[c * d..(c + 1) * d], dist_method);
                // Include learned balance penalty on primary tie-breaking when lambda > 0
                let pen_d = if eff_replicas == 1 && lambda > 0.0 {
                    raw_d + lambda * (final_counts[c] as f32)
                } else {
                    raw_d
                };
                cands[c] = NodeDistPair::new(c as SizeType, if eff_replicas == 1 { pen_d } else { raw_d });
            }
        });
        cands.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.node.cmp(&b.node))
        });
        all_candidates.push(cands);
    }

    let mut total_dist = 0.0_f32;

    // Pass 0: Primary partition assignment (guarantees every vector gets at least 1 partition).
    // Sort vectors by distance to primary center so closest vectors get priority if `hard_cut > 0`.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        all_candidates[i][0]
            .distance
            .total_cmp(&all_candidates[j][0].distance)
            .then_with(|| i.cmp(&j))
    });

    for &vid in &order {
        let cands = &all_candidates[vid];
        let chosen = if hard_cut > 0 {
            cands
                .iter()
                .find(|cand| counts[cand.node as usize] < max_per_partition)
                .unwrap_or(&cands[0])
        } else {
            // If primary balanced penalty was learned (`lambda > 0`), pick minimum penalized distance
            // while still keeping raw distances in `cands` for replica selection.
            if lambda > 0.0 {
                let mut best_c = cands[0];
                let mut best_pen = f32::INFINITY;
                for cand in cands {
                    let c_idx = cand.node as usize;
                    let pen = cand.distance + lambda * (final_counts[c_idx] as f32);
                    if pen < best_pen {
                        best_pen = pen;
                        best_c = *cand;
                    }
                }
                // Copy into temporary by finding matching cand
                cands
                    .iter()
                    .find(|c| c.node == best_c.node)
                    .unwrap_or(&cands[0])
            } else {
                &cands[0]
            }
        };
        let cid = chosen.node as usize;
        flat_labels[vid * eff_replicas] = cid as LabelType;
        counts[cid] += 1;
        total_dist += chosen.distance;
    }

    // Passes 1..eff_replicas: Boundary replica assignment ordered by candidate distance.
    for slot_idx in 1..eff_replicas {
        // Collect candidate `(cluster_id, dist, vid)` across all vectors for their next eligible replica.
        let mut proposals: Vec<(usize, f32, usize)> = Vec::with_capacity(n);
        for vid in 0..n {
            let assigned_slice = &flat_labels[vid * eff_replicas..vid * eff_replicas + slot_idx];
            let best_dist = all_candidates[vid][0].distance;

            for cand in &all_candidates[vid] {
                let cid = cand.node as usize;
                if assigned_slice.contains(&(cid as LabelType)) {
                    continue;
                }
                if closure_factor > 0.0 && cand.distance > best_dist * closure_factor {
                    break;
                }
                if rng_factor > 0.0 {
                    let mut keep = true;
                    for &prev_lbl in assigned_slice {
                        if prev_lbl == UNASSIGNED_LABEL {
                            continue;
                        }
                        let prev_c = prev_lbl as usize;
                        if rng_factor * center_dists[prev_c * num_clusters + cid] < cand.distance {
                            keep = false;
                            break;
                        }
                    }
                    if !keep {
                        continue;
                    }
                }
                proposals.push((cid, cand.distance, vid));
                break;
            }
        }

        // Prioritize closest boundary replicas within each shard's `max_per_partition` budget.
        proposals.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
        for (cid, dist, vid) in proposals {
            if counts[cid] < max_per_partition {
                flat_labels[vid * eff_replicas + slot_idx] = cid as LabelType;
                counts[cid] += 1;
                total_dist += dist;
            }
        }
    }

    (flat_labels, counts, total_dist)
}

#[allow(clippy::too_many_arguments)]
fn write_partition_shards<T: VectorElement>(
    vectors: &BasicVectorSet,
    metas: Option<&Arc<dyn MetadataSet>>,
    global_ids: &[SizeType],
    labels: &Dataset<LabelType>,
    num_clusters: usize,
    options: &PartitionOptions,
    local_rank_prefix: Option<&str>,
) -> SptagResult<(Vec<SizeType>, Vec<PathBuf>, Vec<PathBuf>)> {
    let out_dir = Path::new(&options.outdir);
    fs::create_dir_all(out_dir).map_err(|_| ErrorCode::FailedCreateFile)?;

    let gid_base_name = if options.gid_file != "-" {
        Path::new(&options.gid_file)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&options.outgidfile)
            .to_string()
    } else {
        options.outgidfile.clone()
    };

    let n = vectors.count();
    let dim = vectors.dimension();
    let label_cols = labels.cols().max(0) as usize;

    let mut shard_counts = Vec::with_capacity(num_clusters);
    let mut vec_files = Vec::with_capacity(num_clusters);
    let mut gid_files = Vec::with_capacity(num_clusters);

    for cid in 0..num_clusters {
        let suffix = match local_rank_prefix {
            Some(rk) => format!("{rk}.{cid}"),
            None => cid.to_string(),
        };
        let vec_path = out_dir.join(format!("{}.{}", options.outfile, suffix));
        let gid_path = out_dir.join(format!("{}.{}", gid_base_name, cid));

        let mut shard_vs = BasicVectorSet::new(T::VALUE_TYPE, dim);
        let mut shard_gids: Vec<SizeType> = Vec::new();
        let shard_meta = crate::Core::MemMetadataSet::new();

        for row_idx in 0..n {
            let Some(lbl_row) = labels.get_row(row_idx) else {
                continue;
            };
            let matched = lbl_row
                .iter()
                .take(label_cols)
                .any(|&lbl| lbl == cid as LabelType);
            if matched {
                if let Some(vec_bytes) = vectors.get_vector(row_idx) {
                    shard_vs.append_vector(vec_bytes)?;
                }
                let gid = global_ids
                    .get(row_idx as usize)
                    .copied()
                    .unwrap_or(row_idx);
                shard_gids.push(gid);
                if let Some(m) = metas {
                    let mbytes = m.get_metadata(row_idx).unwrap_or_default();
                    shard_meta.add(&mbytes);
                }
            }
        }

        let shard_count = shard_vs.count();
        shard_vs.save(&vec_path)?;

        let gid_ds = Dataset::<SizeType>::with_shape(
            shard_count,
            1,
            1024 * 1024,
            shard_count.max(1),
            Some(&shard_gids),
        );
        gid_ds.save_to_file(&gid_path)?;

        if metas.is_some() {
            let meta_path = out_dir.join(format!("{}.{}", options.outmetafile, suffix));
            let meta_idx_path = out_dir.join(format!("{}.{}", options.outmetaindexfile, suffix));
            shard_meta.save_to_files(&meta_path, &meta_idx_path)?;
        }

        shard_counts.push(shard_count);
        vec_files.push(vec_path);
        gid_files.push(gid_path);
    }

    Ok((shard_counts, vec_files, gid_files))
}

fn run_clustering_typed<T: VectorElement>(options: &PartitionOptions) -> SptagResult<PartitionReport> {
    let reader_opts = ReaderOptions::new(
        options.input_value_type,
        options.dimension,
        options.input_file_type,
    )
    .with_delimiter(options.vector_delimiter.clone())
    .with_threads(options.thread_num)
    .with_normalized(options.normalized);
    let mut reader = create_vector_reader(reader_opts)?;
    let resolved_input = crate::Core::str_utils::replace_all(&options.input_files, "*", "0");
    reader.load_file(&resolved_input)?;

    let mut vectors = reader.get_all_vectors()?;
    let metas = reader.get_metadata_set()?;
    if vectors.count() <= 0 {
        return Err(ErrorCode::EmptyData);
    }
    if options.dimension > 0 && vectors.dimension() != options.dimension {
        return Err(ErrorCode::DimensionSizeMismatch);
    }

    let n = vectors.count();
    let dim = vectors.dimension();
    let threads = (options.thread_num as usize).max(1);
    if options.dist_method == DistCalcMethod::Cosine {
        vectors.normalize(threads);
    }

    let weights = if options.weight_file != "-" {
        let wp = crate::Core::str_utils::replace_all(&options.weight_file, "*", "0");
        load_weights_file(Path::new(&wp), n)?
    } else {
        vec![0.0_f32; n as usize]
    };

    let global_ids: Vec<SizeType> = if options.gid_file != "-" {
        let gp = crate::Core::str_utils::replace_all(&options.gid_file, "*", "0");
        load_global_ids_file(Path::new(&gp), n)?
    } else {
        (0..n).collect()
    };

    let typed_slice = vectors.as_slice::<T>().ok_or(ErrorCode::FailedParseValue)?;
    let data = Dataset::<T>::with_shape(n, dim, 1024 * 1024, n + 1, Some(typed_slice));

    let k = options.num_clusters.max(1).min(n as usize);
    let mut args = KmeansArgs::<T>::new(k, dim, n, threads, options.dist_method, None);
    let mut local_indices: Vec<SizeType> = (0..n).collect();

    if options.seed >= 0 {
        // Deterministically shuffle `local_indices` for reproducible initial centroid sampling.
        let mut rng = SplitMix64::new(options.seed as u64);
        for i in (1..local_indices.len()).rev() {
            let j = rng.gen_usize(i + 1);
            local_indices.swap(i, j);
        }
    }

    let centers_path = resolve_artifact_path(&options.outdir, &options.centers_file);
    let labels_path = resolve_artifact_path(&options.outdir, &options.labels_file);

    let mut lambda = options.lambda;
    let mut curr_diff = 1.0_f32;
    let mut min_cluster_dist = MAX_DIST;
    let mut no_improvement = 0i32;

    if let Some((loaded_c, loaded_l, loaded_d, loaded_md, loaded_ni)) =
        try_load_centers_file::<T>(k as SizeType, dim, &centers_path)
            .filter(|_| options.recover_iter >= 0 || options.max_iter == 0)
    {
        args.new_t_centers.copy_from_slice(&loaded_c);
        args.centers.copy_from_slice(&loaded_c);
        lambda = loaded_l;
        curr_diff = loaded_d;
        min_cluster_dist = loaded_md;
        no_improvement = loaded_ni;
    } else {
        if options.max_iter > 0 && lambda < -1e-6 {
            let balance_factor =
                dynamic_factor_select::<T>(&data, &mut local_indices, 0, n, &mut args, n as i32);
            let base = T::base_value() as f32;
            lambda = (base * base) / balance_factor.max(1e-6) / (n as f32);
        } else if lambda < 0.0 {
            lambda = 0.0;
        }
        // Sample `init_iter` candidate center initializations matching `COMMON::InitCenters`.
        let seed_val = if options.seed >= 0 {
            options.seed as u64
        } else {
            5489u64
        };
        let mut init_rng = SplitMix64::new(seed_val ^ 0x4B4D_4541_4E53_494E);
        let batch_end = (options.local_samples.max(1) as SizeType).min(n);
        let d_usize = dim as usize;
        let mut best_init_dist = MAX_DIST;
        for _ in 0..options.init_iter.max(1) {
            for c in 0..args.dk {
                let randid = init_rng.gen_usize(n as usize);
                data.with_row(local_indices[randid], |row| {
                    args.centers[c * d_usize..(c + 1) * d_usize].copy_from_slice(&row[..d_usize]);
                });
            }
            args.clear_counts();
            args.clear_dists(-MAX_DIST);
            let curr_d = kmeans_assign::<T, T>(&data, &local_indices, 0, batch_end, &mut args, true, 0.0);
            if curr_d < best_init_dist {
                best_init_dist = curr_d;
                args.new_t_centers.copy_from_slice(&args.centers);
                args.counts.copy_from_slice(&args.new_counts[..args.k]);
            }
        }
    }

    // Restore sequential order for assignment.
    for (idx, slot) in local_indices.iter_mut().enumerate() {
        *slot = idx as SizeType;
    }

    let mut iteration = options.recover_iter.max(0) as usize;
    while no_improvement < 10 && curr_diff > options.stop_difference && iteration < options.max_iter
    {
        args.centers.copy_from_slice(&args.new_t_centers);
        let eff_l = if iteration == 0 { 0.0 } else { lambda };
        let eff_wl = if iteration == 0 { 0.0 } else { options.wlambda };
        let curr_dist = balanced_primary_kmeans_assign(
            &data,
            &local_indices,
            &mut args,
            &weights,
            eff_l,
            eff_wl,
            options.new_penalty,
        );

        if curr_dist < min_cluster_dist {
            no_improvement = 0;
            min_cluster_dist = curr_dist;
        } else {
            no_improvement += 1;
        }
        if no_improvement >= 10 {
            break;
        }

        curr_diff = refine_centers::<T, T>(&data, &mut args);
        iteration += 1;
    }

    if options.max_iter == 0 {
        args.centers.copy_from_slice(&args.new_t_centers);
    }

    let eff_replicas = options.replica_count.max(1).min(k);
    let (flat_labels, assigned_counts, final_dist) = assign_balanced_replicas(
        &data,
        &args.centers,
        k,
        dim,
        options.dist_method,
        eff_replicas,
        options.rng_factor,
        options.closure_factor,
        options.vector_factor,
        options.hard_cut,
        lambda,
        &args.counts,
    );

    let label_ds = Dataset::<LabelType>::with_shape(
        n,
        eff_replicas as DimensionType,
        n.max(1),
        n.max(1),
        Some(&flat_labels),
    );
    if let Some(parent) = labels_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
        }
    }
    label_ds.save_to_file(&labels_path)?;
    save_centers_file(
        &args.centers,
        k as SizeType,
        dim,
        &centers_path,
        lambda,
        curr_diff,
        min_cluster_dist,
        no_improvement,
    )?;

    let (cluster_counts, vector_shard_files, gid_shard_files) = if options.outdir != "-" {
        write_partition_shards::<T>(
            &vectors,
            metas.as_ref(),
            &global_ids,
            &label_ds,
            k,
            options,
            None,
        )?
    } else {
        (assigned_counts.clone(), Vec::new(), Vec::new())
    };

    let total_assignments: usize = cluster_counts.iter().map(|&c| c.max(0) as usize).sum();

    Ok(PartitionReport {
        num_input_vectors: n,
        num_clusters: k,
        cluster_counts,
        total_assignments,
        final_distance: final_dist,
        lambda,
        vector_shard_files,
        gid_shard_files,
        centers_path: Some(centers_path),
        labels_path: Some(labels_path),
    })
}

fn run_local_partition_typed<T: VectorElement>(
    options: &PartitionOptions,
) -> SptagResult<PartitionReport> {
    if options.outdir == "-" {
        return Err(ErrorCode::FailedParseValue);
    }

    let rank_str = options
        .labels_file
        .rsplit('.')
        .next()
        .filter(|s| *s != "*" && s.chars().all(|c| c.is_ascii_digit()))
        .unwrap_or("0")
        .to_string();

    let reader_opts = ReaderOptions::new(
        options.input_value_type,
        options.dimension,
        options.input_file_type,
    )
    .with_delimiter(options.vector_delimiter.clone())
    .with_threads(options.thread_num)
    .with_normalized(options.normalized);
    let mut reader = create_vector_reader(reader_opts)?;
    let resolved_input = crate::Core::str_utils::replace_all(&options.input_files, "*", &rank_str);
    reader.load_file(&resolved_input)?;

    let mut vectors = reader.get_all_vectors()?;
    let metas = reader.get_metadata_set()?;
    let n = vectors.count();
    if options.dist_method == DistCalcMethod::Cosine {
        vectors.normalize(options.thread_num as usize);
    }

    let resolved_labels =
        crate::Core::str_utils::replace_all(&options.labels_file, "*", &rank_str);
    let labels_path = resolve_artifact_path(&options.outdir, &resolved_labels);
    let label_ds = Dataset::<LabelType>::new();
    let load_lbl_path = if labels_path.exists() {
        labels_path.clone()
    } else {
        PathBuf::from(&resolved_labels)
    };
    label_ds.load_from_file(&load_lbl_path, n.max(1), n.max(1))?;

    let global_ids: Vec<SizeType> = if options.gid_file != "-" {
        let gp = crate::Core::str_utils::replace_all(&options.gid_file, "*", &rank_str);
        load_global_ids_file(Path::new(&gp), n)?
    } else {
        (0..n).collect()
    };

    let (cluster_counts, vector_shard_files, gid_shard_files) = write_partition_shards::<T>(
        &vectors,
        metas.as_ref(),
        &global_ids,
        &label_ds,
        options.num_clusters,
        options,
        Some(&rank_str),
    )?;
    let total_assignments: usize = cluster_counts.iter().map(|&c| c.max(0) as usize).sum();

    Ok(PartitionReport {
        num_input_vectors: n,
        num_clusters: options.num_clusters,
        cluster_counts,
        total_assignments,
        final_distance: 0.0,
        lambda: options.lambda,
        vector_shard_files,
        gid_shard_files,
        centers_path: None,
        labels_path: Some(load_lbl_path),
    })
}

/// Runs `balanced_data_partition` from CLI arguments.
pub fn run_cli<I, S>(args: I) -> SptagResult<PartitionReport>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let opts = PartitionOptions::parse_from_iter(args)?;
    run(&opts)
}

/// Executes `balanced_data_partition` (`Clustering`, `ClusteringWithoutMPI`, or `LocalPartition`).
pub fn run(options: &PartitionOptions) -> SptagResult<PartitionReport> {
    if options.input_files.is_empty() || options.num_clusters == 0 {
        return Err(ErrorCode::FailedParseValue);
    }

    match options.stage.trim().to_ascii_lowercase().as_str() {
        "clustering" | "clusteringwithoutmpi" => match options.input_value_type {
            VectorValueType::Float => run_clustering_typed::<f32>(options),
            VectorValueType::Int16 => run_clustering_typed::<i16>(options),
            VectorValueType::Int8 => run_clustering_typed::<i8>(options),
            VectorValueType::UInt8 => run_clustering_typed::<u8>(options),
            VectorValueType::Undefined => Err(ErrorCode::FailedParseValue),
        },
        "localpartition" => match options.input_value_type {
            VectorValueType::Float => run_local_partition_typed::<f32>(options),
            VectorValueType::Int16 => run_local_partition_typed::<i16>(options),
            VectorValueType::Int8 => run_local_partition_typed::<i8>(options),
            VectorValueType::UInt8 => run_local_partition_typed::<u8>(options),
            VectorValueType::Undefined => Err(ErrorCode::FailedParseValue),
        },
        _ => Err(ErrorCode::FailedParseValue),
    }
}
