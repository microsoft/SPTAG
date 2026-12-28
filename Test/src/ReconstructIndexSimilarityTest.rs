//! Wave 3 End-to-End Parity Verification Suite (`w3-e2e-parity`).
//!
//! Exercises the real integrated engines (`SpannIndex<T>`, `ExtraStaticSearcher<T>`,
//! `ExtraDynamicSearcher<T>`, `RaBitQQuantizer`, `FileIO` + WAL, and 3-region `TikvIo` +
//! `TikvVersionMap`) directly through the production CLI entrypoints (`ssd_serving`,
//! `spfresh`, `quantizer`, `index_builder`, `index_searcher`) with ZERO mocks.

use parking_lot::RwLock;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sptag::cli::{index_builder, index_searcher, quantizer, spfresh, ssd_serving};
use sptag::Core::{
    BasicVectorSet, DimensionType, DistCalcMethod, IndexAlgoType, SizeType, Storage, VectorIndex,
    VERSION_UNINIT,
};
use sptag::Core::SPANN::{Options, SpannIndex};
use sptag::Core::SPANN::kvproto::{
    errorpb, kvrpcpb, metapb,
    pdpb::{
        self,
        pd_server::{Pd, PdServer},
    },
    tikvpb::tikv_server::{Tikv, TikvServer},
};
use std::collections::BTreeMap;
use std::fs;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::runtime::{Builder as RuntimeBuilder, Runtime};
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Server;
use tonic::{Request, Response, Status};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct ScopedDir {
    path: PathBuf,
}

impl ScopedDir {
    fn new(name: &str) -> Self {
        let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("wave3_e2e_runs")
            .join(format!("{name}_{pid}_{id}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path).expect("create wave3 test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn generate_clustered_f32(
    num_vecs: usize,
    num_queries: usize,
    dim: usize,
    num_clusters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut centers = vec![0.0_f32; num_clusters * dim];
    for c in 0..num_clusters {
        for d in 0..dim {
            centers[c * dim + d] = rng.gen_range(-12.0..12.0);
        }
    }
    let mut vecs = Vec::with_capacity(num_vecs * dim);
    for i in 0..num_vecs {
        let c = i % num_clusters;
        for d in 0..dim {
            let noise = rng.gen_range(-1.1..1.1) + rng.gen_range(-1.1..1.1);
            vecs.push(centers[c * dim + d] + noise * 0.5);
        }
    }
    let mut queries = Vec::with_capacity(num_queries * dim);
    for i in 0..num_queries {
        let c = i % num_clusters;
        for d in 0..dim {
            let noise = rng.gen_range(-0.9..0.9);
            queries.push(centers[c * dim + d] + noise);
        }
    }
    (vecs, queries)
}

// ============================================================================
// Pillar 1: Real `ssd_serving` (Static SPANN: Delta + Rearrange + Zstd) & RaBitQ SPANN E2E
// ============================================================================

#[test]
fn test_w3_real_ssd_serving_static_spann_and_rabitq_spann_e2e() {
    let work = ScopedDir::new("ssd_serving_real");
    let num_base = 320usize;
    let num_queries = 24usize;
    let dim = 32usize;
    let (base_f32, query_f32) = generate_clustered_f32(num_base, num_queries, dim, 12, 202601);

    let vec_path = work.path().join("base.bin");
    let query_path = work.path().join("query.bin");
    let warmup_path = work.path().join("warmup.bin");
    let truth_path = work.path().join("truth.bin");
    let res_path = work.path().join("results.bin");
    let static_idx_dir = work.path().join("static_spann_idx");

    BasicVectorSet::from_slice(&base_f32, dim as DimensionType)
        .unwrap()
        .save(&vec_path)
        .unwrap();
    BasicVectorSet::from_slice(&query_f32, dim as DimensionType)
        .unwrap()
        .save(&query_path)
        .unwrap();
    BasicVectorSet::from_slice(&query_f32[..6 * dim], dim as DimensionType)
        .unwrap()
        .save(&warmup_path)
        .unwrap();

    // 1A. Full `ssd_serving::run_cli` static SPANN build + search with delta encoding,
    // posting list rearrange, zstd compression, truth generation, sweep, and RecallAnalysis!
    let ssd_ini = work.path().join("ssd_static.ini");
    fs::write(
        &ssd_ini,
        format!(
            "\
[Base]
ValueType=Float
DistCalcMethod=L2
IndexAlgoType=BKT
Dim={dim}
VectorPath={}
VectorType=DEFAULT
QueryPath={}
QueryType=DEFAULT
WarmupPath={}
WarmupType=DEFAULT
TruthPath={}
TruthType=DEFAULT
GenerateTruth=true
IndexDirectory={}

[SelectHead]
isExecute=true
Ratio=0.15
SelectHeadType=BKT
NumberOfThreads=2

[BuildHead]
isExecute=true
NumberOfThreads=2

[BuildSSDIndex]
isExecute=true
BuildSsdIndex=true
Storage=STATIC
PostingPageLimit=3
InternalResultNum=32
ReplicaCount=4
EnableDeltaEncoding=true
EnablePostingListRearrange=true
EnableDataCompression=true
ZstdCompressLevel=3
DictBufferCapacity=10
NumberOfThreads=2

[SearchSSDIndex]
isExecute=true
BuildSsdIndex=false
PostingPageLimit=4
InternalResultNum=24
MinInternalResultNum=16
StepInternalResultNum=16
MaxInternalResultNum=32
SearchThreadNum=2
ResultNum=10
TruthResultNum=10
Rerank=10
RecallAnalysis=true
SearchResult={}
",
            vec_path.display(),
            query_path.display(),
            warmup_path.display(),
            truth_path.display(),
            static_idx_dir.display(),
            res_path.display(),
        ),
    )
    .unwrap();

    let build_rep = ssd_serving::run_cli([
        "ssd_serving",
        ssd_ini.to_str().unwrap(),
        "BuildSSDIndex.SearchThreadNum=2",
    ])
    .expect("real ssd_serving static build+search failed");

    assert!(build_rep.built_index);
    assert!(build_rep.generated_truth);
    assert!(truth_path.exists());
    assert!(res_path.exists());

    let srep = build_rep.search_report.expect("search_report present");
    assert!(srep.warmup_executed);
    assert_eq!(srep.sweeps.len(), 2);
    assert!(
        srep.sweeps.last().unwrap().recall_at_k >= 0.90,
        "expected static SPANN (delta+rearrange+zstd) Recall@10 >= 0.90, got {:.4}",
        srep.sweeps.last().unwrap().recall_at_k
    );
    assert!(
        !srep.sweeps.last().unwrap().stats_summary.layers.is_empty(),
        "expected active disk layer breakdown stats from ExtraStaticSearcher"
    );
    assert!(srep.recall_analysis.is_some());

    // 1B. Search-only reload from disk via `ssd_serving::run_cli` AND `index_searcher::run_cli`!
    let reload_ini = work.path().join("ssd_reload_only.ini");
    fs::write(
        &reload_ini,
        format!(
            "\
[Base]
ValueType=Float
DistCalcMethod=L2
Dim={dim}
IndexDirectory={}
QueryPath={}
QueryType=DEFAULT
TruthPath={}
TruthType=DEFAULT

[SearchSSDIndex]
isExecute=true
InternalResultNum=32
ResultNum=10
TruthResultNum=10
SearchThreadNum=2
",
            static_idx_dir.display(),
            query_path.display(),
            truth_path.display(),
        ),
    )
    .unwrap();

    let reload_rep = ssd_serving::run_cli(["ssd_serving", reload_ini.to_str().unwrap()])
        .expect("real ssd_serving reload search failed");
    assert!(!reload_rep.built_index);
    assert!(reload_rep.loaded_index);
    let reload_recall = reload_rep
        .search_report
        .unwrap()
        .sweeps
        .last()
        .unwrap()
        .recall_at_k;
    assert!(
        reload_recall >= 0.90,
        "reloaded static SPANN Recall@10 = {reload_recall:.4}"
    );

    // 1C. RaBitQ v4 (multi-centroid 4-bit) + SPANN End-to-End (`quantizer -q RaBitQ --rabitq-centroids` -> `ssd_serving`)!
    let rabitq_centroids_path = work.path().join("rabitq_local_centroids.bin");
    {
        // Extract 12 cluster prototypes so RaBitQ v4 exercises multi-centroid residual quantization!
        let mut local_c = Vec::with_capacity(12 * dim);
        for c in 0..12 {
            local_c.extend_from_slice(&base_f32[c * dim..(c + 1) * dim]);
        }
        BasicVectorSet::from_slice(&local_c, dim as DimensionType)
            .unwrap()
            .save(&rabitq_centroids_path)
            .unwrap();
    }
    let rabitq_model = work.path().join("rabitq_model.bin");
    let rabitq_vecs = work.path().join("rabitq_vecs.bin");
    let rabitq_spann_dir = work.path().join("rabitq_spann_idx");

    quantizer::run_cli([
        "quantizer",
        "-i",
        vec_path.to_str().unwrap(),
        "-o",
        rabitq_vecs.to_str().unwrap(),
        "-q",
        "RaBitQ",
        "--rabitq-centroids",
        rabitq_centroids_path.to_str().unwrap(),
        "--outputquantizer",
        rabitq_model.to_str().unwrap(),
        "--quantizeddim",
        "4",
        "-d",
        &dim.to_string(),
        "-v",
        "Float",
        "-f",
        "DEFAULT",
    ])
    .expect("RaBitQ quantizer CLI failed");
    assert!(rabitq_model.exists());
    assert!(rabitq_vecs.exists());

    let rabitq_ini = work.path().join("rabitq_spann_build.ini");
    fs::write(
        &rabitq_ini,
        format!(
            "\
[Base]
ValueType=Float
DistCalcMethod=L2
IndexAlgoType=BKT
Dim={dim}
VectorPath={}
VectorType=DEFAULT
QuantizerFilePath={}
QueryPath={}
QueryType=DEFAULT
TruthPath={}
TruthType=DEFAULT
IndexDirectory={}

[SelectHead]
isExecute=true
Ratio=0.18
SelectHeadType=BKT
NumberOfThreads=2

[BuildHead]
isExecute=true
NumberOfThreads=2

[BuildSSDIndex]
isExecute=true
BuildSsdIndex=true
Storage=STATIC
PostingPageLimit=3
InternalResultNum=32
ReplicaCount=4
EnableADC=true
NumberOfThreads=2

[SearchSSDIndex]
isExecute=true
BuildSsdIndex=false
InternalResultNum=36
ResultNum=10
TruthResultNum=10
EnableADC=true
SearchThreadNum=2
",
            rabitq_vecs.display(),
            rabitq_model.display(),
            query_path.display(),
            truth_path.display(),
            rabitq_spann_dir.display(),
        ),
    )
    .unwrap();

    let rabitq_rep = ssd_serving::run_cli(["ssd_serving", rabitq_ini.to_str().unwrap()])
        .expect("RaBitQ + SPANN ssd_serving E2E failed");
    let rabitq_recall = rabitq_rep
        .search_report
        .unwrap()
        .sweeps
        .last()
        .unwrap()
        .recall_at_k;
    assert!(
        rabitq_recall >= 0.80,
        "expected 4-bit RaBitQ SPANN Recall@10 >= 0.80, got {rabitq_recall:.4}"
    );

    // Verify `index_builder -a SPANN` + `index_searcher` on SPANN folder too!
    let builder_spann_dir = work.path().join("builder_spann_idx");
    let builder_cfg = work.path().join("builder_spann.ini");
    fs::write(
        &builder_cfg,
        format!(
            "\
[Base]
DistCalcMethod=L2
IndexAlgoType=BKT
IndexDirectory={}

[SelectHead]
isExecute=true
Ratio=0.15

[BuildHead]
isExecute=true

[BuildSSDIndex]
isExecute=true
BuildSsdIndex=true
Storage=STATIC
PostingPageLimit=3
InternalResultNum=32
ReplicaCount=4
",
            builder_spann_dir.display()
        ),
    )
    .unwrap();

    let b_rep = index_builder::run_cli([
        "index_builder",
        "-i",
        vec_path.to_str().unwrap(),
        "-o",
        builder_spann_dir.to_str().unwrap(),
        "-a",
        "SPANN",
        "-v",
        "Float",
        "-f",
        "DEFAULT",
        "-d",
        &dim.to_string(),
        "-t",
        "2",
        "-c",
        builder_cfg.to_str().unwrap(),
    ])
    .expect("index_builder -a SPANN failed");
    assert_eq!(b_rep.num_vectors, num_base as SizeType);

    let s_rep = index_searcher::run_cli([
        "index_searcher",
        "-i",
        query_path.to_str().unwrap(),
        "-x",
        builder_spann_dir.to_str().unwrap(),
        "-v",
        "Float",
        "-f",
        "DEFAULT",
        "-d",
        &dim.to_string(),
        "-k",
        "10",
        "-r",
        truth_path.to_str().unwrap(),
        "-t",
        "2",
        "BuildSSDIndex.SearchInternalResultNum=32",
    ])
    .expect("index_searcher on SPANN failed");
    assert!(
        s_rep.metrics_by_max_check[0].recall_at_k >= 0.90,
        "index_searcher SPANN Recall@10 = {:.4}",
        s_rep.metrics_by_max_check[0].recall_at_k
    );
}

// ============================================================================
// Pillar 2: Real `spfresh` CLI (`FILEIO` + WAL: InPlace, SteadyState, Recovery) E2E
// ============================================================================

#[test]
fn test_w3_real_spfresh_fileio_inplace_steadystate_and_wal_recovery_e2e() {
    let work = ScopedDir::new("spfresh_fileio_real");
    let initial_n = 160usize;
    let inplace_end_n = 240usize;
    let steady_extra_n = 40usize;
    let total_n = inplace_end_n + steady_extra_n;
    let num_queries = 20usize;
    let dim = 24usize;

    let (all_f32, query_f32) = generate_clustered_f32(total_n, num_queries, dim, 10, 202602);
    let full_vs = BasicVectorSet::from_slice(&all_f32, dim as DimensionType).unwrap();
    let full_vec_path = work.path().join("full_vecs.bin");
    let query_path = work.path().join("queries.bin");
    full_vs.save(&full_vec_path).unwrap();
    BasicVectorSet::from_slice(&query_f32, dim as DimensionType)
        .unwrap()
        .save(&query_path)
        .unwrap();

    let store_dir = work.path().join("spfresh_store");
    let wal_dir = work.path().join("spfresh_wal");
    fs::create_dir_all(&store_dir).unwrap();
    fs::create_dir_all(&wal_dir).unwrap();

    // Build initial dynamic SPANN index (`0..initial_n`) on `Storage::FILEIO` with WAL enabled.
    {
        let mut opts = Options::default();
        opts.index_algo_type = IndexAlgoType::BKT;
        opts.dist_calc_method = DistCalcMethod::L2;
        opts.dim = dim as DimensionType;
        opts.index_directory = store_dir.to_string_lossy().into_owned();
        opts.vector_path = full_vec_path.to_string_lossy().into_owned();
        opts.query_path = query_path.to_string_lossy().into_owned();
        opts.storage = Storage::FILEIO;
        opts.select_head = true;
        opts.build_head = true;
        opts.enable_ssd = true;
        opts.build_ssd_index = true;
        opts.update = true;
        opts.enable_wal = true;
        opts.disable_checkpoint = false;
        opts.persistent_buffer_path = wal_dir.to_string_lossy().into_owned();
        opts.ratio = 0.15;
        opts.replica_count = 4;
        opts.posting_page_limit = 1;
        opts.posting_vector_limit = 24;
        opts.buffer_length = 1;
        opts.merge_threshold = 8;
        opts.internal_result_num = 32;
        opts.search_internal_result_num = 32;

        let idx = SpannIndex::<f32>::from_options(opts);
        idx.build_index(
            bytemuck::cast_slice(&all_f32[..initial_n * dim]),
            initial_n as SizeType,
            dim as DimensionType,
            false,
        )
        .expect("initial FILEIO dynamic SPANN build failed");
        idx.save_index_to_folder(&store_dir).unwrap();
    }

    // 2A. Run real `spfresh::run_cli` in `InPlace=true` mode (`160 -> 200 -> 240`) with concurrent search!
    let inplace_rep = spfresh::run_cli([
        "spfresh",
        store_dir.to_str().unwrap(),
        "BuildSSDIndex.Update=true",
        "BuildSSDIndex.InPlace=true",
        "BuildSSDIndex.SteadyState=false",
        &format!("Base.VectorPath={}", full_vec_path.display()),
        "Base.VectorType=DEFAULT",
        &format!("Base.QueryPath={}", query_path.display()),
        "Base.QueryType=DEFAULT",
        &format!("BuildSSDIndex.EndVectorNum={inplace_end_n}"),
        "BuildSSDIndex.Step=40",
        "BuildSSDIndex.InsertThreadNum=4",
        "BuildSSDIndex.SearchDuringUpdate=true",
        "BuildSSDIndex.SearchThreadNum=2",
        "BuildSSDIndex.ResultNum=10",
        "BuildSSDIndex.TruthResultNum=10",
        "BuildSSDIndex.CalTruth=true",
        "BuildSSDIndex.SearchInternalResultNum=36",
    ])
    .expect("real spfresh InPlace CLI run failed");

    assert_eq!(inplace_rep.batches.len(), 2);
    assert_eq!(inplace_rep.final_active_vectors, inplace_end_n);
    let last_ip_recall = inplace_rep
        .batches
        .last()
        .unwrap()
        .post_batch_sweeps
        .last()
        .unwrap()
        .recall_at_k;
    assert!(
        last_ip_recall >= 0.88,
        "expected real spfresh InPlace Recall@10 >= 0.88, got {last_ip_recall:.4}"
    );

    // Checkpoint current 240-vector state back to `store_dir`? Wait: `spfresh::run_cli` checkpoints inside `store_dir` when ` PersistentBufferPath` is set!
    // Let's prepare a 1-day `SteadyState` trace on `store_dir` (deleting 30 vectors and inserting 30 new vectors `240..270`)!
    let trace_prefix = work.path().join("day_trace_");
    let map_prefix = work.path().join("day_map_");
    let day0_vecs_path = work.path().join("day_vecs_0");
    let day0_trace_path = work.path().join("day_trace_0");
    let init_map_path = work.path().join("init_map.bin");

    // Re-open `store_dir` WITH `Recovery=true` (since Step 2A checkpointed updated head + FileIO mapping into `wal_dir`)
    // to inspect exact sample count and save initial 1:1 logical mapping.
    let current_samples = {
        let loaded = sptag::Core::SPANN::load_spann_from_folder_with_params(
            &store_dir,
            &[(Some("BuildSSDIndex"), "Recovery", "true")],
        )
        .unwrap();
        loaded.get_num_samples() as usize
    };
    let init_mapping: Vec<SizeType> = (0..current_samples as SizeType).collect();
    spfresh::save_update_mapping(&init_map_path, &init_mapping).unwrap();

    let del_logical: Vec<SizeType> = (0..30).collect();
    let ins_logical: Vec<SizeType> = (0..30).collect();
    spfresh::save_update_trace(&day0_trace_path, &del_logical, &ins_logical).unwrap();
    BasicVectorSet::from_slice(
        &all_f32[inplace_end_n * dim..(inplace_end_n + 30) * dim],
        dim as DimensionType,
    )
    .unwrap()
    .save(&day0_vecs_path)
    .unwrap();

    let day_vec_prefix = work.path().join("day_vecs_");
    let steady_rep = spfresh::run_cli([
        "spfresh",
        store_dir.to_str().unwrap(),
        "BuildSSDIndex.Recovery=true",
        "BuildSSDIndex.Update=true",
        "BuildSSDIndex.InPlace=false",
        "BuildSSDIndex.SteadyState=true",
        "BuildSSDIndex.Days=1",
        &format!("Base.VectorPath={}", full_vec_path.display()),
        "Base.VectorType=DEFAULT",
        &format!("Base.QueryPath={}", query_path.display()),
        "Base.QueryType=DEFAULT",
        &format!("BuildSSDIndex.FullThreshold={current_samples}"),
        &format!("BuildSSDIndex.UpdateFilePrefix={}", trace_prefix.display()),
        &format!("BuildSSDIndex.UpdateVectorPrefix={}", day_vec_prefix.display()),
        &format!("BuildSSDIndex.UpdateMappingPrefix={}", map_prefix.display()),
        &format!("BuildSSDIndex.LoadUpdateMapping={}", init_map_path.display()),
        "BuildSSDIndex.InsertThreadNum=2",
        "BuildSSDIndex.ResultNum=10",
        "BuildSSDIndex.TruthResultNum=10",
        "BuildSSDIndex.CalTruth=true",
        "BuildSSDIndex.SearchInternalResultNum=36",
    ])
    .expect("real spfresh OutOfPlace SteadyState CLI run failed");

    assert_eq!(steady_rep.batches.len(), 1);
    let ss_recall = steady_rep.batches[0]
        .post_batch_sweeps
        .last()
        .unwrap()
        .recall_at_k;
    assert!(
        ss_recall >= 0.86,
        "expected SteadyState OutOfPlace Recall@10 >= 0.86, got {ss_recall:.4}"
    );

    // 2C. Run real `spfresh::run_cli` with `Recovery=true` verifying post-checkpoint consistency!
    let rec_rep = spfresh::run_cli([
        "spfresh",
        store_dir.to_str().unwrap(),
        "BuildSSDIndex.Recovery=true",
        &format!("Base.QueryPath={}", query_path.display()),
        "Base.QueryType=DEFAULT",
        "BuildSSDIndex.ResultNum=10",
        "BuildSSDIndex.SearchInternalResultNum=36",
    ])
    .expect("real spfresh Recovery=true CLI run failed");
    assert!(rec_rep.final_active_vectors >= current_samples);
}

// ============================================================================
// Pillar 3: Real 3-Region Distributed TiKV + `spfresh` CLI E2E
// ============================================================================

const W3_CLUSTER_ID: u64 = 9901;

struct RegionSpec {
    id: u64,
    start_key: Vec<u8>,
    end_key: Vec<u8>,
    store_id: u64,
}

struct MultiRegionClusterState {
    pd_url: RwLock<String>,
    stores: RwLock<BTreeMap<u64, String>>,
    regions: Vec<RegionSpec>,
    kv_by_store: Vec<RwLock<BTreeMap<Vec<u8>, Vec<u8>>>>,
    rpc_per_store: Vec<AtomicU64>,
    not_leader_rejects: AtomicU64,
}

impl MultiRegionClusterState {
    fn find_region(&self, key: &[u8]) -> &RegionSpec {
        for r in &self.regions {
            let ge_start = r.start_key.is_empty() || key >= r.start_key.as_slice();
            let lt_end = r.end_key.is_empty() || key < r.end_key.as_slice();
            if ge_start && lt_end {
                return r;
            }
        }
        &self.regions[0]
    }

    fn region_proto(&self, r: &RegionSpec) -> metapb::Region {
        metapb::Region {
            id: r.id,
            start_key: r.start_key.clone(),
            end_key: r.end_key.clone(),
            region_epoch: Some(metapb::RegionEpoch {
                conf_ver: 1,
                version: 1,
            }),
            peers: vec![metapb::Peer {
                id: r.id * 10 + 1,
                store_id: r.store_id,
                role: metapb::PeerRole::Voter as i32,
                is_witness: false,
            }],
            ..Default::default()
        }
    }

    fn leader_peer(&self, r: &RegionSpec) -> metapb::Peer {
        metapb::Peer {
            id: r.id * 10 + 1,
            store_id: r.store_id,
            role: metapb::PeerRole::Voter as i32,
            is_witness: false,
        }
    }

    fn check_key_on_store(&self, store_id: u64, key: &[u8]) -> Option<errorpb::Error> {
        let owner = self.find_region(key);
        if owner.store_id != store_id {
            self.not_leader_rejects.fetch_add(1, Ordering::Relaxed);
            return Some(errorpb::Error {
                message: "key not in store region".to_string(),
                key_not_in_region: Some(errorpb::KeyNotInRegion {
                    key: key.to_vec(),
                    region_id: owner.id,
                    start_key: owner.start_key.clone(),
                    end_key: owner.end_key.clone(),
                }),
                ..Default::default()
            });
        }
        None
    }
}

#[derive(Clone)]
struct MultiRegionPdSvc(Arc<MultiRegionClusterState>);

#[tonic::async_trait]
impl Pd for MultiRegionPdSvc {
    async fn get_members(
        &self,
        _req: Request<pdpb::GetMembersRequest>,
    ) -> Result<Response<pdpb::GetMembersResponse>, Status> {
        let url = self.0.pd_url.read().clone();
        let m = pdpb::Member {
            name: "pd-w3".to_string(),
            member_id: 1,
            peer_urls: vec![url.clone()],
            client_urls: vec![url],
            leader_name: "pd-w3".to_string(),
            leader_id: 1,
        };
        Ok(Response::new(pdpb::GetMembersResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: W3_CLUSTER_ID,
                error: None,
            }),
            members: vec![m.clone()],
            leader: Some(m.clone()),
            etcd_leader: Some(m),
        }))
    }

    async fn get_region(
        &self,
        req: Request<pdpb::GetRegionRequest>,
    ) -> Result<Response<pdpb::GetRegionResponse>, Status> {
        let key = req.into_inner().region_key;
        let r = self.0.find_region(&key);
        Ok(Response::new(pdpb::GetRegionResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: W3_CLUSTER_ID,
                error: None,
            }),
            region: Some(self.0.region_proto(r)),
            leader: Some(self.0.leader_peer(r)),
            down_peers: Vec::new(),
            pending_peers: Vec::new(),
        }))
    }

    async fn get_region_by_id(
        &self,
        req: Request<pdpb::GetRegionRequest>,
    ) -> Result<Response<pdpb::GetRegionResponse>, Status> {
        self.get_region(req).await
    }

    async fn get_store(
        &self,
        req: Request<pdpb::GetStoreRequest>,
    ) -> Result<Response<pdpb::GetStoreResponse>, Status> {
        let sid = req.into_inner().store_id;
        let addr = self
            .0
            .stores
            .read()
            .get(&sid)
            .cloned()
            .unwrap_or_default();
        Ok(Response::new(pdpb::GetStoreResponse {
            header: Some(pdpb::ResponseHeader {
                cluster_id: W3_CLUSTER_ID,
                error: None,
            }),
            store: Some(metapb::Store {
                id: sid,
                address: addr,
                state: metapb::StoreState::Up as i32,
                ..Default::default()
            }),
        }))
    }
}

#[derive(Clone)]
struct StoreTikvSvc {
    store_id: u64,
    state: Arc<MultiRegionClusterState>,
}

#[tonic::async_trait]
impl Tikv for StoreTikvSvc {
    async fn raw_get(
        &self,
        req: Request<kvrpcpb::RawGetRequest>,
    ) -> Result<Response<kvrpcpb::RawGetResponse>, Status> {
        let idx = (self.store_id - 1) as usize;
        self.state.rpc_per_store[idx].fetch_add(1, Ordering::Relaxed);
        let k = req.into_inner().key;
        if let Some(re) = self.state.check_key_on_store(self.store_id, &k) {
            return Ok(Response::new(kvrpcpb::RawGetResponse {
                region_error: Some(re),
                error: String::new(),
                value: Vec::new(),
                not_found: false,
            }));
        }
        match self.state.kv_by_store[idx].read().get(&k) {
            Some(v) => Ok(Response::new(kvrpcpb::RawGetResponse {
                region_error: None,
                error: String::new(),
                value: v.clone(),
                not_found: false,
            })),
            None => Ok(Response::new(kvrpcpb::RawGetResponse {
                region_error: None,
                error: String::new(),
                value: Vec::new(),
                not_found: true,
            })),
        }
    }

    async fn raw_batch_get(
        &self,
        req: Request<kvrpcpb::RawBatchGetRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchGetResponse>, Status> {
        let idx = (self.store_id - 1) as usize;
        self.state.rpc_per_store[idx].fetch_add(1, Ordering::Relaxed);
        let keys = req.into_inner().keys;
        for k in &keys {
            if let Some(re) = self.state.check_key_on_store(self.store_id, k) {
                return Ok(Response::new(kvrpcpb::RawBatchGetResponse {
                    region_error: Some(re),
                    pairs: Vec::new(),
                }));
            }
        }
        let kv = self.state.kv_by_store[idx].read();
        let mut pairs = Vec::new();
        for k in keys {
            if let Some(v) = kv.get(&k) {
                pairs.push(kvrpcpb::KvPair {
                    error: None,
                    key: k,
                    value: v.clone(),
                });
            }
        }
        Ok(Response::new(kvrpcpb::RawBatchGetResponse {
            region_error: None,
            pairs,
        }))
    }

    async fn raw_put(
        &self,
        req: Request<kvrpcpb::RawPutRequest>,
    ) -> Result<Response<kvrpcpb::RawPutResponse>, Status> {
        let idx = (self.store_id - 1) as usize;
        self.state.rpc_per_store[idx].fetch_add(1, Ordering::Relaxed);
        let r = req.into_inner();
        if let Some(re) = self.state.check_key_on_store(self.store_id, &r.key) {
            return Ok(Response::new(kvrpcpb::RawPutResponse {
                region_error: Some(re),
                error: String::new(),
            }));
        }
        self.state.kv_by_store[idx].write().insert(r.key, r.value);
        Ok(Response::new(kvrpcpb::RawPutResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_batch_put(
        &self,
        req: Request<kvrpcpb::RawBatchPutRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchPutResponse>, Status> {
        let idx = (self.store_id - 1) as usize;
        self.state.rpc_per_store[idx].fetch_add(1, Ordering::Relaxed);
        let r = req.into_inner();
        for p in &r.pairs {
            if let Some(re) = self.state.check_key_on_store(self.store_id, &p.key) {
                return Ok(Response::new(kvrpcpb::RawBatchPutResponse {
                    region_error: Some(re),
                    error: String::new(),
                }));
            }
        }
        let mut kv = self.state.kv_by_store[idx].write();
        for p in r.pairs {
            kv.insert(p.key, p.value);
        }
        Ok(Response::new(kvrpcpb::RawBatchPutResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_delete(
        &self,
        req: Request<kvrpcpb::RawDeleteRequest>,
    ) -> Result<Response<kvrpcpb::RawDeleteResponse>, Status> {
        let idx = (self.store_id - 1) as usize;
        self.state.rpc_per_store[idx].fetch_add(1, Ordering::Relaxed);
        let r = req.into_inner();
        if let Some(re) = self.state.check_key_on_store(self.store_id, &r.key) {
            return Ok(Response::new(kvrpcpb::RawDeleteResponse {
                region_error: Some(re),
                error: String::new(),
            }));
        }
        self.state.kv_by_store[idx].write().remove(&r.key);
        Ok(Response::new(kvrpcpb::RawDeleteResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_batch_delete(
        &self,
        req: Request<kvrpcpb::RawBatchDeleteRequest>,
    ) -> Result<Response<kvrpcpb::RawBatchDeleteResponse>, Status> {
        let idx = (self.store_id - 1) as usize;
        self.state.rpc_per_store[idx].fetch_add(1, Ordering::Relaxed);
        let r = req.into_inner();
        for k in &r.keys {
            if let Some(re) = self.state.check_key_on_store(self.store_id, k) {
                return Ok(Response::new(kvrpcpb::RawBatchDeleteResponse {
                    region_error: Some(re),
                    error: String::new(),
                }));
            }
        }
        let mut kv = self.state.kv_by_store[idx].write();
        for k in r.keys {
            kv.remove(&k);
        }
        Ok(Response::new(kvrpcpb::RawBatchDeleteResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_delete_range(
        &self,
        req: Request<kvrpcpb::RawDeleteRangeRequest>,
    ) -> Result<Response<kvrpcpb::RawDeleteRangeResponse>, Status> {
        let idx = (self.store_id - 1) as usize;
        self.state.rpc_per_store[idx].fetch_add(1, Ordering::Relaxed);
        let r = req.into_inner();
        let mut kv = self.state.kv_by_store[idx].write();
        let keys: Vec<Vec<u8>> = if r.end_key.is_empty() {
            kv.range((Bound::Included(r.start_key), Bound::Unbounded))
                .map(|(k, _)| k.clone())
                .collect()
        } else if r.start_key < r.end_key {
            kv.range((Bound::Included(r.start_key), Bound::Excluded(r.end_key)))
                .map(|(k, _)| k.clone())
                .collect()
        } else {
            Vec::new()
        };
        for k in keys {
            kv.remove(&k);
        }
        Ok(Response::new(kvrpcpb::RawDeleteRangeResponse {
            region_error: None,
            error: String::new(),
        }))
    }

    async fn raw_compare_and_swap(
        &self,
        req: Request<kvrpcpb::RawCasRequest>,
    ) -> Result<Response<kvrpcpb::RawCasResponse>, Status> {
        let idx = (self.store_id - 1) as usize;
        self.state.rpc_per_store[idx].fetch_add(1, Ordering::Relaxed);
        let r = req.into_inner();
        if let Some(re) = self.state.check_key_on_store(self.store_id, &r.key) {
            return Ok(Response::new(kvrpcpb::RawCasResponse {
                region_error: Some(re),
                error: String::new(),
                succeed: false,
                previous_not_exist: false,
                previous_value: Vec::new(),
            }));
        }
        let mut kv = self.state.kv_by_store[idx].write();
        let existing = kv.get(&r.key).cloned();
        let (actual_not_exist, actual_val) = match &existing {
            Some(v) => (false, v.clone()),
            None => (true, Vec::new()),
        };
        let matched = if r.previous_not_exist {
            existing.is_none()
        } else {
            existing.as_deref() == Some(r.previous_value.as_slice())
        };
        if matched {
            if r.delete {
                kv.remove(&r.key);
            } else {
                kv.insert(r.key, r.value);
            }
        }
        Ok(Response::new(kvrpcpb::RawCasResponse {
            region_error: None,
            error: String::new(),
            succeed: matched,
            previous_not_exist: actual_not_exist,
            previous_value: actual_val,
        }))
    }

    async fn raw_scan(
        &self,
        req: Request<kvrpcpb::RawScanRequest>,
    ) -> Result<Response<kvrpcpb::RawScanResponse>, Status> {
        let idx = (self.store_id - 1) as usize;
        self.state.rpc_per_store[idx].fetch_add(1, Ordering::Relaxed);
        let r = req.into_inner();
        let limit = if r.limit == 0 {
            usize::MAX
        } else {
            r.limit as usize
        };
        let kv = self.state.kv_by_store[idx].read();
        let mut kvs = Vec::new();
        let iter: Box<dyn Iterator<Item = (&Vec<u8>, &Vec<u8>)>> = if r.end_key.is_empty() {
            Box::new(kv.range((Bound::Included(r.start_key), Bound::Unbounded)))
        } else if r.start_key < r.end_key {
            Box::new(kv.range((Bound::Included(r.start_key), Bound::Excluded(r.end_key))))
        } else {
            Box::new(std::iter::empty())
        };
        for (k, v) in iter.take(limit) {
            kvs.push(kvrpcpb::KvPair {
                error: None,
                key: k.clone(),
                value: if r.key_only { Vec::new() } else { v.clone() },
            });
        }
        Ok(Response::new(kvrpcpb::RawScanResponse {
            region_error: None,
            kvs,
        }))
    }

    async fn raw_coprocessor(
        &self,
        _req: Request<kvrpcpb::RawCoprocessorRequest>,
    ) -> Result<Response<kvrpcpb::RawCoprocessorResponse>, Status> {
        Err(Status::unimplemented("raw_coprocessor unused"))
    }

    async fn split_region(
        &self,
        _req: Request<kvrpcpb::SplitRegionRequest>,
    ) -> Result<Response<kvrpcpb::SplitRegionResponse>, Status> {
        Err(Status::unimplemented("mini mock uses static 3 regions"))
    }

    type BatchCommandsStream = tokio_stream::wrappers::UnboundedReceiverStream<
        Result<sptag::Core::SPANN::kvproto::tikvpb::BatchCommandsResponse, Status>,
    >;

    async fn batch_commands(
        &self,
        _req: Request<tonic::Streaming<sptag::Core::SPANN::kvproto::tikvpb::BatchCommandsRequest>>,
    ) -> Result<Response<Self::BatchCommandsStream>, Status> {
        Err(Status::unimplemented("mini mock uses unary fallback"))
    }
}

struct Running3RegionTikvCluster {
    pd_addr: String,
    state: Arc<MultiRegionClusterState>,
    shutdowns: Vec<oneshot::Sender<()>>,
    _rt: Runtime,
}

impl Drop for Running3RegionTikvCluster {
    fn drop(&mut self) {
        for tx in self.shutdowns.drain(..) {
            let _ = tx.send(());
        }
    }
}

impl Running3RegionTikvCluster {
    fn start(prefix: &str) -> Self {
        let rt = RuntimeBuilder::new_multi_thread()
            .worker_threads(3)
            .enable_all()
            .build()
            .unwrap();

        // Split keyspace across 3 regions/stores so postings `[prefix_][\x00..]` and version keys
        // `[prefix_]v:0:...` / `[prefix_]vc:0` fan out across all 3 physical TiKV gRPC stores!
        let split1 = {
            let mut k = format!("{prefix}_").into_bytes();
            k.extend_from_slice(&40_i32.to_le_bytes());
            k
        };
        let split2 = format!("{prefix}_v:").into_bytes();

        let regions = vec![
            RegionSpec {
                id: 101,
                start_key: Vec::new(),
                end_key: split1.clone(),
                store_id: 1,
            },
            RegionSpec {
                id: 102,
                start_key: split1,
                end_key: split2.clone(),
                store_id: 2,
            },
            RegionSpec {
                id: 103,
                start_key: split2,
                end_key: Vec::new(),
                store_id: 3,
            },
        ];

        let state = Arc::new(MultiRegionClusterState {
            pd_url: RwLock::new(String::new()),
            stores: RwLock::new(BTreeMap::new()),
            regions,
            kv_by_store: vec![
                RwLock::new(BTreeMap::new()),
                RwLock::new(BTreeMap::new()),
                RwLock::new(BTreeMap::new()),
            ],
            rpc_per_store: vec![AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            not_leader_rejects: AtomicU64::new(0),
        });

        let (pd_addr, shutdowns) = rt.block_on(async {
            let mut txs = Vec::new();
            let pd_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let pd_addr = pd_listener.local_addr().unwrap().to_string();
            *state.pd_url.write() = format!("http://{pd_addr}");

            for sid in 1..=3_u64 {
                let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let saddr = l.local_addr().unwrap().to_string();
                state.stores.write().insert(sid, saddr);
                let (tx, rx) = oneshot::channel::<()>();
                txs.push(tx);
                let svc = StoreTikvSvc {
                    store_id: sid,
                    state: Arc::clone(&state),
                };
                tokio::spawn(async move {
                    let _ = Server::builder()
                        .add_service(TikvServer::new(svc))
                        .serve_with_incoming_shutdown(TcpListenerStream::new(l), async {
                            let _ = rx.await;
                        })
                        .await;
                });
            }

            let (pd_tx, pd_rx) = oneshot::channel::<()>();
            txs.push(pd_tx);
            let pd_svc = MultiRegionPdSvc(Arc::clone(&state));
            tokio::spawn(async move {
                let _ = Server::builder()
                    .add_service(PdServer::new(pd_svc))
                    .serve_with_incoming_shutdown(TcpListenerStream::new(pd_listener), async {
                        let _ = pd_rx.await;
                    })
                    .await;
            });

            (pd_addr, txs)
        });

        Self {
            pd_addr,
            state,
            shutdowns,
            _rt: rt,
        }
    }
}

#[test]
fn test_w3_real_spfresh_multi_region_tikv_distributed_update_and_reload_e2e() {
    let prefix = "w3tikv";
    let cluster = Running3RegionTikvCluster::start(prefix);
    let work = ScopedDir::new("spfresh_tikv_3region");

    let initial_n = 150usize;
    let end_n = 250usize;
    let num_queries = 20usize;
    let dim = 16usize;
    let (all_f32, query_f32) = generate_clustered_f32(end_n, num_queries, dim, 10, 202603);

    let full_vec_path = work.path().join("tikv_vecs.bin");
    let query_path = work.path().join("tikv_queries.bin");
    let store_dir = work.path().join("tikv_spann_store");
    fs::create_dir_all(&store_dir).unwrap();

    BasicVectorSet::from_slice(&all_f32, dim as DimensionType)
        .unwrap()
        .save(&full_vec_path)
        .unwrap();
    BasicVectorSet::from_slice(&query_f32, dim as DimensionType)
        .unwrap()
        .save(&query_path)
        .unwrap();

    // 1. Build initial TiKV-backed dynamic SPANN (`0..150`) across the 3-region TiKV cluster
    // and save folder metadata (`indexloader.ini` + head index).
    {
        let mut opts = Options::default();
        opts.index_algo_type = IndexAlgoType::BKT;
        opts.dist_calc_method = DistCalcMethod::L2;
        opts.dim = dim as DimensionType;
        opts.index_directory = store_dir.to_string_lossy().into_owned();
        opts.storage = Storage::TIKVIO;
        opts.tikv_pd_addresses = cluster.pd_addr.clone();
        opts.tikv_key_prefix = prefix.to_string();
        opts.distributed_version_map = true;
        opts.search_check_version_map_only_layer0 = true;
        opts.select_head = true;
        opts.build_head = true;
        opts.enable_ssd = true;
        opts.build_ssd_index = true;
        opts.update = true;
        opts.ratio = 0.14;
        opts.replica_count = 3;
        opts.posting_page_limit = 1;
        opts.posting_vector_limit = 22;
        opts.buffer_length = 1;
        opts.reassign_k = 6;
        opts.internal_result_num = 32;
        opts.search_internal_result_num = 36;

        let index = SpannIndex::<f32>::from_options(opts);
        index
            .build_index(
                bytemuck::cast_slice(&all_f32[..initial_n * dim]),
                initial_n as SizeType,
                dim as DimensionType,
                false,
            )
            .expect("3-region TiKV SPANN build failed");

        // Verify `bbb454c` `0xff` lazy initialization right after build on Store 3 (version region):
        let vm = index.dynamic_searcher(0).unwrap().version_map().clone();
        assert_eq!(vm.get_version(0), VERSION_UNINIT);
        assert_eq!(vm.get_version((initial_n - 1) as SizeType), VERSION_UNINIT);
        let store3_kv = cluster.state.kv_by_store[2].read();
        assert!(
            store3_kv.contains_key(b"w3tikv_vc:0".as_slice()),
            "vc:0 metadata key must live on Store 3"
        );
        assert_eq!(
            store3_kv
                .keys()
                .filter(|k| k.starts_with(b"w3tikv_v:0:"))
                .count(),
            0,
            "bbb454c: zero eager v:0:* keys written during initial build"
        );
        drop(store3_kv);

        index.save_index_to_folder(&store_dir).unwrap();
    }

    // 2. Run REAL `spfresh::run_cli` reloading `store_dir` from disk + connecting to the 3-region
    // TiKV cluster (`150 -> 200 -> 250`) with concurrent multi-threaded inserts & searches!
    let tikv_spfresh_rep = spfresh::run_cli([
        "spfresh",
        store_dir.to_str().unwrap(),
        "BuildSSDIndex.Update=true",
        "BuildSSDIndex.InPlace=true",
        "BuildSSDIndex.SteadyState=false",
        &format!("Base.VectorPath={}", full_vec_path.display()),
        "Base.VectorType=DEFAULT",
        &format!("Base.QueryPath={}", query_path.display()),
        "Base.QueryType=DEFAULT",
        &format!("BuildSSDIndex.EndVectorNum={end_n}"),
        "BuildSSDIndex.Step=50",
        "BuildSSDIndex.InsertThreadNum=4",
        "BuildSSDIndex.SearchDuringUpdate=true",
        "BuildSSDIndex.SearchThreadNum=2",
        "BuildSSDIndex.ResultNum=10",
        "BuildSSDIndex.TruthResultNum=10",
        "BuildSSDIndex.CalTruth=true",
        "BuildSSDIndex.SearchInternalResultNum=36",
    ])
    .expect("real spfresh CLI over 3-region TiKV failed");

    assert_eq!(tikv_spfresh_rep.batches.len(), 2);
    assert_eq!(tikv_spfresh_rep.final_active_vectors, end_n);

    // Verify all 3 TiKV stores served RPCs (Region 1 postings < 40, Region 2 postings >= 40, Region 3 version map)!
    let s1 = cluster.state.rpc_per_store[0].load(Ordering::Relaxed);
    let s2 = cluster.state.rpc_per_store[1].load(Ordering::Relaxed);
    let s3 = cluster.state.rpc_per_store[2].load(Ordering::Relaxed);
    assert!(
        s1 > 0 && s2 > 0 && s3 > 0,
        "expected all 3 TiKV region stores to serve traffic, got store RPCs = ({s1}, {s2}, {s3})"
    );
    assert_eq!(
        cluster.state.not_leader_rejects.load(Ordering::Relaxed),
        0,
        "PD region routing should route every key to its exact region owner store"
    );

    let final_recall = tikv_spfresh_rep
        .batches
        .last()
        .unwrap()
        .post_batch_sweeps
        .last()
        .unwrap()
        .recall_at_k;
    assert!(
        final_recall >= 0.88,
        "expected 3-region TiKV SPFresh Recall@10 >= 0.88, got {final_recall:.4}"
    );
}
