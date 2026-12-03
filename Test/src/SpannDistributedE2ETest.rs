//! Wave 3 End-to-End Distributed SPANN Serving Test (`w3-e2e-parity`).
//!
//! Verifies 3 real dynamic `SpannIndex<f32>` (`Storage::FILEIO`) shards served by
//! 3 `SearchService` TCP servers behind an `AggregatorService` (`CenterIndex` routing
//! and broadcast fan-out) queried via `ClientWrapper`, including live dynamic `AddIndex`
//! updates becoming immediately searchable across the distributed cluster.

use sptag::Core::{
    DimensionType, DistCalcMethod, IndexAlgoType, MemMetadataSet, MetadataSet, SizeType, Storage,
    VectorIndex,
};
use sptag::Core::Graph::BktIndex;
use sptag::Aggregator::aggregator_service::{AggregatorContext, AggregatorService};
use sptag::Client::client_wrapper::{ClientOptions, ClientWrapper};
use sptag::Socket::remote_search_query::ResultStatus;
use sptag::Server::search_service::{SearchService, ServiceContext};
use sptag::Core::Common::compute_distance;
use sptag::Core::SPANN::{Options, SpannIndex};
use std::collections::HashSet;
use std::fs;
use std::sync::Arc;
use std::time::Duration;
use tempfile::tempdir;

#[test]
fn test_w3_three_dynamic_spann_shards_distributed_serving_and_live_insert() {
    let tmp = tempdir().unwrap();
    let dim = 16usize;
    let num_shards = 3usize;
    let vecs_per_shard = 120usize;
    let total_vecs = num_shards * vecs_per_shard;
    let num_queries = 30usize;
    let top_k = 10usize;

    // Generate 3 well-separated cluster regions (one per SPANN shard) with deterministic values.
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_f32 = |lo: f32, hi: f32| -> f32 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let unit = ((v >> 40) as f32) / ((1u32 << 24) as f32);
        lo + unit * (hi - lo)
    };

    let mut centers = vec![0.0_f32; num_shards * dim];
    for s in 0..num_shards {
        let shift = ((s as f32) - 1.0) * 40.0;
        for d in 0..dim {
            centers[s * dim + d] = shift + next_f32(-3.0, 3.0);
        }
    }

    let mut global_vecs = Vec::with_capacity(total_vecs * dim);
    let mut shard_vecs = vec![Vec::with_capacity(vecs_per_shard * dim); num_shards];
    let mut empirical_centroids = vec![0.0_f32; num_shards * dim];

    for s in 0..num_shards {
        for _ in 0..vecs_per_shard {
            for d in 0..dim {
                let val = centers[s * dim + d] + next_f32(-2.2, 2.2);
                global_vecs.push(val);
                shard_vecs[s].push(val);
                empirical_centroids[s * dim + d] += val / (vecs_per_shard as f32);
            }
        }
    }

    // Build & save 3 REAL dynamic `SpannIndex<f32>` (`Storage::FILEIO`) shards on disk,
    // then load them into 3 `SearchService` TCP servers via `ServiceContext` (`load_any_index`)!
    let mut shard_services = Vec::with_capacity(num_shards);
    let mut shard_ports = Vec::with_capacity(num_shards);
    let mut shard_contexts = Vec::with_capacity(num_shards);

    for s in 0..num_shards {
        let shard_dir = tmp.path().join(format!("spann_shard_{s}"));
        fs::create_dir_all(&shard_dir).unwrap();

        let meta = Arc::new(MemMetadataSet::new());
        for local_i in 0..vecs_per_shard {
            let gvid = s * vecs_per_shard + local_i;
            meta.add(format!("spann_gvid:{gvid}").as_bytes());
        }

        let mut opts = Options::default();
        opts.index_algo_type = IndexAlgoType::BKT;
        opts.dist_calc_method = DistCalcMethod::L2;
        opts.dim = dim as DimensionType;
        opts.index_directory = shard_dir.to_string_lossy().into_owned();
        opts.storage = Storage::FILEIO;
        opts.select_head = true;
        opts.build_head = true;
        opts.enable_ssd = true;
        opts.build_ssd_index = true;
        opts.update = true;
        opts.ratio = 0.16;
        opts.replica_count = 4;
        opts.posting_page_limit = 2;
        opts.posting_vector_limit = 32;
        opts.internal_result_num = 32;
        opts.search_internal_result_num = 32;

        let spann = SpannIndex::<f32>::from_options(opts);
        spann.set_metadata(Some(meta));
        spann
            .build_index(
                bytemuck::cast_slice(&shard_vecs[s]),
                vecs_per_shard as SizeType,
                dim as DimensionType,
                false,
            )
            .expect("build SPANN shard");
        spann
            .save_index_to_folder(&shard_dir)
            .expect("save SPANN shard");
        drop(spann);

        let srv_ini = format!(
            "[Service]\n\
             ListenAddr=127.0.0.1\n\
             ListenPort=0\n\
             ThreadNumber=2\n\
             SocketThreadNumber=2\n\
             \n\
             [QueryConfig]\n\
             DefaultMaxResultNumber={top_k}\n\
             DefaultSeparator=|\n\
             \n\
             [Index]\n\
             List=spann_{s}\n\
             \n\
             [Index_spann_{s}]\n\
             IndexFolder={}\n",
            shard_dir.display()
        );
        let ctx = Arc::new(ServiceContext::from_ini_str(&srv_ini, None).unwrap());
        let mut srv = SearchService::from_context(Arc::clone(&ctx));
        let addr = srv.start_listen().expect("start SPANN SearchService");
        shard_ports.push(addr.port());
        shard_contexts.push(ctx);
        shard_services.push(srv);
    }

    // Build & save `CenterIndex` (`BktIndex<f32>`) for centroid-routed `AggregatorService`
    let center_dir = tmp.path().join("spann_center_bkt");
    fs::create_dir_all(&center_dir).unwrap();
    let center_meta = Arc::new(MemMetadataSet::new());
    for s in 0..num_shards {
        center_meta.add(s.to_string().as_bytes());
    }
    let center_bkt = BktIndex::<f32>::new();
    center_bkt.set_parameter("DistCalcMethod", "L2", None).unwrap();
    center_bkt.set_metadata(Some(center_meta));
    center_bkt
        .build_index(
            bytemuck::cast_slice(&empirical_centroids),
            num_shards as SizeType,
            dim as DimensionType,
            false,
        )
        .unwrap();
    center_bkt.save_index_to_folder(&center_dir).unwrap();

    // Start `AggregatorService` routing top-2 shards via `CenterIndex`
    let agg_ini = format!(
        "[Service]\n\
         ListenAddr=127.0.0.1\n\
         ListenPort=0\n\
         SearchTimeout=5000\n\
         ThreadNumber=4\n\
         SocketThreadNumber=2\n\
         TopK=2\n\
         CenterIndex={}\n\
         ValueType=Float\n\
         DistCalcMethod=L2\n\
         \n\
         [Servers]\n\
         Number=3\n\
         \n\
         [Server_0]\n\
         Address=127.0.0.1\n\
         Port={}\n\
         VidOffset=0\n\
         \n\
         [Server_1]\n\
         Address=127.0.0.1\n\
         Port={}\n\
         VidOffset=120\n\
         \n\
         [Server_2]\n\
         Address=127.0.0.1\n\
         Port={}\n\
         VidOffset=240\n",
        center_dir.display(),
        shard_ports[0],
        shard_ports[1],
        shard_ports[2]
    );

    let agg_ctx = Arc::new(AggregatorContext::from_ini_str(&agg_ini, None).unwrap());
    let mut agg = AggregatorService::from_context(agg_ctx);
    let agg_addr = agg.start().expect("start SPANN aggregator");
    assert!(agg.wait_for_shards(3, Duration::from_secs(5)));

    let cli = ClientWrapper::connect(
        ClientOptions::new("127.0.0.1", agg_addr.port().to_string())
            .with_timeout_ms(5000)
            .with_threads(2, 2),
    )
    .expect("connect ClientWrapper to SPANN aggregator");

    let mut total_hits = 0usize;
    for qi in 0..num_queries {
        let c = qi % num_shards;
        let mut q = Vec::with_capacity(dim);
        for d in 0..dim {
            q.push(centers[c * dim + d] + next_f32(-1.8, 1.8));
        }

        // Brute-force ground truth over all 360 vectors
        let mut dists: Vec<(SizeType, f32)> = (0..total_vecs)
            .map(|vid| {
                let row = &global_vecs[vid * dim..(vid + 1) * dim];
                (vid as SizeType, compute_distance(&q, row, DistCalcMethod::L2))
            })
            .collect();
        dists.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let kth_dist = dists[top_k - 1].1;
        let truth_ids: HashSet<SizeType> = dists[..top_k].iter().map(|&(id, _)| id).collect();

        let res = cli.search_vector(&q, top_k, true);
        assert_eq!(res.status, ResultStatus::Success);
        let hits = &res.all_index_results[0].results.results;
        assert_eq!(hits.len(), top_k);

        for item in hits {
            assert_eq!(
                String::from_utf8_lossy(&item.meta),
                format!("spann_gvid:{}", item.vid)
            );
            if truth_ids.contains(&item.vid) || item.dist <= kth_dist + 1e-4 {
                total_hits += 1;
            }
        }
    }

    let recall = (total_hits as f64) / ((num_queries * top_k) as f64);
    assert!(
        recall >= 0.90,
        "expected 3-shard distributed SPANN Recall@10 >= 0.90, got {recall:.4}"
    );

    // Dynamically insert a brand-new exact beacon vector into live SPANN Shard 2 (`VidOffset=240`,
    // local VID `120` -> global VID `360`) and verify it is immediately returned at rank #0!
    let mut beacon = Vec::with_capacity(dim);
    for d in 0..dim {
        beacon.push(centers[2 * dim + d] + 0.1234);
    }
    let beacon_meta = Arc::new(MemMetadataSet::new());
    beacon_meta.add(b"spann_gvid:live_beacon_360");

    let live_shard2 = shard_contexts[2].index_map()["spann_2"].clone();
    live_shard2
        .add_index(
            bytemuck::cast_slice(&beacon),
            1,
            dim as DimensionType,
            Some(beacon_meta),
            false,
            false,
        )
        .expect("live add_index on served SPANN shard failed");

    let live_res = cli.search_vector(&beacon, top_k, true);
    assert_eq!(live_res.status, ResultStatus::Success);
    let top_hit = &live_res.all_index_results[0].results.results[0];
    assert_eq!(top_hit.vid, 240 + (vecs_per_shard as SizeType));
    assert!(top_hit.dist < 1e-5);
    assert_eq!(
        String::from_utf8_lossy(&top_hit.meta),
        "spann_gvid:live_beacon_360"
    );

    cli.shutdown();
    agg.shutdown();
    for mut srv in shard_services {
        srv.shutdown();
    }
}
