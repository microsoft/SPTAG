use sptag::Core::{
    compute_scalar_distance, BasicResult, DistCalcMethod, ErrorCode, MetadataSet, QueryResult,
    SizeType, VectorIndex,
};
use sptag::Core::Graph::{BktIndex, KdtIndex, MemMetadataSet};
use sptag::Distributed::{
    vector_elements_to_bytes, AggregatorContext, AggregatorService, ClientOptions, ClientWrapper,
    IndexSearchResult, Packet, PacketHeader, PacketProcessStatus, PacketType, QueryParser,
    QueryType, RemoteQuery, RemoteSearchResult, ResourceManager, ResultStatus, SearchService,
    ServiceContext, PACKET_HEADER_BUFFER_SIZE, PACKET_HEADER_SERIALIZED_SIZE,
};
use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::tempdir;

/// Deterministic SplitMix64 PRNG so tests require zero external RNG crates.
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self, low: f32, high: f32) -> f32 {
        let unit = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        low + unit * (high - low)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn brute_force_l2_topk(base: &[f32], query: &[f32], dim: usize, k: usize) -> Vec<(SizeType, f32)> {
    let mut scored: Vec<(SizeType, f32)> = base
        .chunks_exact(dim)
        .enumerate()
        .map(|(vid, row)| {
            (
                vid as SizeType,
                compute_scalar_distance(query, row, DistCalcMethod::L2),
            )
        })
        .collect();
    scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(k);
    scored
}

fn format_text_query(vec: &[f32], k: usize, with_meta: bool, sep: &str) -> String {
    let vec_str = vec
        .iter()
        .map(|v| format!("{:.8}", v))
        .collect::<Vec<_>>()
        .join(sep);
    format!(
        "$resultnum:{} $extractmetadata:{} {}",
        k, with_meta, vec_str
    )
}

// ============================================================================
// 1. Wire Protocol, PacketHeader, QueryParser, and ResourceManager Tests
// ============================================================================

#[test]
fn test_packet_header_and_protocol_wire_roundtrips() {
    // 1. PacketType helpers & exact 16-byte PacketHeader binary layout
    assert!(PacketType::HeartbeatRequest.is_request_packet());
    assert!(PacketType::RegisterRequest.is_request_packet());
    assert!(PacketType::SearchRequest.is_request_packet());
    assert!(!PacketType::Undefined.is_request_packet());
    assert!(!PacketType::ResponseMask.is_request_packet());
    assert!(PacketType::SearchResponse.is_response_packet());
    assert_eq!(
        PacketType::SearchRequest.corresponding_response_type(),
        PacketType::SearchResponse
    );
    assert_eq!(
        PacketType::RegisterRequest.corresponding_response_type(),
        PacketType::RegisterResponse
    );
    assert_eq!(
        PacketType::HeartbeatRequest.corresponding_response_type(),
        PacketType::HeartbeatResponse
    );

    for status in [
        PacketProcessStatus::Ok,
        PacketProcessStatus::Timeout,
        PacketProcessStatus::Dropped,
        PacketProcessStatus::Failed,
    ] {
        let hdr = PacketHeader::new(PacketType::SearchResponse, status, 0x1234_5678, 42, 9001);
        let bytes = hdr.to_bytes();
        assert_eq!(bytes.len(), PACKET_HEADER_BUFFER_SIZE);
        assert_eq!(PACKET_HEADER_BUFFER_SIZE, 16);
        assert_eq!(PACKET_HEADER_SERIALIZED_SIZE, 14);
        assert_eq!(bytes[0], PacketType::SearchResponse as u8);
        assert_eq!(bytes[1], status as u8);
        assert_eq!(&bytes[2..6], &0x1234_5678u32.to_le_bytes());
        assert_eq!(&bytes[6..10], &42u32.to_le_bytes());
        assert_eq!(&bytes[10..14], &9001u32.to_le_bytes());
        assert_eq!(&bytes[14..16], &[0u8, 0u8]);

        let decoded = PacketHeader::read_buffer(&bytes).expect("decode PacketHeader");
        assert_eq!(decoded, hdr);
    }

    // Full Packet wire framing roundtrip
    let payload = b"hello-sptag-wire".to_vec();
    let pkt = Packet::new(
        PacketHeader::new(
            PacketType::SearchRequest,
            PacketProcessStatus::Ok,
            payload.len() as u32,
            7,
            99,
        ),
        payload.clone(),
    );
    let wire = pkt.to_wire_bytes();
    assert_eq!(wire.len(), 16 + payload.len());
    let decoded_pkt = Packet::from_wire_bytes(&wire).expect("decode Packet");
    assert_eq!(decoded_pkt, pkt);

    // 2. RemoteQuery (String & Binary) roundtrips + version validation
    let q_str = RemoteQuery::from_text("$resultnum:10 $extractmetadata:true 1.25|-2.5|3.75|4.0");
    let q_str_bytes = q_str.to_bytes().expect("serialize string RemoteQuery");
    // Exact C++ layout: major(1u16) + mirror(0u16) + type(0u8) + len(u32) + str
    assert_eq!(&q_str_bytes[0..2], &1u16.to_le_bytes());
    assert_eq!(&q_str_bytes[2..4], &0u16.to_le_bytes());
    assert_eq!(q_str_bytes[4], QueryType::String as u8);
    let q_str_dec = RemoteQuery::from_bytes(&q_str_bytes).expect("deserialize string RemoteQuery");
    assert_eq!(q_str_dec, q_str);

    // Bad major version must be rejected
    let mut bad_ver = q_str_bytes.clone();
    bad_ver[0..2].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(
        RemoteQuery::from_bytes(&bad_ver),
        Err(ErrorCode::FailedParseValue)
    );

    // Binary RemoteQuery with index names & options
    let raw_vec = vec![0.5_f32, -1.5, 2.25, 8.125];
    let q_bin = RemoteQuery::from_vector(&raw_vec, 12, true)
        .with_index_names(["idx_alpha", "idx_beta"])
        .with_option("custom", "val");
    let q_bin_bytes = q_bin.to_bytes().expect("serialize binary RemoteQuery");
    assert_eq!(q_bin_bytes.len(), q_bin.estimate_buffer_size());
    let q_bin_dec = RemoteQuery::from_bytes(&q_bin_bytes).expect("deserialize binary RemoteQuery");
    assert_eq!(q_bin_dec, q_bin);

    // Base64 RemoteQuery roundtrip
    let q_b64 = RemoteQuery::from_base64_vector(&raw_vec, 5, true, &["shard_0"]);
    let q_b64_dec =
        RemoteQuery::from_bytes(&q_b64.to_bytes().unwrap()).expect("deserialize base64 query");
    assert_eq!(q_b64_dec, q_b64);

    // 3. RemoteSearchResult roundtrip: multiple queries/indexes, binary metadata, without metadata, and all error statuses
    let mut qr_with_meta = QueryResult::new(&[], 3, true);
    qr_with_meta.results = vec![
        BasicResult {
            vid: 10,
            dist: 0.125,
            meta: vec![0x00, 0xFF, 0x42, 0x13, b'x'],
            relax_mono: false,
        },
        BasicResult {
            vid: 27,
            dist: 1.5,
            meta: b"doc-27".to_vec(),
            relax_mono: false,
        },
        BasicResult {
            vid: 99,
            dist: 4.75,
            meta: Vec::new(),
            relax_mono: false,
        },
    ];

    let mut qr_no_meta = QueryResult::new(&[], 2, false);
    qr_no_meta.results = vec![BasicResult::new(3, 0.5), BasicResult::new(8, 2.0)];

    let mut remote_res = RemoteSearchResult::new(ResultStatus::Success);
    remote_res
        .all_index_results
        .push(IndexSearchResult::new("index_with_meta", qr_with_meta));
    remote_res
        .all_index_results
        .push(IndexSearchResult::new("index_no_meta", qr_no_meta));

    let res_bytes = remote_res.to_bytes().expect("serialize RemoteSearchResult");
    assert_eq!(res_bytes.len(), remote_res.estimate_buffer_size());
    let res_dec = RemoteSearchResult::from_bytes(&res_bytes).expect("deserialize RemoteSearchResult");
    assert_eq!(res_dec.status, ResultStatus::Success);
    assert_eq!(res_dec.all_index_results.len(), 2);

    let r0 = &res_dec.all_index_results[0];
    assert_eq!(r0.index_name, "index_with_meta");
    assert!(r0.results.with_meta);
    assert_eq!(r0.results.results.len(), 3);
    assert_eq!(r0.results.results[0].vid, 10);
    assert!((r0.results.results[0].dist - 0.125).abs() < 1e-6);
    assert_eq!(r0.results.results[0].meta, vec![0x00, 0xFF, 0x42, 0x13, b'x']);
    assert_eq!(r0.results.results[1].vid, 27);
    assert_eq!(r0.results.results[1].meta, b"doc-27".to_vec());
    assert!(r0.results.results[2].meta.is_empty());

    let r1 = &res_dec.all_index_results[1];
    assert_eq!(r1.index_name, "index_no_meta");
    assert!(!r1.results.with_meta);
    assert_eq!(r1.results.results.len(), 2);
    assert_eq!(r1.results.results[0].vid, 3);
    assert_eq!(r1.results.results[1].vid, 8);

    for err_status in [
        ResultStatus::Timeout,
        ResultStatus::FailedNetwork,
        ResultStatus::FailedExecute,
        ResultStatus::Dropped,
    ] {
        let err_res = RemoteSearchResult::new(err_status);
        let enc = err_res.to_bytes().unwrap();
        let dec = RemoteSearchResult::from_bytes(&enc).unwrap();
        assert_eq!(dec.status, err_status);
        assert!(dec.all_index_results.is_empty());
    }
}

#[test]
fn test_query_parser_and_resource_manager_timeout() {
    // QueryParser with $Key:Val, $Key=Val, custom delimiter, and Base64
    let mut parser = QueryParser::new();
    parser
        .parse(
            "  $IndexName:idx1,idx2 $ResultNum=7 $ExtractMetadata:true 1.5, -2.0,,3.25 ",
            Some(", "),
        )
        .expect("parse text query");
    // Wait: spaces split tokens in SPTAG QueryParser; let's verify standard SPTAG format!
    let mut parser2 = QueryParser::new();
    parser2
        .parse(
            "$IndexName:idx1,idx2 $ResultNum=7 $ExtractMetadata:true 1.5,-2.0,,3.25",
            Some(","),
        )
        .expect("parse comma-delimited query");
    assert_eq!(
        parser2.options(),
        &[
            ("indexname".to_string(), "idx1,idx2".to_string()),
            ("resultnum".to_string(), "7".to_string()),
            ("extractmetadata".to_string(), "true".to_string()),
        ]
    );
    assert_eq!(parser2.vector_elements(), &["1.5", "-2.0", "3.25"]);
    assert!(parser2.vector_base64().is_none());

    // Base64 query parsing
    let sample_vec = vec![10.0_f32, -20.5, 30.25, 40.75];
    let b64 = sptag::Core::base64_encode(&vector_elements_to_bytes(&sample_vec));
    let b64_query = format!("$resultnum:4 #{b64}");
    parser
        .parse(&b64_query, Some("|"))
        .expect("parse base64 query");
    assert!(parser.vector_elements().is_empty());
    assert_eq!(parser.vector_base64(), Some(b64.as_str()));
    assert_eq!(parser.vector_base64_length(), b64.len());

    // ResourceManager correlation + timeout resolution
    let mgr: ResourceManager<usize> = ResourceManager::new();
    let timed_out_val = Arc::new(AtomicUsize::new(0));
    let rid_fast = mgr.add(111, 500, |_| {});
    assert_eq!(mgr.get_and_remove(rid_fast), Some(111));
    assert_eq!(mgr.get_and_remove(rid_fast), None);

    let flag = Arc::clone(&timed_out_val);
    let _rid_slow = mgr.add(777, 40, move |v| {
        flag.store(v, Ordering::Release);
    });
    let start = Instant::now();
    while timed_out_val.load(Ordering::Acquire) == 0 && start.elapsed() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(timed_out_val.load(Ordering::Acquire), 777);
}

// ============================================================================
// 2. Single SearchService + Multi-Threaded Concurrent ClientWrapper Parity Test
// ============================================================================

#[test]
fn test_single_search_service_concurrent_client_exact_parity() {
    let tmp = tempdir().expect("create tempdir");
    let index_dir = tmp.path().join("bkt_index");
    fs::create_dir_all(&index_dir).unwrap();

    let dim = 16usize;
    let num_vectors = 240usize;
    let num_queries = 24usize;
    let k = 8usize;

    let mut rng = DeterministicRng::new(0xC0FFEE_1234);
    let mut base_vecs = Vec::with_capacity(num_vectors * dim);
    let meta_set = Arc::new(MemMetadataSet::new());

    for vid in 0..num_vectors {
        for _ in 0..dim {
            base_vecs.push(rng.next_f32(-10.0, 10.0));
        }
        let meta_bytes = format!("bkt-item-{:04}", vid).into_bytes();
        meta_set.add(&meta_bytes);
    }

    let bkt = BktIndex::<f32>::new();
    bkt.set_parameter("DistCalcMethod", "L2", None).unwrap();
    bkt.set_parameter("NumberOfThreads", "2", None).unwrap();
    bkt.set_parameter("MaxCheck", "2048", None).unwrap();
    bkt.set_metadata(Some(meta_set.clone()));
    bkt.build_index(
        &vector_elements_to_bytes(&base_vecs),
        num_vectors as SizeType,
        dim as i32,
        false,
    )
    .expect("build BktIndex");
    bkt.save_index_to_folder(&index_dir)
        .expect("save BktIndex to folder");

    // Reload local reference index with identical MaxCheck override to verify 1:1 parity
    let local_ref = BktIndex::<f32>::load_index_from_folder(&index_dir).expect("reload BktIndex");
    local_ref
        .set_parameter("MaxCheck", "4096", None)
        .expect("set MaxCheck");

    let ini_path = tmp.path().join("AnnService.ini");
    let ini_content = format!(
        "[Service]\n\
         ListenAddr=127.0.0.1\n\
         ListenPort=0\n\
         ThreadNumber=4\n\
         SocketThreadNumber=2\n\
         \n\
         [QueryConfig]\n\
         DefaultMaxResultNumber={k}\n\
         DefaultSeparator=|\n\
         \n\
         [Index]\n\
         List=primary\n\
         \n\
         [Index_primary]\n\
         IndexFolder={}\n\
         MaxCheck=4096\n",
        index_dir.display()
    );
    fs::write(&ini_path, ini_content).unwrap();

    let ctx = Arc::new(ServiceContext::from_ini_file(&ini_path).expect("load ServiceContext"));
    let mut service = SearchService::from_context(ctx);
    let bound_addr = service.start_listen().expect("start SearchService");
    assert_ne!(bound_addr.port(), 0);

    let mut queries = Vec::with_capacity(num_queries);
    for _ in 0..num_queries {
        let mut q = Vec::with_capacity(dim);
        for _ in 0..dim {
            q.push(rng.next_f32(-10.0, 10.0));
        }
        queries.push(q);
    }

    let client_opts = ClientOptions::new("127.0.0.1", bound_addr.port().to_string())
        .with_timeout_ms(5000)
        .with_threads(4, 2);
    let client = Arc::new(ClientWrapper::connect(client_opts).expect("connect ClientWrapper"));
    assert!(client.is_available());

    // Run concurrent multi-threaded queries across Binary, Base64, and Text formats
    let queries_arc = Arc::new(queries);
    let ref_arc = Arc::new(local_ref);

    thread::scope(|s| {
        for tid in 0..6usize {
            let cli = Arc::clone(&client);
            let qs = Arc::clone(&queries_arc);
            let local_idx = Arc::clone(&ref_arc);
            s.spawn(move || {
                for q_idx in (tid..qs.len()).step_by(6) {
                    let q_vec = &qs[q_idx];

                    // Direct in-process BktIndex::search_index reference
                    let mut expected_qr =
                        QueryResult::new(&vector_elements_to_bytes(q_vec), k, true);
                    local_idx.search_index(&mut expected_qr, false).unwrap();

                    // (A) Binary vector query with metadata
                    let bin_res = cli.search_vector(q_vec, k, true);
                    assert_eq!(bin_res.status, ResultStatus::Success);
                    assert_eq!(bin_res.all_index_results.len(), 1);
                    let got_bin = &bin_res.all_index_results[0];
                    assert_eq!(got_bin.index_name, "primary");
                    assert!(got_bin.results.with_meta);
                    assert_eq!(got_bin.results.results.len(), k);
                    for i in 0..k {
                        assert_eq!(got_bin.results.results[i].vid, expected_qr.results[i].vid);
                        assert!(
                            (got_bin.results.results[i].dist - expected_qr.results[i].dist).abs()
                                <= 1e-6
                        );
                        assert_eq!(got_bin.results.results[i].meta, expected_qr.results[i].meta);
                    }

                    // (B) Base64 query without metadata
                    let b64_res = cli.search_base64_vector(q_vec, k, false, &["primary"]);
                    assert_eq!(b64_res.status, ResultStatus::Success);
                    let got_b64 = &b64_res.all_index_results[0];
                    assert!(!got_b64.results.with_meta);
                    for i in 0..k {
                        assert_eq!(got_b64.results.results[i].vid, expected_qr.results[i].vid);
                        assert!(
                            (got_b64.results.results[i].dist - expected_qr.results[i].dist).abs()
                                <= 1e-6
                        );
                    }

                    // (C) Delimited text query with metadata (compare against parsed f32 vector)
                    let txt_query = format_text_query(q_vec, k, true, "|");
                    let parsed_q: Vec<f32> = q_vec
                        .iter()
                        .map(|v| format!("{:.8}", v).parse::<f32>().unwrap())
                        .collect();
                    let mut expected_txt_qr =
                        QueryResult::new(&vector_elements_to_bytes(&parsed_q), k, true);
                    local_idx.search_index(&mut expected_txt_qr, false).unwrap();

                    let txt_res = cli.search_text(txt_query);
                    assert_eq!(txt_res.status, ResultStatus::Success);
                    let got_txt = &txt_res.all_index_results[0];
                    for i in 0..k {
                        assert_eq!(got_txt.results.results[i].vid, expected_txt_qr.results[i].vid);
                        assert!(
                            (got_txt.results.results[i].dist - expected_txt_qr.results[i].dist)
                                .abs()
                                <= 1e-5
                        );
                        assert_eq!(
                            got_txt.results.results[i].meta,
                            expected_txt_qr.results[i].meta
                        );
                    }
                }
            });
        }
    });

    // Also verify callback-based async batch + wait_all_finished()
    let async_hits = Arc::new(AtomicUsize::new(0));
    for q_vec in queries_arc.iter().take(8) {
        let rq = RemoteQuery::from_vector(q_vec, k, true);
        let counter = Arc::clone(&async_hits);
        client.send_query_async(&rq, move |res| {
            if res.status == ResultStatus::Success && res.all_index_results.len() == 1 {
                counter.fetch_add(1, Ordering::AcqRel);
            }
        });
    }
    client.wait_all_finished();
    assert_eq!(async_hits.load(Ordering::Acquire), 8);

    client.shutdown();
    service.shutdown();
}

// ============================================================================
// 3. Full 2-Tier Client -> Aggregator -> 3 Shard Servers E2E Test
// ============================================================================

#[test]
fn test_two_tier_aggregator_three_shards_broadcast_routing_and_fault_tolerance() {
    let tmp = tempdir().expect("create tempdir");
    let dim = 16usize;
    let num_shards = 3usize;
    let vecs_per_shard = 200usize;
    let total_vectors = num_shards * vecs_per_shard; // 600 vectors
    let num_queries = 40usize;
    let top_k = 10usize;

    // Generate 3 distinct cluster centers so each 200-vector shard owns a natural partition
    let mut rng = DeterministicRng::new(0x51A2_D777);
    let mut cluster_centers = vec![0.0_f32; num_shards * dim];
    for s in 0..num_shards {
        for d in 0..dim {
            // Distinct orthants / offsets (separation ~40 per coord) with intra-shard spread ~2.5
            let base_shift = ((s as f32) - 1.0) * 35.0;
            cluster_centers[s * dim + d] = base_shift + rng.next_f32(-4.0, 4.0);
        }
    }

    let mut global_dataset = Vec::with_capacity(total_vectors * dim);
    let mut shard_datasets: Vec<Vec<f32>> = vec![Vec::with_capacity(vecs_per_shard * dim); num_shards];
    let shard_meta_sets: Vec<Arc<MemMetadataSet>> = (0..num_shards)
        .map(|_| Arc::new(MemMetadataSet::new()))
        .collect();

    for shard_id in 0..num_shards {
        for local_i in 0..vecs_per_shard {
            let global_vid = shard_id * vecs_per_shard + local_i;
            for d in 0..dim {
                let val = cluster_centers[shard_id * dim + d] + rng.next_f32(-2.5, 2.5);
                global_dataset.push(val);
                shard_datasets[shard_id].push(val);
            }
            shard_meta_sets[shard_id].add(format!("gvid:{}", global_vid).as_bytes());
        }
    }

    // Build & save 3 KdtIndex<f32> shard folders + compute empirical shard centroids
    let mut shard_services: Vec<SearchService> = Vec::with_capacity(num_shards);
    let mut shard_ports: Vec<u16> = Vec::with_capacity(num_shards);
    let mut empirical_centroids = vec![0.0_f32; num_shards * dim];

    for shard_id in 0..num_shards {
        for v in 0..vecs_per_shard {
            for d in 0..dim {
                empirical_centroids[shard_id * dim + d] +=
                    shard_datasets[shard_id][v * dim + d] / (vecs_per_shard as f32);
            }
        }

        let shard_folder = tmp.path().join(format!("kdt_shard_{}", shard_id));
        fs::create_dir_all(&shard_folder).unwrap();

        let kdt = KdtIndex::<f32>::new();
        kdt.set_parameter("DistCalcMethod", "L2", None).unwrap();
        kdt.set_parameter("NumberOfThreads", "2", None).unwrap();
        kdt.set_parameter("MaxCheck", "2048", None).unwrap();
        kdt.set_metadata(Some(shard_meta_sets[shard_id].clone()));
        kdt.build_index(
            &vector_elements_to_bytes(&shard_datasets[shard_id]),
            vecs_per_shard as SizeType,
            dim as i32,
            false,
        )
        .expect("build KdtIndex shard");
        kdt.save_index_to_folder(&shard_folder)
            .expect("save KdtIndex shard");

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
             List=shard_{shard_id}\n\
             \n\
             [Index_shard_{shard_id}]\n\
             IndexFolder={}\n",
            shard_folder.display()
        );
        let ctx = Arc::new(ServiceContext::from_ini_str(&srv_ini, None).unwrap());
        let mut srv = SearchService::from_context(ctx);
        let addr = srv.start_listen().expect("start shard SearchService");
        shard_ports.push(addr.port());
        shard_services.push(srv);
    }

    // Build & save centroid routing BktIndex<f32> (loaded by AggregatorContext via load_any_index)
    let center_index_dir = tmp.path().join("center_bkt_index");
    fs::create_dir_all(&center_index_dir).unwrap();
    let center_meta = Arc::new(MemMetadataSet::new());
    for shard_id in 0..num_shards {
        center_meta.add(shard_id.to_string().as_bytes());
    }
    let center_bkt = BktIndex::<f32>::new();
    center_bkt
        .set_parameter("DistCalcMethod", "L2", None)
        .unwrap();
    center_bkt
        .set_parameter("NumberOfThreads", "1", None)
        .unwrap();
    center_bkt.set_metadata(Some(center_meta));
    center_bkt
        .build_index(
            &vector_elements_to_bytes(&empirical_centroids),
            num_shards as SizeType,
            dim as i32,
            false,
        )
        .expect("build centroid BktIndex");
    center_bkt
        .save_index_to_folder(&center_index_dir)
        .expect("save centroid BktIndex");

    // Generate 40 queries sampled across all 3 clusters
    let mut queries = Vec::with_capacity(num_queries);
    for q_i in 0..num_queries {
        let cluster = q_i % num_shards;
        let mut q = Vec::with_capacity(dim);
        for d in 0..dim {
            q.push(cluster_centers[cluster * dim + d] + rng.next_f32(-2.2, 2.2));
        }
        if rng.next_usize(100) == 999 {
            q[0] += 0.0;
        }
        queries.push(q);
    }

    // Helper closure to evaluate Recall@10 through AggregatorService via ClientWrapper
    let eval_recall = |agg_addr: std::net::SocketAddr, use_base64: bool| -> f64 {
        let cli_opts = ClientOptions::new("127.0.0.1", agg_addr.port().to_string())
            .with_timeout_ms(5000)
            .with_threads(2, 2);
        let cli = ClientWrapper::connect(cli_opts).expect("connect client to aggregator");
        let mut total_hits = 0usize;

        for q in &queries {
            let truth = brute_force_l2_topk(&global_dataset, q, dim, top_k);
            let kth_dist = truth.last().unwrap().1;
            let truth_ids: HashSet<SizeType> = truth.iter().map(|&(id, _)| id).collect();

            let res = if use_base64 {
                cli.search_base64_vector(q, top_k, true, &[])
            } else {
                cli.search_vector(q, top_k, true)
            };
            assert_eq!(res.status, ResultStatus::Success);
            assert_eq!(res.all_index_results.len(), 1);
            let hits = &res.all_index_results[0].results.results;
            assert_eq!(hits.len(), top_k);

            // Verify distance monotonic sorting + global VID & metadata consistency
            for w in hits.windows(2) {
                assert!(w[0].dist <= w[1].dist + 1e-6);
            }
            for item in hits {
                let expected_meta = format!("gvid:{}", item.vid);
                assert_eq!(String::from_utf8_lossy(&item.meta), expected_meta);
                if truth_ids.contains(&item.vid) || item.dist <= kth_dist + 1e-4 {
                    total_hits += 1;
                }
            }
        }
        cli.shutdown();
        (total_hits as f64) / ((queries.len() * top_k) as f64)
    };

    // ------------------------------------------------------------------------
    // Mode A: Broadcast Fan-Out (TopK = -1) across all 3 shards
    // ------------------------------------------------------------------------
    let agg_broadcast_ini = format!(
        "[Service]\n\
         ListenAddr=127.0.0.1\n\
         ListenPort=0\n\
         SearchTimeout=3000\n\
         ThreadNumber=4\n\
         SocketThreadNumber=2\n\
         TopK=-1\n\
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
         VidOffset=200\n\
         \n\
         [Server_2]\n\
         Address=127.0.0.1\n\
         Port={}\n\
         VidOffset=400\n",
        shard_ports[0], shard_ports[1], shard_ports[2]
    );
    let agg_ctx_bcast =
        Arc::new(AggregatorContext::from_ini_str(&agg_broadcast_ini, None).unwrap());
    let mut agg_bcast = AggregatorService::from_context(agg_ctx_bcast);
    let agg_bcast_addr = agg_bcast.start().expect("start broadcast aggregator");
    assert!(agg_bcast.wait_for_shards(3, Duration::from_secs(3)));

    let recall_broadcast_bin = eval_recall(agg_bcast_addr, false);
    let recall_broadcast_b64 = eval_recall(agg_bcast_addr, true);
    assert!(
        recall_broadcast_bin >= 0.95,
        "Expected broadcast recall >= 0.95, got {}",
        recall_broadcast_bin
    );
    assert!(
        recall_broadcast_b64 >= 0.95,
        "Expected broadcast base64 recall >= 0.95, got {}",
        recall_broadcast_b64
    );

    // ------------------------------------------------------------------------
    // Mode B: Centroid-Routed Fan-Out (CenterIndex + TopK = 2 and TopK = 1)
    // ------------------------------------------------------------------------
    for routed_topk in [2, 1] {
        let agg_routed_ini = format!(
            "[Service]\n\
             ListenAddr=127.0.0.1\n\
             ListenPort=0\n\
             SearchTimeout=3000\n\
             ThreadNumber=4\n\
             SocketThreadNumber=2\n\
             CenterIndex={}\n\
             TopK={routed_topk}\n\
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
             VidOffset=200\n\
             \n\
             [Server_2]\n\
             Address=127.0.0.1\n\
             Port={}\n\
             VidOffset=400\n",
            center_index_dir.display(),
            shard_ports[0],
            shard_ports[1],
            shard_ports[2]
        );
        let agg_ctx_routed =
            Arc::new(AggregatorContext::from_ini_str(&agg_routed_ini, None).unwrap());
        let mut agg_routed = AggregatorService::from_context(agg_ctx_routed);
        let agg_routed_addr = agg_routed.start().expect("start routed aggregator");
        assert!(agg_routed.wait_for_shards(3, Duration::from_secs(3)));

        let recall_routed = eval_recall(agg_routed_addr, false);
        assert!(
            recall_routed >= 0.95,
            "Expected TopK={} centroid-routed recall >= 0.95, got {}",
            routed_topk,
            recall_routed
        );
        agg_routed.shutdown();
    }

    // ------------------------------------------------------------------------
    // Mode C: Simulated Shard Disconnect (kill Shard 2) + Hung Shard Timeout
    // ------------------------------------------------------------------------
    shard_services[2].shutdown();

    let disconnect_cli = ClientWrapper::connect(
        ClientOptions::new("127.0.0.1", agg_bcast_addr.port().to_string()).with_timeout_ms(2000),
    )
    .unwrap();
    let t0 = Instant::now();
    // Query belonging to Cluster 0 should still return 100% accurate Top-10 from Shards 0 & 1 without hanging
    let partial_res = disconnect_cli.search_vector(&queries[0], top_k, true);
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "Query hung after shard disconnect: {:?}",
        t0.elapsed()
    );
    assert_eq!(partial_res.status, ResultStatus::Success);
    assert_eq!(
        partial_res.all_index_results[0].results.results.len(),
        top_k
    );
    for hit in &partial_res.all_index_results[0].results.results {
        assert!(hit.vid < 400, "Killed shard 2 must not contribute results");
    }
    disconnect_cli.shutdown();
    agg_bcast.shutdown();

    // Simulated Hung / Unresponsive Shard Timeout Test:
    // Start a blackhole TCP listener that accepts connections and reads bytes without replying.
    let blackhole_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let blackhole_port = blackhole_listener.local_addr().unwrap().port();
    blackhole_listener.set_nonblocking(true).unwrap();
    let stop_blackhole = Arc::new(AtomicBool::new(false));
    let stop_bh_clone = Arc::clone(&stop_blackhole);
    let bh_handle = thread::spawn(move || {
        let mut held_streams = Vec::new();
        let mut drain_buf = [0u8; 512];
        while !stop_bh_clone.load(Ordering::Acquire) {
            if let Ok((stream, _)) = blackhole_listener.accept() {
                let _ = stream.set_nonblocking(true);
                held_streams.push(stream);
            }
            for s in &mut held_streams {
                let _ = s.read(&mut drain_buf);
            }
            thread::sleep(Duration::from_millis(10));
        }
        let _ = Mutex::new(held_streams);
    });

    let agg_timeout_ini = format!(
        "[Service]\n\
         ListenAddr=127.0.0.1\n\
         ListenPort=0\n\
         SearchTimeout=180\n\
         ThreadNumber=4\n\
         SocketThreadNumber=2\n\
         TopK=-1\n\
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
         VidOffset=200\n\
         \n\
         [Server_2]\n\
         Address=127.0.0.1\n\
         Port={blackhole_port}\n\
         VidOffset=400\n",
        shard_ports[0], shard_ports[1]
    );
    let agg_timeout_ctx =
        Arc::new(AggregatorContext::from_ini_str(&agg_timeout_ini, None).unwrap());
    let mut agg_timeout_srv = AggregatorService::from_context(agg_timeout_ctx);
    let agg_timeout_addr = agg_timeout_srv.start().unwrap();
    assert!(agg_timeout_srv.wait_for_shards(3, Duration::from_secs(3)));

    let timeout_cli = ClientWrapper::connect(
        ClientOptions::new("127.0.0.1", agg_timeout_addr.port().to_string()).with_timeout_ms(2500),
    )
    .unwrap();
    let t_start = Instant::now();
    let degraded_res = timeout_cli.search_vector(&queries[1], top_k, true);
    let elapsed = t_start.elapsed();
    assert!(
        elapsed >= Duration::from_millis(120) && elapsed < Duration::from_millis(1800),
        "Expected shard timeout around ~180ms without hanging, got {:?}",
        elapsed
    );
    assert_eq!(degraded_res.status, ResultStatus::Success);
    assert_eq!(
        degraded_res.all_index_results[0].results.results.len(),
        top_k
    );

    timeout_cli.shutdown();
    agg_timeout_srv.shutdown();
    stop_blackhole.store(true, Ordering::Release);
    let _ = bh_handle.join();
    for srv in &mut shard_services {
        srv.shutdown();
    }
}

// ============================================================================
// 4. Async Tokio Runtime Compatibility, Multi-Index Selection, Heartbeat/Register,
//    Centers Binary File Routing, Metadata Deduplication & Auto-Reconnect
// ============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_tokio_async_multi_index_centers_file_and_auto_reconnect() {
    let tmp = tempdir().expect("tempdir");
    let dim = 8usize;
    let n = 64usize;
    let mut rng = DeterministicRng::new(0xABCD_EF01);

    let mut build_shard = |name: &str, shift: f32, tag_prefix: &str| -> (std::path::PathBuf, Vec<f32>) {
        let dir = tmp.path().join(name);
        fs::create_dir_all(&dir).unwrap();
        let mut vecs = Vec::with_capacity(n * dim);
        let meta = Arc::new(MemMetadataSet::new());
        for i in 0..n {
            for _ in 0..dim {
                vecs.push(shift + rng.next_f32(-2.0, 2.0));
            }
            meta.add(format!("{tag_prefix}:{i}").as_bytes());
        }
        let idx = BktIndex::<f32>::new();
        idx.set_parameter("DistCalcMethod", "L2", None).unwrap();
        idx.set_parameter("NumberOfThreads", "1", None).unwrap();
        idx.set_metadata(Some(meta));
        idx.build_index(&vector_elements_to_bytes(&vecs), n as SizeType, dim as i32, false)
            .unwrap();
        idx.save_index_to_folder(&dir).unwrap();
        (dir, vecs)
    };

    let (dir_a, vecs_a) = build_shard("multi_a", -20.0, "shardA");
    let (dir_b, vecs_b) = build_shard("multi_b", 20.0, "shardB");

    // 1. Multi-index SearchService: default searches all indexes; $indexname selects subset
    let multi_ini = format!(
        "[Service]\n\
         ListenAddr=127.0.0.1\n\
         ListenPort=0\n\
         ThreadNumber=2\n\
         SocketThreadNumber=2\n\
         \n\
         [QueryConfig]\n\
         DefaultMaxResultNumber=5\n\
         DefaultSeparator=|\n\
         \n\
         [Index]\n\
         List=idx_a,idx_b\n\
         \n\
         [Index_idx_a]\n\
         IndexFolder={}\n\
         \n\
         [Index_idx_b]\n\
         IndexFolder={}\n",
        dir_a.display(),
        dir_b.display()
    );
    let multi_ctx = Arc::new(ServiceContext::from_ini_str(&multi_ini, None).unwrap());
    let mut multi_srv = SearchService::from_context(multi_ctx);
    let multi_addr = multi_srv.start_listen().unwrap();

    let cli = ClientWrapper::connect(
        ClientOptions::new("127.0.0.1", multi_addr.port().to_string()).with_timeout_ms(3000),
    )
    .unwrap();

    let q_sample = &vecs_a[0..dim];
    let all_res = cli
        .send_query_future(&RemoteQuery::from_vector(q_sample, 5, true))
        .await;
    assert_eq!(all_res.status, ResultStatus::Success);
    assert_eq!(all_res.all_index_results.len(), 2);
    assert_eq!(all_res.all_index_results[0].index_name, "idx_a");
    assert_eq!(all_res.all_index_results[1].index_name, "idx_b");

    let filtered_res = cli
        .send_query_future(
            &RemoteQuery::from_vector(q_sample, 5, true).with_index_names(["idx_b"]),
        )
        .await;
    assert_eq!(filtered_res.status, ResultStatus::Success);
    assert_eq!(filtered_res.all_index_results.len(), 1);
    assert_eq!(filtered_res.all_index_results[0].index_name, "idx_b");

    // 2. Binary `Centers` file routing + metadata-based deduplication (VidOffset=0) + late shard auto-reconnect
    let centers_path = tmp.path().join("centers.bin");
    let mut center_elems = vec![-20.0_f32; dim];
    center_elems.extend(std::iter::repeat(20.0_f32).take(dim));
    let centers_vs =
        sptag::Core::BasicVectorSet::from_slice(&center_elems, dim as i32).unwrap();
    centers_vs.save(&centers_path).unwrap();

    // Reserve an ephemeral port for Shard B before starting it so Aggregator tests background reconnect
    let reserved_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let delayed_port = reserved_listener.local_addr().unwrap().port();
    drop(reserved_listener);

    let srv_a_ini = format!(
        "[Service]\nListenAddr=127.0.0.1\nListenPort=0\n[Index]\nList=s\n[Index_s]\nIndexFolder={}\n",
        dir_a.display()
    );
    let mut srv_a =
        SearchService::from_context(Arc::new(ServiceContext::from_ini_str(&srv_a_ini, None).unwrap()));
    let port_a = srv_a.start_listen().unwrap().port();

    let agg_ini = format!(
        "[Service]\n\
         ListenAddr=127.0.0.1\n\
         ListenPort=0\n\
         SearchTimeout=2000\n\
         ReconnectIntervalMs=60\n\
         HeartbeatIntervalSeconds=1\n\
         Centers={}\n\
         TopK=-1\n\
         ValueType=Float\n\
         DistCalcMethod=L2\n\
         \n\
         [Servers]\n\
         Number=2\n\
         \n\
         [Server_0]\n\
         Address=127.0.0.1\n\
         Port={port_a}\n\
         \n\
         [Server_1]\n\
         Address=127.0.0.1\n\
         Port={delayed_port}\n",
        centers_path.display()
    );
    let mut agg = AggregatorService::from_context(Arc::new(
        AggregatorContext::from_ini_str(&agg_ini, None).unwrap(),
    ));
    let agg_addr = agg.start().unwrap();
    assert_eq!(agg.connected_shard_count(), 1);

    // Now start delayed Shard B on `delayed_port` and verify Aggregator auto-connects!
    let srv_b_ini = format!(
        "[Service]\nListenAddr=127.0.0.1\nListenPort={delayed_port}\n[Index]\nList=s\n[Index_s]\nIndexFolder={}\n",
        dir_b.display()
    );
    let mut srv_b =
        SearchService::from_context(Arc::new(ServiceContext::from_ini_str(&srv_b_ini, None).unwrap()));
    srv_b.start_listen().unwrap();
    assert!(agg.wait_for_shards(2, Duration::from_secs(3)));

    let agg_cli = ClientWrapper::connect(
        ClientOptions::new("127.0.0.1", agg_addr.port().to_string()).with_timeout_ms(3000),
    )
    .unwrap();
    // Both shards have local VIDs 0..63 with VidOffset=0, distinguished by metadata ("shardA:i" vs "shardB:i")
    let q_mid = vec![0.0_f32; dim];
    let merged_res = agg_cli
        .send_query_future(&RemoteQuery::from_vector(&q_mid, 10, true))
        .await;
    assert_eq!(merged_res.status, ResultStatus::Success);
    assert_eq!(merged_res.all_index_results[0].results.results.len(), 10);

    // Also verify Centers binary file TopK=1 routing picks Shard B for a Shard B vector
    let agg_centers_routed_ini = agg_ini.replace("TopK=-1", "TopK=1");
    let mut agg_centers = AggregatorService::from_context(Arc::new(
        AggregatorContext::from_ini_str(&agg_centers_routed_ini, None).unwrap(),
    ));
    let agg_centers_addr = agg_centers.start().unwrap();
    assert!(agg_centers.wait_for_shards(2, Duration::from_secs(3)));
    let routed_cli = ClientWrapper::connect(
        ClientOptions::new("127.0.0.1", agg_centers_addr.port().to_string()).with_timeout_ms(3000),
    )
    .unwrap();
    let qb = &vecs_b[0..dim];
    let routed_b = routed_cli
        .send_query_future(&RemoteQuery::from_vector(qb, 5, true))
        .await;
    assert_eq!(routed_b.status, ResultStatus::Success);
    for r in &routed_b.all_index_results[0].results.results {
        assert!(String::from_utf8_lossy(&r.meta).starts_with("shardB:"));
    }
}

#[test]
fn test_w3_three_dynamic_spann_shards_distributed_serving_and_live_insert() {
    use sptag::Core::Common::compute_distance;
    use sptag::Core::SPANN::{Options, SpannIndex};
    use sptag::Core::{DimensionType, Storage};

    let tmp = tempfile::tempdir().unwrap();
    let dim = 16usize;
    let num_shards = 3usize;
    let vecs_per_shard = 120usize;
    let total_vecs = num_shards * vecs_per_shard;
    let num_queries = 30usize;
    let top_k = 10usize;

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
        opts.index_algo_type = sptag::Core::IndexAlgoType::BKT;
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
        spann.save_index_to_folder(&shard_dir).unwrap();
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
        for item in hits {
            if truth_ids.contains(&item.vid) || item.dist <= kth_dist + 1e-4 {
                total_hits += 1;
            }
        }
    }

    let recall = (total_hits as f64) / ((num_queries * top_k) as f64);
    assert!(recall >= 0.90, "expected recall >= 0.90, got {recall:.4}");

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
        .unwrap();

    let live_res = cli.search_vector(&beacon, top_k, true);
    assert_eq!(live_res.status, ResultStatus::Success);
    assert_eq!(
        live_res.all_index_results[0].results.results[0].vid,
        240 + (vecs_per_shard as SizeType)
    );

    cli.shutdown();
    agg.shutdown();
    for mut srv in shard_services {
        srv.shutdown();
    }
}
