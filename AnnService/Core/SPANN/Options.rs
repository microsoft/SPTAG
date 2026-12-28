//! SPANN `Options` matching `AnnService/inc/Core/SPANN/Options.h` and `ParameterDefinitionList.h`.

use crate::Core::{
    DistCalcMethod, DimensionType, ErrorCode, IndexAlgoType, IniReader, SizeType, SptagResult,
    Storage, TruthFileType, VectorFileType, VectorValueType, MAX_SIZE,
};
use std::io::Write;
use std::str::FromStr;

fn parse_bool_ci(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    }
}

fn dist_to_str(d: DistCalcMethod) -> &'static str {
    match d {
        DistCalcMethod::L2 => "L2",
        DistCalcMethod::Cosine => "Cosine",
        DistCalcMethod::InnerProduct => "InnerProduct",
        DistCalcMethod::Undefined => "Undefined",
    }
}

fn val_to_str(v: VectorValueType) -> &'static str {
    match v {
        VectorValueType::Int8 => "Int8",
        VectorValueType::UInt8 => "UInt8",
        VectorValueType::Int16 => "Int16",
        VectorValueType::Float => "Float",
        VectorValueType::Undefined => "Undefined",
    }
}

fn algo_to_str(a: IndexAlgoType) -> &'static str {
    match a {
        IndexAlgoType::BKT => "BKT",
        IndexAlgoType::KDT => "KDT",
        IndexAlgoType::SPANN => "SPANN",
        IndexAlgoType::Undefined => "Undefined",
    }
}

fn vft_to_str(f: VectorFileType) -> &'static str {
    match f {
        VectorFileType::DEFAULT => "DEFAULT",
        VectorFileType::XVEC => "XVEC",
        VectorFileType::TXT => "TXT",
        VectorFileType::Undefined => "Undefined",
    }
}

fn tft_to_str(t: TruthFileType) -> &'static str {
    match t {
        TruthFileType::TXT => "TXT",
        TruthFileType::XVEC => "XVEC",
        TruthFileType::DEFAULT => "DEFAULT",
        TruthFileType::Undefined => "Undefined",
    }
}

fn storage_to_str(s: Storage) -> &'static str {
    match s {
        Storage::STATIC => "STATIC",
        Storage::FILEIO => "FILEIO",
        Storage::SPDKIO => "SPDKIO",
        Storage::ROCKSDBIO => "ROCKSDBIO",
        Storage::TIKVIO => "TIKVIO",
        Storage::Undefined => "Undefined",
    }
}

/// Complete SPANN configuration options (`[Base]`, `[SelectHead]`, `[BuildHead]`, `[BuildSSDIndex]`).
#[derive(Debug, Clone)]
pub struct Options {
    // [Base]
    pub value_type: VectorValueType,
    pub dist_calc_method: DistCalcMethod,
    pub index_algo_type: IndexAlgoType,
    pub dim: DimensionType,
    pub vector_path: String,
    pub vector_type: VectorFileType,
    pub vector_size: SizeType,
    pub vector_delimiter: String,
    pub query_path: String,
    pub query_type: VectorFileType,
    pub query_size: SizeType,
    pub query_delimiter: String,
    pub warmup_path: String,
    pub warmup_type: VectorFileType,
    pub warmup_size: SizeType,
    pub warmup_delimiter: String,
    pub truth_path: String,
    pub truth_type: TruthFileType,
    pub generate_truth: bool,
    pub global_id_path: String,
    pub index_directory: String,
    pub head_id_file: String,
    pub delete_id_file: String,
    pub head_vector_file: String,
    pub head_index_folder: String,
    pub ssd_index: String,
    pub delete_head_vectors: bool,
    pub ssd_index_file_num: i32,
    pub quantizer_file_path: String,
    pub dataset_rows_in_block: SizeType,
    pub dataset_capacity: SizeType,

    // [SelectHead]
    pub select_head: bool,
    pub tree_number: i32,
    pub bkt_kmeans_k: i32,
    pub bkt_leaf_size: i32,
    pub samples: i32,
    pub balance_factor: f32,
    pub select_head_number_of_threads: i32,
    pub save_bkt: bool,
    pub analyze_only: bool,
    pub calc_std: bool,
    pub select_dynamically: bool,
    pub no_output: bool,
    pub select_threshold: i32,
    pub split_factor: i32,
    pub split_threshold: i32,
    pub max_random_try_count: i32,
    pub ratio: f64,
    pub head_vector_count: SizeType,
    pub recursive_check_small_cluster: bool,
    pub print_size_count: bool,
    pub select_type: String,
    pub parallel_bkt_build: bool,

    // [BuildHead]
    pub build_head: bool,

    // [BuildSSDIndex]
    pub enable_ssd: bool,
    pub build_ssd_index: bool,
    pub ssd_number_of_threads: i32,
    pub enable_delta_encoding: bool,
    pub enable_posting_list_rearrange: bool,
    pub enable_data_compression: bool,
    pub enable_dict_training: bool,
    pub min_dict_training_buffer_size: i32,
    pub dict_buffer_capacity: i32,
    pub zstd_compress_level: i32,

    pub internal_result_num: i32,
    pub posting_page_limit: i32,
    pub replica_count: i32,
    pub output_empty_replica_id: bool,
    pub batches: i32,
    pub tmpdir: String,
    pub rng_factor: f32,
    pub recall_test_samples: i32,
    pub exclude_head: bool,
    pub posting_vector_limit: i32,
    pub full_deleted_id_file: String,
    pub storage: Storage,
    pub spdk_batch_size: i32,
    pub kv_file: String,
    pub tikv_pd_addresses: String,
    pub tikv_key_prefix: String,
    pub ssd_mapping_file: String,
    pub ssd_info_file: String,
    pub checksum_file: String,
    pub use_direct_io: bool,
    pub buffer_length: i32,
    pub enable_wal: bool,
    pub disable_checkpoint: bool,

    // Multi-chunk posting
    pub use_multi_chunk_posting: bool,
    pub posting_count_cache_capacity: i32,

    // Distributed VersionMap & Routing
    pub distributed_version_map: bool,
    pub search_check_version_map_only_layer0: bool,
    pub tikv_hash_shard_keys: bool,
    pub version_chunk_size: i32,
    pub async_rpc_max_inflight: i32,
    pub remote_lock_ttl_ms: i32,
    pub remote_append_chunk_size: i32,
    pub remote_append_retry: i32,
    pub remote_append_timeout_sec: i32,

    // GPU building
    pub gpu_ssd_num_trees: i32,
    pub gpu_ssd_leaf_size: i32,
    pub num_gpus: i32,

    // Searching
    pub search_result: String,
    pub log_file: String,
    pub qps_limit: i32,
    pub result_num: i32,
    pub truth_result_num: i32,
    pub max_check: i32,
    pub hash_exp: i32,
    pub query_count_limit: i32,
    pub max_dist_ratio: f32,
    pub io_threads: i32,
    pub search_internal_result_num: i32,
    pub search_posting_page_limit: i32,
    pub rerank: i32,
    pub enable_adc: bool,
    pub recall_analysis: bool,
    pub debug_build_internal_result_num: i32,
    pub io_timeout: i32,

    // Calculating
    pub truth_file_prefix: String,
    pub cal_truth: bool,
    pub only_search_final_batch: bool,
    pub search_times: i32,
    pub search_thread_num: i32,
    pub min_internal_result_num: i32,
    pub step_internal_result_num: i32,
    pub max_internal_result_num: i32,

    // Updating (SPFresh Update Test & Dynamic)
    pub update: bool,
    pub in_place: bool,
    pub out_of_place: bool,
    pub latency_limit: f32,
    pub step: i32,
    pub insert_thread_num: i32,
    pub end_vector_num: i32,
    pub persistent_buffer_path: String,
    pub append_thread_num: i32,
    pub reassign_thread_num: i32,
    pub batch: i32,
    pub full_vector_path: String,
    pub update_file_prefix: String,
    pub update_mapping_prefix: String,
    pub days: i32,
    pub delete_qps: i32,
    pub sampling: i32,
    pub show_update_progress: bool,
    pub merge_threshold: i32,
    pub load_all_vectors: bool,
    pub steady_state: bool,
    pub stress_test: bool,

    pub disable_reassign: bool,
    pub search_during_update: bool,
    pub reassign_k: i32,
    pub recovery: bool,
    pub max_file_size: i32,
    pub start_file_size: i32,
    pub growth_file_size: i32,
    pub grow_threshold: f32,
    pub delete_percentage_for_refine: f32,
    pub one_cluster_cut_max: bool,
    pub async_merge_in_search: bool,
    pub consistency_check: bool,
    pub checksum_check: bool,
    pub checksum_in_read: bool,
    pub cache_size: i32,
    pub cache_shards: i32,
    pub async_append_queue_size: i32,
    pub allow_zero_replica: bool,
    pub centering_to_zero: bool,

    // Iterative
    pub head_batch: i32,

    // Multi layers
    pub layers: i32,
    pub resume_layer: i32,
    pub max_id: SizeType,
    pub share_db: bool,

    // Mixed-precision Head + Quantized SSD options
    pub assign_vector_path: String,
    pub rng_backfill: bool,
    pub head_search_beam: i32,
    pub mixed_query_scale: f32,
    pub rabitq_lcb_weight: f32,
    pub query_rng_factor: f32,
    pub insert_max_check: i32,
    pub insert_internal_result_num: i32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            value_type: VectorValueType::Undefined,
            dist_calc_method: DistCalcMethod::Undefined,
            index_algo_type: IndexAlgoType::KDT,
            dim: -1,
            vector_path: String::new(),
            vector_type: VectorFileType::DEFAULT,
            vector_size: -1,
            vector_delimiter: "|".to_string(),
            query_path: String::new(),
            query_type: VectorFileType::Undefined,
            query_size: -1,
            query_delimiter: "|".to_string(),
            warmup_path: String::new(),
            warmup_type: VectorFileType::Undefined,
            warmup_size: -1,
            warmup_delimiter: "|".to_string(),
            truth_path: String::new(),
            truth_type: TruthFileType::Undefined,
            generate_truth: false,
            global_id_path: String::new(),
            index_directory: "SPANN".to_string(),
            head_id_file: "SPTAGHeadVectorIDs.bin".to_string(),
            delete_id_file: "DeletedIDs.bin".to_string(),
            head_vector_file: "SPTAGHeadVectors.bin".to_string(),
            head_index_folder: "HeadIndex".to_string(),
            ssd_index: "SPTAGFullList.bin".to_string(),
            delete_head_vectors: false,
            ssd_index_file_num: 1,
            quantizer_file_path: String::new(),
            dataset_rows_in_block: 1024 * 1024,
            dataset_capacity: MAX_SIZE,

            select_head: false,
            tree_number: 1,
            bkt_kmeans_k: 32,
            bkt_leaf_size: 8,
            samples: 1000,
            balance_factor: -1.0,
            select_head_number_of_threads: 4,
            save_bkt: false,
            analyze_only: false,
            calc_std: false,
            select_dynamically: true,
            no_output: false,
            select_threshold: 6,
            split_factor: 5,
            split_threshold: 25,
            max_random_try_count: 8,
            ratio: 0.2,
            head_vector_count: 0,
            recursive_check_small_cluster: true,
            print_size_count: true,
            select_type: "BKT".to_string(),
            parallel_bkt_build: true,

            build_head: false,

            enable_ssd: false,
            build_ssd_index: false,
            ssd_number_of_threads: 16,
            enable_delta_encoding: false,
            enable_posting_list_rearrange: false,
            enable_data_compression: false,
            enable_dict_training: true,
            min_dict_training_buffer_size: 10_240_000,
            dict_buffer_capacity: 204_800,
            zstd_compress_level: 0,

            internal_result_num: 64,
            posting_page_limit: 3,
            replica_count: 8,
            output_empty_replica_id: false,
            batches: 1,
            tmpdir: ".".to_string(),
            rng_factor: 1.0,
            recall_test_samples: 100,
            exclude_head: true,
            posting_vector_limit: 118,
            full_deleted_id_file: "fulldeleted".to_string(),
            storage: Storage::STATIC,
            spdk_batch_size: 64,
            kv_file: "rocksdb".to_string(),
            tikv_pd_addresses: "127.0.0.1:2379".to_string(),
            tikv_key_prefix: "spann".to_string(),
            ssd_mapping_file: "ssdmapping".to_string(),
            ssd_info_file: "ssdinfo".to_string(),
            checksum_file: "checksum".to_string(),
            use_direct_io: false,
            buffer_length: 3,
            enable_wal: false,
            disable_checkpoint: true,

            use_multi_chunk_posting: false,
            posting_count_cache_capacity: 100_000,

            distributed_version_map: true,
            search_check_version_map_only_layer0: false,
            tikv_hash_shard_keys: false,
            version_chunk_size: 4096,
            async_rpc_max_inflight: 0,
            remote_lock_ttl_ms: 30_000,
            remote_append_chunk_size: 4096,
            remote_append_retry: 3,
            remote_append_timeout_sec: 30,

            gpu_ssd_num_trees: 100,
            gpu_ssd_leaf_size: 200,
            num_gpus: 1,

            search_result: String::new(),
            log_file: String::new(),
            qps_limit: 0,
            result_num: 5,
            truth_result_num: -1,
            max_check: 4096,
            hash_exp: 4,
            query_count_limit: i32::MAX,
            max_dist_ratio: 10000.0,
            io_threads: 4,
            search_internal_result_num: 64,
            search_posting_page_limit: 3,
            rerank: 0,
            enable_adc: false,
            recall_analysis: false,
            debug_build_internal_result_num: 64,
            io_timeout: 30,

            truth_file_prefix: String::new(),
            cal_truth: true,
            only_search_final_batch: false,
            search_times: 1,
            search_thread_num: 2,
            min_internal_result_num: -1,
            step_internal_result_num: -1,
            max_internal_result_num: -1,

            update: false,
            in_place: true,
            out_of_place: false,
            latency_limit: 10.0,
            step: 0,
            insert_thread_num: 1,
            end_vector_num: -1,
            persistent_buffer_path: String::new(),
            append_thread_num: 1,
            reassign_thread_num: 0,
            batch: 1000,
            full_vector_path: String::new(),
            update_file_prefix: String::new(),
            update_mapping_prefix: String::new(),
            days: 0,
            delete_qps: -1,
            sampling: -1,
            show_update_progress: true,
            merge_threshold: 10,
            load_all_vectors: false,
            steady_state: false,
            stress_test: false,

            disable_reassign: false,
            search_during_update: false,
            reassign_k: 64,
            recovery: false,
            max_file_size: 300,
            start_file_size: 10,
            growth_file_size: 10,
            grow_threshold: 0.05,
            delete_percentage_for_refine: 0.4,
            one_cluster_cut_max: false,
            async_merge_in_search: true,
            consistency_check: false,
            checksum_check: false,
            checksum_in_read: false,
            cache_size: 0,
            cache_shards: 1,
            async_append_queue_size: 0,
            allow_zero_replica: false,
            centering_to_zero: false,

            head_batch: 32,

            layers: 1,
            resume_layer: -1,
            max_id: 1_000_000_000 as SizeType,
            share_db: true,

            assign_vector_path: String::new(),
            rng_backfill: false,
            head_search_beam: 0,
            mixed_query_scale: 0.0,
            rabitq_lcb_weight: 0.0,
            query_rng_factor: 0.0,
            insert_max_check: 0,
            insert_internal_result_num: 0,
        }
    }
}

impl Options {
    pub fn set_parameter(&mut self, section: &str, param: &str, value: &str) -> SptagResult<()> {
        let sec = section.trim().to_ascii_lowercase();
        let key = param.trim().to_ascii_lowercase();
        let val = value.trim();

        match sec.as_str() {
            "base" => match key.as_str() {
                "valuetype" => {
                    if let Ok(v) = VectorValueType::from_str(val) {
                        self.value_type = v;
                    }
                }
                "distcalcmethod" => {
                    if let Ok(v) = DistCalcMethod::from_str(val) {
                        self.dist_calc_method = v;
                    }
                }
                "indexalgotype" => {
                    if let Ok(v) = IndexAlgoType::from_str(val) {
                        self.index_algo_type = v;
                    }
                }
                "dim" => {
                    if let Ok(v) = val.parse() {
                        self.dim = v;
                    }
                }
                "vectorpath" => self.vector_path = val.to_string(),
                "vectortype" => {
                    if let Ok(v) = VectorFileType::from_str(val) {
                        self.vector_type = v;
                    }
                }
                "vectorsize" => {
                    if let Ok(v) = val.parse() {
                        self.vector_size = v;
                    }
                }
                "vectordelimiter" => self.vector_delimiter = val.to_string(),
                "querypath" => self.query_path = val.to_string(),
                "querytype" => {
                    if let Ok(v) = VectorFileType::from_str(val) {
                        self.query_type = v;
                    }
                }
                "querysize" => {
                    if let Ok(v) = val.parse() {
                        self.query_size = v;
                    }
                }
                "querydelimiter" => self.query_delimiter = val.to_string(),
                "warmuppath" => self.warmup_path = val.to_string(),
                "warmuptype" => {
                    if let Ok(v) = VectorFileType::from_str(val) {
                        self.warmup_type = v;
                    }
                }
                "warmupsize" => {
                    if let Ok(v) = val.parse() {
                        self.warmup_size = v;
                    }
                }
                "warmupdelimiter" => self.warmup_delimiter = val.to_string(),
                "truthpath" => self.truth_path = val.to_string(),
                "truthtype" => {
                    if let Ok(v) = TruthFileType::from_str(val) {
                        self.truth_type = v;
                    }
                }
                "generatetruth" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.generate_truth = v;
                    }
                }
                "globalidpath" => self.global_id_path = val.to_string(),
                "indexdirectory" => self.index_directory = val.to_string(),
                "headvectorids" => self.head_id_file = val.to_string(),
                "deletedids" => self.delete_id_file = val.to_string(),
                "headvectors" => self.head_vector_file = val.to_string(),
                "headindexfolder" => self.head_index_folder = val.to_string(),
                "ssdindex" => self.ssd_index = val.to_string(),
                "deleteheadvectors" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.delete_head_vectors = v;
                    }
                }
                "ssdindexfilenum" => {
                    if let Ok(v) = val.parse() {
                        self.ssd_index_file_num = v;
                    }
                }
                "quantizerfilepath" => self.quantizer_file_path = val.to_string(),
                "datablocksize" => {
                    if let Ok(v) = val.parse() {
                        self.dataset_rows_in_block = v;
                    }
                }
                "datacapacity" => {
                    if let Ok(v) = val.parse() {
                        self.dataset_capacity = v;
                    }
                }
                _ => {}
            },
            "selecthead" => match key.as_str() {
                "isexecute" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.select_head = v;
                    }
                }
                "treenumber" => {
                    if let Ok(v) = val.parse() {
                        self.tree_number = v;
                    }
                }
                "bktkmeansk" => {
                    if let Ok(v) = val.parse() {
                        self.bkt_kmeans_k = v;
                    }
                }
                "bktleafsize" => {
                    if let Ok(v) = val.parse() {
                        self.bkt_leaf_size = v;
                    }
                }
                "samplesnumber" => {
                    if let Ok(v) = val.parse() {
                        self.samples = v;
                    }
                }
                "bktlambdafactor" => {
                    if let Ok(v) = val.parse() {
                        self.balance_factor = v;
                    }
                }
                "numberofthreads" => {
                    if let Ok(v) = val.parse() {
                        self.select_head_number_of_threads = v;
                    }
                }
                "savebkt" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.save_bkt = v;
                    }
                }
                "analyzeonly" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.analyze_only = v;
                    }
                }
                "calcstd" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.calc_std = v;
                    }
                }
                "selectdynamically" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.select_dynamically = v;
                    }
                }
                "nooutput" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.no_output = v;
                    }
                }
                "selectthreshold" => {
                    if let Ok(v) = val.parse() {
                        self.select_threshold = v;
                    }
                }
                "splitfactor" => {
                    if let Ok(v) = val.parse() {
                        self.split_factor = v;
                    }
                }
                "splitthreshold" => {
                    if let Ok(v) = val.parse() {
                        self.split_threshold = v;
                    }
                }
                "splitmaxtry" => {
                    if let Ok(v) = val.parse() {
                        self.max_random_try_count = v;
                    }
                }
                "ratio" => {
                    if let Ok(v) = val.parse() {
                        self.ratio = v;
                    }
                }
                "count" => {
                    if let Ok(v) = val.parse() {
                        self.head_vector_count = v;
                    }
                }
                "recursivechecksmallcluster" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.recursive_check_small_cluster = v;
                    }
                }
                "printsizecount" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.print_size_count = v;
                    }
                }
                "selectheadtype" => self.select_type = val.to_string(),
                "parallelbktbuild" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.parallel_bkt_build = v;
                    }
                }
                _ => {}
            },
            "buildhead" => {
                if key == "isexecute" {
                    if let Some(v) = parse_bool_ci(val) {
                        self.build_head = v;
                    }
                }
            }
            "buildssdindex" => match key.as_str() {
                "isexecute" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.enable_ssd = v;
                    }
                }
                "buildssdindex" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.build_ssd_index = v;
                    }
                }
                "numberofthreads" => {
                    if let Ok(v) = val.parse() {
                        self.ssd_number_of_threads = v;
                    }
                }
                "enabledeltaencoding" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.enable_delta_encoding = v;
                    }
                }
                "enablepostinglistrearrange" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.enable_posting_list_rearrange = v;
                    }
                }
                "enabledatacompression" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.enable_data_compression = v;
                    }
                }
                "enabledicttraining" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.enable_dict_training = v;
                    }
                }
                "mindicttrainingbuffersize" => {
                    if let Ok(v) = val.parse() {
                        self.min_dict_training_buffer_size = v;
                    }
                }
                "dictbuffercapacity" => {
                    if let Ok(v) = val.parse() {
                        self.dict_buffer_capacity = v;
                    }
                }
                "zstdcompresslevel" => {
                    if let Ok(v) = val.parse() {
                        self.zstd_compress_level = v;
                    }
                }
                "internalresultnum" => {
                    if let Ok(v) = val.parse() {
                        self.internal_result_num = v;
                    }
                }
                "postingpagelimit" => {
                    if let Ok(v) = val.parse() {
                        self.posting_page_limit = v;
                    }
                }
                "replicacount" => {
                    if let Ok(v) = val.parse() {
                        self.replica_count = v;
                    }
                }
                "outputemptyreplicaid" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.output_empty_replica_id = v;
                    }
                }
                "batches" => {
                    if let Ok(v) = val.parse() {
                        self.batches = v;
                    }
                }
                "tmpdir" => self.tmpdir = val.to_string(),
                "rngfactor" => {
                    if let Ok(v) = val.parse() {
                        self.rng_factor = v;
                    }
                }
                "recalltestsamplenumber" => {
                    if let Ok(v) = val.parse() {
                        self.recall_test_samples = v;
                    }
                }
                "excludehead" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.exclude_head = v;
                    }
                }
                "postingvectorlimit" => {
                    if let Ok(v) = val.parse() {
                        self.posting_vector_limit = v;
                    }
                }
                "fulldeletedidfile" => self.full_deleted_id_file = val.to_string(),
                "storage" => {
                    if let Ok(v) = Storage::from_str(val) {
                        self.storage = v;
                    }
                }
                "spdkbatchsize" => {
                    if let Ok(v) = val.parse() {
                        self.spdk_batch_size = v;
                    }
                }
                "kvfile" => self.kv_file = val.to_string(),
                "tikvpdaddresses" => self.tikv_pd_addresses = val.to_string(),
                "tikvkeyprefix" => self.tikv_key_prefix = val.to_string(),
                "ssdmappingfile" => self.ssd_mapping_file = val.to_string(),
                "ssdinfofile" => self.ssd_info_file = val.to_string(),
                "checksumfile" => self.checksum_file = val.to_string(),
                "usedirectio" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.use_direct_io = v;
                    }
                }
                "bufferlength" => {
                    if let Ok(v) = val.parse() {
                        self.buffer_length = v;
                    }
                }
                "enablewal" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.enable_wal = v;
                    }
                }
                "disablecheckpoint" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.disable_checkpoint = v;
                    }
                }
                "usemultichunkposting" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.use_multi_chunk_posting = v;
                    }
                }
                "postingcountcachecapacity" => {
                    if let Ok(v) = val.parse() {
                        self.posting_count_cache_capacity = v;
                    }
                }
                "distributedversionmap" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.distributed_version_map = v;
                    }
                }
                "searchcheckversionmaponlylayer0" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.search_check_version_map_only_layer0 = v;
                    }
                }
                "tikvhashshardkeys" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.tikv_hash_shard_keys = v;
                    }
                }
                "insertmaxcheck" => {
                    if let Ok(v) = val.parse() {
                        self.insert_max_check = v;
                    }
                }
                "insertinternalresultnum" => {
                    if let Ok(v) = val.parse() {
                        self.insert_internal_result_num = v;
                    }
                }
                "versionchunksize" => {
                    if let Ok(v) = val.parse() {
                        self.version_chunk_size = v;
                    }
                }
                "asyncrpcmaxinflight" => {
                    if let Ok(v) = val.parse() {
                        self.async_rpc_max_inflight = v;
                    }
                }
                "remotelockttlms" => {
                    if let Ok(v) = val.parse() {
                        self.remote_lock_ttl_ms = v;
                    }
                }
                "remoteappendchunksize" => {
                    if let Ok(v) = val.parse() {
                        self.remote_append_chunk_size = v;
                    }
                }
                "remoteappendretry" => {
                    if let Ok(v) = val.parse() {
                        self.remote_append_retry = v;
                    }
                }
                "remoteappendtimeoutsec" => {
                    if let Ok(v) = val.parse() {
                        self.remote_append_timeout_sec = v;
                    }
                }
                "gpussdnumtrees" => {
                    if let Ok(v) = val.parse() {
                        self.gpu_ssd_num_trees = v;
                    }
                }
                "gpussdleafsize" => {
                    if let Ok(v) = val.parse() {
                        self.gpu_ssd_leaf_size = v;
                    }
                }
                "numgpus" => {
                    if let Ok(v) = val.parse() {
                        self.num_gpus = v;
                    }
                }
                "searchresult" => self.search_result = val.to_string(),
                "logfile" => self.log_file = val.to_string(),
                "qpslimit" => {
                    if let Ok(v) = val.parse() {
                        self.qps_limit = v;
                    }
                }
                "resultnum" => {
                    if let Ok(v) = val.parse() {
                        self.result_num = v;
                    }
                }
                "truthresultnum" => {
                    if let Ok(v) = val.parse() {
                        self.truth_result_num = v;
                    }
                }
                "maxcheck" => {
                    if let Ok(v) = val.parse() {
                        self.max_check = v;
                    }
                }
                "hashtableexponent" => {
                    if let Ok(v) = val.parse() {
                        self.hash_exp = v;
                    }
                }
                "querycountlimit" => {
                    if let Ok(v) = val.parse() {
                        self.query_count_limit = v;
                    }
                }
                "maxdistratio" => {
                    if let Ok(v) = val.parse() {
                        self.max_dist_ratio = v;
                    }
                }
                "iothreadsperhandler" | "iothreads" => {
                    if let Ok(v) = val.parse() {
                        self.io_threads = v;
                    }
                }
                "searchinternalresultnum" => {
                    if let Ok(v) = val.parse() {
                        self.search_internal_result_num = v;
                    }
                }
                "searchpostingpagelimit" => {
                    if let Ok(v) = val.parse() {
                        self.search_posting_page_limit = v;
                    }
                }
                "rerank" => {
                    if let Ok(v) = val.parse() {
                        self.rerank = v;
                    }
                }
                "enableadc" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.enable_adc = v;
                    }
                }
                "recallanalysis" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.recall_analysis = v;
                    }
                }
                "debugbuildinternalresultnum" => {
                    if let Ok(v) = val.parse() {
                        self.debug_build_internal_result_num = v;
                    }
                }
                "iotimeout" => {
                    if let Ok(v) = val.parse() {
                        self.io_timeout = v;
                    }
                }
                "truthfileprefix" => self.truth_file_prefix = val.to_string(),
                "caltruth" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.cal_truth = v;
                    }
                }
                "onlysearchfinalbatch" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.only_search_final_batch = v;
                    }
                }
                "searchtimes" => {
                    if let Ok(v) = val.parse() {
                        self.search_times = v;
                    }
                }
                "searchthreadnum" => {
                    if let Ok(v) = val.parse() {
                        self.search_thread_num = v;
                    }
                }
                "mininternalresultnum" => {
                    if let Ok(v) = val.parse() {
                        self.min_internal_result_num = v;
                    }
                }
                "stepinternalresultnum" => {
                    if let Ok(v) = val.parse() {
                        self.step_internal_result_num = v;
                    }
                }
                "maxinternalresultnum" => {
                    if let Ok(v) = val.parse() {
                        self.max_internal_result_num = v;
                    }
                }
                "update" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.update = v;
                    }
                }
                "inplace" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.in_place = v;
                    }
                }
                "outofplace" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.out_of_place = v;
                    }
                }
                "latencylimit" => {
                    if let Ok(v) = val.parse() {
                        self.latency_limit = v;
                    }
                }
                "step" => {
                    if let Ok(v) = val.parse() {
                        self.step = v;
                    }
                }
                "insertthreadnum" => {
                    if let Ok(v) = val.parse() {
                        self.insert_thread_num = v;
                    }
                }
                "endvectornum" => {
                    if let Ok(v) = val.parse() {
                        self.end_vector_num = v;
                    }
                }
                "persistentbufferpath" => self.persistent_buffer_path = val.to_string(),
                "appendthreadnum" => {
                    if let Ok(v) = val.parse() {
                        self.append_thread_num = v;
                    }
                }
                "reassignthreadnum" => {
                    if let Ok(v) = val.parse() {
                        self.reassign_thread_num = v;
                    }
                }
                "batch" => {
                    if let Ok(v) = val.parse() {
                        self.batch = v;
                    }
                }
                "fullvectorpath" => self.full_vector_path = val.to_string(),
                "updatefileprefix" => self.update_file_prefix = val.to_string(),
                "updatemappingprefix" => self.update_mapping_prefix = val.to_string(),
                "days" => {
                    if let Ok(v) = val.parse() {
                        self.days = v;
                    }
                }
                "deleteqps" => {
                    if let Ok(v) = val.parse() {
                        self.delete_qps = v;
                    }
                }
                "sampling" => {
                    if let Ok(v) = val.parse() {
                        self.sampling = v;
                    }
                }
                "showupdateprogress" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.show_update_progress = v;
                    }
                }
                "mergethreshold" => {
                    if let Ok(v) = val.parse() {
                        self.merge_threshold = v;
                    }
                }
                "loadallvectors" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.load_all_vectors = v;
                    }
                }
                "steadystate" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.steady_state = v;
                    }
                }
                "stresstest" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.stress_test = v;
                    }
                }
                "disablereassign" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.disable_reassign = v;
                    }
                }
                "searchduringupdate" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.search_during_update = v;
                    }
                }
                "reassignk" => {
                    if let Ok(v) = val.parse() {
                        self.reassign_k = v;
                    }
                }
                "recovery" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.recovery = v;
                    }
                }
                "maxsizegb" | "maxfilesizegb" => {
                    if let Ok(v) = val.parse() {
                        self.max_file_size = v;
                    }
                }
                "startfilesizegb" => {
                    if let Ok(v) = val.parse() {
                        self.start_file_size = v;
                    }
                }
                "growthfilesizegb" => {
                    if let Ok(v) = val.parse() {
                        self.growth_file_size = v;
                    }
                }
                "growththreshold" => {
                    if let Ok(v) = val.parse() {
                        self.grow_threshold = v;
                    }
                }
                "deletepercentageforrefine" => {
                    if let Ok(v) = val.parse() {
                        self.delete_percentage_for_refine = v;
                    }
                }
                "oneclustercutmax" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.one_cluster_cut_max = v;
                    }
                }
                "asyncmergeinsearch" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.async_merge_in_search = v;
                    }
                }
                "consistencycheck" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.consistency_check = v;
                    }
                }
                "checksumcheck" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.checksum_check = v;
                    }
                }
                "checksuminread" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.checksum_in_read = v;
                    }
                }
                "cachesizegb" => {
                    if let Ok(v) = val.parse() {
                        self.cache_size = v;
                    }
                }
                "cacheshards" => {
                    if let Ok(v) = val.parse() {
                        self.cache_shards = v;
                    }
                }
                "asyncappendqueuesize" => {
                    if let Ok(v) = val.parse() {
                        self.async_append_queue_size = v;
                    }
                }
                "allowzeroreplica" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.allow_zero_replica = v;
                    }
                }
                "centeringtozero" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.centering_to_zero = v;
                    }
                }
                "iterativesearchheadbatch" => {
                    if let Ok(v) = val.parse() {
                        self.head_batch = v;
                    }
                }
                "layers" => {
                    if let Ok(v) = val.parse() {
                        self.layers = v;
                    }
                }
                "resumelayer" => {
                    if let Ok(v) = val.parse() {
                        self.resume_layer = v;
                    }
                }
                "maxid" => {
                    if let Ok(v) = val.parse() {
                        self.max_id = v;
                    }
                }
                "sharedb" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.share_db = v;
                    }
                }
                "assignvectorpath" => self.assign_vector_path = val.to_string(),
                "rngbackfill" => {
                    if let Some(v) = parse_bool_ci(val) {
                        self.rng_backfill = v;
                    }
                }
                "headsearchbeam" => {
                    if let Ok(v) = val.parse() {
                        self.head_search_beam = v;
                    }
                }
                "mixedqueryscale" => {
                    if let Ok(v) = val.parse() {
                        self.mixed_query_scale = v;
                    }
                }
                "rabitqlcbweight" => {
                    if let Ok(v) = val.parse() {
                        self.rabitq_lcb_weight = v;
                    }
                }
                "queryrngfactor" => {
                    if let Ok(v) = val.parse() {
                        self.query_rng_factor = v;
                    }
                }
                _ => {}
            },
            _ => {}
        }
        Ok(())
    }

    pub fn get_parameter(&self, section: &str, param: &str) -> String {
        let sec = section.trim().to_ascii_lowercase();
        let key = param.trim().to_ascii_lowercase();

        match sec.as_str() {
            "base" => match key.as_str() {
                "valuetype" => val_to_str(self.value_type).to_string(),
                "distcalcmethod" => dist_to_str(self.dist_calc_method).to_string(),
                "indexalgotype" => algo_to_str(self.index_algo_type).to_string(),
                "dim" => self.dim.to_string(),
                "vectorpath" => self.vector_path.clone(),
                "vectortype" => vft_to_str(self.vector_type).to_string(),
                "vectorsize" => self.vector_size.to_string(),
                "vectordelimiter" => self.vector_delimiter.clone(),
                "querypath" => self.query_path.clone(),
                "querytype" => vft_to_str(self.query_type).to_string(),
                "querysize" => self.query_size.to_string(),
                "querydelimiter" => self.query_delimiter.clone(),
                "warmuppath" => self.warmup_path.clone(),
                "warmuptype" => vft_to_str(self.warmup_type).to_string(),
                "warmupsize" => self.warmup_size.to_string(),
                "warmupdelimiter" => self.warmup_delimiter.clone(),
                "truthpath" => self.truth_path.clone(),
                "truthtype" => tft_to_str(self.truth_type).to_string(),
                "generatetruth" => self.generate_truth.to_string(),
                "globalidpath" => self.global_id_path.clone(),
                "indexdirectory" => self.index_directory.clone(),
                "headvectorids" => self.head_id_file.clone(),
                "deletedids" => self.delete_id_file.clone(),
                "headvectors" => self.head_vector_file.clone(),
                "headindexfolder" => self.head_index_folder.clone(),
                "ssdindex" => self.ssd_index.clone(),
                "deleteheadvectors" => self.delete_head_vectors.to_string(),
                "ssdindexfilenum" => self.ssd_index_file_num.to_string(),
                "quantizerfilepath" => self.quantizer_file_path.clone(),
                "datablocksize" => self.dataset_rows_in_block.to_string(),
                "datacapacity" => self.dataset_capacity.to_string(),
                _ => String::new(),
            },
            "selecthead" => match key.as_str() {
                "isexecute" => self.select_head.to_string(),
                "treenumber" => self.tree_number.to_string(),
                "bktkmeansk" => self.bkt_kmeans_k.to_string(),
                "bktleafsize" => self.bkt_leaf_size.to_string(),
                "samplesnumber" => self.samples.to_string(),
                "bktlambdafactor" => self.balance_factor.to_string(),
                "numberofthreads" => self.select_head_number_of_threads.to_string(),
                "savebkt" => self.save_bkt.to_string(),
                "analyzeonly" => self.analyze_only.to_string(),
                "calcstd" => self.calc_std.to_string(),
                "selectdynamically" => self.select_dynamically.to_string(),
                "nooutput" => self.no_output.to_string(),
                "selectthreshold" => self.select_threshold.to_string(),
                "splitfactor" => self.split_factor.to_string(),
                "splitthreshold" => self.split_threshold.to_string(),
                "splitmaxtry" => self.max_random_try_count.to_string(),
                "ratio" => self.ratio.to_string(),
                "count" => self.head_vector_count.to_string(),
                "recursivechecksmallcluster" => self.recursive_check_small_cluster.to_string(),
                "printsizecount" => self.print_size_count.to_string(),
                "selectheadtype" => self.select_type.clone(),
                "parallelbktbuild" => self.parallel_bkt_build.to_string(),
                _ => String::new(),
            },
            "buildhead" => {
                if key == "isexecute" {
                    self.build_head.to_string()
                } else {
                    String::new()
                }
            }
            "buildssdindex" => match key.as_str() {
                "isexecute" => self.enable_ssd.to_string(),
                "buildssdindex" => self.build_ssd_index.to_string(),
                "numberofthreads" => self.ssd_number_of_threads.to_string(),
                "enabledeltaencoding" => self.enable_delta_encoding.to_string(),
                "enablepostinglistrearrange" => self.enable_posting_list_rearrange.to_string(),
                "enabledatacompression" => self.enable_data_compression.to_string(),
                "enabledicttraining" => self.enable_dict_training.to_string(),
                "mindicttrainingbuffersize" => self.min_dict_training_buffer_size.to_string(),
                "dictbuffercapacity" => self.dict_buffer_capacity.to_string(),
                "zstdcompresslevel" => self.zstd_compress_level.to_string(),
                "internalresultnum" => self.internal_result_num.to_string(),
                "postingpagelimit" => self.posting_page_limit.to_string(),
                "replicacount" => self.replica_count.to_string(),
                "outputemptyreplicaid" => self.output_empty_replica_id.to_string(),
                "batches" => self.batches.to_string(),
                "tmpdir" => self.tmpdir.clone(),
                "rngfactor" => self.rng_factor.to_string(),
                "recalltestsamplenumber" => self.recall_test_samples.to_string(),
                "excludehead" => self.exclude_head.to_string(),
                "postingvectorlimit" => self.posting_vector_limit.to_string(),
                "fulldeletedidfile" => self.full_deleted_id_file.clone(),
                "storage" => storage_to_str(self.storage).to_string(),
                "spdkbatchsize" => self.spdk_batch_size.to_string(),
                "kvfile" => self.kv_file.clone(),
                "tikvpdaddresses" => self.tikv_pd_addresses.clone(),
                "tikvkeyprefix" => self.tikv_key_prefix.clone(),
                "ssdmappingfile" => self.ssd_mapping_file.clone(),
                "ssdinfofile" => self.ssd_info_file.clone(),
                "checksumfile" => self.checksum_file.clone(),
                "usedirectio" => self.use_direct_io.to_string(),
                "bufferlength" => self.buffer_length.to_string(),
                "enablewal" => self.enable_wal.to_string(),
                "disablecheckpoint" => self.disable_checkpoint.to_string(),
                "usemultichunkposting" => self.use_multi_chunk_posting.to_string(),
                "postingcountcachecapacity" => self.posting_count_cache_capacity.to_string(),
                "distributedversionmap" => self.distributed_version_map.to_string(),
                "searchcheckversionmaponlylayer0" => {
                    self.search_check_version_map_only_layer0.to_string()
                }
                "versionchunksize" => self.version_chunk_size.to_string(),
                "asyncrpcmaxinflight" => self.async_rpc_max_inflight.to_string(),
                "resultnum" => self.result_num.to_string(),
                "truthresultnum" => self.truth_result_num.to_string(),
                "maxcheck" => self.max_check.to_string(),
                "hashtableexponent" => self.hash_exp.to_string(),
                "maxdistratio" => self.max_dist_ratio.to_string(),
                "iothreadsperhandler" => self.io_threads.to_string(),
                "searchinternalresultnum" => self.search_internal_result_num.to_string(),
                "searchpostingpagelimit" => self.search_posting_page_limit.to_string(),
                "rerank" => self.rerank.to_string(),
                "enableadc" => self.enable_adc.to_string(),
                "iotimeout" => self.io_timeout.to_string(),
                "searchthreadnum" => self.search_thread_num.to_string(),
                "update" => self.update.to_string(),
                "inplace" => self.in_place.to_string(),
                "outofplace" => self.out_of_place.to_string(),
                "latencylimit" => self.latency_limit.to_string(),
                "step" => self.step.to_string(),
                "insertthreadnum" => self.insert_thread_num.to_string(),
                "endvectornum" => self.end_vector_num.to_string(),
                "persistentbufferpath" => self.persistent_buffer_path.clone(),
                "appendthreadnum" => self.append_thread_num.to_string(),
                "reassignthreadnum" => self.reassign_thread_num.to_string(),
                "batch" => self.batch.to_string(),
                "mergethreshold" => self.merge_threshold.to_string(),
                "disablereassign" => self.disable_reassign.to_string(),
                "reassignk" => self.reassign_k.to_string(),
                "recovery" => self.recovery.to_string(),
                "deletepercentageforrefine" => self.delete_percentage_for_refine.to_string(),
                "iterativesearchheadbatch" => self.head_batch.to_string(),
                "layers" => self.layers.to_string(),
                "resumelayer" => self.resume_layer.to_string(),
                "maxid" => self.max_id.to_string(),
                "sharedb" => self.share_db.to_string(),
                "assignvectorpath" => self.assign_vector_path.clone(),
                "rngbackfill" => self.rng_backfill.to_string(),
                "headsearchbeam" => self.head_search_beam.to_string(),
                "mixedqueryscale" => self.mixed_query_scale.to_string(),
                "rabitqlcbweight" => self.rabitq_lcb_weight.to_string(),
                "queryrngfactor" => self.query_rng_factor.to_string(),
                "tikvhashshardkeys" => self.tikv_hash_shard_keys.to_string(),
                "insertmaxcheck" => self.insert_max_check.to_string(),
                "insertinternalresultnum" => self.insert_internal_result_num.to_string(),
                _ => String::new(),
            },
            _ => String::new(),
        }
    }

    pub fn load_from_ini(&mut self, reader: &IniReader) -> SptagResult<()> {
        for section in ["Base", "SelectHead", "BuildHead", "BuildSSDIndex"] {
            for (k, v) in reader.get_parameters(section) {
                self.set_parameter(section, k, v)?;
            }
        }
        Ok(())
    }

    pub fn save_config(&self, out: &mut dyn Write, top_params: &[(String, String)]) -> SptagResult<()> {
        writeln!(out, "[Index]").map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "IndexAlgoType=SPANN").map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ValueType={}", val_to_str(self.value_type)).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out).map_err(|_| ErrorCode::DiskIOFail)?;

        writeln!(out, "[Base]").map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ValueType={}", val_to_str(self.value_type)).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "DistCalcMethod={}", dist_to_str(self.dist_calc_method)).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "IndexAlgoType={}", algo_to_str(self.index_algo_type)).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "Dim={}", self.dim).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "VectorSize={}", self.vector_size).map_err(|_| ErrorCode::DiskIOFail)?;
        if !self.vector_path.is_empty() {
            writeln!(out, "VectorPath={}", self.vector_path).map_err(|_| ErrorCode::DiskIOFail)?;
            writeln!(out, "VectorType={:?}", self.vector_type).map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if !self.query_path.is_empty() {
            writeln!(out, "QueryPath={}", self.query_path).map_err(|_| ErrorCode::DiskIOFail)?;
            writeln!(out, "QueryType={:?}", self.query_type).map_err(|_| ErrorCode::DiskIOFail)?;
            writeln!(out, "QuerySize={}", self.query_size).map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if !self.truth_path.is_empty() {
            writeln!(out, "TruthPath={}", self.truth_path).map_err(|_| ErrorCode::DiskIOFail)?;
            writeln!(out, "TruthType={:?}", self.truth_type).map_err(|_| ErrorCode::DiskIOFail)?;
        }
        writeln!(out, "IndexDirectory={}", self.index_directory).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "HeadVectorIDs={}", self.head_id_file).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "HeadVectors={}", self.head_vector_file).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "HeadIndexFolder={}", self.head_index_folder).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "SSDIndex={}", self.ssd_index).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "SSDIndexFileNum={}", self.ssd_index_file_num).map_err(|_| ErrorCode::DiskIOFail)?;
        if !self.quantizer_file_path.is_empty() {
            writeln!(out, "QuantizerFilePath={}", self.quantizer_file_path).map_err(|_| ErrorCode::DiskIOFail)?;
        }
        writeln!(out, "DataBlockSize={}", self.dataset_rows_in_block).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "DataCapacity={}", self.dataset_capacity).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out).map_err(|_| ErrorCode::DiskIOFail)?;

        writeln!(out, "[SelectHead]").map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "isExecute={}", self.select_head).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "TreeNumber={}", self.tree_number).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "BKTKmeansK={}", self.bkt_kmeans_k).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "BKTLeafSize={}", self.bkt_leaf_size).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "SamplesNumber={}", self.samples).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "BKTLambdaFactor={}", self.balance_factor).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "NumberOfThreads={}", self.select_head_number_of_threads).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "Ratio={}", self.ratio).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "Count={}", self.head_vector_count).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "SelectHeadType={}", self.select_type).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ParallelBKTBuild={}", self.parallel_bkt_build).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out).map_err(|_| ErrorCode::DiskIOFail)?;

        writeln!(out, "[BuildHead]").map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "isExecute={}", self.build_head).map_err(|_| ErrorCode::DiskIOFail)?;
        for (k, v) in top_params {
            if !k.eq_ignore_ascii_case("isExecute") {
                writeln!(out, "{}={}", k, v).map_err(|_| ErrorCode::DiskIOFail)?;
            }
        }
        writeln!(out).map_err(|_| ErrorCode::DiskIOFail)?;

        writeln!(out, "[BuildSSDIndex]").map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "isExecute={}", self.enable_ssd).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "BuildSsdIndex={}", self.build_ssd_index).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "NumberOfThreads={}", self.ssd_number_of_threads).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "EnableDeltaEncoding={}", self.enable_delta_encoding).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "EnablePostingListRearrange={}", self.enable_posting_list_rearrange).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "EnableDataCompression={}", self.enable_data_compression).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "EnableDictTraining={}", self.enable_dict_training).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ZstdCompressLevel={}", self.zstd_compress_level).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "InternalResultNum={}", self.internal_result_num).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "PostingPageLimit={}", self.posting_page_limit).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ReplicaCount={}", self.replica_count).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "RNGFactor={}", self.rng_factor).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ExcludeHead={}", self.exclude_head).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "PostingVectorLimit={}", self.posting_vector_limit).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "Storage={}", storage_to_str(self.storage)).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "KVFile={}", self.kv_file).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "TiKVPDAddresses={}", self.tikv_pd_addresses).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "TiKVKeyPrefix={}", self.tikv_key_prefix).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "SsdMappingFile={}", self.ssd_mapping_file).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "SsdInfoFile={}", self.ssd_info_file).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ChecksumFile={}", self.checksum_file).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "BufferLength={}", self.buffer_length).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "EnableWAL={}", self.enable_wal).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "DisableCheckpoint={}", self.disable_checkpoint)
            .map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "UseMultiChunkPosting={}", self.use_multi_chunk_posting).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "PostingCountCacheCapacity={}", self.posting_count_cache_capacity).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "DistributedVersionMap={}", self.distributed_version_map).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "SearchCheckVersionMapOnlyLayer0={}", self.search_check_version_map_only_layer0).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ResultNum={}", self.result_num).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "MaxCheck={}", self.max_check).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "HashTableExponent={}", self.hash_exp).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "MaxDistRatio={}", self.max_dist_ratio).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "SearchInternalResultNum={}", self.search_internal_result_num).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "SearchPostingPageLimit={}", self.search_posting_page_limit).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "SpdkBatchSize={}", self.spdk_batch_size).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "Rerank={}", self.rerank).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "EnableADC={}", self.enable_adc).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "Update={}", self.update).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "InPlace={}", self.in_place).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "OutOfPlace={}", self.out_of_place).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "MergeThreshold={}", self.merge_threshold).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "DisableReassign={}", self.disable_reassign).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ReassignK={}", self.reassign_k).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "AppendThreadNum={}", self.append_thread_num).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ReassignThreadNum={}", self.reassign_thread_num).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "InsertThreadNum={}", self.insert_thread_num).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "SearchThreadNum={}", self.search_thread_num).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "LatencyLimit={}", self.latency_limit).map_err(|_| ErrorCode::DiskIOFail)?;
        if self.step > 0 {
            writeln!(out, "Step={}", self.step).map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if self.batches > 0 {
            writeln!(out, "Batches={}", self.batches).map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if self.end_vector_num > 0 {
            writeln!(out, "EndVectorNum={}", self.end_vector_num).map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if !self.full_vector_path.is_empty() {
            writeln!(out, "FullVectorPath={}", self.full_vector_path).map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if !self.update_file_prefix.is_empty() {
            writeln!(out, "UpdateFilePrefix={}", self.update_file_prefix).map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if !self.truth_file_prefix.is_empty() {
            writeln!(out, "TruthFilePrefix={}", self.truth_file_prefix).map_err(|_| ErrorCode::DiskIOFail)?;
        }
        writeln!(out, "CalTruth={}", self.cal_truth).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "PersistentBufferPath={}", self.persistent_buffer_path).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "IterativeSearchHeadBatch={}", self.head_batch).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "DeletePercentageForRefine={}", self.delete_percentage_for_refine).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "OneClusterCutMax={}", self.one_cluster_cut_max).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "AsyncMergeInSearch={}", self.async_merge_in_search).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ConsistencyCheck={}", self.consistency_check).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ChecksumCheck={}", self.checksum_check).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ChecksumInRead={}", self.checksum_in_read).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "AllowZeroReplica={}", self.allow_zero_replica).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "SteadyState={}", self.steady_state).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "MaxSizeGB={}", self.max_file_size).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "StartFileSizeGB={}", self.start_file_size).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "GrowthFileSizeGB={}", self.growth_file_size).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "GrowthThreshold={}", self.grow_threshold).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "Layers={}", self.layers).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "MaxID={}", self.max_id).map_err(|_| ErrorCode::DiskIOFail)?;
        writeln!(out, "ShareDB={}", self.share_db).map_err(|_| ErrorCode::DiskIOFail)?;
        if self.tikv_hash_shard_keys {
            writeln!(out, "TiKVHashShardKeys=true").map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if self.insert_max_check > 0 {
            writeln!(out, "InsertMaxCheck={}", self.insert_max_check)
                .map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if self.insert_internal_result_num > 0 {
            writeln!(out, "InsertInternalResultNum={}", self.insert_internal_result_num)
                .map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if !self.assign_vector_path.is_empty() {
            writeln!(out, "AssignVectorPath={}", self.assign_vector_path)
                .map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if self.rng_backfill {
            writeln!(out, "RNGBackfill={}", self.rng_backfill)
                .map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if self.head_search_beam > 0 {
            writeln!(out, "HeadSearchBeam={}", self.head_search_beam)
                .map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if self.mixed_query_scale > 0.0 {
            writeln!(out, "MixedQueryScale={}", self.mixed_query_scale)
                .map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if self.rabitq_lcb_weight != 0.0 {
            writeln!(out, "RabitqLcbWeight={}", self.rabitq_lcb_weight)
                .map_err(|_| ErrorCode::DiskIOFail)?;
        }
        if self.query_rng_factor > 0.0 {
            writeln!(out, "QueryRngFactor={}", self.query_rng_factor)
                .map_err(|_| ErrorCode::DiskIOFail)?;
        }
        Ok(())
    }
}
