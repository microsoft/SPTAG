//! `SpannIndex<T>` top-level SPANN/SPFresh index orchestrator.
//! Owned by Wave 2 `w2-spann-dynamic`.

use crate::Core::SPANN::Distributed::{InsertDelivery, WorkerNode};
use crate::Core::SPANN::extra_dynamic_searcher::ExtraDynamicSearcher;
use crate::Core::SPANN::spann_result_iterator::SpannResultIterator;
use crate::Core::SPANN::options::Options;
use crate::SSDServing::select_head::select_head_internal;
use crate::Core::SPANN::shared_index_state::SharedIndexState;
use crate::Core::SPANN::extra_static_searcher::ExtraStaticSearcher;
use crate::Core::SPANN::stats::SearchStats;
use crate::Core::SPANN::iextra_searcher::{IExtraSearcher, SpannParentOps};
use crate::Core::SPANN::extra_workspace::ExtraWorkSpace;
use crate::Core::SPANN::SpannIndexOps;
use crate::Core::{
    create_vector_reader, BasicResult, BasicVectorSet, Dataset, DefaultVectorReader, DimensionType,
    DistCalcMethod, ErrorCode, IQuantizer, IndexAlgoType, IniReader, KeyValueIO, MemMetadataSet,
    MemoryVectorReader, MetadataSet, QueryResult, ReaderOptions, SizeType, SptagResult, Storage,
    VectorElement, VectorFileType, VectorIndex, VectorSetReader, VectorValueType, EPSILON,
    MAX_DIST,
};
use crate::Core::Graph::{
    create_instance, load_index_from_folder as load_mem_index_from_folder,
    query_add_point, query_sort_result, ResultIterator,
};
use crate::Quantizer::load_quantizer_from_file;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub struct SpannIndex<T: VectorElement> {
    state: Arc<SharedIndexState<T>>,
}

impl<T: VectorElement> Default for SpannIndex<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: VectorElement> SpannIndex<T> {
    pub fn new() -> Self {
        let mut opts = Options::default();
        opts.value_type = T::VALUE_TYPE;
        Self::from_options(opts)
    }

    pub fn from_options(mut opts: Options) -> Self {
        opts.value_type = T::VALUE_TYPE;
        Self {
            state: Arc::new(SharedIndexState::new(opts)),
        }
    }

    fn from_shared_state(state: Arc<SharedIndexState<T>>) -> Self {
        Self { state }
    }

    /// Injects or clears a pre-configured `KeyValueIO` backend (e.g. `TikvIo` with custom limits or `MemoryKV`).
    pub fn set_shared_db(&self, db: Option<Arc<dyn KeyValueIO>>) {
        *self.state.shared_db.write() = db;
    }

    pub fn shared_db(&self) -> Option<Arc<dyn KeyValueIO>> {
        self.state.shared_db.read().clone()
    }

    pub fn shared_state(&self) -> &Arc<SharedIndexState<T>> {
        &self.state
    }

    pub fn dynamic_searcher(&self, layer: usize) -> Option<Arc<ExtraDynamicSearcher<T>>> {
        self.state
            .dynamic_searchers
            .read()
            .get(layer)
            .and_then(|o| o.clone())
    }

    /// Binds (or detaches) a distributed `WorkerNode` across all dynamic SPANN layers.
    pub fn set_worker(&self, router: Option<Arc<WorkerNode>>) -> SptagResult<()> {
        let searchers = self.state.dynamic_searchers.read().clone();
        for dyn_opt in searchers {
            if let Some(ds) = dyn_opt {
                ds.set_worker(router.clone())?;
            }
        }
        Ok(())
    }

    pub fn load_index_from_folder(folder: &Path) -> SptagResult<Self> {
        let idx = Self::new();
        idx.load_from_folder(folder)?;
        Ok(idx)
    }

    /// Publishes an immutable cold SPANN base index (`SPB1` manifest + 256 KiB SHA-256 paged blobs)
    /// into TiKV `hs/base/v1/*`, 1:1 compatible with C++ `Index<T>::PublishDistributedBase`.
    pub fn publish_distributed_base(dir: &Path, pd: &str, prefix: &str, shards: i32) -> bool {
        crate::Core::SPANN::distributed_base::publish_distributed_base::<T>(dir, pd, prefix, shards)
    }

    /// Provisions and opens a stateless SPANN worker on an empty local directory `local_root`
    /// directly from TiKV `hs/base/v1/root` + `HeadSyncLog::read_base_cut`, 1:1 compatible
    /// with C++ `Index<T>::OpenDistributedBase`.
    pub fn open_distributed_base(
        local_root: &Path,
        pd: &str,
        prefix: &str,
    ) -> Option<Arc<Self>> {
        crate::Core::SPANN::distributed_base::open_distributed_base::<T>(local_root, pd, prefix)
    }

    /// Loads SPANN index from `folder`, preserving recovery flags (`recovery`, `enable_wal`,
    /// `persistent_buffer_path`) if already configured on `self`.
    pub fn load_from_folder(&self, folder: &Path) -> SptagResult<()> {
        let ini_path = folder.join("indexloader.ini");
        let mut ini = IniReader::new();
        ini.load_ini_file(&ini_path)?;

        let (pre_recovery, pre_wal, pre_pb_path, pre_pd, pre_prefix) = {
            let g = self.state.options.read();
            (
                g.recovery,
                g.enable_wal,
                g.persistent_buffer_path.clone(),
                g.tikv_pd_addresses.clone(),
                g.tikv_key_prefix.clone(),
            )
        };

        {
            let mut opts = self.state.options.read().clone();
            opts.load_from_ini(&ini)?;
            opts.value_type = T::VALUE_TYPE;
            opts.index_directory = folder.to_string_lossy().into_owned();
            if pre_recovery {
                opts.recovery = true;
            }
            if pre_wal {
                opts.enable_wal = true;
            }
            if !pre_pb_path.is_empty() {
                opts.persistent_buffer_path = pre_pb_path;
            }
            if pre_pd != "127.0.0.1:2379" && !pre_pd.is_empty() {
                opts.tikv_pd_addresses = pre_pd;
            }
            if pre_prefix != "spann" && !pre_prefix.is_empty() {
                opts.tikv_key_prefix = pre_prefix;
            }
            self.state.options.store(opts);
        }

        // Capture `[BuildHead]` custom parameters
        {
            let mut top_params = self.state.top_parameters.write();
            top_params.clear();
            for (k, v) in ini.get_parameters("BuildHead") {
                if !k.eq_ignore_ascii_case("isExecute") {
                    top_params.push((k.to_string(), v.to_string()));
                }
            }
        }

        let opts_snap = self.state.options.read().clone();
        if !opts_snap.persistent_buffer_path.is_empty()
            && opts_snap.persistent_buffer_path != ":memory:"
        {
            let _ = fs::create_dir_all(&opts_snap.persistent_buffer_path);
        }

        // Load quantizer if configured
        if !opts_snap.quantizer_file_path.is_empty() {
            let q_direct = Path::new(&opts_snap.quantizer_file_path);
            let q_in_folder = folder.join(&opts_snap.quantizer_file_path);
            let resolved_q = if q_in_folder.exists() {
                Some(q_in_folder)
            } else if q_direct.exists() {
                Some(q_direct.to_path_buf())
            } else {
                None
            };
            if let Some(qp) = resolved_q {
                if let Some(q) = load_quantizer_from_file(&qp)? {
                    q.set_enable_adc(opts_snap.enable_adc);
                    self.state.quantizer.store(Some(q));
                }
            }
        }

        // Load metadata if `[MetaData]` section exists
        if ini.does_section_exist("MetaData") {
            let m_file = ini.get_parameter("MetaData", "MetaDataFilePath", "metadata.bin".to_string());
            let mi_file = ini.get_parameter(
                "MetaData",
                "MetaDataIndexPath",
                "metadataIndex.bin".to_string(),
            );
            let mp = folder.join(&m_file);
            let mip = folder.join(&mi_file);
            if mp.exists() && mip.exists() {
                let mut mf = BufReader::new(File::open(&mp).map_err(|_| ErrorCode::FailedOpenFile)?);
                let mut mif =
                    BufReader::new(File::open(&mip).map_err(|_| ErrorCode::FailedOpenFile)?);
                let mem_meta = MemMetadataSet::load_from_readers(&mut mf, &mut mif, 0, -1)?;
                let meta_arc: Arc<dyn MetadataSet> = Arc::new(mem_meta);
                let with_map = ini
                    .get_parameter("MetaData", "MetaDataToVectorIndex", "false".to_string())
                    .eq_ignore_ascii_case("true");
                if with_map {
                    let mut map = HashMap::new();
                    for vid in 0..meta_arc.count() {
                        if let Some(b) = meta_arc.get_metadata(vid) {
                            map.insert(b, vid);
                        }
                    }
                    *self.state.meta_to_vec.write() = Some(map);
                }
                self.state.metadata.store(Some(meta_arc));
            }
        }

        let opts_snap = self.state.options.read().clone();
        let quantizer_snap = self.state.quantizer.read().clone();
        let stored_dim = if let Some(ref q) = quantizer_snap {
            q.num_subvectors()
        } else {
            opts_snap.dim
        };
        let stored_bytes = self.state.stored_vector_bytes();
        let expected_digest = self.state.head_gen.lock().distributed_base_digest.clone();

        if let Some(installed) = crate::Core::SPANN::head_generation::try_load_installed_heads(
            &opts_snap,
            stored_dim,
            stored_bytes,
            &expected_digest,
            quantizer_snap.as_ref(),
        )? {
            let top_idx = installed.top_index;
            if top_idx.get_vector_value_type() == VectorValueType::UInt8 {
                if let Some(q) = quantizer_snap.clone() {
                    top_idx.set_quantizer(Some(q));
                    top_idx.set_quantizer_adc(opts_snap.enable_adc);
                }
            }
            let _ = top_idx.set_parameter(
                "NumberOfThreads",
                &opts_snap.ssd_number_of_threads.to_string(),
                None,
            );
            let _ = top_idx.set_parameter("RebuildThreads", "1", None);
            let _ = top_idx.set_parameter("MaxCheck", &opts_snap.max_check.to_string(), None);
            let _ = top_idx.set_parameter(
                "HashTableExponent",
                &opts_snap.hash_exp.to_string(),
                None,
            );
            self.state
                .replace_top_local_to_global_slots(&installed.local_to_global);
            self.state.numa_top_replicas.store(Vec::new());
            self.state.top_index.store(Some(top_idx));
            *self.state.head_gen.lock() = installed.tracker;
        } else {
            // Load top in-memory head index (from `persistent_buffer_path` if `recovery` is active)
            let head_folder = if opts_snap.recovery
                && !opts_snap.persistent_buffer_path.is_empty()
                && opts_snap.persistent_buffer_path != ":memory:"
            {
                let ckpt_head =
                    Path::new(&opts_snap.persistent_buffer_path).join(&opts_snap.head_index_folder);
                if ckpt_head.exists() {
                    ckpt_head
                } else {
                    folder.join(&opts_snap.head_index_folder)
                }
            } else {
                folder.join(&opts_snap.head_index_folder)
            };

            let top_idx = load_mem_index_from_folder(&head_folder)?;
            if top_idx.get_vector_value_type() == VectorValueType::UInt8 {
                if let Some(q) = quantizer_snap.clone() {
                    top_idx.set_quantizer(Some(q));
                    top_idx.set_quantizer_adc(opts_snap.enable_adc);
                }
            }
            let _ = top_idx.set_parameter(
                "NumberOfThreads",
                &opts_snap.ssd_number_of_threads.to_string(),
                None,
            );
            let _ = top_idx.set_parameter("RebuildThreads", "1", None);
            let _ = top_idx.set_parameter("MaxCheck", &opts_snap.max_check.to_string(), None);
            let _ =
                top_idx.set_parameter("HashTableExponent", &opts_snap.hash_exp.to_string(), None);

            // Load `top_local_to_global_id`
            let head_id_path = if opts_snap.recovery
                && !opts_snap.persistent_buffer_path.is_empty()
                && opts_snap.persistent_buffer_path != ":memory:"
            {
                let ckpt_hid =
                    Path::new(&opts_snap.persistent_buffer_path).join(&opts_snap.head_id_file);
                if ckpt_hid.exists() {
                    ckpt_hid
                } else {
                    folder.join(&opts_snap.head_id_file)
                }
            } else {
                folder.join(&opts_snap.head_id_file)
            };

            self.state.top_local_to_global_id.load_from_file(
                &head_id_path,
                opts_snap.dataset_rows_in_block,
                opts_snap.dataset_capacity,
            )?;
            self.state
                .rebuild_top_global_to_local(top_idx.get_num_samples());
            self.state.numa_top_replicas.store(Vec::new());
            self.state.top_index.store(Some(top_idx));
            let prev_digest = self.state.head_gen.lock().distributed_base_digest.clone();
            *self.state.head_gen.lock() = crate::Core::SPANN::head_generation::HeadGenTracker {
                distributed_base_digest: prev_digest,
                ..crate::Core::SPANN::head_generation::HeadGenTracker::default()
            };
        }

        self.state.allocator.set_vector_size(opts_snap.vector_size);

        if opts_snap.share_db
            && opts_snap.storage != Storage::STATIC
            && self.state.shared_db.read().is_none()
        {
            let db = crate::Core::SPANN::iextra_searcher::SpannParentOps::prepare_db(self.state.as_ref(), 0)?;
            *self.state.shared_db.write() = Some(db);
        }

        let layers = opts_snap.layers.max(1) as usize;
        let mut built_layers: Vec<Option<Arc<dyn IExtraSearcher>>> = vec![None; layers];
        let mut max_replayed: i32 = -1;
        let parent_ops = self.state.parent_handle();

        // Initialize from top disk layer down to layer 0 so upper layers exist during WAL replay!
        self.state.dynamic_searchers.store(Vec::new());
        for layer_idx in (0..layers).rev() {
            let mut layer_opts = self.state.options.read().clone();
            let (searcher, dyn_opt): (
                Arc<dyn IExtraSearcher>,
                Option<Arc<ExtraDynamicSearcher<T>>>,
            ) = if layer_opts.storage == Storage::STATIC {
                (
                    Arc::new(ExtraStaticSearcher::<T>::new(
                        layer_idx,
                        Arc::clone(&parent_ops),
                    )),
                    None,
                )
            } else {
                let db_opt = if layer_opts.share_db {
                    self.state.shared_db.read().clone()
                } else {
                    None
                };
                let dyn_s = Arc::new(ExtraDynamicSearcher::<T>::new(
                    &mut layer_opts,
                    layer_idx,
                    Arc::clone(&parent_ops),
                    db_opt,
                )?);
                if !dyn_s.available() {
                    return Err(ErrorCode::Fail);
                }
                (
                    Arc::clone(&dyn_s) as Arc<dyn IExtraSearcher>,
                    Some(dyn_s),
                )
            };

            // Publish upper layers into `state.extra_searchers` progressively so lower layer WAL replay
            // can search/split against `layer + 1`!
            built_layers[layer_idx] = Some(Arc::clone(&searcher));
            self.state.extra_searchers.update(|es_guard| {
                es_guard.resize_with(layers, || {
                    Arc::new(ExtraStaticSearcher::<T>::new(0, Arc::clone(&parent_ops)))
                });
                es_guard[layer_idx] = Arc::clone(&searcher);
            });
            self.state.dynamic_searchers.update(|ds_guard| {
                ds_guard.resize_with(layers, || None);
                ds_guard[layer_idx] = dyn_opt.clone();
            });

            if !searcher.load_index(&mut layer_opts) {
                return Err(ErrorCode::Fail);
            }
            if layer_idx == 0 {
                if let Some(ref ds) = dyn_opt {
                    max_replayed = max_replayed.max(ds.max_known_vid());
                }
                let samples = searcher.get_num_samples();
                if samples > 0 {
                    max_replayed = max_replayed.max((samples - 1) as i32);
                }
            }
            self.state.options.store(layer_opts);
        }

        if max_replayed >= 0 {
            let min_vec_sz = (max_replayed as SizeType) + 1;
            self.state.allocator.bump_vector_size_at_least(min_vec_sz);
            self.state.options.update(|og| {
                if og.vector_size < min_vec_sz {
                    og.vector_size = min_vec_sz;
                }
            });
        }

        self.state.refresh_numa_top_replicas();
        self.state.ready.store(true, Ordering::Release);
        Ok(())
    }

    pub fn get_options(&self) -> Options {
        self.state.options.read().clone()
    }

    pub fn set_options(&self, mut opts: Options) {
        opts.value_type = T::VALUE_TYPE;
        if opts.vector_size > 0 {
            self.state.allocator.set_vector_size(opts.vector_size);
        }
        self.state.options.store(opts);
    }

    pub fn update_options(&self, f: impl FnOnce(&mut Options)) {
        self.state.options.update(|guard| {
            f(guard);
            guard.value_type = T::VALUE_TYPE;
        });
    }

    pub fn memory_index(&self) -> Option<Arc<dyn VectorIndex>> {
        self.state.top_index.read().clone()
    }

    pub fn disk_index(&self, layer: usize) -> Option<Arc<dyn IExtraSearcher>> {
        self.state.extra_searchers.read().get(layer).cloned()
    }

    pub fn build_index_from_options(&self, normalized: bool) -> SptagResult<()> {
        let opts = self.state.options.read().clone();
        let quantizer = self.state.quantizer.read().clone();
        let threads = opts.ssd_number_of_threads.max(1) as u32;
        let (vt, dim) = if let Some(ref q) = quantizer {
            (VectorValueType::UInt8, q.num_subvectors())
        } else {
            (T::VALUE_TYPE, opts.dim)
        };

        let reader_opts = ReaderOptions::new(vt, dim, opts.vector_type)
            .with_delimiter(&opts.vector_delimiter)
            .with_threads(threads)
            .with_normalized(normalized);

        let mut reader = create_vector_reader(reader_opts)?;
        let need_base_vectors = opts.select_head || opts.build_ssd_index;
        if need_base_vectors && !opts.vector_path.is_empty() {
            let load_ok = match reader.load_file(&opts.vector_path) {
                Ok(()) if opts.vector_type == VectorFileType::DEFAULT => {
                    let v1 = reader.get_vector_set(0, 1);
                    if let (Ok(one), Ok(mut f)) = (&v1, File::open(&opts.vector_path)) {
                        use std::io::Read;
                        let mut hdr = [0u8; 8];
                        if f.read_exact(&mut hdr).is_ok() {
                            let cnt =
                                i32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as SizeType;
                            let fdim = if let Some(ref q) = quantizer {
                                if opts.dim > 0 {
                                    opts.dim
                                } else {
                                    q.reconstruct_dim()
                                }
                            } else {
                                one.dimension()
                            };
                            self.state.options.update(|og| {
                                og.vector_size = cnt;
                                if og.dim <= 0 {
                                    og.dim = fdim;
                                }
                            });
                            self.state.allocator.set_vector_size(cnt);
                            if self.state.metadata.read().is_none() {
                                if let Ok(Some(meta)) = reader.get_metadata_set() {
                                    self.state.metadata.store(Some(meta));
                                }
                            }
                            return self.build_index_internal(reader.as_ref());
                        }
                    }
                    v1
                }
                Ok(()) => reader.get_all_vectors(),
                Err(e) => Err(e),
            };
            let vs = match (load_ok, quantizer.as_ref()) {
                (Ok(v), _) => v,
                (Err(_), Some(q)) => {
                    // Fallback: `VectorPath` contains unquantized reconstruction-type vectors; quantize on the fly.
                    let raw_opts = ReaderOptions::new(
                        q.reconstruct_type(),
                        q.reconstruct_dim(),
                        opts.vector_type,
                    )
                    .with_delimiter(&opts.vector_delimiter)
                    .with_threads(threads)
                    .with_normalized(normalized);
                    let mut raw_reader = create_vector_reader(raw_opts)?;
                    raw_reader.load_file(&opts.vector_path)?;
                    let mut raw_vs = raw_reader.get_all_vectors()?;
                    if opts.dist_calc_method == DistCalcMethod::Cosine && !normalized {
                        raw_vs.normalize(threads as usize);
                    }
                    let n = raw_vs.count().max(0) as usize;
                    let sub_dim = q.num_subvectors();
                    let sub_u = sub_dim.max(1) as usize;
                    let mut codes = vec![0u8; n * sub_u];
                    for i in 0..n {
                        let row = raw_vs.get_vector(i as SizeType).ok_or(ErrorCode::LackOfInputs)?;
                        q.quantize_vector(row, &mut codes[i * sub_u..(i + 1) * sub_u], false);
                    }
                    let q_vs =
                        BasicVectorSet::from_bytes(codes, VectorValueType::UInt8, sub_dim, n as SizeType)?;
                    if let Ok(Some(meta)) = raw_reader.get_metadata_set() {
                        self.state.metadata.store(Some(meta));
                    }
                    reader = Box::new(MemoryVectorReader::new(
                        ReaderOptions::new(VectorValueType::UInt8, sub_dim, VectorFileType::DEFAULT)
                            .with_threads(threads)
                            .with_normalized(true),
                        q_vs.clone(),
                    ));
                    q_vs
                }
                (Err(e), None) => return Err(e),
            };

            let cnt = vs.count();
            let fdim = if let Some(ref q) = quantizer {
                if opts.dim > 0 {
                    opts.dim
                } else {
                    q.reconstruct_dim()
                }
            } else {
                vs.dimension()
            };
            self.state.options.update(|og| {
                og.vector_size = cnt;
                if og.dim <= 0 {
                    og.dim = fdim;
                }
            });
            self.state.allocator.set_vector_size(cnt);
            if self.state.metadata.read().is_none() {
                if let Ok(Some(meta)) = reader.get_metadata_set() {
                    self.state.metadata.store(Some(meta));
                }
            }
        }

        self.build_index_internal(reader.as_ref())
    }

    fn build_index_internal(&self, base_reader: &dyn VectorSetReader) -> SptagResult<()> {
        let init_opts = self.state.options.read().clone();
        // During index construction (`SelectHead`, `BuildHead`, `BuildSSDIndex`), all vector-to-vector
        // comparisons operate on stored `u8` codewords (SDC), never on query ADC LUTs.
        let desired_adc = init_opts.enable_adc;
        if let Some(q) = self.state.quantizer.read().as_ref() {
            q.set_enable_adc(false);
        }
        let is_mem_dir =
            init_opts.index_directory.is_empty() || init_opts.index_directory == ":memory:";
        if !is_mem_dir {
            fs::create_dir_all(&init_opts.index_directory)
                .map_err(|_| ErrorCode::FailedCreateFile)?;
        }
        if !init_opts.persistent_buffer_path.is_empty()
            && init_opts.persistent_buffer_path != ":memory:"
        {
            fs::create_dir_all(&init_opts.persistent_buffer_path)
                .map_err(|_| ErrorCode::FailedCreateFile)?;
        }

        if init_opts.share_db
            && init_opts.storage != Storage::STATIC
            && self.state.shared_db.read().is_none()
        {
            let db = crate::Core::SPANN::iextra_searcher::SpannParentOps::prepare_db(self.state.as_ref(), 0)?;
            *self.state.shared_db.write() = Some(db);
        }

        let layers = init_opts.layers.max(1) as usize;
        let orig_head_id_file = init_opts.head_id_file.clone();
        let orig_head_vec_file = init_opts.head_vector_file.clone();
        let orig_head_idx_folder = init_opts.head_index_folder.clone();

        let set_layer_paths = |opts: &mut Options, layer: usize| {
            if layers > 1 && layer < layers - 1 {
                let suffix = format!("_layer{}", layer);
                opts.head_id_file = format!("{}{}", orig_head_id_file, suffix);
                opts.head_vector_file = format!("{}{}", orig_head_vec_file, suffix);
                opts.head_index_folder = format!("{}{}", orig_head_idx_folder, suffix);
            } else {
                opts.head_id_file = orig_head_id_file.clone();
                opts.head_vector_file = orig_head_vec_file.clone();
                opts.head_index_folder = orig_head_idx_folder.clone();
            }
        };

        self.state.extra_searchers.store(Vec::new());
        self.state.dynamic_searchers.store(Vec::new());
        self.state.top_index.store(None);
        self.state.numa_top_replicas.store(Vec::new());

        // Optional external global_id_path for layer 0
        let mut cur_local_to_global: Vec<SizeType> = Vec::new();
        if !init_opts.global_id_path.is_empty() && Path::new(&init_opts.global_id_path).exists() {
            let ds = Dataset::<SizeType>::new();
            if ds
                .load_from_file(
                    Path::new(&init_opts.global_id_path),
                    init_opts.dataset_rows_in_block,
                    init_opts.dataset_capacity,
                )
                .is_ok()
            {
                for r in 0..ds.rows() {
                    if let Some(gid) = ds.with_row(r, |row| row[0]) {
                        cur_local_to_global.push(gid);
                    }
                }
            }
        }

        let mut prev_head_vectors: Option<BasicVectorSet> = None;

        for layer in 0..layers {
            let need_return_head_vs = layer + 1 < layers;
            self.state
                .options
                .update(|og| set_layer_paths(og, layer));
            self.state.top_index.store(None);
            self.state.numa_top_replicas.store(Vec::new());

            let build_res = if layer == 0 {
                self.build_index_internal_layer(
                    base_reader,
                    &cur_local_to_global,
                    need_return_head_vs,
                )
            } else if let Some(ref prev_vs) = prev_head_vectors {
                let r_opts = ReaderOptions::new(
                    prev_vs.value_type(),
                    prev_vs.dimension(),
                    VectorFileType::DEFAULT,
                )
                .with_normalized(true);
                let mem_reader = MemoryVectorReader::new(r_opts, prev_vs.clone());
                self.build_index_internal_layer(
                    &mem_reader,
                    &cur_local_to_global,
                    need_return_head_vs,
                )
            } else {
                // Disk fallback if `prev_head_vectors` wasn't in memory
                let mut prev_opts = self.state.options.read().clone();
                set_layer_paths(&mut prev_opts, layer - 1);
                let prev_path = Path::new(&prev_opts.index_directory).join(&prev_opts.head_vector_file);
                let quant = self.state.quantizer.read().clone();
                let (vt, dim) = if let Some(ref q) = quant {
                    (VectorValueType::UInt8, q.num_subvectors())
                } else {
                    (T::VALUE_TYPE, prev_opts.dim)
                };
                let mut d_reader = DefaultVectorReader::new(
                    ReaderOptions::new(vt, dim, VectorFileType::DEFAULT).with_normalized(true),
                );
                d_reader.load_path(&prev_path)?;
                self.build_index_internal_layer(
                    &d_reader,
                    &cur_local_to_global,
                    need_return_head_vs,
                )
            };

            let (layer_head_vs, layer_head_global_ids) = match build_res {
                Ok(pair) => pair,
                Err(err) => {
                    if let Some(q) = self.state.quantizer.read().as_ref() {
                        q.set_enable_adc(desired_adc);
                    }
                    self.state.options.update(|og| {
                        og.head_id_file = orig_head_id_file.clone();
                        og.head_vector_file = orig_head_vec_file.clone();
                        og.head_index_folder = orig_head_idx_folder.clone();
                    });
                    return Err(err);
                }
            };

            prev_head_vectors = Some(layer_head_vs);
            cur_local_to_global = layer_head_global_ids;
        }

        if let Some(q) = self.state.quantizer.read().as_ref() {
            q.set_enable_adc(desired_adc);
        }
        if let Some(top) = self.state.top_index.read().as_ref() {
            if top.get_vector_value_type() == VectorValueType::UInt8 {
                top.set_quantizer_adc(desired_adc);
            }
        }

        self.state.options.update(|og| {
            og.head_id_file = orig_head_id_file;
            og.head_vector_file = orig_head_vec_file;
            og.head_index_folder = orig_head_idx_folder;
        });

        // Remove last layer's temporary head vector file matching `SPANNIndex.cpp` line 1640,
        // and write `indexloader.ini` so `index_directory` is immediately loadable.
        let any_build =
            init_opts.select_head || init_opts.build_head || init_opts.build_ssd_index;
        if !is_mem_dir && any_build {
            let final_opts = self.state.options.read().clone();
            let last_hv = Path::new(&final_opts.index_directory).join(&final_opts.head_vector_file);
            if init_opts.select_head && last_hv.exists() {
                let _ = fs::remove_file(last_hv);
            }
            let _ = self.write_index_ini(Path::new(&final_opts.index_directory));
        }

        self.state.refresh_numa_top_replicas();
        self.state.ready.store(true, Ordering::Release);
        Ok(())
    }

    /// Builds one SPANN layer (`SelectHead` -> `BuildHead` -> `BuildSSDIndex`) and returns
    /// `(selected_head_vectors, mapped_global_head_ids)` for the next upper layer (if any).
    fn build_index_internal_layer(
        &self,
        reader: &dyn VectorSetReader,
        local_to_global: &[SizeType],
        need_return_head_vs: bool,
    ) -> SptagResult<(BasicVectorSet, Vec<SizeType>)> {
        use crate::Core::SPANN::extra_dynamic_searcher::BuildVectorSource;

        let mut opts = self.state.options.read().clone();
        let is_mem_dir = opts.index_directory.is_empty() || opts.index_directory == ":memory:";
        let quantizer = self.state.quantizer.read().clone();

        // 1. SelectHead
        let mut in_mem_head_vs: Option<BasicVectorSet> = None;
        let mut in_mem_head_local_ids: Option<Vec<SizeType>> = None;

        if opts.select_head && self.state.top_index.read().is_none() {
            let selected = if let Some(ref q) = quantizer {
                select_head_internal::<u8>(&mut opts, reader, Some(Arc::clone(q)))?
            } else {
                select_head_internal::<T>(&mut opts, reader, None)?
            };

            if selected.is_empty() {
                return Err(ErrorCode::Fail);
            }

            let mut sorted_sel = selected;
            sorted_sel.sort_unstable();
            sorted_sel.dedup();

            let disk_hv_ready = !opts.no_output
                && !is_mem_dir
                && Path::new(&opts.index_directory)
                    .join(&opts.head_vector_file)
                    .is_file()
                && Path::new(&opts.index_directory)
                    .join(&opts.head_id_file)
                    .is_file();

            if !disk_hv_ready {
                let mut full_vs = reader.get_all_vectors()?;
                if opts.dist_calc_method == DistCalcMethod::Cosine
                    && !reader.is_normalized()
                    && quantizer.is_none()
                {
                    full_vs.normalize(opts.select_head_number_of_threads.max(1) as usize);
                }

                let mut head_vs = BasicVectorSet::new(full_vs.value_type(), full_vs.dimension());
                for &hid in &sorted_sel {
                    let row = full_vs.get_vector(hid).ok_or(ErrorCode::VectorNotFound)?;
                    head_vs.append_vector(row)?;
                }

                if !opts.no_output && !is_mem_dir {
                    let dir = Path::new(&opts.index_directory);
                    fs::create_dir_all(dir).map_err(|_| ErrorCode::FailedCreateFile)?;
                    let hv_path = dir.join(&opts.head_vector_file);
                    let hid_path = dir.join(&opts.head_id_file);
                    if !hv_path.exists() {
                        head_vs.save(&hv_path)?;
                    }
                    if !hid_path.exists() {
                        let id_ds = Dataset::<SizeType>::with_shape(
                            sorted_sel.len() as SizeType,
                            1,
                            opts.dataset_rows_in_block,
                            opts.dataset_capacity,
                            Some(&sorted_sel),
                        );
                        id_ds.save_to_file(&hid_path)?;
                    }
                }

                in_mem_head_vs = Some(head_vs);
            }

            in_mem_head_local_ids = Some(sorted_sel);
            self.state.options.store(opts.clone());
        }

        let (head_vt, head_dim) = if let Some(ref q) = quantizer {
            (VectorValueType::UInt8, q.num_subvectors())
        } else {
            (T::VALUE_TYPE, opts.dim)
        };

        // Resolve unmapped `head_local_ids` (`0..prev_layer_count`)
        let head_local_ids: Vec<SizeType> = match in_mem_head_local_ids {
            Some(ids) => ids,
            None => {
                let ds = Dataset::<SizeType>::new();
                ds.load_from_file(
                    &Path::new(&opts.index_directory).join(&opts.head_id_file),
                    opts.dataset_rows_in_block,
                    opts.dataset_capacity,
                )?;
                let mut v = Vec::with_capacity(ds.rows().max(0) as usize);
                for i in 0..ds.rows() {
                    if let Some(id) = ds.with_row(i, |r| r[0]) {
                        v.push(id);
                    }
                }
                v
            }
        };

        // 2. BuildHead
        if opts.build_head && self.state.top_index.read().is_none() {
            let (vt, dims) = (head_vt, head_dim);

            let top_idx = create_instance(opts.index_algo_type, vt)
                .ok_or(ErrorCode::FailedParseValue)?;
            let dist_str = opts.get_parameter("Base", "DistCalcMethod");
            let _ = top_idx.set_parameter("DistCalcMethod", &dist_str, None);
            let _ = top_idx.set_parameter(
                "ParallelBKTBuild",
                if opts.parallel_bkt_build {
                    "true"
                } else {
                    "false"
                },
                None,
            );
            top_idx.set_quantizer(quantizer.clone());

            for (k, v) in self.state.top_parameters.read().iter() {
                let _ = top_idx.set_parameter(k, v, None);
            }

            if let Some(ref vs) = in_mem_head_vs {
                top_idx.build_index(vs.data(), vs.count(), dims, true)?;
                if !need_return_head_vs {
                    in_mem_head_vs = None;
                }
            } else if is_mem_dir {
                return Err(ErrorCode::FailedOpenFile);
            } else {
                let hv_path = Path::new(&opts.index_directory).join(&opts.head_vector_file);
                let head_src: BuildVectorSource = {
                    #[cfg(target_os = "linux")]
                    {
                        match BuildVectorSource::try_mmap_default(&hv_path, vt, dims) {
                            Some(m) => m,
                            None => BuildVectorSource::Owned(BasicVectorSet::load(&hv_path, vt)?),
                        }
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        BuildVectorSource::Owned(BasicVectorSet::load(&hv_path, vt)?)
                    }
                };
                top_idx.build_index(head_src.data(), head_src.count(), dims, true)?;
                drop(head_src);
            }

            if !is_mem_dir {
                let head_folder = Path::new(&opts.index_directory).join(&opts.head_index_folder);
                top_idx.save_index_to_folder(&head_folder)?;
                drop(top_idx);
                let reloaded = load_mem_index_from_folder(&head_folder)?;
                if reloaded.get_vector_value_type() == VectorValueType::UInt8 {
                    reloaded.set_quantizer(quantizer.clone());
                }
                self.state.top_index.store(Some(reloaded));
            } else {
                self.state.top_index.store(Some(top_idx));
            }
        }

        let head_vs = if need_return_head_vs {
            match in_mem_head_vs {
                Some(vs) => vs,
                None if !is_mem_dir => {
                    let hv_path = Path::new(&opts.index_directory).join(&opts.head_vector_file);
                    if hv_path.is_file() {
                        BasicVectorSet::load(&hv_path, head_vt)?
                    } else {
                        BasicVectorSet::new(head_vt, head_dim)
                    }
                }
                None => BasicVectorSet::new(head_vt, head_dim),
            }
        } else {
            BasicVectorSet::new(head_vt, head_dim)
        };

        // 3. BuildSSDIndex
        let mut mapped_global_head_ids = head_local_ids.clone();
        if opts.enable_ssd {
            if self.state.top_index.read().is_none() {
                let head_folder = Path::new(&opts.index_directory).join(&opts.head_index_folder);
                let loaded_top = load_mem_index_from_folder(&head_folder)?;
                for (k, v) in self.state.top_parameters.read().iter() {
                    let _ = loaded_top.set_parameter(k, v, None);
                }
                self.state.top_index.store(Some(loaded_top));
            }
            let top_idx = self
                .state
                .top_index
                .read()
                .clone()
                .ok_or(ErrorCode::EmptyIndex)?;
            if top_idx.get_vector_value_type() == VectorValueType::UInt8 {
                top_idx.set_quantizer(quantizer.clone());
            }
            if top_idx.get_vector_value_type() != T::VALUE_TYPE && quantizer.is_none() {
                return Err(ErrorCode::Fail);
            }

            let _ = top_idx.set_parameter(
                "NumberOfThreads",
                &opts.ssd_number_of_threads.to_string(),
                None,
            );
            let build_rebuild_threads = if opts.build_ssd_index {
                opts.ssd_number_of_threads.max(1)
            } else {
                1
            };
            let _ = top_idx.set_parameter(
                "RebuildThreads",
                &build_rebuild_threads.to_string(),
                None,
            );
            let _ = top_idx.set_parameter("MaxCheck", &opts.max_check.to_string(), None);
            let _ = top_idx.set_parameter("HashTableExponent", &opts.hash_exp.to_string(), None);

            // Populate initial `top_local_to_global_id` (mapped to GLOBAL IDs when `layer > 0`!)
            // BEFORE calling `searcher.build_index` so any head splits or searches during zero-replica
            // refill operate on original global VIDs rather than previous-layer local indices!
            let init_global_head_ids: Vec<SizeType> = if !local_to_global.is_empty() {
                head_local_ids
                    .iter()
                    .map(|&hid| local_to_global[hid as usize])
                    .collect()
            } else {
                head_local_ids.clone()
            };
            {
                let _wg = self.state.top_local_to_global_write_lock.lock();
                self.state.top_local_to_global_id.initialize(
                    init_global_head_ids.len() as SizeType,
                    1,
                    opts.dataset_rows_in_block,
                    opts.dataset_capacity,
                    Some(&init_global_head_ids),
                );
                self.state.top_global_to_local_id.clear();
                for (i, &gid) in init_global_head_ids.iter().enumerate() {
                    if gid >= 0 {
                        self.state.top_global_to_local_id.insert(gid, i as SizeType);
                    }
                }
            }

            let layer_idx = self.state.extra_searchers.read().len();
            let parent_ops = self.state.parent_handle();
            let (searcher, dyn_opt): (
                Arc<dyn IExtraSearcher>,
                Option<Arc<ExtraDynamicSearcher<T>>>,
            ) = if opts.storage == Storage::STATIC {
                (
                    Arc::new(ExtraStaticSearcher::<T>::new(
                        layer_idx,
                        Arc::clone(&parent_ops),
                    )),
                    None,
                )
            } else {
                let db_opt = if opts.share_db {
                    self.state.shared_db.read().clone()
                } else {
                    None
                };
                let dyn_s = Arc::new(ExtraDynamicSearcher::<T>::new(
                    &mut opts,
                    layer_idx,
                    Arc::clone(&parent_ops),
                    db_opt,
                )?);
                (
                    Arc::clone(&dyn_s) as Arc<dyn IExtraSearcher>,
                    Some(dyn_s),
                )
            };

            if opts.build_ssd_index {
                if opts.storage != Storage::STATIC && !searcher.available() {
                    return Err(ErrorCode::Fail);
                }
                if !searcher.build_index(
                    reader,
                    Arc::clone(&top_idx),
                    &mut opts,
                    &head_local_ids,
                    &self.state.top_global_to_local_id,
                    local_to_global,
                    -1,
                ) {
                    return Err(ErrorCode::Fail);
                }
            }

            // Refresh `mapped_global_head_ids` & `top_local_to_global_id` after `build_index` mapped them
            // (including any new or deleted head slots created during zero-replica refill!)
            let live_slots = crate::Core::SPANN::iextra_searcher::SpannParentOps::snapshot_top_local_to_global_slots(self.state.as_ref());
            if !is_mem_dir {
                let hid_file = Path::new(&opts.index_directory).join(&opts.head_id_file);
                if hid_file.exists() {
                    let ds = Dataset::<SizeType>::new();
                    if ds
                        .load_from_file(
                            &hid_file,
                            opts.dataset_rows_in_block,
                            opts.dataset_capacity,
                        )
                        .is_ok()
                    {
                        let mut reloaded = Vec::with_capacity(ds.rows().max(0) as usize);
                        for i in 0..ds.rows() {
                            if let Some(g) = ds.with_row(i, |r| r[0]) {
                                reloaded.push(g);
                            }
                        }
                        if !reloaded.is_empty() {
                            mapped_global_head_ids = reloaded;
                        }
                    }
                }
            } else if !live_slots.is_empty() {
                if !local_to_global.is_empty() && live_slots.len() == head_local_ids.len() {
                    mapped_global_head_ids = head_local_ids
                        .iter()
                        .map(|&hid| local_to_global[hid as usize])
                        .collect();
                } else {
                    mapped_global_head_ids = live_slots;
                }
            } else if !local_to_global.is_empty() {
                mapped_global_head_ids = head_local_ids
                    .iter()
                    .map(|&hid| local_to_global[hid as usize])
                    .collect();
            }

            {
                let _wg = self.state.top_local_to_global_write_lock.lock();
                self.state.top_local_to_global_id.initialize(
                    mapped_global_head_ids.len() as SizeType,
                    1,
                    opts.dataset_rows_in_block,
                    opts.dataset_capacity,
                    Some(&mapped_global_head_ids),
                );
                self.state.top_global_to_local_id.clear();
                for (i, &gid) in mapped_global_head_ids.iter().enumerate() {
                    if gid >= 0 {
                        self.state.top_global_to_local_id.insert(gid, i as SizeType);
                    }
                }
            }

            // Re-fetch `top_idx` in case `searcher.build_index` refined and reloaded `HeadIndex`!
            let top_idx = self
                .state
                .top_index
                .read()
                .clone()
                .unwrap_or(top_idx);
            let _ = top_idx.set_parameter("RebuildThreads", "1", None);

            // Refresh `head_vs` & `mapped_global_head_ids` for any upper layer (`layers > 1`):
            // compact ONLY live (`gid >= 0` && `top_idx.contain_sample(loc_i)`) head entries so Layer `L + 1`
            // never receives `-1` deleted global IDs in its `local_to_global` table!
            let final_head_vs = if need_return_head_vs
                && top_idx.get_num_samples() as usize == mapped_global_head_ids.len()
                && (mapped_global_head_ids.len() != head_vs.count().max(0) as usize
                    || mapped_global_head_ids.iter().any(|&g| g < 0))
            {
                let mut synced_vs = BasicVectorSet::new(head_vs.value_type(), head_vs.dimension());
                let mut live_global_ids = Vec::with_capacity(mapped_global_head_ids.len());
                for (loc_i, &gid) in mapped_global_head_ids.iter().enumerate() {
                    if gid >= 0 && top_idx.contain_sample(loc_i as SizeType) {
                        if let Some(row_bytes) = top_idx.get_sample_bytes(loc_i as SizeType) {
                            synced_vs.append_vector(&row_bytes)?;
                            live_global_ids.push(gid);
                        }
                    }
                }
                mapped_global_head_ids = live_global_ids;
                synced_vs
            } else {
                head_vs
            };

            if !searcher.load_index(&mut opts) {
                if opts.build_ssd_index {
                    return Err(ErrorCode::Fail);
                }
            } else {
                self.state
                    .extra_searchers
                    .update(|es| es.push(searcher));
                self.state
                    .dynamic_searchers
                    .update(|ds| ds.push(dyn_opt));
            }
            self.state.options.store(opts);
            return Ok((final_head_vs, mapped_global_head_ids));
        }

        if !local_to_global.is_empty() {
            mapped_global_head_ids = head_local_ids
                .iter()
                .map(|&hid| local_to_global[hid as usize])
                .collect();
        }
        {
            let _wg = self.state.top_local_to_global_write_lock.lock();
            self.state.top_local_to_global_id.initialize(
                mapped_global_head_ids.len() as SizeType,
                1,
                opts.dataset_rows_in_block,
                opts.dataset_capacity,
                Some(&mapped_global_head_ids),
            );
            self.state.top_global_to_local_id.clear();
            for (i, &gid) in mapped_global_head_ids.iter().enumerate() {
                if gid >= 0 {
                    self.state.top_global_to_local_id.insert(gid, i as SizeType);
                }
            }
        }
        self.state.options.store(opts);
        Ok((head_vs, mapped_global_head_ids))
    }

    pub fn search_with_stats(
        &self,
        query: &mut QueryResult,
        mut stats: Option<&mut SearchStats>,
        _search_deleted: bool,
    ) -> SptagResult<()> {
        if !self.state.ready.load(Ordering::Acquire) {
            return Err(ErrorCode::EmptyIndex);
        }
        let top = self.state.current_numa_top().ok_or(ErrorCode::EmptyIndex)?;
        let opts_load = self.state.options.load();
        let internal_num = opts_load.search_internal_result_num.max(1) as usize;
        let head_beam = internal_num.max(opts_load.head_search_beam.max(0) as usize);
        let mixed_scale = opts_load.mixed_query_scale;
        let query_rng = opts_load.query_rng_factor;
        let quantizer = self.state.quantizer.load();

        let search_start = Instant::now();
        if query.result_num >= internal_num {
            crate::Core::SPANN::shared_index_state::search_top_index_mixed(
                top,
                query,
                &quantizer,
                head_beam,
                mixed_scale,
                query_rng,
                true,
            )?;
            let head_end = Instant::now();
            if let Some(st) = stats.as_deref_mut() {
                st.total_latency = head_end.duration_since(search_start).as_secs_f64() * 1000.0;
            }
            {
                let n = query.result_num.min(query.results.len());
                for res in &mut query.results[..n] {
                    if res.vid == -1 {
                        break;
                    }
                    res.vid = self
                        .state
                        .top_local_to_global_id
                        .with_row(res.vid, |r| r[0])
                        .unwrap_or(-1);
                }
            }
            self.state
                .search_disk_index_internal(query, stats.as_deref_mut(), 0, None)?;
            let disk_end = Instant::now();
            if let Some(st) = stats {
                st.ex_latency = disk_end.duration_since(head_end).as_secs_f64() * 1000.0;
                let tot = disk_end.duration_since(search_start).as_secs_f64() * 1000.0;
                st.total_latency = tot;
                st.total_search_latency = tot;
            }
        } else {
            let mut internal_qr = QueryResult::new(&query.target, internal_num, query.with_meta);
            internal_qr.quantized_target = query.quantized_target.clone();
            crate::Core::SPANN::shared_index_state::search_top_index_mixed(
                top,
                &mut internal_qr,
                &quantizer,
                head_beam,
                mixed_scale,
                query_rng,
                true,
            )?;
            let head_end = Instant::now();
            if let Some(st) = stats.as_deref_mut() {
                st.total_latency = head_end.duration_since(search_start).as_secs_f64() * 1000.0;
            }
            {
                for res in &mut internal_qr.results[..internal_num] {
                    if res.vid == -1 {
                        break;
                    }
                    res.vid = self
                        .state
                        .top_local_to_global_id
                        .with_row(res.vid, |r| r[0])
                        .unwrap_or(-1);
                }
            }
            self.state.search_disk_index_internal(
                &mut internal_qr,
                stats.as_deref_mut(),
                0,
                None,
            )?;
            let disk_end = Instant::now();
            if let Some(st) = stats {
                st.ex_latency = disk_end.duration_since(head_end).as_secs_f64() * 1000.0;
                let tot = disk_end.duration_since(search_start).as_secs_f64() * 1000.0;
                st.total_latency = tot;
                st.total_search_latency = tot;
            }
            let copy_n = query
                .result_num
                .min(query.results.len())
                .min(internal_qr.results.len());
            query.results[..copy_n].clone_from_slice(&internal_qr.results[..copy_n]);
        }

        if query.with_meta {
            if let Some(ref meta) = self.state.metadata.load() {
                let n = query.result_num.min(query.results.len());
                for item in &mut query.results[..n] {
                    if item.vid >= 0 {
                        item.meta = meta.get_metadata(item.vid).unwrap_or_default();
                    } else {
                        item.meta.clear();
                    }
                }
            }
        }

        Ok(())
    }

    pub fn search_head_index(
        &self,
        query: &mut QueryResult,
        to_layer: usize,
        ws: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()> {
        self.state.search_head_index_internal(query, to_layer, ws)
    }

    pub fn search_disk_index(
        &self,
        query: &mut QueryResult,
        stats: Option<&mut SearchStats>,
        to_layer: usize,
        ws: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()> {
        self.state
            .search_disk_index_internal(query, stats, to_layer, ws)
    }

    pub fn debug_search_disk_index(
        &self,
        query: &mut QueryResult,
        sub_internal_result_num: i32,
        internal_result_num: i32,
        mut stats: Option<&mut SearchStats>,
        truth: Option<&BTreeSet<SizeType>>,
        mut found: Option<&mut BTreeMap<SizeType, BTreeSet<SizeType>>>,
    ) -> SptagResult<()> {
        let top_disk = self
            .state
            .extra_searchers
            .read()
            .last()
            .cloned()
            .ok_or(ErrorCode::EmptyIndex)?;

        let mut new_results = query.clone();
        {
            let has_map = self.state.top_local_to_global_id.rows() > 0;
            for res in &mut new_results.results {
                if res.vid == -1 {
                    break;
                }
                let local_vid = res.vid;
                let global_vid = if has_map {
                    self.state
                        .top_local_to_global_id
                        .with_row(local_vid, |r| r[0])
                        .unwrap_or(-1)
                } else {
                    -1
                };
                if let (Some(t), Some(f)) = (truth, found.as_deref_mut()) {
                    if t.contains(&global_vid) {
                        f.entry(local_vid).or_default().insert(global_vid);
                    }
                }
                res.vid = global_vid;
            }
        }

        // Convert sorted ascending `new_results` into a max-heap by resetting and re-inserting
        let initial_cands: Vec<BasicResult> = new_results.results.clone();
        new_results.reset();
        for c in initial_cands {
            if c.vid >= 0 {
                query_add_point(&mut new_results, c.vid, c.dist);
            }
        }

        let mut ws = self.state.rent_extra_workspace();
        ws.deduper.clear();

        let sub_n = sub_internal_result_num.max(1) as usize;
        let tot_n = internal_result_num.max(0) as usize;
        let partitions = tot_n.div_ceil(sub_n);
        let max_dist_ratio = self.state.options.read().max_dist_ratio;
        let limit_dist = query
            .results
            .first()
            .map_or(MAX_DIST, |r| r.dist * max_dist_ratio);

        for p in 0..partitions {
            let cur_sub = sub_n.min(tot_n - sub_n * p);
            ws.posting_ids.clear();
            let start = p * sub_n;
            let end = (start + cur_sub).min(query.results.len());
            for item in &mut query.results[start..end] {
                if item.vid == -1 || (limit_dist > 0.1 && item.dist > limit_dist) {
                    break;
                }
                if let Some(gid) = self.state.map_top_local_to_global(item.vid) {
                    item.vid = gid;
                }
                ws.posting_ids.push(item.vid);
            }
            top_disk.search_index(
                &mut ws,
                &mut new_results,
                stats.as_deref_mut(),
                truth,
                found.as_deref_mut(),
                true,
            )?;
        }

        self.state.return_extra_workspace(ws);
        query_sort_result(&mut new_results);
        let copy_n = query.results.len().min(new_results.results.len());
        query.results[..copy_n].clone_from_slice(&new_results.results[..copy_n]);
        Ok(())
    }

    pub fn add_index_with_vids(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        metadata: Option<Arc<dyn MetadataSet>>,
        with_meta_index: bool,
        normalized: bool,
    ) -> SptagResult<Vec<SizeType>> {
        self.add_index_distributed(
            data,
            vector_num,
            dimension,
            metadata,
            with_meta_index,
            normalized,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_index_distributed(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        metadata: Option<Arc<dyn MetadataSet>>,
        with_meta_index: bool,
        normalized: bool,
        item_keys: Option<&[String]>,
        pending: Option<&InsertDelivery>,
    ) -> SptagResult<Vec<SizeType>> {
        let (storage, method, threads, capacity) = {
            let g = self.state.options.read();
            (
                g.storage,
                g.dist_calc_method,
                g.ssd_number_of_threads.max(1) as usize,
                g.dataset_capacity,
            )
        };
        let layer0 = self
            .state
            .extra_searchers
            .read()
            .first()
            .cloned()
            .ok_or(ErrorCode::Fail)?;
        if storage == Storage::STATIC {
            return Err(ErrorCode::Fail);
        }
        if data.is_empty() || vector_num <= 0 || dimension <= 0 {
            return Err(ErrorCode::EmptyData);
        }
        let expected_dim = self.get_feature_dim();
        if expected_dim > 0 && dimension != expected_dim {
            return Err(ErrorCode::DimensionSizeMismatch);
        }

        // Phase 1 Lock Hierarchy:
        // 1. Acquire `checkpoint_lock.read()`.
        // 2. If distributed shared insert allocator is active, resolve idempotent VIDs via `vm:0` CAS.
        // 3. Acquire `allocator.add_lock`, allocate `[begin, end)` + metadata, update `vector_size`,
        //    and release `allocator.add_lock` BEFORE posting search/append!
        let _ckpt_guard = self.state.checkpoint_lock.read();

        let assigned_ids = if layer0.has_shared_insert_allocator() {
            let row_width = if data.len() == (vector_num as usize) * (dimension as usize)
                && std::mem::size_of::<T>() != 1
            {
                dimension as usize
            } else {
                (dimension as usize) * std::mem::size_of::<T>()
            };
            Some(layer0.resolve_insert_ids(vector_num, item_keys, data, row_width)?)
        } else if item_keys.is_some() {
            return Err(ErrorCode::Undefined);
        } else {
            None
        };

        if with_meta_index && self.state.meta_to_vec.read().is_none() {
            *self.state.meta_to_vec.write() = Some(HashMap::new());
        }
        if metadata.is_some() && self.state.metadata.read().is_none() {
            let _add_guard = self.state.allocator.lock_add();
            if self.state.metadata.read().is_none() {
                let existing_sz = self.state.allocator.vector_size().max(0);
                let mem_meta = MemMetadataSet::from_raw_parts(
                    Vec::new(),
                    vec![0u64; (existing_sz as usize) + 1],
                )?;
                self.state.metadata.store(Some(Arc::new(mem_meta)));
            }
        }

        let (begin, end) = if let Some(ids) = assigned_ids.as_ref().filter(|_| {
            metadata.is_none() && !with_meta_index && self.state.metadata.load().is_none()
        }) {
            // Replaying a reservation must not consume another local VID range.
            let end = ids.iter().max().and_then(|v| v.checked_add(1)).ok_or(ErrorCode::KeyOverFlow)?;
            self.state.allocator.bump_vector_size_at_least(end);
            (ids[0], end)
        } else {
            let idx_meta = self.state.metadata.read().clone();
            let mut m2v_guard = self.state.meta_to_vec.write();
            self.state.allocator.allocate_batch(
                vector_num,
                capacity,
                idx_meta.as_ref(),
                metadata.as_ref(),
                m2v_guard.as_mut(),
                |_b, _e| {
                    // `allocator.vector_size` tracks `e` atomically; avoid cloning/swapping `Options` on every AddIndex batch!
                    Ok((0, 0))
                },
            )?
        };

        let vids: Vec<SizeType> = if let Some(ref assigned) = assigned_ids {
            assigned.clone()
        } else if let Some(ds0) = self.dynamic_searcher(0) {
            (begin..end).map(|i| ds0.allocate_global_vid(i)).collect()
        } else {
            (begin..end).collect()
        };
        let quantizer = self.state.quantizer.read().clone();

        let mut assign_vs_opt: Option<BasicVectorSet> = None;
        let vector_set = if let Some(ref q) = quantizer {
            let sub_dim = q.num_subvectors();
            let sub_u = sub_dim.max(1) as usize;
            let rec_sz = q.reconstruct_size();
            let n = vector_num as usize;
            if data.len() == n * sub_u && n * sub_u != n * rec_sz {
                BasicVectorSet::from_bytes(
                    data.to_vec(),
                    VectorValueType::UInt8,
                    sub_dim,
                    vector_num,
                )?
            } else if data.len() == n * (dimension as usize)
                && (dimension as usize) != sub_u
                && (dimension as usize) != rec_sz
            {
                // Raw Int8 vectors passed into a mixed-precision / quantized Float SPANN index:
                // keep exact Int8 vectors for lossless HeadIndex routing and quantize into RaBitQ / PQ codes in parallel.
                let dim_u = dimension as usize;
                let mut codes = vec![0u8; n * sub_u];
                let encode_one = |i: usize, dst: &mut [u8]| {
                    let src = &data[i * dim_u..(i + 1) * dim_u];
                    let mut stack_f = [0.0_f32; 1024];
                    let mut heap_f: Vec<f32>;
                    let f_row: &mut [f32] = if dim_u <= 1024 {
                        &mut stack_f[..dim_u]
                    } else {
                        heap_f = vec![0.0_f32; dim_u];
                        &mut heap_f[..]
                    };
                    for d in 0..dim_u {
                        f_row[d] = ((src[d] as i8) as f32) / 127.0;
                    }
                    if method == DistCalcMethod::Cosine && !normalized {
                        let norm = f_row.iter().map(|&v| v * v).sum::<f32>().sqrt();
                        if norm > 0.0 {
                            for v in f_row.iter_mut() {
                                *v /= norm;
                            }
                        }
                    }
                    q.quantize_vector(bytemuck::cast_slice(f_row), dst, false);
                };
                if n >= 8 {
                    use rayon::prelude::*;
                    codes
                        .par_chunks_mut(sub_u)
                        .enumerate()
                        .for_each(|(i, dst)| encode_one(i, dst));
                } else {
                    for (i, dst) in codes.chunks_mut(sub_u).enumerate() {
                        encode_one(i, dst);
                    }
                }
                assign_vs_opt = Some(BasicVectorSet::from_bytes(
                    data.to_vec(),
                    VectorValueType::Int8,
                    dimension,
                    vector_num,
                )?);
                BasicVectorSet::from_bytes(codes, VectorValueType::UInt8, sub_dim, vector_num)?
            } else {
                if data.len() < n * rec_sz {
                    return Err(ErrorCode::LackOfInputs);
                }
                let mut raw_vs = BasicVectorSet::from_bytes(
                    data[..n * rec_sz].to_vec(),
                    q.reconstruct_type(),
                    dimension,
                    vector_num,
                )?;
                if method == DistCalcMethod::Cosine && !normalized {
                    raw_vs.normalize(threads);
                }
                let mut codes = vec![0u8; n * sub_u];
                if n >= 8 {
                    use rayon::prelude::*;
                    codes
                        .par_chunks_mut(sub_u)
                        .enumerate()
                        .for_each(|(i, dst)| {
                            q.quantize_vector(raw_vs.get_vector(i as SizeType).unwrap(), dst, false);
                        });
                } else {
                    for i in 0..n {
                        q.quantize_vector(
                            raw_vs.get_vector(i as SizeType).unwrap(),
                            &mut codes[i * sub_u..(i + 1) * sub_u],
                            false,
                        );
                    }
                }
                assign_vs_opt = Some(raw_vs);
                BasicVectorSet::from_bytes(codes, VectorValueType::UInt8, sub_dim, vector_num)?
            }
        } else {
            let per_vec = (dimension as usize) * std::mem::size_of::<T>();
            let needed = (vector_num as usize)
                .checked_mul(per_vec)
                .ok_or(ErrorCode::MemoryOverFlow)?;
            if data.len() < needed {
                return Err(ErrorCode::LackOfInputs);
            }
            let mut vs = BasicVectorSet::from_bytes(
                data[..needed].to_vec(),
                T::VALUE_TYPE,
                dimension,
                vector_num,
            )?;
            if method == DistCalcMethod::Cosine && !normalized {
                vs.normalize(threads);
            }
            vs
        };

        let mut ws = self.state.rent_extra_workspace();
        ws.deduper.clear();
        ws.posting_ids.clear();
        let first_vid = vids.first().copied().unwrap_or(begin);
        let res = layer0.add_index_distributed(
            &mut ws,
            &vector_set,
            assign_vs_opt.as_ref(),
            first_vid,
            false,
            assigned_ids.as_deref(),
            pending,
        );
        self.state.return_extra_workspace(ws);
        res?;

        Ok(vids)
    }

    pub fn delete_index_in_layer(&self, id: SizeType, layer: usize) -> SptagResult<()> {
        crate::Core::SPANN::iextra_searcher::SpannParentOps::delete_in_layer(self.state.as_ref(), id, layer)
    }

    pub fn reset_index_in_layer(&self, id: SizeType, layer: usize) -> SptagResult<()> {
        let _dg = self.state.data_delete_lock.read();
        let searcher_opt = self.state.extra_searchers.read().get(layer).cloned();
        if let Some(searcher) = searcher_opt {
            return searcher.reset_index(id);
        }
        let Some(local_id) = self.state.top_global_to_local_id.get(&id).map(|v| *v) else {
            return Err(ErrorCode::VectorNotFound);
        };
        let top = self
            .state
            .top_index
            .read()
            .clone()
            .ok_or(ErrorCode::EmptyIndex)?;
        top.reset_index_by_id(local_id)
    }

    pub fn get_iterator(
        &self,
        target: &[u8],
        search_deleted: bool,
        filter: Option<Arc<dyn Fn(&[u8]) -> bool + Send + Sync>>,
        max_check: i32,
    ) -> SptagResult<SpannResultIterator<T>> {
        if !self.state.ready.load(Ordering::Acquire) {
            return Err(ErrorCode::EmptyIndex);
        }
        let top = self
            .state
            .top_index
            .read()
            .clone()
            .ok_or(ErrorCode::EmptyIndex)?;

        let opts = self.state.options.read().clone();
        let eff_max_check = if max_check > 0 {
            max_check
        } else {
            opts.max_check
        };
        let Some(head_iter) = ResultIterator::from_index(&top, target, false, None, eff_max_check)
        else {
            return Err(ErrorCode::Fail);
        };

        let mut extra_ws = self.state.rent_extra_workspace();
        extra_ws.filter_func = filter;
        extra_ws.version_read_policy = crate::Core::VersionReadPolicy::BypassCacheNoFill;
        extra_ws.relaxed_mono = false;
        extra_ws.loaded_posting_num = 0;
        extra_ws.deduper.clear();
        extra_ws.posting_ids.clear();
        extra_ws.reset_iterator_state(
            self.state.extra_searchers.read().len(),
            eff_max_check.max(16),
            opts.hash_exp,
        );

        Ok(SpannResultIterator::new(
            Arc::clone(&self.state),
            head_iter,
            extra_ws,
            target.to_vec(),
            search_deleted,
        ))
    }

    pub fn all_finished(&self) -> bool {
        if self.state.options.read().storage == Storage::STATIC {
            return true;
        }
        let searchers = self.state.extra_searchers.read().clone();
        searchers.iter().all(|s| s.all_finished())
    }

    pub fn get_db_stat(&self) {
        if self.state.options.read().storage != Storage::STATIC {
            let searchers = self.state.extra_searchers.read().clone();
            for s in searchers {
                s.get_db_stats();
            }
        }
    }

    pub fn force_compaction(&self) {
        if self.state.options.read().storage != Storage::STATIC {
            let searchers = self.state.extra_searchers.read().clone();
            for s in searchers {
                s.force_compaction();
            }
        }
    }

    pub fn stop_merge(&self) {
        self.state.options.update(|o| o.in_place = true);
    }

    pub fn open_merge(&self) {
        self.state.options.update(|o| o.in_place = false);
    }

    pub fn checkpoint(&self) -> SptagResult<()> {
        while !self.all_finished() {
            std::thread::sleep(Duration::from_millis(10));
        }

        let pb_path = self.state.options.read().persistent_buffer_path.clone();
        if pb_path.is_empty() {
            return Err(ErrorCode::FailedCreateFile);
        }

        let _ckpt_guard = self.state.checkpoint_lock.write();

        let searchers = self.state.extra_searchers.read().clone();
        for searcher in &searchers {
            searcher.checkpoint(&pb_path)?;
        }
        if self.state.options.read().share_db {
            if let Some(db) = self.state.shared_db.read().clone() {
                db.checkpoint(&pb_path)?;
            }
        }

        if pb_path != ":memory:" {
            let opts = self.state.options.read().clone();
            if opts.storage == Storage::TIKVIO && (1..=8).contains(&opts.layers) {
                for searcher in &searchers {
                    searcher.checkpoint_heads()?;
                }
            } else {
                let pb_dir = Path::new(&pb_path);
                fs::create_dir_all(pb_dir).map_err(|_| ErrorCode::FailedCreateFile)?;
                let mut head_old_to_new: Vec<SizeType> = Vec::new();
                if let Some(ref top) = *self.state.top_index.read() {
                    top.save_index_to_folder_with_mapping(
                        &pb_dir.join(&opts.head_index_folder),
                        Some(&mut head_old_to_new),
                    )?;
                    if !head_old_to_new.is_empty() {
                        let cur_slots = crate::Core::SPANN::iextra_searcher::SpannParentOps::snapshot_top_local_to_global_slots(self.state.as_ref());
                        let new_len =
                            (top.get_num_samples() - top.get_num_deleted()).max(0) as usize;
                        let mut remapped = vec![-1 as SizeType; new_len];
                        for (old_i, &gid) in cur_slots.iter().enumerate() {
                            if let Some(&new_i) = head_old_to_new.get(old_i) {
                                if new_i >= 0 && (new_i as usize) < remapped.len() {
                                    remapped[new_i as usize] = gid;
                                }
                            }
                        }
                        let remapped_ds = Dataset::<SizeType>::with_shape(
                            remapped.len() as SizeType,
                            1,
                            opts.dataset_rows_in_block,
                            opts.dataset_capacity,
                            Some(&remapped),
                        );
                        remapped_ds.save_to_file(&pb_dir.join(&opts.head_id_file))?;
                    } else {
                        self.state
                            .top_local_to_global_id
                            .save_to_file(&pb_dir.join(&opts.head_id_file))?;
                    }
                } else {
                    self.state
                        .top_local_to_global_id
                        .save_to_file(&pb_dir.join(&opts.head_id_file))?;
                }
            }
        }

        Ok(())
    }

    pub fn check(&self) -> SptagResult<()> {
        while !self.all_finished() {
            std::thread::sleep(Duration::from_millis(10));
        }

        let searchers = self.state.extra_searchers.read().clone();
        let num_threads = self.state.options.read().ssd_number_of_threads.max(1) as usize;

        for layer in (0..searchers.len()).rev() {
            let gids =
                crate::Core::SPANN::iextra_searcher::SpannParentOps::get_head_index_mapping(self.state.as_ref(), layer + 1)?;
            if gids.is_empty() {
                continue;
            }
            let sent = AtomicUsize::new(0);
            let failed = AtomicBool::new(false);
            let workers = num_threads.min(gids.len()).max(1);
            let searcher = &searchers[layer];

            std::thread::scope(|s| {
                for _ in 0..workers {
                    let sent_ref = &sent;
                    let failed_ref = &failed;
                    let gids_ref = &gids;
                    s.spawn(move || {
                        let mut ws = self.state.rent_extra_workspace();
                        loop {
                            if failed_ref.load(Ordering::Acquire) {
                                break;
                            }
                            let idx = sent_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= gids_ref.len() {
                                break;
                            }
                            let pid = gids_ref[idx];
                            if crate::Core::SPANN::iextra_searcher::SpannParentOps::contain_sample_in_layer(
                                self.state.as_ref(),
                                pid,
                                layer + 1,
                            ) && searcher.check_posting(pid, None, Some(&mut ws)).is_err()
                            {
                                failed_ref.store(true, Ordering::Release);
                                break;
                            }
                        }
                        self.state.return_extra_workspace(ws);
                    });
                }
            });

            if failed.load(Ordering::Acquire) {
                return Err(ErrorCode::Fail);
            }
        }
        Ok(())
    }

    fn write_index_ini(&self, folder: &Path) -> SptagResult<()> {
        fs::create_dir_all(folder).map_err(|_| ErrorCode::FailedCreateFile)?;
        let ini_file = File::create(folder.join("indexloader.ini"))
            .map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(ini_file);

        if self.state.metadata.read().is_some() {
            writeln!(writer, "[MetaData]").map_err(|_| ErrorCode::DiskIOFail)?;
            writeln!(writer, "MetaDataFilePath=metadata.bin").map_err(|_| ErrorCode::DiskIOFail)?;
            writeln!(writer, "MetaDataIndexPath=metadataIndex.bin")
                .map_err(|_| ErrorCode::DiskIOFail)?;
            if self.state.meta_to_vec.read().is_some() {
                writeln!(writer, "MetaDataToVectorIndex=true")
                    .map_err(|_| ErrorCode::DiskIOFail)?;
            }
            writeln!(writer).map_err(|_| ErrorCode::DiskIOFail)?;
        }

        let opts = self.state.options.read().clone();
        let top_params = self.state.top_parameters.read().clone();
        opts.save_config(&mut writer, &top_params)?;
        writer.flush().map_err(|_| ErrorCode::DiskIOFail)?;
        Ok(())
    }
}

impl<T: VectorElement> VectorIndex for SpannIndex<T> {
    fn build_index(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        normalized: bool,
    ) -> SptagResult<()> {
        if data.is_empty() || vector_num <= 0 || dimension <= 0 {
            return Err(ErrorCode::EmptyData);
        }

        let (method, threads) = self.state.options.update(|g| {
            g.value_type = T::VALUE_TYPE;
            g.dim = dimension;
            g.vector_size = vector_num;
            // Ensure build stages are enabled when invoked via `VectorIndex::build_index`
            if !g.select_head && !g.build_head && !g.enable_ssd {
                g.select_head = true;
                g.build_head = true;
                g.enable_ssd = true;
                g.build_ssd_index = true;
            }
            (g.dist_calc_method, g.ssd_number_of_threads.max(1) as usize)
        });
        self.state.allocator.set_vector_size(vector_num);

        let quantizer = self.state.quantizer.read().clone();
        let (vector_set, vt, vdim) = if let Some(ref q) = quantizer {
            let sub_dim = q.num_subvectors();
            let sub_u = sub_dim.max(1) as usize;
            let rec_sz = q.reconstruct_size();
            let n = vector_num as usize;
            if data.len() == n * sub_u && n * sub_u != n * rec_sz {
                let vs = BasicVectorSet::from_bytes(
                    data.to_vec(),
                    VectorValueType::UInt8,
                    sub_dim,
                    vector_num,
                )?;
                (vs, VectorValueType::UInt8, sub_dim)
            } else {
                if data.len() < n * rec_sz {
                    return Err(ErrorCode::LackOfInputs);
                }
                let mut raw_vs = BasicVectorSet::from_bytes(
                    data[..n * rec_sz].to_vec(),
                    q.reconstruct_type(),
                    dimension,
                    vector_num,
                )?;
                if method == DistCalcMethod::Cosine && !normalized {
                    raw_vs.normalize(threads);
                }
                let mut codes = vec![0u8; n * sub_u];
                for i in 0..n {
                    q.quantize_vector(
                        raw_vs.get_vector(i as SizeType).unwrap(),
                        &mut codes[i * sub_u..(i + 1) * sub_u],
                        false,
                    );
                }
                let vs =
                    BasicVectorSet::from_bytes(codes, VectorValueType::UInt8, sub_dim, vector_num)?;
                (vs, VectorValueType::UInt8, sub_dim)
            }
        } else {
            let per_vec = (dimension as usize) * std::mem::size_of::<T>();
            let needed = (vector_num as usize)
                .checked_mul(per_vec)
                .ok_or(ErrorCode::MemoryOverFlow)?;
            if data.len() < needed {
                return Err(ErrorCode::LackOfInputs);
            }
            let mut vs = BasicVectorSet::from_bytes(
                data[..needed].to_vec(),
                T::VALUE_TYPE,
                dimension,
                vector_num,
            )?;
            if method == DistCalcMethod::Cosine && !normalized {
                vs.normalize(threads);
            }
            (vs, T::VALUE_TYPE, dimension)
        };

        let r_opts = ReaderOptions::new(vt, vdim, VectorFileType::DEFAULT)
            .with_threads(threads as u32)
            .with_normalized(true);
        let mem_reader = MemoryVectorReader::new(r_opts, vector_set);
        self.build_index_internal(&mem_reader)
    }

    fn add_index(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        metadata: Option<Arc<dyn MetadataSet>>,
        with_meta_index: bool,
        normalized: bool,
    ) -> SptagResult<()> {
        self.add_index_with_vids(
            data,
            vector_num,
            dimension,
            metadata,
            with_meta_index,
            normalized,
        )
        .map(|_| ())
    }

    fn delete_index_by_id(&self, id: SizeType) -> SptagResult<()> {
        self.delete_index_in_layer(id, 0)
    }

    fn reset_index_by_id(&self, id: SizeType) -> SptagResult<()> {
        self.reset_index_in_layer(id, 0)
    }

    fn delete_index_by_vectors(&self, vectors: &[u8], vector_num: SizeType) -> SptagResult<()> {
        if vector_num <= 0 {
            return Ok(());
        }
        let dim = self.get_feature_dim();
        if dim <= 0 {
            return Err(ErrorCode::EmptyIndex);
        }
        let (method, threads) = {
            let g = self.state.options.read();
            (g.dist_calc_method, g.ssd_number_of_threads.max(1) as usize)
        };
        let per_vec = crate::Core::SPANN::iextra_searcher::SpannParentOps::raw_vector_bytes(self.state.as_ref());
        let needed = (vector_num as usize)
            .checked_mul(per_vec)
            .ok_or(ErrorCode::MemoryOverFlow)?;
        if vectors.len() < needed {
            return Err(ErrorCode::LackOfInputs);
        }

        let mut vs = BasicVectorSet::from_bytes(
            vectors[..needed].to_vec(),
            T::VALUE_TYPE,
            dim,
            vector_num,
        )?;
        if method == DistCalcMethod::Cosine && self.state.quantizer.read().is_none() {
            vs.normalize(threads);
        }

        for i in 0..vector_num {
            let vec_bytes = vs.get_vector(i).ok_or(ErrorCode::LackOfInputs)?;
            let mut qr = QueryResult::new(vec_bytes, 1, false);
            self.search_head_index(&mut qr, 0, None)?;
            let Some(best) = qr.results.first() else {
                return Err(ErrorCode::VectorNotFound);
            };
            if best.vid >= 0 && best.dist < EPSILON {
                self.delete_index_by_id(best.vid)?;
            } else {
                return Err(ErrorCode::VectorNotFound);
            }
        }
        Ok(())
    }

    fn search_index(&self, query: &mut QueryResult, search_deleted: bool) -> SptagResult<()> {
        self.search_with_stats(query, None, search_deleted)
    }

    fn search_index_with_filter(
        &self,
        query: &mut QueryResult,
        filter: &dyn Fn(&[u8]) -> bool,
        max_check: i32,
        search_deleted: bool,
    ) -> SptagResult<()> {
        if !self.state.ready.load(Ordering::Acquire) {
            return Err(ErrorCode::EmptyIndex);
        }
        let k = query.result_num.max(1);
        query.reset();

        let mut iter = self.get_iterator(&query.target, search_deleted, None, max_check)?;
        let meta_opt = self.state.metadata.read().clone();
        let pull_step = k.max(32);
        let max_candidates = (if max_check > 0 {
            max_check
        } else {
            self.state.options.read().max_check
        })
        .max(k as i32) as usize
            * 4;

        let mut scanned = 0usize;
        let mut accepted = 0usize;
        while accepted < k && scanned < max_candidates {
            let batch = iter.next_batch(pull_step);
            if batch.is_empty() {
                break;
            }
            for item in batch {
                scanned += 1;
                let mbytes = meta_opt
                    .as_ref()
                    .and_then(|m| m.get_metadata(item.vid))
                    .unwrap_or_default();
                if filter(&mbytes) {
                    query_add_point(query, item.vid, item.dist);
                    accepted += 1;
                    if accepted >= k {
                        break;
                    }
                }
            }
        }
        iter.close();
        query_sort_result(query);

        if query.with_meta {
            if let Some(ref meta) = meta_opt {
                let n = k.min(query.results.len());
                for slot in &mut query.results[..n] {
                    if slot.vid >= 0 {
                        slot.meta = meta.get_metadata(slot.vid).unwrap_or_default();
                    }
                }
            }
        }
        Ok(())
    }

    fn compute_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        crate::Core::SPANN::iextra_searcher::SpannParentOps::compute_distance(self.state.as_ref(), p_x, p_y)
    }

    fn accurate_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        self.state.accurate_distance(p_x, p_y)
    }

    fn get_sample_bytes(&self, _idx: SizeType) -> Option<Vec<u8>> {
        None
    }

    fn contain_sample(&self, idx: SizeType) -> bool {
        crate::Core::SPANN::iextra_searcher::SpannParentOps::contain_sample_in_layer(self.state.as_ref(), idx, 0)
    }

    fn need_refine(&self) -> bool {
        if let Some(top) = self.state.top_index.read().as_ref() {
            if top.need_refine() {
                return true;
            }
        }
        let ratio = self.state.options.read().delete_percentage_for_refine;
        let total = self.get_num_samples();
        let deleted = self.get_num_deleted();
        total > 0 && (deleted as f32) > (total as f32) * ratio
    }

    fn refine_index(
        &self,
        old_to_new: Option<&mut Vec<SizeType>>,
    ) -> SptagResult<Arc<dyn VectorIndex>> {
        let top = self
            .state
            .top_index
            .read()
            .clone()
            .ok_or(ErrorCode::EmptyIndex)?;

        while !self.all_finished() {
            std::thread::sleep(Duration::from_millis(10));
        }

        // Phase 1 Lock Order: `allocator.add_lock` (`m_dataAddLock`) -> `data_delete_lock.write()` (`m_dataDeleteLock`)
        let _add_guard = self.state.allocator.lock_add();
        let _del_guard = self.state.data_delete_lock.write();

        let mut head_old_to_new = Vec::new();
        let refined_top = top.refine_index(Some(&mut head_old_to_new))?;

        {
            let _wg = self.state.top_local_to_global_write_lock.lock();
            let old_rows = self.state.top_local_to_global_id.rows();
            let new_rows = refined_top.get_num_samples().max(0);
            let mut new_l2g = vec![-1 as SizeType; new_rows as usize];
            for old_i in 0..old_rows {
                if top.contain_sample(old_i) {
                    if let Some(&new_i) = head_old_to_new.get(old_i as usize) {
                        if new_i >= 0 && (new_i as usize) < new_l2g.len() {
                            if let Some(gid) =
                                self.state.top_local_to_global_id.with_row(old_i, |r| r[0])
                            {
                                new_l2g[new_i as usize] = gid;
                            }
                        }
                    }
                }
            }
            let opts = self.state.options.read();
            self.state.top_local_to_global_id.initialize(
                new_rows,
                1,
                opts.dataset_rows_in_block,
                opts.dataset_capacity,
                Some(&new_l2g),
            );
            self.state.top_global_to_local_id.clear();
            for (new_i, &gid) in new_l2g.iter().enumerate() {
                if gid >= 0 {
                    self.state
                        .top_global_to_local_id
                        .insert(gid, new_i as SizeType);
                }
            }
        }

        self.state.top_index.store(Some(refined_top));
        self.state.refresh_numa_top_replicas();
        if let Some(out_map) = old_to_new {
            *out_map = head_old_to_new;
        }

        Ok(Arc::new(Self::from_shared_state(Arc::clone(&self.state))))
    }

    fn get_feature_dim(&self) -> DimensionType {
        if let Some(q) = self.state.quantizer.read().as_ref() {
            return q.reconstruct_dim();
        }
        crate::Core::SPANN::iextra_searcher::SpannParentOps::feature_dim(self.state.as_ref())
    }

    fn get_num_samples(&self) -> SizeType {
        if let Some(s0) = self.state.extra_searchers.read().first() {
            return s0.get_num_samples();
        }
        if let Some(top) = self.state.top_index.read().as_ref() {
            return top.get_num_samples();
        }
        0
    }

    fn get_num_deleted(&self) -> SizeType {
        if let Some(s0) = self.state.extra_searchers.read().first() {
            return s0.get_num_deleted();
        }
        if let Some(top) = self.state.top_index.read().as_ref() {
            return top.get_num_deleted();
        }
        0
    }

    fn get_dist_calc_method(&self) -> DistCalcMethod {
        self.state.options.read().dist_calc_method
    }

    fn get_index_algo_type(&self) -> IndexAlgoType {
        IndexAlgoType::SPANN
    }

    fn get_vector_value_type(&self) -> VectorValueType {
        T::VALUE_TYPE
    }

    fn get_parameter(&self, param: &str, section: Option<&str>) -> String {
        if param.eq_ignore_ascii_case("VectorSize")
            && section.is_none_or(|s| s.eq_ignore_ascii_case("Base"))
        {
            let cur = self
                .state
                .allocator
                .vector_size()
                .max(self.state.options.read().vector_size);
            return cur.to_string();
        }
        if let Some(sec) = section {
            if sec.eq_ignore_ascii_case("BuildHead") && !param.eq_ignore_ascii_case("isExecute") {
                if let Some(top) = self.state.top_index.read().as_ref() {
                    return top.get_parameter(param, None);
                }
                for (k, v) in self.state.top_parameters.read().iter() {
                    if k.eq_ignore_ascii_case(param) {
                        return v.clone();
                    }
                }
                return "Undefined!".to_string();
            }
            return self.state.options.read().get_parameter(sec, param);
        }
        self.state
            .options
            .read()
            .get_parameter("BuildSSDIndex", param)
    }

    fn set_parameter(&self, param: &str, value: &str, section: Option<&str>) -> SptagResult<()> {
        if let Some(sec) = section {
            if sec.eq_ignore_ascii_case("BuildHead") && !param.eq_ignore_ascii_case("isExecute") {
                if let Some(top) = self.state.top_index.read().as_ref() {
                    let res = top.set_parameter(param, value, None);
                    for rep in self.state.numa_top_replicas.load().iter().skip(1) {
                        let _ = rep.set_parameter(param, value, None);
                    }
                    return res;
                }
                let mut tp = self.state.top_parameters.write();
                if let Some(existing) = tp.iter_mut().find(|(k, _)| k.eq_ignore_ascii_case(param)) {
                    existing.1 = value.to_string();
                } else {
                    tp.push((param.to_string(), value.to_string()));
                }
                return Ok(());
            }
            let mut res = Ok(());
            self.state.options.update(|o| {
                res = o.set_parameter(sec, param, value);
            });
            res?;
        } else {
            self.state.options.update(|guard| {
                for sec in ["Base", "SelectHead", "BuildHead", "BuildSSDIndex"] {
                    let _ = guard.set_parameter(sec, param, value);
                }
            });
        }

        if param.eq_ignore_ascii_case("MaxCheck") {
            if let Some(top) = self.state.top_index.read().as_ref() {
                let _ = top.set_parameter("MaxCheck", value, None);
            }
            for rep in self.state.numa_top_replicas.load().iter().skip(1) {
                let _ = rep.set_parameter("MaxCheck", value, None);
            }
        }
        if param.eq_ignore_ascii_case("EnableADC") {
            let adc = self.state.options.read().enable_adc;
            if let Some(q) = self.state.quantizer.read().as_ref() {
                q.set_enable_adc(adc);
            }
            if let Some(top) = self.state.top_index.read().as_ref() {
                top.set_quantizer_adc(adc);
            }
            for rep in self.state.numa_top_replicas.load().iter().skip(1) {
                rep.set_quantizer_adc(adc);
            }
        }
        Ok(())
    }

    fn set_quantizer(&self, quantizer: Option<Arc<dyn IQuantizer>>) {
        let adc = self.state.options.read().enable_adc;
        if let Some(ref q) = quantizer {
            q.set_enable_adc(adc);
        }
        self.state.quantizer.store(quantizer.clone());
        if let Some(top) = self.state.top_index.read().as_ref() {
            if top.get_vector_value_type() == VectorValueType::UInt8 {
                top.set_quantizer(quantizer.clone());
            }
        }
        for rep in self.state.numa_top_replicas.load().iter().skip(1) {
            if rep.get_vector_value_type() == VectorValueType::UInt8 {
                rep.set_quantizer(quantizer.clone());
            }
        }
    }

    fn get_quantizer(&self) -> Option<Arc<dyn IQuantizer>> {
        self.state.quantizer.read().clone()
    }

    fn set_quantizer_adc(&self, enable_adc: bool) {
        self.state.options.update(|o| o.enable_adc = enable_adc);
        if let Some(q) = self.state.quantizer.read().as_ref() {
            q.set_enable_adc(enable_adc);
        }
        if let Some(top) = self.state.top_index.read().as_ref() {
            top.set_quantizer_adc(enable_adc);
        }
        for rep in self.state.numa_top_replicas.load().iter().skip(1) {
            rep.set_quantizer_adc(enable_adc);
        }
    }

    fn set_metadata(&self, metadata: Option<Arc<dyn MetadataSet>>) {
        self.state.metadata.store(metadata);
    }

    fn get_metadata(&self) -> Option<Arc<dyn MetadataSet>> {
        self.state.metadata.read().clone()
    }

    fn save_index_to_folder(&self, folder: &Path) -> SptagResult<()> {
        let top = self
            .state
            .top_index
            .read()
            .clone()
            .ok_or(ErrorCode::EmptyIndex)?;

        while !self.all_finished() {
            std::thread::sleep(Duration::from_millis(10));
        }

        fs::create_dir_all(folder).map_err(|_| ErrorCode::FailedCreateFile)?;
        let orig_index_dir = self.state.options.read().index_directory.clone();

        self.state.options.update(|og| {
            let cur_alloc = self.state.allocator.vector_size();
            if cur_alloc > og.vector_size {
                og.vector_size = cur_alloc;
            }
            og.index_directory = folder.to_string_lossy().into_owned();
        });

        let opts = self.state.options.read().clone();
        let mut head_old_to_new: Vec<SizeType> = Vec::new();
        top.save_index_to_folder_with_mapping(
            &folder.join(&opts.head_index_folder),
            Some(&mut head_old_to_new),
        )?;

        if !head_old_to_new.is_empty() {
            let cur_slots = crate::Core::SPANN::iextra_searcher::SpannParentOps::snapshot_top_local_to_global_slots(self.state.as_ref());
            let new_len = (top.get_num_samples() - top.get_num_deleted()).max(0) as usize;
            let mut remapped = vec![-1 as SizeType; new_len];
            for (old_i, &gid) in cur_slots.iter().enumerate() {
                if let Some(&new_i) = head_old_to_new.get(old_i) {
                    if new_i >= 0 && (new_i as usize) < remapped.len() {
                        remapped[new_i as usize] = gid;
                    }
                }
            }
            let remapped_ds = Dataset::<SizeType>::with_shape(
                remapped.len() as SizeType,
                1,
                opts.dataset_rows_in_block,
                opts.dataset_capacity,
                Some(&remapped),
            );
            remapped_ds.save_to_file(&folder.join(&opts.head_id_file))?;
        } else {
            self.state
                .top_local_to_global_id
                .save_to_file(&folder.join(&opts.head_id_file))?;
        }

        if let Some(q) = self.state.quantizer.read().clone() {
            let q_name = if opts.quantizer_file_path.is_empty() {
                "quantizer.bin".to_string()
            } else {
                Path::new(&opts.quantizer_file_path)
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "quantizer.bin".to_string())
            };
            let q_file =
                File::create(folder.join(&q_name)).map_err(|_| ErrorCode::FailedCreateFile)?;
            let mut qw = BufWriter::new(q_file);
            q.save_quantizer(&mut qw)?;
            qw.flush().map_err(|_| ErrorCode::DiskIOFail)?;
            self.state
                .options
                .update(|o| o.quantizer_file_path = q_name);
        }

        if let Some(meta) = self.state.metadata.read().clone() {
            meta.save_to_files(&folder.join("metadata.bin"), &folder.join("metadataIndex.bin"))?;
        }

        let folder_str = folder.to_str().ok_or(ErrorCode::FailedCreateFile)?;
        let searchers = self.state.extra_searchers.read().clone();
        for searcher in &searchers {
            searcher.checkpoint(folder_str)?;
        }
        if opts.share_db {
            if let Some(db) = self.state.shared_db.read().clone() {
                db.checkpoint(folder_str)?;
            }
        }

        // If saving to a new folder different from `orig_index_dir` under `FILEIO`, copy raw `_postings` files too.
        if opts.storage == Storage::FILEIO
            && !orig_index_dir.is_empty()
            && orig_index_dir != ":memory:"
            && Path::new(&orig_index_dir) != folder
        {
            let src_dir = Path::new(&orig_index_dir);
            let max_l = if opts.share_db { 1 } else { searchers.len() };
            for l in 0..max_l {
                let p_name = format!("{}_{}_postings", opts.ssd_mapping_file, l);
                let src_p = src_dir.join(&p_name);
                let dst_p = folder.join(&p_name);
                if src_p.exists() && src_p != dst_p {
                    let _ = fs::copy(&src_p, &dst_p);
                }
            }
        }

        self.write_index_ini(folder)
    }
}

impl<T: VectorElement> SpannIndexOps for SpannIndex<T> {
    fn get_options(&self) -> Options {
        SpannIndex::get_options(self)
    }

    fn set_options(&self, opts: Options) {
        SpannIndex::set_options(self, opts)
    }

    fn build_index_from_options(&self, normalized: bool) -> SptagResult<()> {
        SpannIndex::build_index_from_options(self, normalized)
    }

    fn search_with_stats(
        &self,
        query: &mut QueryResult,
        stats: Option<&mut SearchStats>,
        search_deleted: bool,
    ) -> SptagResult<()> {
        SpannIndex::search_with_stats(self, query, stats, search_deleted)
    }

    fn debug_search_disk_index(
        &self,
        query: &mut QueryResult,
        sub_internal_result_num: i32,
        internal_result_num: i32,
        stats: Option<&mut SearchStats>,
        truth: Option<&BTreeSet<SizeType>>,
        found: Option<&mut BTreeMap<SizeType, BTreeSet<SizeType>>>,
    ) -> SptagResult<()> {
        SpannIndex::debug_search_disk_index(
            self,
            query,
            sub_internal_result_num,
            internal_result_num,
            stats,
            truth,
            found,
        )
    }

    fn add_index_with_vids(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        metadata: Option<Arc<dyn MetadataSet>>,
        with_meta_index: bool,
        normalized: bool,
    ) -> SptagResult<Vec<SizeType>> {
        SpannIndex::add_index_with_vids(
            self,
            data,
            vector_num,
            dimension,
            metadata,
            with_meta_index,
            normalized,
        )
    }

    fn delete_index_in_layer(&self, id: SizeType, layer: usize) -> SptagResult<()> {
        SpannIndex::delete_index_in_layer(self, id, layer)
    }

    fn reset_index_in_layer(&self, id: SizeType, layer: usize) -> SptagResult<()> {
        SpannIndex::reset_index_in_layer(self, id, layer)
    }

    fn all_finished(&self) -> bool {
        SpannIndex::all_finished(self)
    }

    fn get_db_stat(&self) {
        SpannIndex::get_db_stat(self)
    }

    fn force_compaction(&self) {
        SpannIndex::force_compaction(self)
    }

    fn stop_merge(&self) {
        SpannIndex::stop_merge(self)
    }

    fn open_merge(&self) {
        SpannIndex::open_merge(self)
    }

    fn checkpoint(&self) -> SptagResult<()> {
        SpannIndex::checkpoint(self)
    }

    fn check(&self) -> SptagResult<()> {
        SpannIndex::check(self)
    }

    fn memory_index(&self) -> Option<Arc<dyn VectorIndex>> {
        SpannIndex::memory_index(self)
    }

    fn disk_index(&self, layer: usize) -> Option<Arc<dyn IExtraSearcher>> {
        SpannIndex::disk_index(self, layer)
    }
}
