use crate::Core::definition_list::SptagResult;
use crate::Core::common_data_structure::*;
use std::io::{Read, Seek, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

pub trait AbortOperation: Send + Sync {
    fn should_abort(&self) -> bool;
}

/// Abstract Quantizer matching `SPTAG::COMMON::IQuantizer`.
/// Explicitly distinguishes `l2_distance` (ADC when enabled) from `l2_distance_sdc` (two stored codes).
pub trait IQuantizer: Send + Sync {
    fn l2_distance_sdc(&self, p_x: &[u8], p_y: &[u8]) -> f32;
    fn l2_distance(&self, p_query_or_code: &[u8], p_stored_code: &[u8]) -> f32;
    fn cosine_distance_sdc(&self, p_x: &[u8], p_y: &[u8]) -> f32;
    fn cosine_distance(&self, p_query_or_code: &[u8], p_stored_code: &[u8]) -> f32;

    /// When `adc == true`, prepares an ADC query buffer into `vec_out` (size `quantize_size()`).
    /// When `adc == false`, encodes a base vector into compact stored code (size `num_subvectors()`).
    fn quantize_vector(&self, raw_vec: &[u8], vec_out: &mut [u8], adc: bool);
    fn quantize_size(&self) -> usize;

    /// Returns true if `len` matches a valid `QueryResult::quantized_target` buffer for this quantizer.
    fn is_valid_query_target_len(&self, len: usize) -> bool {
        len == self.quantize_size()
    }

    /// Prepares a fast predecoded query buffer directly from an already-encoded stored codeword `stored_code`,
    /// avoiding redundant `reconstruct_vector` + `quantize_vector` roundtrips and per-candidate re-unpacking.
    fn prepare_stored_code_query(&self, _stored_code: &[u8]) -> Option<Vec<u8>> {
        None
    }

    /// Decodes `stored_code` into an isometric `f32` clustering space of dimension
    /// `isometric_clustering_dim()` (avoiding orthogonal inverse-rotation matrix multiplies
    /// during 2-means posting splits when `R^T * R = I`).
    fn decode_for_isometric_clustering(&self, _stored_code: &[u8], _out: &mut [f32]) -> bool {
        false
    }

    fn isometric_clustering_dim(&self) -> DimensionType {
        0
    }

    fn reconstruct_vector(&self, qvec: &[u8], vec_out: &mut [u8]);
    fn reconstruct_size(&self) -> usize;
    fn reconstruct_dim(&self) -> DimensionType;
    fn num_subvectors(&self) -> DimensionType;

    fn buffer_size(&self) -> u64;
    fn save_quantizer(&self, writer: &mut dyn Write) -> SptagResult<()>;
    fn get_enable_adc(&self) -> bool;
    fn set_enable_adc(&self, enable_adc: bool);
    fn quantizer_type(&self) -> QuantizerType;
    fn reconstruct_type(&self) -> VectorValueType;
    fn get_base(&self) -> i32;
    fn trained(&self) -> bool {
        true
    }

    /// Returns `(padded_dim, bits)` when this quantizer is a global IP-capable RaBitQ model in ADC mode.
    fn rabitq_global_ip_adc_params(&self) -> Option<(usize, u8)> {
        None
    }
}

/// Abstract VersionMap matching `SPTAG::COMMON::IVersionMap` (Phase 1 synchronous interface).
pub trait IVersionMap: Send + Sync {
    fn delete_all(&self);
    fn count(&self) -> SizeType;
    fn get_delete_count(&self) -> SizeType;
    fn buffer_size(&self) -> u64;

    fn deleted(&self, key: SizeType) -> bool;
    fn deleted_with_policy(&self, key: SizeType, _policy: VersionReadPolicy) -> bool {
        self.deleted(key)
    }
    fn delete(&self, key: SizeType) -> bool;

    fn get_contained_ids(&self) -> SptagResult<Vec<SizeType>>;
    fn get_version(&self, key: SizeType) -> u8;
    fn get_version_with_policy(&self, key: SizeType, _policy: VersionReadPolicy) -> u8 {
        self.get_version(key)
    }
    fn default_version(&self) -> u8;
    fn set_default_version(&self, default_v: u8);
    fn set_version(&self, key: SizeType, version: u8);

    /// Increment version `(old + 1) & 0x7f`.
    /// When `expected_old != 0xff`, validates `expected_old` atomically (with TiKV idempotent hit semantics).
    fn inc_version(&self, key: SizeType, expected_old: u8) -> Option<u8>;

    fn add_batch(&self, num: SizeType, deleted: bool) -> SptagResult<()> {
        let _ = (num, deleted);
        Ok(())
    }

    fn initialize(
        &self,
        vector_size: SizeType,
        block_size: SizeType,
        capacity: SizeType,
        global_ids: Option<&[SizeType]>,
    ) -> SptagResult<()> {
        let _ = (vector_size, block_size, capacity, global_ids);
        Ok(())
    }

    fn save_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()>;
    fn save_to_file(&self, path: &Path) -> SptagResult<()>;
    fn load_from_reader(&self, reader: &mut dyn Read, block_size: SizeType, capacity: SizeType) -> SptagResult<()>;
    fn load_from_file(&self, path: &Path, block_size: SizeType, capacity: SizeType) -> SptagResult<()>;

    fn batch_get_versions(&self, vids: &[SizeType], policy: VersionReadPolicy) -> Vec<u8> {
        let cnt = self.count();
        vids.iter()
            .map(|&vid| {
                if vid < 0 || vid >= cnt {
                    VERSION_DELETED
                } else {
                    self.get_version_with_policy(vid, policy)
                }
            })
            .collect()
    }
}

#[derive(Debug, Clone, Default)]
pub struct CasResult {
    pub swapped: bool,
    pub actual_not_exist: bool,
    pub actual_value: Vec<u8>,
}

/// Synchronous `KeyValueIO` matching `SPTAG::Helper::key_value_io` (Phase 1 seam: async RPCs are batched internally).
pub trait KeyValueIO: Send + Sync {
    fn shut_down(&self);

    fn get_str(&self, _key: &str, _timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        Err(crate::Core::definition_list::ErrorCode::Undefined)
    }
    fn get(&self, key: SizeType, timeout: Duration) -> SptagResult<Option<Vec<u8>>>;

    fn multi_get(&self, keys: &[SizeType], timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>>;

    /// Zero-allocation batch read into caller-owned reusable `buffers` (`lengths[i] = Some(n)` on hit, `None` on miss).
    /// `FileIO` overrides this to submit a single batched `O_DIRECT` `libaio` (`io_submit` / `io_getevents`) request
    /// across all postings directly into 4096-byte-aligned workspace buffers.
    fn multi_get_into(
        &self,
        keys: &[SizeType],
        buffers: &mut [Vec<u8>],
        lengths: &mut Vec<Option<usize>>,
        timeout: Duration,
    ) -> SptagResult<()> {
        let res = self.multi_get(keys, timeout)?;
        lengths.clear();
        lengths.reserve(res.len());
        for (i, opt) in res.into_iter().enumerate() {
            match opt {
                Some(bytes) => {
                    let n = bytes.len();
                    if i < buffers.len() {
                        if buffers[i].len() < n {
                            buffers[i].resize(n, 0);
                        }
                        buffers[i][..n].copy_from_slice(&bytes);
                    }
                    lengths.push(Some(n));
                }
                None => lengths.push(None),
            }
        }
        Ok(())
    }

    /// Streams completed postings to `on_posting(key_idx, posting_bytes)` as I/O completes,
    /// returning pure I/O wait time in microseconds so callers can overlap CPU scoring with ongoing DMA.
    fn multi_get_streaming(
        &self,
        keys: &[SizeType],
        buffers: &mut [Vec<u8>],
        lengths: &mut Vec<Option<usize>>,
        timeout: Duration,
        on_posting: &mut dyn FnMut(usize, &[u8]),
    ) -> SptagResult<f64> {
        let t0 = std::time::Instant::now();
        self.multi_get_into(keys, buffers, lengths, timeout)?;
        let io_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        for (i, len_opt) in lengths.iter().copied().enumerate() {
            if let Some(n) = len_opt {
                if i < buffers.len() {
                    on_posting(i, &buffers[i][..n]);
                }
            }
        }
        Ok(io_us)
    }

    fn multi_get_str(&self, keys: &[String], timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> {
        keys.iter().map(|k| self.get_str(k, timeout)).collect()
    }

    fn put_str(&self, _key: &str, _value: &[u8], _timeout: Duration) -> SptagResult<()> {
        Err(crate::Core::definition_list::ErrorCode::Undefined)
    }
    fn put(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<()>;

    fn multi_put(&self, keys: &[SizeType], values: &[Vec<u8>], timeout: Duration) -> SptagResult<()> {
        if keys.len() != values.len() {
            return Err(crate::Core::definition_list::ErrorCode::Undefined);
        }
        for (&k, v) in keys.iter().zip(values.iter()) {
            self.put(k, v, timeout)?;
        }
        Ok(())
    }

    fn multi_put_str(&self, keys: &[String], values: &[Vec<u8>], timeout: Duration) -> SptagResult<Vec<bool>> {
        if keys.len() != values.len() {
            return Err(crate::Core::definition_list::ErrorCode::Undefined);
        }
        let mut ok_flags = Vec::with_capacity(keys.len());
        for (k, v) in keys.iter().zip(values.iter()) {
            ok_flags.push(self.put_str(k, v, timeout).is_ok());
        }
        Ok(ok_flags)
    }

    fn compare_and_swap(
        &self,
        _key: &str,
        _value: &[u8],
        _previous_not_exist: bool,
        _previous_value: &[u8],
        _timeout: Duration,
    ) -> SptagResult<CasResult> {
        Err(crate::Core::definition_list::ErrorCode::Undefined)
    }

    fn multi_compare_and_swap(
        &self,
        keys: &[String],
        values: &[Vec<u8>],
        previous_not_exist: &[bool],
        previous_values: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<Vec<CasResult>> {
        if keys.len() != values.len()
            || keys.len() != previous_not_exist.len()
            || keys.len() != previous_values.len()
        {
            return Err(crate::Core::definition_list::ErrorCode::Undefined);
        }
        let mut out = Vec::with_capacity(keys.len());
        for i in 0..keys.len() {
            out.push(self.compare_and_swap(
                &keys[i],
                &values[i],
                previous_not_exist[i],
                &previous_values[i],
                timeout,
            )?);
        }
        Ok(out)
    }

    /// Atomic single-key compare-and-swap on an integer posting key (`key`).
    /// If `value` is empty and `previous_not_exist == false`, backends supporting delete-on-empty
    /// or posting overwrite atomically replace/clear `key` iff current bytes match `previous_value`.
    fn compare_and_swap_posting(
        &self,
        _key: SizeType,
        _value: &[u8],
        _previous_not_exist: bool,
        _previous_value: &[u8],
        _timeout: Duration,
    ) -> SptagResult<CasResult> {
        Err(crate::Core::definition_list::ErrorCode::Undefined)
    }

    /// A leased posting is a versioned record in the roster's namespace (including
    /// when the immutable cold posting is stored in a separate layer namespace).
    fn commit_posting(
        &self,
        control: &dyn KeyValueIO,
        _head: SizeType,
        record: &str,
        expected: Option<&[u8]>,
        next: &[u8],
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        control.compare_and_swap(record, next, expected.is_none(), expected.unwrap_or_default(), timeout)
    }

    fn commit_postings(
        &self,
        control: &dyn KeyValueIO,
        _heads: &[SizeType],
        records: &[String],
        expected: &[Option<Vec<u8>>],
        next: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<Vec<CasResult>> {
        if records.len() != expected.len() || records.len() != next.len() {
            return Err(crate::Core::definition_list::ErrorCode::Undefined);
        }
        let mut not_exist = Vec::with_capacity(expected.len());
        let mut prev_vals = Vec::with_capacity(expected.len());
        for exp in expected {
            match exp {
                Some(bytes) => {
                    not_exist.push(false);
                    prev_vals.push(bytes.clone());
                }
                None => {
                    not_exist.push(true);
                    prev_vals.push(Vec::new());
                }
            }
        }
        control.multi_compare_and_swap(records, next, &not_exist, &prev_vals, timeout)
    }

    /// Appends `value` bytes to posting `key` and returns new byte length.
    fn merge(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize>;

    fn merge_with_cas(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
        self.merge(key, value, timeout)
    }

    fn multi_merge(&self, keys: &[SizeType], values: &[Vec<u8>], timeout: Duration) -> SptagResult<Vec<usize>> {
        if keys.len() != values.len() {
            return Err(crate::Core::definition_list::ErrorCode::Undefined);
        }
        keys.iter()
            .zip(values.iter())
            .map(|(&k, v)| self.merge(k, v, timeout))
            .collect()
    }

    fn multi_merge_dedup(
        &self,
        keys: &[SizeType],
        values: &[Vec<u8>],
        record_stride: usize,
        timeout: Duration,
    ) -> SptagResult<Vec<usize>> {
        if keys.len() != values.len() || record_stride == 0 {
            return Err(crate::Core::definition_list::ErrorCode::Undefined);
        }
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let existing = self.multi_get(keys, timeout)?;
        if existing.len() != keys.len() {
            return Err(crate::Core::definition_list::ErrorCode::DiskIOFail);
        }
        let mut out_sizes = vec![0usize; keys.len()];
        let mut active_pos = Vec::with_capacity(keys.len());
        let mut active_keys = Vec::with_capacity(keys.len());
        let mut active_vals = Vec::with_capacity(keys.len());
        for (idx, ((&k, bytes), cur_opt)) in
            keys.iter().zip(values.iter()).zip(existing.into_iter()).enumerate()
        {
            let cur = cur_opt.unwrap_or_default();
            if cur.len() % record_stride != 0 || bytes.len() % record_stride != 0 {
                return Err(crate::Core::definition_list::ErrorCode::DiskIOFail);
            }
            let mut seen: std::collections::HashSet<&[u8]> =
                cur.chunks_exact(record_stride).collect();
            let mut delta = Vec::new();
            for entry in bytes.chunks_exact(record_stride) {
                if seen.insert(entry) {
                    delta.extend_from_slice(entry);
                }
            }
            if delta.is_empty() {
                out_sizes[idx] = cur.len();
            } else {
                active_pos.push(idx);
                active_keys.push(k);
                active_vals.push(delta);
            }
        }
        if !active_keys.is_empty() {
            let merged = self.multi_merge(&active_keys, &active_vals, timeout)?;
            for (pos, sz) in active_pos.into_iter().zip(merged) {
                out_sizes[pos] = sz;
            }
        }
        Ok(out_sizes)
    }

    fn delete(&self, key: SizeType) -> SptagResult<()>;
    fn delete_str(&self, _key: &str, _timeout: Duration) -> SptagResult<()> {
        Err(crate::Core::definition_list::ErrorCode::Undefined)
    }
    fn multi_delete_str(&self, keys: &[String], timeout: Duration) -> SptagResult<()> {
        for k in keys {
            self.delete_str(k, timeout)?;
        }
        Ok(())
    }
    fn scan_prefix(
        &self,
        _prefix: &str,
        _limit: usize,
        _timeout: Duration,
    ) -> SptagResult<Vec<(String, Vec<u8>)>> {
        Err(crate::Core::definition_list::ErrorCode::Undefined)
    }
    fn delete_range(&self, _start: SizeType, _end: SizeType) -> SptagResult<()> {
        Err(crate::Core::definition_list::ErrorCode::Undefined)
    }

    fn force_compaction(&self) {}
    fn get_num_blocks(&self) -> i64 { 0 }
    fn available(&self) -> bool { true }
    fn checkpoint(&self, _prefix: &str) -> SptagResult<()> { Ok(()) }

    fn start_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        Err(crate::Core::definition_list::ErrorCode::Undefined)
    }
    fn next_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        Err(crate::Core::definition_list::ErrorCode::Undefined)
    }
}

/// Abstract `MetadataSet` matching `SPTAG::MetadataSet`.
pub trait MetadataSet: Send + Sync {
    fn get_metadata(&self, vector_id: SizeType) -> Option<Vec<u8>>;
    fn count(&self) -> SizeType;
    fn byte_size(&self) -> usize;
    fn add(&self, data: &[u8]);
    fn add_batch(&self, other: &dyn MetadataSet);
    fn save_metadata(&self, meta_out: &mut dyn Write, offsets_out: &mut dyn Write) -> SptagResult<()>;
    fn save_to_files(&self, meta_file: &Path, offsets_file: &Path) -> SptagResult<()>;
}

/// Unified `VectorIndex` trait matching `SPTAG::VectorIndex`.
pub trait VectorIndex: Send + Sync {
    fn build_index(&self, data: &[u8], vector_num: SizeType, dimension: DimensionType, normalized: bool) -> SptagResult<()>;
    fn add_index(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        metadata: Option<Arc<dyn MetadataSet>>,
        with_meta_index: bool,
        normalized: bool,
    ) -> SptagResult<()>;
    fn add_index_id(&self, _data: &[u8], _vector_num: SizeType, _dimension: DimensionType) -> SptagResult<(SizeType, SizeType)> {
        Err(crate::Core::definition_list::ErrorCode::Undefined)
    }
    fn add_index_idx(&self, _begin: SizeType, _end: SizeType) -> SptagResult<()> {
        Err(crate::Core::definition_list::ErrorCode::Undefined)
    }
    fn delete_index_by_id(&self, id: SizeType) -> SptagResult<()>;
    fn reset_index_by_id(&self, _id: SizeType) -> SptagResult<()> {
        Err(crate::Core::definition_list::ErrorCode::Undefined)
    }
    fn delete_index_by_vectors(&self, vectors: &[u8], vector_num: SizeType) -> SptagResult<()>;

    fn search_index(&self, query: &mut QueryResult, search_deleted: bool) -> SptagResult<()>;

    fn search_index_with_max_check(
        &self,
        query: &mut QueryResult,
        _max_check: i32,
        search_deleted: bool,
    ) -> SptagResult<()> {
        self.search_index(query, search_deleted)
    }

    fn search_index_with_filter(
        &self,
        query: &mut QueryResult,
        filter: &dyn Fn(&[u8]) -> bool,
        max_check: i32,
        search_deleted: bool,
    ) -> SptagResult<()>;

    fn compute_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32;
    fn accurate_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32;
    fn compute_distance_between_stored_vectors(&self, p_x: &[u8], p_y: &[u8]) -> f32 {
        if let Some(q) = self.get_quantizer() {
            match self.get_dist_calc_method() {
                DistCalcMethod::L2 => q.l2_distance_sdc(p_x, p_y),
                _ => q.cosine_distance_sdc(p_x, p_y),
            }
        } else {
            self.compute_distance(p_x, p_y)
        }
    }

    fn get_sample_bytes(&self, idx: SizeType) -> Option<Vec<u8>>;

    /// Zero-copy raw pointer and byte length of stored sample `idx` (`0` heap allocations).
    /// Callers must only dereference the returned pointer while `self` remains alive without storage replacement.
    fn raw_sample_ptr(&self, _idx: SizeType) -> Option<(*const u8, usize)> {
        None
    }

    /// Approximate in-memory footprint in bytes (`vectors + graph + trees`) for NUMA replica budgeting.
    fn estimated_memory_bytes(&self) -> usize {
        0
    }

    /// Allocates an uncontended per-worker `WorkSpace` configured for `result_num` candidates.
    fn create_search_workspace(
        &self,
        _result_num: usize,
    ) -> Option<Box<crate::Core::Common::workspace::WorkSpace>> {
        None
    }

    /// Searches using a caller-owned `WorkSpace` (zero `WorkSpacePool` atomic CAS contention).
    fn search_with_workspace(
        &self,
        query: &mut QueryResult,
        _ws: &mut crate::Core::Common::workspace::WorkSpace,
        search_deleted: bool,
    ) -> SptagResult<()> {
        self.search_index(query, search_deleted)
    }

    /// Creates a deep read-local replica bound to physical NUMA `node_id` (`MPOL_PREFERRED` + `MADV_HUGEPAGE`).
    fn clone_for_numa_node(&self, _node_id: usize) -> Option<Arc<dyn VectorIndex>> {
        None
    }

    fn diversify_candidates(
        &self,
        _candidates: &mut [BasicResult],
        _target_count: usize,
        _rng_factor: f32,
    ) {
    }
    fn contain_sample(&self, idx: SizeType) -> bool;
    fn need_refine(&self) -> bool;
    fn refine_index(&self, old_to_new: Option<&mut Vec<SizeType>>) -> SptagResult<Arc<dyn VectorIndex>>;

    fn get_feature_dim(&self) -> DimensionType;
    fn get_num_samples(&self) -> SizeType;
    fn get_num_deleted(&self) -> SizeType;
    fn get_dist_calc_method(&self) -> DistCalcMethod;
    fn get_index_algo_type(&self) -> IndexAlgoType;
    fn get_vector_value_type(&self) -> VectorValueType;

    fn get_parameter(&self, param: &str, section: Option<&str>) -> String;
    fn set_parameter(&self, param: &str, value: &str, section: Option<&str>) -> SptagResult<()>;

    fn set_quantizer(&self, quantizer: Option<Arc<dyn IQuantizer>>);
    fn get_quantizer(&self) -> Option<Arc<dyn IQuantizer>>;
    fn set_quantizer_adc(&self, enable_adc: bool) {
        if let Some(q) = self.get_quantizer() {
            q.set_enable_adc(enable_adc);
        }
    }

    fn set_metadata(&self, metadata: Option<Arc<dyn MetadataSet>>);
    fn get_metadata(&self) -> Option<Arc<dyn MetadataSet>>;

    fn save_index_to_folder(&self, folder: &Path) -> SptagResult<()>;

    /// Saves the index to `folder`, optionally populating `old_to_new` (`reverse_indices`)
    /// when `need_refine()` compacts deleted slots during save (matching C++ `VectorIndex::SaveIndex(folder, &mapping)`).
    fn save_index_to_folder_with_mapping(
        &self,
        folder: &Path,
        old_to_new: Option<&mut Vec<SizeType>>,
    ) -> SptagResult<()> {
        if let Some(out) = old_to_new {
            out.clear();
        }
        self.save_index_to_folder(folder)
    }
}

pub trait SeekableReadWrite: Read + Write + Seek + Send + Sync {}
impl<T: Read + Write + Seek + Send + Sync> SeekableReadWrite for T {}

/// Factory for in-memory `BKT` / `KDT` indexes matching `SPTAG::VectorIndex::CreateInstance`.
pub fn create_mem_instance(
    algo: IndexAlgoType,
    value_type: VectorValueType,
) -> Option<Arc<dyn VectorIndex>> {
    use crate::Core::BKT::BktIndex;
    use crate::Core::KDT::KdtIndex;
    match (algo, value_type) {
        (IndexAlgoType::BKT, VectorValueType::Int8) => Some(Arc::new(BktIndex::<i8>::new())),
        (IndexAlgoType::BKT, VectorValueType::UInt8) => Some(Arc::new(BktIndex::<u8>::new())),
        (IndexAlgoType::BKT, VectorValueType::Int16) => Some(Arc::new(BktIndex::<i16>::new())),
        (IndexAlgoType::BKT, VectorValueType::Float) => Some(Arc::new(BktIndex::<f32>::new())),
        (IndexAlgoType::KDT, VectorValueType::Int8) => Some(Arc::new(KdtIndex::<i8>::new())),
        (IndexAlgoType::KDT, VectorValueType::UInt8) => Some(Arc::new(KdtIndex::<u8>::new())),
        (IndexAlgoType::KDT, VectorValueType::Int16) => Some(Arc::new(KdtIndex::<i16>::new())),
        (IndexAlgoType::KDT, VectorValueType::Float) => Some(Arc::new(KdtIndex::<f32>::new())),
        _ => None,
    }
}

/// Polymorphic folder loader for in-memory `BKT` / `KDT` indexes.
pub fn load_mem_index_from_folder(folder: &Path) -> SptagResult<Arc<dyn VectorIndex>> {
    use crate::Core::BKT::BktIndex;
    use crate::Core::definition_list::ErrorCode;
    use crate::Core::index_ini::IniReader;
    use crate::Core::KDT::KdtIndex;
    use std::str::FromStr;

    let ini = IniReader::load_from_file(&folder.join("indexloader.ini"))?;
    let algo_str = ini
        .get_parameter("Index", "IndexAlgoType")
        .ok_or(ErrorCode::FailedParseValue)?;
    let val_str = ini
        .get_parameter("Index", "ValueType")
        .ok_or(ErrorCode::FailedParseValue)?;

    let algo = IndexAlgoType::from_str(algo_str).map_err(|_| ErrorCode::FailedParseValue)?;
    let val_type = VectorValueType::from_str(val_str).map_err(|_| ErrorCode::FailedParseValue)?;

    match (algo, val_type) {
        (IndexAlgoType::BKT, VectorValueType::Int8) => {
            Ok(Arc::new(BktIndex::<i8>::load_index_from_folder(folder)?))
        }
        (IndexAlgoType::BKT, VectorValueType::UInt8) => {
            Ok(Arc::new(BktIndex::<u8>::load_index_from_folder(folder)?))
        }
        (IndexAlgoType::BKT, VectorValueType::Int16) => {
            Ok(Arc::new(BktIndex::<i16>::load_index_from_folder(folder)?))
        }
        (IndexAlgoType::BKT, VectorValueType::Float) => {
            Ok(Arc::new(BktIndex::<f32>::load_index_from_folder(folder)?))
        }
        (IndexAlgoType::KDT, VectorValueType::Int8) => {
            Ok(Arc::new(KdtIndex::<i8>::load_index_from_folder(folder)?))
        }
        (IndexAlgoType::KDT, VectorValueType::UInt8) => {
            Ok(Arc::new(KdtIndex::<u8>::load_index_from_folder(folder)?))
        }
        (IndexAlgoType::KDT, VectorValueType::Int16) => {
            Ok(Arc::new(KdtIndex::<i16>::load_index_from_folder(folder)?))
        }
        (IndexAlgoType::KDT, VectorValueType::Float) => {
            Ok(Arc::new(KdtIndex::<f32>::load_index_from_folder(folder)?))
        }
        _ => Err(ErrorCode::FailedParseValue),
    }
}
