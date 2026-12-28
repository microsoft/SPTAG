//! `IExtraSearcher` and `SpannParentOps` traits breaking C++'s `SPANN::Index<T>* m_headIndex` cycle.

use crate::Core::SPANN::options::Options;
use crate::Core::SPANN::stats::SearchStats;
use crate::Core::SPANN::Distributed::InsertDelivery;
use crate::Core::SPANN::extra_workspace::ExtraWorkSpace;
use dashmap::DashMap;
use crate::Core::{
    BasicResult, BasicVectorSet, DistCalcMethod, DimensionType, ErrorCode, IQuantizer, KeyValueIO,
    QueryResult, SizeType, SptagResult, VectorIndex, VectorSetReader, VectorValueType,
    VersionReadPolicy,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Parent SPANN index operations exposed to `ExtraStaticSearcher` and `ExtraDynamicSearcher`.
/// Replaces C++'s raw `SPANN::Index<ValueType>* m_headIndex` back-pointer cleanly.
pub trait SpannParentOps: Send + Sync {
    /// Computes distance between query (`p_x`, or prepared ADC buffer) and stored vector/code (`p_y`).
    fn compute_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32;

    /// Computes symmetric distance between two stored vectors/codes (uses SDC when quantized).
    fn compute_stored_distance(&self, p_x: &[u8], p_y: &[u8]) -> f32;

    fn quantizer(&self) -> Option<Arc<dyn IQuantizer>>;
    fn dist_calc_method(&self) -> DistCalcMethod;
    fn value_type(&self) -> VectorValueType;
    fn feature_dim(&self) -> DimensionType;

    /// Byte size of one stored posting vector (`quantizer.num_subvectors()` if quantized, else `dim * sizeof(T)`).
    fn stored_vector_bytes(&self) -> usize;

    /// Byte size of one raw vector (`dim * sizeof(T)`).
    fn raw_vector_bytes(&self) -> usize;

    fn data_block_size(&self) -> SizeType;
    fn data_capacity(&self) -> SizeType;
    fn options_ref(&self) -> &Options;
    fn quantizer_ref(&self) -> Option<&Arc<dyn IQuantizer>>;
    fn get_options_snapshot(&self) -> Options {
        self.options_ref().clone()
    }

    fn get_metadata_bytes(&self, vid: SizeType) -> Option<Vec<u8>>;
    fn init_workspace(&self, ws: &mut ExtraWorkSpace, clear: bool);
    fn prepare_db(&self, layer: usize) -> SptagResult<Arc<dyn KeyValueIO>>;

    fn top_index(&self) -> Option<Arc<dyn VectorIndex>>;
    fn set_top_index(&self, _idx: Option<Arc<dyn VectorIndex>>) {}
    fn extra_layer_count(&self) -> usize {
        1
    }
    fn get_top_sample_bytes(&self, local_or_global_vid: SizeType, by_global_id: bool) -> Option<Vec<u8>>;

    fn contain_sample_in_layer(&self, vid: SizeType, layer: usize) -> bool;
    fn get_head_index_mapping(&self, to_layer: usize) -> SptagResult<Vec<SizeType>>;

    /// Returns a snapshot of every `top_local_to_global_id` slot (`len == top_local_to_global_id.rows()`,
    /// including `-1` for deleted local head slots) so `head_id_file` stays 1:1 indexed by `HeadIndex` local VIDs.
    fn snapshot_top_local_to_global_slots(&self) -> Vec<SizeType> {
        self.get_head_index_mapping(usize::MAX).unwrap_or_default()
    }

    fn replace_top_local_to_global_slots(&self, _new_slots: &[SizeType]) {}

    fn add_head_index(
        &self,
        vector_bytes: &[u8],
        vid: SizeType,
        version: u8,
        dim: DimensionType,
        to_layer: usize,
        ws: &mut ExtraWorkSpace,
    ) -> SptagResult<()>;

    fn delete_in_layer(&self, vid: SizeType, layer: usize) -> SptagResult<()>;

    fn has_disk_layer(&self, layer: usize) -> bool {
        let _ = layer;
        false
    }

    fn search_head_index(
        &self,
        query: &mut QueryResult,
        to_layer: usize,
        ws: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()>;

    fn search_head_index_with_max_check(
        &self,
        query: &mut QueryResult,
        to_layer: usize,
        ws: Option<&mut ExtraWorkSpace>,
        max_check: i32,
    ) -> SptagResult<()> {
        let _ = max_check;
        self.search_head_index(query, to_layer, ws)
    }

    fn loaded_head_cut(&self) -> crate::Core::SPANN::Distributed::HeadSyncCursors {
        std::collections::BTreeMap::new()
    }

    fn install_head_snapshot(
        &self,
        _entries: &[crate::Core::SPANN::Distributed::VersionedHeadSyncEntry],
        _cut: &crate::Core::SPANN::Distributed::HeadSyncCursors,
        _version: u64,
        _checkpoint_only: bool,
    ) -> bool {
        false
    }

    fn persist_head_suffix(
        &self,
        _entries: &[crate::Core::SPANN::Distributed::VersionedHeadSyncEntry],
        _count: usize,
    ) -> bool {
        true
    }
}

/// Rust port of `SPTAG::SPANN::IExtraSearcher`.
pub trait IExtraSearcher: Send + Sync {
    fn available(&self) -> bool;

    fn load_index(&self, opts: &mut Options) -> bool;

    fn search_index(
        &self,
        ws: &mut ExtraWorkSpace,
        query_results: &mut QueryResult,
        stats: Option<&mut SearchStats>,
        truth: Option<&BTreeSet<SizeType>>,
        found: Option<&mut BTreeMap<SizeType, BTreeSet<SizeType>>>,
        check_version_map: bool,
    ) -> SptagResult<()>;

    fn search_index_iterative_scan(
        &self,
        ws: &mut ExtraWorkSpace,
        query_results: &QueryResult,
        out_results: &mut Vec<BasicResult>,
        check_version_map: bool,
    ) -> SptagResult<()>;

    fn search_iterative_next(
        &self,
        ws: &mut ExtraWorkSpace,
        head_results: &QueryResult,
        query_results: &mut QueryResult,
    ) -> SptagResult<()>;

    fn search_index_without_parsing(&self, ws: &mut ExtraWorkSpace) -> SptagResult<()>;

    fn search_next_in_posting(
        &self,
        ws: &mut ExtraWorkSpace,
        head_results: &QueryResult,
        query_results: &mut QueryResult,
    ) -> SptagResult<()>;

    #[allow(clippy::too_many_arguments)]
    fn build_index(
        &self,
        reader: &dyn VectorSetReader,
        head_index: Arc<dyn VectorIndex>,
        opts: &mut Options,
        head_local_to_global: &[SizeType],
        head_global_to_local: &DashMap<SizeType, SizeType>,
        local_to_global: &[SizeType],
        upper_bound: SizeType,
    ) -> bool;

    fn refine_index(&self) -> SptagResult<()> {
        Err(ErrorCode::Undefined)
    }

    fn add_index(
        &self,
        _ws: &mut ExtraWorkSpace,
        _vector_set: &BasicVectorSet,
        _begin: SizeType,
        _disable_split: bool,
    ) -> SptagResult<()> {
        Err(ErrorCode::Undefined)
    }

    fn add_index_with_assign(
        &self,
        ws: &mut ExtraWorkSpace,
        vector_set: &BasicVectorSet,
        assign_vectors: Option<&BasicVectorSet>,
        begin: SizeType,
        disable_split: bool,
    ) -> SptagResult<()> {
        let _ = assign_vectors;
        self.add_index(ws, vector_set, begin, disable_split)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_index_distributed(
        &self,
        ws: &mut ExtraWorkSpace,
        vector_set: &BasicVectorSet,
        assign_vectors: Option<&BasicVectorSet>,
        begin: SizeType,
        disable_split: bool,
        ids: Option<&[SizeType]>,
        delivery: Option<&InsertDelivery>,
    ) -> SptagResult<()> {
        let _ = (ids, delivery);
        self.add_index_with_assign(ws, vector_set, assign_vectors, begin, disable_split)
    }

    fn has_shared_insert_allocator(&self) -> bool {
        false
    }

    fn resolve_insert_ids(
        &self,
        _count: SizeType,
        _keys: Option<&[String]>,
        _data: &[u8],
        _width: usize,
    ) -> SptagResult<Vec<SizeType>> {
        Err(ErrorCode::Undefined)
    }

    fn delete_index(&self, _id: SizeType) -> SptagResult<()> {
        Err(ErrorCode::Undefined)
    }

    fn reset_index(&self, _id: SizeType) -> SptagResult<()> {
        Err(ErrorCode::Undefined)
    }

    fn get_num_samples(&self) -> SizeType;

    fn contain_sample(&self, _idx: SizeType) -> bool {
        true
    }

    fn contain_sample_with_policy(&self, idx: SizeType, _policy: VersionReadPolicy) -> bool {
        self.contain_sample(idx)
    }

    fn contain_samples(&self, ids: &[SizeType], policy: VersionReadPolicy) -> Vec<u8> {
        ids.iter()
            .map(|&id| u8::from(self.contain_sample_with_policy(id, policy)))
            .collect()
    }

    fn get_num_deleted(&self) -> SizeType {
        0
    }

    fn get_contained_ids(&self) -> SptagResult<Vec<SizeType>> {
        Err(ErrorCode::Undefined)
    }

    fn all_finished(&self) -> bool {
        true
    }

    fn get_db_stats(&self) {}

    fn get_num_blocks(&self) -> i64 {
        0
    }

    fn get_index_stats(&self, _finished_insert: i32, _cost: bool, _reset: bool) {}

    fn force_compaction(&self) {}

    fn check_posting(
        &self,
        _posting_id: SizeType,
        _visited: Option<&mut Vec<u8>>,
        _ws: Option<&mut ExtraWorkSpace>,
    ) -> SptagResult<()>;

    fn get_write_posting(
        &self,
        _ws: Option<&mut ExtraWorkSpace>,
        _pid: SizeType,
        _posting: &mut Vec<u8>,
        _write: bool,
    ) -> SptagResult<()> {
        Err(ErrorCode::Undefined)
    }

    fn checkpoint(&self, _prefix: &str) -> SptagResult<()> {
        Ok(())
    }

    fn checkpoint_heads(&self) -> SptagResult<()> {
        Err(ErrorCode::Undefined)
    }
}
