//! SPANN static & SPFresh dynamic multi-layer index (`AnnService/Core/SPANN`).

#[path = "Compressor.rs"]
pub mod compressor;
#[path = "Distributed/mod.rs"]
pub mod Distributed;
#[path = "DistributedBase.rs"]
pub mod distributed_base;
#[path = "ExtraDynamicSearcher.rs"]
pub mod extra_dynamic_searcher;
#[path = "ExtraFileController.rs"]
pub mod extra_file_controller;
#[path = "ExtraStaticSearcher.rs"]
pub mod extra_static_searcher;
#[path = "ExtraTiKVController.rs"]
pub mod extra_tikv_controller;
#[path = "ExtraWorkSpace.rs"]
pub mod extra_workspace;
#[path = "HeadGeneration.rs"]
pub mod head_generation;
#[path = "IExtraSearcher.rs"]
pub mod iextra_searcher;
#[path = "IdMetaAllocator.rs"]
pub mod id_meta_allocator;
#[path = "Index.rs"]
pub mod index;
#[path = "MemoryKV.rs"]
pub mod memory_kv;
#[path = "Options.rs"]
pub mod options;
#[path = "PersistentBuffer.rs"]
pub mod persistent_buffer;
#[path = "PostingCountCache.rs"]
pub mod posting_count_cache;
#[path = "SPANNResultIterator.rs"]
pub mod spann_result_iterator;
#[path = "SharedIndexState.rs"]
pub mod shared_index_state;
#[path = "Stats.rs"]
pub mod stats;
pub mod kvproto;

pub use crate::Core::Common::{LocalVersionMap, TikvVersionMap, VersionLabel};
pub use compressor::Compressor;
pub use distributed_base::{open_distributed_base, publish_distributed_base};
pub use extra_dynamic_searcher::ExtraDynamicSearcher;
pub use extra_file_controller::{AddressType, CacheStats, FileIO, FileIOOptions};
pub use extra_static_searcher::ExtraStaticSearcher;
pub use extra_tikv_controller::{RegionCache, RegionInfo, StoreChannelCache, TikvIo, TikvIoConfig};
pub use extra_workspace::{ExtraWorkSpace, IteratorLayerState};
pub use head_generation::{
    compute_generation_seal, install_head_snapshot, persist_head_suffix, try_load_installed_heads,
    HeadGenTracker, LoadedHeadGeneration,
};
pub use id_meta_allocator::IdMetaAllocator;
pub use iextra_searcher::{IExtraSearcher, SpannParentOps};
pub use index::SpannIndex;
pub use memory_kv::MemoryKV;
pub use options::Options;
pub use persistent_buffer::PersistentBuffer;
pub use posting_count_cache::{
    PostingCountCache, DEFAULT_POSTING_COUNT_CACHE_CAPACITY, DEFAULT_POSTING_COUNT_CACHE_SHARDS,
};
pub use shared_index_state::SharedIndexState;
pub use spann_result_iterator::SpannResultIterator;
pub use stats::{IndexStats, SearchStats, HIST_BUCKETS, SEARCH_LATENCY_BREAKDOWN_LAYERS};
pub use crate::SSDServing::select_head::{
    select_head_adjust_options, select_head_dynamically, select_head_internal,
};

use crate::Core::vector_index::{
    create_mem_instance, load_mem_index_from_folder, MetadataSet, VectorIndex,
};
use crate::Core::{
    DimensionType, ErrorCode, IndexAlgoType, QueryResult, SizeType, SptagResult, VectorElement,
    VectorValueType,
};
use crate::Helper::IniReader;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

/// Type-erased SPANN operations extending `VectorIndex` for CLI/Serving harnesses (`ssdserving`, `spfresh`).
pub trait SpannIndexOps: VectorIndex {
    fn get_options(&self) -> Options;
    fn set_options(&self, opts: Options);
    fn build_index_from_options(&self, normalized: bool) -> SptagResult<()>;
    fn search_with_stats(
        &self,
        query: &mut QueryResult,
        stats: Option<&mut SearchStats>,
        search_deleted: bool,
    ) -> SptagResult<()>;
    fn debug_search_disk_index(
        &self,
        query: &mut QueryResult,
        sub_internal_result_num: i32,
        internal_result_num: i32,
        stats: Option<&mut SearchStats>,
        truth: Option<&BTreeSet<SizeType>>,
        found: Option<&mut BTreeMap<SizeType, BTreeSet<SizeType>>>,
    ) -> SptagResult<()>;
    fn add_index_with_vids(
        &self,
        data: &[u8],
        vector_num: SizeType,
        dimension: DimensionType,
        metadata: Option<Arc<dyn MetadataSet>>,
        with_meta_index: bool,
        normalized: bool,
    ) -> SptagResult<Vec<SizeType>>;
    fn delete_index_in_layer(&self, id: SizeType, layer: usize) -> SptagResult<()>;
    fn reset_index_in_layer(&self, id: SizeType, layer: usize) -> SptagResult<()>;
    fn all_finished(&self) -> bool;
    fn get_db_stat(&self);
    fn force_compaction(&self);
    fn stop_merge(&self);
    fn open_merge(&self);
    fn checkpoint(&self) -> SptagResult<()>;
    fn check(&self) -> SptagResult<()>;
    fn memory_index(&self) -> Option<Arc<dyn VectorIndex>>;
    fn disk_index(&self, layer: usize) -> Option<Arc<dyn IExtraSearcher>>;
}

pub fn create_spann_instance(value_type: VectorValueType) -> Option<Arc<dyn SpannIndexOps>> {
    match value_type {
        VectorValueType::Int8 => Some(Arc::new(SpannIndex::<i8>::new())),
        VectorValueType::UInt8 => Some(Arc::new(SpannIndex::<u8>::new())),
        VectorValueType::Int16 => Some(Arc::new(SpannIndex::<i16>::new())),
        VectorValueType::Float => Some(Arc::new(SpannIndex::<f32>::new())),
        VectorValueType::Undefined => None,
    }
}

pub fn load_spann_from_folder(folder: &Path) -> SptagResult<Arc<dyn SpannIndexOps>> {
    load_spann_from_folder_with_params(folder, &[])
}

pub fn load_spann_from_folder_with_params(
    folder: &Path,
    overrides: &[(Option<&str>, &str, &str)],
) -> SptagResult<Arc<dyn SpannIndexOps>> {
    let mut ini = IniReader::new();
    ini.load_ini_file(&folder.join("indexloader.ini"))?;
    let mut val_str = ini.get_parameter("Index", "ValueType", String::new());
    if val_str.is_empty() {
        val_str = ini.get_parameter("Base", "ValueType", String::new());
    }
    if val_str.is_empty() {
        return Err(ErrorCode::FailedParseValue);
    }
    let val_type = VectorValueType::from_str(&val_str).map_err(|_| ErrorCode::FailedParseValue)?;

    fn load_typed<T: VectorElement>(
        folder: &Path,
        overrides: &[(Option<&str>, &str, &str)],
    ) -> SptagResult<Arc<dyn SpannIndexOps>> {
        let idx = SpannIndex::<T>::new();
        for &(sec, key, val) in overrides {
            idx.set_parameter(key, val, sec)?;
        }
        idx.load_from_folder(folder)?;
        for &(sec, key, val) in overrides {
            idx.set_parameter(key, val, sec)?;
        }
        Ok(Arc::new(idx))
    }

    match val_type {
        VectorValueType::Int8 => load_typed::<i8>(folder, overrides),
        VectorValueType::UInt8 => load_typed::<u8>(folder, overrides),
        VectorValueType::Int16 => load_typed::<i16>(folder, overrides),
        VectorValueType::Float => load_typed::<f32>(folder, overrides),
        VectorValueType::Undefined => Err(ErrorCode::FailedParseValue),
    }
}

/// Unified factory across `BKT`, `KDT`, and `SPANN` matching `SPTAG::VectorIndex::CreateInstance`.
pub fn create_any_index(
    algo: IndexAlgoType,
    value_type: VectorValueType,
) -> Option<Arc<dyn VectorIndex>> {
    match algo {
        IndexAlgoType::BKT | IndexAlgoType::KDT => create_mem_instance(algo, value_type),
        IndexAlgoType::SPANN => match value_type {
            VectorValueType::Int8 => Some(Arc::new(SpannIndex::<i8>::new())),
            VectorValueType::UInt8 => Some(Arc::new(SpannIndex::<u8>::new())),
            VectorValueType::Int16 => Some(Arc::new(SpannIndex::<i16>::new())),
            VectorValueType::Float => Some(Arc::new(SpannIndex::<f32>::new())),
            VectorValueType::Undefined => None,
        },
        IndexAlgoType::Undefined => None,
    }
}

/// Unified folder loader across `BKT`, `KDT`, and `SPANN` matching `SPTAG::VectorIndex::LoadIndex`.
pub fn load_any_index(folder: &Path) -> SptagResult<Arc<dyn VectorIndex>> {
    let mut ini = IniReader::new();
    ini.load_ini_file(&folder.join("indexloader.ini"))?;
    let algo_str = ini.get_parameter("Index", "IndexAlgoType", String::new());
    if algo_str.is_empty() {
        return Err(ErrorCode::FailedParseValue);
    }
    let algo = IndexAlgoType::from_str(&algo_str).map_err(|_| ErrorCode::FailedParseValue)?;
    match algo {
        IndexAlgoType::BKT | IndexAlgoType::KDT => load_mem_index_from_folder(folder),
        IndexAlgoType::SPANN => {
            let mut val_str = ini.get_parameter("Index", "ValueType", String::new());
            if val_str.is_empty() {
                val_str = ini.get_parameter("Base", "ValueType", String::new());
            }
            if val_str.is_empty() {
                return Err(ErrorCode::FailedParseValue);
            }
            let val_type =
                VectorValueType::from_str(&val_str).map_err(|_| ErrorCode::FailedParseValue)?;
            match val_type {
                VectorValueType::Int8 => {
                    Ok(Arc::new(SpannIndex::<i8>::load_index_from_folder(folder)?))
                }
                VectorValueType::UInt8 => {
                    Ok(Arc::new(SpannIndex::<u8>::load_index_from_folder(folder)?))
                }
                VectorValueType::Int16 => {
                    Ok(Arc::new(SpannIndex::<i16>::load_index_from_folder(folder)?))
                }
                VectorValueType::Float => {
                    Ok(Arc::new(SpannIndex::<f32>::load_index_from_folder(folder)?))
                }
                VectorValueType::Undefined => Err(ErrorCode::FailedParseValue),
            }
        }
        IndexAlgoType::Undefined => Err(ErrorCode::FailedParseValue),
    }
}
