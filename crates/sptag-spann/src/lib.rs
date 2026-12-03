//! SPANN static & SPFresh dynamic multi-layer index (`SpannIndex<T>`, `ExtraStaticSearcher<T>`, `ExtraDynamicSearcher<T>`).

pub mod allocator;
pub mod dynamic_searcher;
pub mod index;
pub mod iterator;
pub mod options;
pub mod select_head;
pub mod shared_state;
pub mod static_searcher;
pub mod stats;
pub mod traits;
pub mod workspace;

pub use allocator::IdMetaAllocator;
pub use dynamic_searcher::ExtraDynamicSearcher;
pub use index::SpannIndex;
pub use iterator::SpannResultIterator;
pub use options::Options;
pub use select_head::{select_head_adjust_options, select_head_dynamically, select_head_internal};
pub use shared_state::SharedIndexState;
pub use static_searcher::ExtraStaticSearcher;
pub use stats::{IndexStats, SearchStats, HIST_BUCKETS, SEARCH_LATENCY_BREAKDOWN_LAYERS};
pub use traits::{IExtraSearcher, SpannParentOps};
pub use workspace::{ExtraWorkSpace, IteratorLayerState};

use sptag_common::{
    DimensionType, ErrorCode, IndexAlgoType, IniReader, MetadataSet, QueryResult, SizeType,
    SptagResult, VectorIndex, VectorValueType,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

/// Type-erased SPANN operations extending `VectorIndex` for CLI/Serving harnesses (`ssd_serving`, `spfresh`).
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

    fn load_typed<T: sptag_common::VectorElement>(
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
        IndexAlgoType::BKT | IndexAlgoType::KDT => sptag_index::create_instance(algo, value_type),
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
        IndexAlgoType::BKT | IndexAlgoType::KDT => sptag_index::load_index_from_folder(folder),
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

