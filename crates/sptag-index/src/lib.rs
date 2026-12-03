//! In-memory SPTAG graph indexes (`BKT`, `KDT`, `NeighborhoodGraph`, `ResultIterator`, `MultiIndexScan`).

pub mod bkt_index;
pub mod bktree;
pub mod graph;
pub mod ini;
pub mod iterator;
pub mod kdt_index;
pub mod kdtree;
pub mod kmeans;
pub mod labelset;
pub mod metadata;
pub mod multi_index;
pub mod workspace;

pub use bkt_index::BktIndex;
pub use bktree::{BKTNode, BKTree};
pub use graph::{
    add_neighbor, approximate_rng, sort_selections, Edge, GraphConfig, GraphIndexContext,
    GraphType, NeighborhoodGraph,
};
pub use ini::IniReader;
pub use iterator::{IterativeSearchBackend, ResultIterator};
pub use kdt_index::KdtIndex;
pub use kdtree::{KDTNode, KDTree};
pub use kmeans::{
    dynamic_factor_select, init_centers, kmeans_assign, kmeans_clustering, refine_centers,
    refine_lambda, try_clustering, KmeansArgs,
};
pub use labelset::{InvalidIDBehavior, LabelSet};
pub use metadata::MemMetadataSet;
pub use multi_index::{MultiIndexScan, RankFn};
pub use workspace::{
    basic_result_less, normalize_slice_exact, prepare_query_quantized_target, query_add_point,
    query_sort_result, query_worst_dist, DistPriorityQueue, FilterFn, Heap, NodeDistPair,
    OptHashPosVector, WorkSpace, WorkSpacePool,
};

use sptag_common::{ErrorCode, IndexAlgoType, SptagResult, VectorIndex, VectorValueType};
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

/// Factory matching `SPTAG::VectorIndex::CreateInstance(algo, valuetype)`.
pub fn create_instance(
    algo: IndexAlgoType,
    value_type: VectorValueType,
) -> Option<Arc<dyn VectorIndex>> {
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

/// Polymorphic folder loader matching `SPTAG::VectorIndex::LoadIndex(folderPath, vectorIndex)`.
pub fn load_index_from_folder(folder: &Path) -> SptagResult<Arc<dyn VectorIndex>> {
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
