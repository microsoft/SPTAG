pub mod BKT;
pub mod Common;
pub mod KDT;
pub mod SPANN;
pub mod Vamana;

#[path = "CommonDataStructure.rs"]
pub mod common_data_structure;
#[path = "DefinitionList.rs"]
pub mod definition_list;
#[path = "IndexIni.rs"]
pub mod index_ini;
#[path = "MemMetadata.rs"]
pub mod mem_metadata;
#[path = "MetadataSet.rs"]
pub mod metadata_set;
#[path = "MultiIndexScan.rs"]
pub mod multi_index_scan;
#[path = "ResultIterator.rs"]
pub mod result_iterator;
#[path = "VectorIndex.rs"]
pub mod vector_index;
#[path = "VectorSet.rs"]
pub mod vector_set;

pub use crate::Core::Common::checksum::{
    crc32_checksum, crc32_checksum_with_seed, verify_crc32, Checksum, ChecksumType, Crc32Checksum,
};
pub use crate::Core::Common::dataset::Dataset;
pub use crate::Core::Common::fine_grained_lock::{
    CachePadded, FineGrainedLock, FineGrainedRWLock, ReadMostly,
};
pub use crate::Core::Common::truth_set::{
    calculate_recall, compute_scalar_distance, generate_truth, RecallStats, TruthSet,
};
pub use crate::Core::Common::workspace_pool::{
    add_point_to_query_result, sort_query_result, DistPriorityQueue, Edge, Heap,
    InvalidIDBehavior, Job, JobThreadPool, LabelSet, MaxHeap, MinHeap, NodeDistPair,
    OptHashPosVector, PostingSizeRecord, ThreadAbort, TopKResultSet, WorkSpace, WorkSpacePool,
};
pub use crate::Helper::{
    base64_decode, base64_decode_bytes, base64_decode_into, base64_encode, base64_encode_into,
    base64_encode_to_writer, capacity_for_decode, capacity_for_encode, convert,
    create_vector_reader, read_xvec_reader, str_utils, write_xvec_file, DefaultVectorReader,
    IniReader, MemoryVectorReader, ParameterValueMap, ReaderOptions, StringConvert,
    TxtVectorReader, VectorSetReader, XvecVectorReader,
};
pub use common_data_structure::*;
pub use definition_list::{ErrorCode, SptagResult};
pub use metadata_set::{get_metadata_offsets, FileMetadataSet, MemMetadataSet};
pub use multi_index_scan::{MultiIndexScan, RankFn};
pub use result_iterator::{IterativeSearchBackend, ResultIterator};
pub use vector_index::{
    create_mem_instance, load_mem_index_from_folder, AbortOperation, CasResult, IQuantizer,
    IVersionMap, KeyValueIO, MetadataSet, SeekableReadWrite, VectorIndex,
};
pub use vector_set::{normalize_vector_slice, BasicVectorSet};

/// In-memory graph index namespace (`BKT`, `KDT`, `NeighborhoodGraph`, `BKTree`, `KDTree`, `WorkSpace`).
pub mod Graph {
    pub use crate::Core::BKT::BktIndex;
    pub use crate::Core::Common::bktree::{BKTNode, BKTree};
    pub use crate::Core::Common::common_utils::{
        dynamic_factor_select, init_centers, kmeans_assign, kmeans_clustering, refine_centers,
        refine_lambda, try_clustering, KmeansArgs,
    };
    pub use crate::Core::Common::kdtree::{KDTNode, KDTree};
    pub use crate::Core::Common::labelset::{InvalidIDBehavior, LabelSet};
    pub use crate::Core::Common::neighborhood_graph::{
        add_neighbor, approximate_rng, sort_selections, Edge, GraphConfig, GraphIndexContext,
        GraphType, NeighborhoodGraph,
    };
    pub use crate::Core::Common::workspace::{
        basic_result_less, make_query_from_stored_code, normalize_slice_exact,
        prepare_query_quantized_target, query_add_point, query_sort_result, query_worst_dist,
        DistPriorityQueue, FilterFn, Heap, NodeDistPair, OptHashPosVector, WorkSpace,
        WorkSpacePool,
    };
    pub use crate::Core::KDT::KdtIndex;
    pub use crate::Core::index_ini::IniReader;
    pub use crate::Core::mem_metadata::MemMetadataSet;
    pub use crate::Core::multi_index_scan::{MultiIndexScan, RankFn};
    pub use crate::Core::result_iterator::{IterativeSearchBackend, ResultIterator};
    pub use crate::Core::vector_index::{
        create_mem_instance as create_instance,
        load_mem_index_from_folder as load_index_from_folder,
    };
}
