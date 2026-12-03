//! TiKV RawKV + PD gRPC backend (`TikvIo`) and `TikvVersionMap`.

pub mod kvproto;
pub mod posting_cache;
pub mod tikv_io;
pub mod version_map;

pub use posting_cache::{
    PostingCountCache, DEFAULT_POSTING_COUNT_CACHE_CAPACITY, DEFAULT_POSTING_COUNT_CACHE_SHARDS,
};
pub use tikv_io::{RegionCache, RegionInfo, StoreChannelCache, TikvIo, TikvIoConfig};
pub use version_map::TikvVersionMap;

