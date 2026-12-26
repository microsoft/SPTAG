//! SPTAG Rust (`AnnService`), organized 1:1 with the C++ `AnnService/` directory hierarchy.

#![allow(non_snake_case)]

pub mod Aggregator;
pub mod BalancedDataPartition;
pub mod Client;
pub mod Core;
pub mod DistributedCluster;
pub mod Helper;
pub mod IndexBuilder;
pub mod IndexSearcher;
pub mod Quantizer;
pub mod SPFresh;
pub mod SSDServing;
pub mod Server;
pub mod Socket;

/// Unified distributed serving re-exports (`Server`, `Client`, `Aggregator`, `Socket`).
pub mod Distributed {
    pub use crate::Aggregator::aggregator_service::{
        AggregatorContext, AggregatorExecutionContext, AggregatorService, AggregatorSettings,
        RemoteMachine, RemoteMachineStatus,
    };
    pub use crate::Client::client_wrapper::{ClientCallback, ClientOptions, ClientWrapper};
    pub use crate::Server::search_service::{
        convert_vector_by_type, convert_vector_from_strings, decode_base64_flexible, QueryParser,
        SearchExecutionContext, SearchExecutor, SearchService, ServeMode, ServiceCmdOptions,
        ServiceContext, ServiceSettings,
    };
    pub use crate::Socket::connection::{
        Connection, ConnectionManager, SocketClient, SocketServer,
    };
    pub use crate::Socket::packet::{
        ConnectionID, Packet, PacketHandler, PacketHandlerMap, PacketHeader, PacketProcessStatus,
        PacketType, ResourceID, ResourceManager, INVALID_CONNECTION_ID, INVALID_RESOURCE_ID,
        PACKET_HEADER_BUFFER_SIZE, PACKET_HEADER_SERIALIZED_SIZE,
    };
    pub use crate::Socket::remote_search_query::{
        simple_serialization, vector_elements_to_bytes, IndexSearchResult, QueryType, RemoteQuery,
        RemoteSearchResult, ResultStatus,
    };
}

/// CLI drivers re-exported under snake_case names for programmatic invocation.
pub mod cli {
    pub use crate::BalancedDataPartition as balanced_data_partition;
    pub use crate::BalancedDataPartition as partition;
    pub use crate::Helper::arguments_parser as common;
    pub use crate::IndexBuilder as index_builder;
    pub use crate::IndexSearcher as index_searcher;
    pub use crate::Quantizer::quantizer_cli as quantizer;
    pub use crate::SPFresh::spfresh_cli as spfresh;
    pub use crate::SSDServing::ssd_index as ssd_serving;
}
