//! SPTAG Server, Client, and Aggregator distributed search services.

pub mod aggregator;
pub mod client;
pub mod packet;
pub mod protocol;
pub mod server;
pub mod socket;

pub use aggregator::{
    AggregatorContext, AggregatorExecutionContext, AggregatorService, AggregatorSettings,
    RemoteMachine, RemoteMachineStatus,
};
pub use client::{ClientCallback, ClientOptions, ClientWrapper};
pub use packet::{
    ConnectionID, Packet, PacketHandler, PacketHandlerMap, PacketHeader, PacketProcessStatus,
    PacketType, ResourceID, ResourceManager, INVALID_CONNECTION_ID, INVALID_RESOURCE_ID,
    PACKET_HEADER_BUFFER_SIZE, PACKET_HEADER_SERIALIZED_SIZE,
};
pub use protocol::{
    simple_serialization, vector_elements_to_bytes, IndexSearchResult, QueryType, RemoteQuery,
    RemoteSearchResult, ResultStatus,
};
pub use server::{
    convert_vector_by_type, convert_vector_from_strings, decode_base64_flexible, QueryParser,
    SearchExecutionContext, SearchExecutor, SearchService, ServeMode, ServiceCmdOptions,
    ServiceContext, ServiceSettings,
};
pub use socket::{Connection, ConnectionManager, SocketClient, SocketServer};

