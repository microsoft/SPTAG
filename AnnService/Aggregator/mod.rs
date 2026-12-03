#[path = "AggregatorService.rs"]
pub mod aggregator_service;

pub use aggregator_service::{
    AggregatorContext, AggregatorExecutionContext, AggregatorService, AggregatorSettings,
    RemoteMachine, RemoteMachineStatus,
};
