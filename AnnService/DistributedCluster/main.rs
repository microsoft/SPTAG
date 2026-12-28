//! Entrypoint for the `distributed` production daemon & cluster control-plane CLI.

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    if let Err(err) = sptag::DistributedCluster::run_distributed_cli(std::env::args_os()) {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}
