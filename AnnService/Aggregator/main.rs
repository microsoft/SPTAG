use sptag::Distributed::AggregatorService;
use std::env;
use std::process;

fn main() {
    let mut config_path = "Aggregator.ini".to_string();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-c" | "--config" => {
                if let Some(p) = args.next() {
                    config_path = p;
                } else {
                    eprintln!("Missing value for -c/--config");
                    process::exit(1);
                }
            }
            "-h" | "--help" => {
                eprintln!("Usage: sptag-aggregator [-c Aggregator.ini]");
                process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                process::exit(1);
            }
        }
    }

    let mut service = AggregatorService::new();
    if !service.initialize_with_config(&config_path) {
        eprintln!("Failed to initialize AggregatorService from {}", config_path);
        process::exit(1);
    }

    if let Err(err) = service.run() {
        eprintln!("sptag-aggregator error: {}", err);
        process::exit(1);
    }
}
