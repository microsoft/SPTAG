use sptag::Distributed::SearchService;
use std::env;
use std::process;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut service = SearchService::new();
    if !service.initialize(&args) {
        eprintln!("Usage: sptag-server [-m interactive|socket] [-c AnnService.ini] [-l log_file]");
        process::exit(1);
    }
    if let Err(err) = service.run() {
        eprintln!("sptag-server exited with error: {}", err);
        process::exit(1);
    }
}
