use sptag::Distributed::{ClientOptions, ClientWrapper};
use std::env;
use std::process;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let options = match ClientOptions::parse_args(&args) {
        Ok(opts) => opts,
        Err(msg) => {
            eprintln!("{}", msg);
            process::exit(1);
        }
    };

    let input_file = options.input_file.clone();
    let client = match ClientWrapper::connect(options) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("Failed to connect client: {}", err);
            process::exit(1);
        }
    };

    client.wait_all_finished();
    if let Err(err) = client.run_cli(input_file.as_deref()) {
        eprintln!("sptag-client error: {}", err);
        process::exit(1);
    }
}
