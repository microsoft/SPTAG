use sptag::Helper::arguments_parser::init_cli_logging;
use std::process::ExitCode;

fn main() -> ExitCode {
    init_cli_logging();
    let args: Vec<_> = std::env::args_os().collect();
    if args.iter().skip(1).any(|a| a == "-h" || a == "--help") {
        println!("Usage: spfresh <STORE_PATH> [Section.Key=Value ...]");
        return ExitCode::SUCCESS;
    }
    match sptag::SPFresh::spfresh_cli::run_cli(args) {
        Ok(_) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("spfresh failed: {err}");
            ExitCode::FAILURE
        }
    }
}
