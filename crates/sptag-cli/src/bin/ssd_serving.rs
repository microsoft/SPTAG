use sptag_cli::common::init_cli_logging;
use std::process::ExitCode;

fn main() -> ExitCode {
    init_cli_logging();
    let args: Vec<_> = std::env::args_os().collect();
    if args.iter().skip(1).any(|a| a == "-h" || a == "--help") {
        println!("Usage: ssd_serving <CONFIG_INI_PATH> [Section.Key=Value ...]");
        return ExitCode::SUCCESS;
    }
    match sptag_cli::ssd_serving::run_cli(args) {
        Ok(_) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ssd_serving failed: {err}");
            ExitCode::FAILURE
        }
    }
}
