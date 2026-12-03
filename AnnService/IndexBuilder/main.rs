use sptag::Helper::arguments_parser::init_cli_logging;
use std::process::ExitCode;

fn main() -> ExitCode {
    init_cli_logging();
    let args: Vec<_> = std::env::args_os().collect();
    if args.iter().skip(1).any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: index_builder -o <OUTPUT_FOLDER> -a <BKT|KDT|SPANN> [-i <INPUT>] [-d <DIM>] [-v <Float|Int8|UInt8|Int16>] [-f <TXT|DEFAULT|XVEC>] [-t <THREADS>] [-c <CONFIG.INI>] [-q <QUANTIZER.BIN>] [-m] [--delimiter <DELIM>] [Section.Key=Value ...]"
        );
        return ExitCode::SUCCESS;
    }
    match sptag::IndexBuilder::run_cli(args) {
        Ok(_) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("index_builder failed: {err}");
            ExitCode::FAILURE
        }
    }
}
