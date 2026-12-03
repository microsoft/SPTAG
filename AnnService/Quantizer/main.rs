use sptag::Helper::arguments_parser::init_cli_logging;
use std::process::ExitCode;

fn main() -> ExitCode {
    init_cli_logging();
    let args: Vec<_> = std::env::args_os().collect();
    if args.iter().skip(1).any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: quantizer -i <INPUT> -o <OUTPUT_VECS> [-q <None|PQ|OPQ|RaBitQ>] [--outputquantizer <MODEL.BIN>] [--quantizeddim <DIM_OR_BITS>] [-d <DIM>] [-v <Float|Int8|UInt8|Int16>] [-f <TXT|DEFAULT|XVEC>] [--output-reconstruct <REC.BIN>]"
        );
        return ExitCode::SUCCESS;
    }
    match sptag::Quantizer::quantizer_cli::run_cli(args) {
        Ok(_) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("quantizer failed: {err}");
            ExitCode::FAILURE
        }
    }
}
