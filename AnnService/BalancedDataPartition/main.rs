use sptag::Helper::arguments_parser::init_cli_logging;
use std::process::ExitCode;

fn main() -> ExitCode {
    init_cli_logging();
    let args: Vec<_> = std::env::args_os().collect();
    if args.iter().skip(1).any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: balanced_data_partition -i <INPUT> -c <NUM_CLUSTERS> [-o <OUTDIR>] [-a <REPLICAS>] [--rng-factor <RNG>] [-d <DIM>] [-v <Float|Int8|UInt8|Int16>] [-f <TXT|DEFAULT|XVEC>]"
        );
        return ExitCode::SUCCESS;
    }
    match sptag::BalancedDataPartition::run_cli(args) {
        Ok(_) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("balanced_data_partition failed: {err}");
            ExitCode::FAILURE
        }
    }
}
