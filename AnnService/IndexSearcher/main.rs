use sptag::Helper::arguments_parser::init_cli_logging;
use std::process::ExitCode;

fn main() -> ExitCode {
    init_cli_logging();
    let args: Vec<_> = std::env::args_os().collect();
    if args.iter().skip(1).any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: index_searcher -i <QUERY_FILE> -x <INDEX_FOLDER> [-d <DIM>] [-v <Float|Int8|UInt8|Int16>] [-f <TXT|DEFAULT|XVEC>] [-t <THREADS>] [-k <KNN>] [-r <TRUTH>] [-g] [--data <DATA_FILE>] [-o <RESULT_FILE>] [-m <MAXCHECK>] [-a] [--adc] [--outputformat <0|1>] [Section.Key=Value ...]"
        );
        return ExitCode::SUCCESS;
    }
    match sptag::IndexSearcher::run_cli(args) {
        Ok(_) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("index_searcher failed: {err}");
            ExitCode::FAILURE
        }
    }
}
