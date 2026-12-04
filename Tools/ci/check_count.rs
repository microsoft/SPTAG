use sptag::Core::SPANN::{SpannIndex, SpannParentOps};
use sptag::Core::{SizeType, VectorIndex};
use std::path::Path;

fn env_size(name: &str, default_val: SizeType) -> SizeType {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<SizeType>().ok())
        .unwrap_or(default_val)
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        return Err("Usage: check_count INDEX".to_string());
    }

    let initial = env_size("CHECK_COUNT_INITIAL", 9_900_000);
    let total = env_size("CHECK_COUNT_TOTAL", 10_000_000);
    let batch = env_size("CHECK_COUNT_BATCH", 10_000);

    let index = SpannIndex::<u8>::load_index_from_folder(Path::new(&args[1]))
        .map_err(|e| format!("Final index reload failed: {e:?}"))?;

    if index.get_num_samples() != total {
        return Err(format!(
            "Final reloaded GetNumSamples ({}) != {total}",
            index.get_num_samples()
        ));
    }

    let mut ids = index
        .shared_state()
        .get_head_index_mapping(0)
        .map_err(|e| format!("GetHeadIndexMapping(0) failed: {e:?}"))?;
    if ids.len() != (total as usize) {
        return Err(format!(
            "Final contained-ID count ({}) != {total}",
            ids.len()
        ));
    }
    ids.sort_unstable();
    for (pos, &vid) in ids.iter().enumerate() {
        if vid != (pos as SizeType) {
            return Err(format!(
                "Final contained IDs differ from [0,{total}) at pos={pos} (vid={vid})"
            ));
        }
    }

    let inserted_total = (total - initial) as usize;
    let mut sources = vec![false; inserted_total];
    let meta = index
        .get_metadata()
        .ok_or_else(|| "Missing metadata set on reloaded index".to_string())?;

    for vid in initial..total {
        let bytes = meta
            .get_metadata(vid)
            .ok_or_else(|| format!("Missing inserted metadata at vid={vid}"))?;
        if bytes.is_empty() {
            return Err(format!("Empty inserted metadata at vid={vid}"));
        }
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| format!("Non-UTF8 metadata at vid={vid}"))?;
        let source: SizeType = text
            .parse()
            .map_err(|_| format!("Metadata {text:?} at vid={vid} is not an exact integer"))?;
        if source < initial
            || source >= total
            || (source - initial) / batch != (vid - initial) / batch
            || sources[(source - initial) as usize]
        {
            return Err(format!(
                "Inserted metadata is not a per-batch source-ID bijection at vid={vid} (source={source})"
            ));
        }
        sources[(source - initial) as usize] = true;
    }

    println!(
        "VERIFIED: saved index reload reports {total} samples; contained IDs exactly \
         [0,{total}); all {inserted_total} inserted metadata entries map bijectively within their batches."
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("ERROR: {err}");
        std::process::exit(1);
    }
}
