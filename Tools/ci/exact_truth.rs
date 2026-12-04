use sptag::Core::Common::compute_l2_distance;
use std::cmp::Ordering;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::time::Instant;

const DIMENSION: usize = 128;
const K: usize = 5;

#[derive(Clone, Copy, Debug)]
struct Neighbor {
    dist: f32,
    id: i32,
}

impl Neighbor {
    #[inline]
    fn empty() -> Self {
        Self {
            dist: f32::MAX,
            id: -1,
        }
    }

    #[inline]
    fn cmp_asc(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}

struct Vectors {
    count: usize,
    data: Vec<u8>,
}

fn load_u8bin(path: &str) -> Result<Vectors, String> {
    let meta = fs::metadata(path).map_err(|e| format!("Invalid UInt8/128D input {path}: {e}"))?;
    let mut reader = BufReader::new(
        File::open(path).map_err(|e| format!("Failed to open {path}: {e}"))?,
    );
    let mut hdr = [0u8; 8];
    reader
        .read_exact(&mut hdr)
        .map_err(|e| format!("Truncated header in {path}: {e}"))?;
    let count = i32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let dim = i32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if count <= 0
        || dim as usize != DIMENSION
        || meta.len() != 8 + (count as u64) * (DIMENSION as u64)
    {
        return Err(format!("Invalid UInt8/128D input: {path}"));
    }
    let mut data = vec![0u8; (count as usize) * DIMENSION];
    reader
        .read_exact(&mut data)
        .map_err(|e| format!("Failed to read payload from {path}: {e}"))?;
    Ok(Vectors {
        count: count as usize,
        data,
    })
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 8 {
        return Err(
            "Usage: exact_truth BASE QUERY INITIAL INSERT_BATCH BATCHES THREADS OUTPUT".to_string(),
        );
    }
    let vectors = load_u8bin(&args[1])?;
    let queries = load_u8bin(&args[2])?;
    let initial: i64 = args[3].parse().map_err(|_| "Invalid INITIAL")?;
    let insert_batch: i64 = args[4].parse().map_err(|_| "Invalid INSERT_BATCH")?;
    let batches: i64 = args[5].parse().map_err(|_| "Invalid BATCHES")?;
    let threads: usize = args[6].parse().map_err(|_| "Invalid THREADS")?;
    let output = &args[7];
    let partial_path = format!("{output}.partial");

    if initial < (K as i64)
        || insert_batch <= 0
        || batches < 1
        || threads < 1
        || initial + insert_batch * batches != (vectors.count as i64)
        || Path::new(output).exists()
        || Path::new(&partial_path).exists()
    {
        return Err("Invalid phase sizes/threads, or output already exists".to_string());
    }

    let num_batches = batches as usize;
    let per_phase = queries.count * K;
    let total = (num_batches + 1) * per_phase;
    if 2 * total / K > (i32::MAX as usize) {
        return Err("Truth header count exceeds int32".to_string());
    }

    let mut ids = vec![0i32; total];
    let mut distances = vec![0.0f32; total];
    let mut heaps: Vec<[Neighbor; K]> = vec![[Neighbor::empty(); K]; queries.count];

    let started = Instant::now();
    let mut begin = 0usize;

    for phase in 0..=num_batches {
        let end = (initial as usize) + phase * (insert_batch as usize);
        println!(
            "Phase {phase}: exact scan of new IDs [{begin}, {end}), queries={}, threads={threads}",
            queries.count
        );

        let completed = AtomicUsize::new(0);
        let phase_ids_slice = &mut ids[phase * per_phase..(phase + 1) * per_phase];
        let phase_dists_slice = &mut distances[phase * per_phase..(phase + 1) * per_phase];

        let q_count = queries.count;
        let chunk_size = q_count.div_ceil(threads).max(1);
        let vec_data = &vectors.data;
        let q_data = &queries.data;

        std::thread::scope(|s| {
            for (chunk_idx, ((heap_chunk, id_chunk), dist_chunk)) in heaps
                .chunks_mut(chunk_size)
                .zip(phase_ids_slice.chunks_mut(chunk_size * K))
                .zip(phase_dists_slice.chunks_mut(chunk_size * K))
                .enumerate()
            {
                let comp_ref = &completed;
                let base_q = chunk_idx * chunk_size;
                s.spawn(move || {
                    for (local_q, heap) in heap_chunk.iter_mut().enumerate() {
                        let q = base_q + local_q;
                        let target = &q_data[q * DIMENSION..(q + 1) * DIMENSION];

                        // Ensure heap[0] is the current worst (maximum) element.
                        let mut worst_idx = 0usize;
                        for idx in 1..K {
                            if heap[idx].cmp_asc(&heap[worst_idx]) == Ordering::Greater {
                                worst_idx = idx;
                            }
                        }

                        for id in begin..end {
                            let cand = Neighbor {
                                dist: compute_l2_distance(
                                    target,
                                    &vec_data[id * DIMENSION..(id + 1) * DIMENSION],
                                ),
                                id: id as i32,
                            };
                            if cand.cmp_asc(&heap[worst_idx]) == Ordering::Less {
                                heap[worst_idx] = cand;
                                worst_idx = 0;
                                for idx in 1..K {
                                    if heap[idx].cmp_asc(&heap[worst_idx]) == Ordering::Greater {
                                        worst_idx = idx;
                                    }
                                }
                            }
                        }

                        let mut sorted = *heap;
                        sorted.sort_by(|a, b| a.cmp_asc(b));
                        for rank in 0..K {
                            id_chunk[local_q * K + rank] = sorted[rank].id;
                            dist_chunk[local_q * K + rank] = sorted[rank].dist;
                        }

                        let done = comp_ref.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                        if phase == 0 && done % 1000 == 0 {
                            println!("Initial exact scan: {done}/{q_count}");
                        }
                    }
                });
            }
        });

        begin = end;
        println!(
            "Phase {phase} completed, elapsed={:.6} seconds",
            started.elapsed().as_secs_f64()
        );
    }

    let rows = (2 * total / K) as i32;
    let cols = K as i32;
    {
        let mut writer = BufWriter::new(
            File::create(&partial_path)
                .map_err(|e| format!("Failed to create {partial_path}: {e}"))?,
        );
        writer
            .write_all(&rows.to_le_bytes())
            .map_err(|e| e.to_string())?;
        writer
            .write_all(&cols.to_le_bytes())
            .map_err(|e| e.to_string())?;
        writer
            .write_all(bytemuck::cast_slice(&ids))
            .map_err(|e| e.to_string())?;
        writer
            .write_all(bytemuck::cast_slice(&distances))
            .map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
    }
    fs::rename(&partial_path, output)
        .map_err(|e| format!("Failed to rename {partial_path} to {output}: {e}"))?;
    println!("Saved exact phase-specific truth: {output}");
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("ERROR: {err}");
        std::process::exit(1);
    }
}
