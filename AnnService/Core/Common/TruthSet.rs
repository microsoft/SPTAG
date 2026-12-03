use crate::Core::definition_list::{ErrorCode, SptagResult};
use crate::Core::vector_index::IQuantizer;
use crate::Core::common_data_structure::{
    DistCalcMethod, QueryResult, SizeType, TruthFileType, VectorElement, VectorValueType, EPSILON,
    MAX_DIST,
};
use crate::Core::vector_set::BasicVectorSet;
use crate::Core::Common::workspace_pool::TopKResultSet;
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Computes exact scalar distance between `x` and `y` matching `SPTAG::COMMON::DistanceUtils`.
#[inline]
pub fn compute_scalar_distance<T: VectorElement>(
    x: &[T],
    y: &[T],
    method: DistCalcMethod,
) -> f32 {
    let n = x.len().min(y.len());
    match method {
        DistCalcMethod::L2 => {
            let mut acc = 0.0f32;
            for i in 0..n {
                let diff = x[i].to_f32() - y[i].to_f32();
                acc += diff * diff;
            }
            acc
        }
        DistCalcMethod::Cosine | DistCalcMethod::InnerProduct => {
            let mut dot = 0.0f32;
            for i in 0..n {
                dot += x[i].to_f32() * y[i].to_f32();
            }
            let base = T::base_value() as f32;
            base * base - dot
        }
        DistCalcMethod::Undefined => MAX_DIST,
    }
}

fn compute_bytes_distance(
    x: &[u8],
    y: &[u8],
    value_type: VectorValueType,
    method: DistCalcMethod,
) -> f32 {
    match value_type {
        VectorValueType::Int8 => {
            compute_scalar_distance::<i8>(bytemuck::cast_slice(x), bytemuck::cast_slice(y), method)
        }
        VectorValueType::UInt8 => {
            compute_scalar_distance::<u8>(bytemuck::cast_slice(x), bytemuck::cast_slice(y), method)
        }
        VectorValueType::Int16 => compute_scalar_distance::<i16>(
            bytemuck::cast_slice(x),
            bytemuck::cast_slice(y),
            method,
        ),
        VectorValueType::Float => compute_scalar_distance::<f32>(
            bytemuck::cast_slice(x),
            bytemuck::cast_slice(y),
            method,
        ),
        VectorValueType::Undefined => MAX_DIST,
    }
}

/// Summary statistics produced by `TruthSet::calculate_recall_stats`.
#[derive(Debug, Clone, Copy, Default)]
pub struct RecallStats {
    pub mean_recall: f32,
    pub std_recall: f32,
    pub min_recall: f32,
    pub max_recall: f32,
    pub mrr: f32,
}

/// Ground-truth neighbor & distance container matching `SPTAG::COMMON::TruthSet` (`TruthSet.h/.cpp`).
#[derive(Debug, Clone, Default)]
pub struct TruthSet {
    pub neighbors: Vec<Vec<SizeType>>,
    pub distances: Vec<Vec<f32>>,
    pub original_k: usize,
}

impl TruthSet {
    pub fn new(neighbors: Vec<Vec<SizeType>>, distances: Vec<Vec<f32>>) -> Self {
        let original_k = neighbors.first().map(|r| r.len()).unwrap_or(0);
        Self {
            neighbors,
            distances,
            original_k,
        }
    }

    #[inline]
    pub fn query_count(&self) -> usize {
        self.neighbors.len()
    }

    #[inline]
    pub fn k(&self) -> usize {
        self.neighbors.first().map(|r| r.len()).unwrap_or(0)
    }

    /// Converts each query's top-`k` ground-truth IDs (`vid >= 0`) into a `BTreeSet<SizeType>`,
    /// matching C++ `std::vector<std::set<SizeType>>`.
    pub fn to_sets(&self, k: usize) -> Vec<BTreeSet<SizeType>> {
        self.neighbors
            .iter()
            .map(|row| {
                row.iter()
                    .take(k)
                    .copied()
                    .filter(|&vid| vid >= 0)
                    .collect()
            })
            .collect()
    }

    /// Loads ground truth from `reader` in `TXT`, `XVEC`, or `DEFAULT` format.
    /// If `num_queries == 0` for `DEFAULT`, reads the query count from the file header.
    pub fn load_from_reader(
        reader: &mut dyn Read,
        file_type: TruthFileType,
        num_queries: usize,
        k: usize,
    ) -> SptagResult<Self> {
        match file_type {
            TruthFileType::TXT => Self::load_txt(BufReader::new(reader), num_queries, k),
            TruthFileType::XVEC => Self::load_xvec(reader, num_queries, k),
            TruthFileType::DEFAULT => Self::load_default(reader, num_queries, k),
            TruthFileType::Undefined => Err(ErrorCode::FailedParseValue),
        }
    }

    pub fn load_from_file(
        path: &Path,
        file_type: TruthFileType,
        num_queries: usize,
        k: usize,
    ) -> SptagResult<Self> {
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);
        Self::load_from_reader(&mut reader, file_type, num_queries, k)
    }

    fn load_txt(mut reader: impl BufRead, num_queries: usize, k: usize) -> SptagResult<Self> {
        let mut neighbors = Vec::with_capacity(num_queries);
        let mut line = String::new();
        let mut inferred_orig_k = k;

        let read_all = num_queries == 0;
        let mut q = 0usize;
        while read_all || q < num_queries {
            line.clear();
            let bytes = reader.read_line(&mut line)?;
            if bytes == 0 {
                if read_all {
                    break;
                }
                return Err(ErrorCode::LackOfInputs);
            }
            let trimmed = line.trim();
            if trimmed.is_empty() && read_all {
                continue;
            }
            let tokens: Vec<&str> = trimmed.split_ascii_whitespace().collect();
            if tokens.len() < k {
                return Err(ErrorCode::LackOfInputs);
            }
            inferred_orig_k = inferred_orig_k.max(tokens.len());
            let mut row = Vec::with_capacity(k);
            for tok in tokens.iter().take(k) {
                let vid = tok
                    .parse::<SizeType>()
                    .map_err(|_| ErrorCode::FailedParseValue)?;
                row.push(vid);
            }
            neighbors.push(row);
            q += 1;
        }

        Ok(Self {
            neighbors,
            distances: Vec::new(),
            original_k: inferred_orig_k,
        })
    }

    fn load_xvec(reader: &mut dyn Read, num_queries: usize, k: usize) -> SptagResult<Self> {
        let mut neighbors = Vec::with_capacity(num_queries);
        let mut original_k = k;
        let read_all = num_queries == 0;
        let mut q = 0usize;

        while read_all || q < num_queries {
            let mut hdr = [0u8; 4];
            match reader.read_exact(&mut hdr) {
                Ok(()) => {}
                Err(e) if read_all && e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            }
            let row_k = i32::from_le_bytes(hdr);
            if row_k < (k as i32) {
                return Err(ErrorCode::DimensionSizeMismatch);
            }
            original_k = row_k as usize;
            let mut raw_ids = vec![0i32; original_k];
            for slot in &mut raw_ids {
                *slot = reader.read_i32::<LittleEndian>()?;
            }
            let row: Vec<SizeType> = raw_ids.into_iter().take(k).map(|v| v as SizeType).collect();
            neighbors.push(row);
            q += 1;
        }

        Ok(Self {
            neighbors,
            distances: Vec::new(),
            original_k,
        })
    }

    fn load_default(reader: &mut dyn Read, num_queries: usize, k: usize) -> SptagResult<Self> {
        let header_rows = reader.read_i32::<LittleEndian>()?;
        let orig_k_i32 = reader.read_i32::<LittleEndian>()?;
        if header_rows < 0 || orig_k_i32 <= 0 || (orig_k_i32 as usize) < k {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        let original_k = orig_k_i32 as usize;
        let total_rows = header_rows as usize;
        let target_queries = if num_queries == 0 {
            total_rows
        } else {
            if num_queries > total_rows {
                return Err(ErrorCode::LackOfInputs);
            }
            num_queries
        };

        let mut neighbors = Vec::with_capacity(target_queries);
        let mut row_buf = vec![0i32; original_k];
        for _ in 0..target_queries {
            for slot in &mut row_buf {
                *slot = reader.read_i32::<LittleEndian>()?;
            }
            neighbors.push(row_buf.iter().take(k).map(|&v| v as SizeType).collect());
        }

        // Skip remaining ID rows if num_queries < total_rows, then optionally read distances if present.
        for _ in target_queries..total_rows {
            for _ in 0..original_k {
                let _ = reader.read_i32::<LittleEndian>()?;
            }
        }

        let mut distances = Vec::new();
        let mut first_dist = [0u8; 4];
        if target_queries > 0 && original_k > 0 && reader.read_exact(&mut first_dist).is_ok() {
            distances.reserve(target_queries);
            let mut dist_buf = vec![0.0f32; original_k];
            dist_buf[0] = f32::from_le_bytes(first_dist);
            for slot in dist_buf.iter_mut().skip(1) {
                *slot = reader.read_f32::<LittleEndian>()?;
            }
            distances.push(dist_buf[..k].to_vec());
            for _ in 1..target_queries {
                for slot in &mut dist_buf {
                    *slot = reader.read_f32::<LittleEndian>()?;
                }
                distances.push(dist_buf[..k].to_vec());
            }
        }

        Ok(Self {
            neighbors,
            distances,
            original_k,
        })
    }

    /// Saves ground truth to `writer` matching `TruthSet::writeTruthFile` in `TruthSet.h`.
    pub fn save_to_writer(
        &self,
        writer: &mut dyn Write,
        file_type: TruthFileType,
    ) -> SptagResult<()> {
        let query_num = self.neighbors.len();
        let k = self.k();

        match file_type {
            TruthFileType::TXT => {
                for row in &self.neighbors {
                    for &vid in row.iter().take(k) {
                        write!(writer, "{} ", vid)?;
                    }
                    writeln!(writer)?;
                }
            }
            TruthFileType::XVEC => {
                let k_i32 = k as i32;
                for row in &self.neighbors {
                    writer.write_i32::<LittleEndian>(k_i32)?;
                    for &vid in row.iter().take(k) {
                        writer.write_i32::<LittleEndian>(vid as i32)?;
                    }
                }
            }
            TruthFileType::DEFAULT => {
                writer.write_i32::<LittleEndian>(query_num as i32)?;
                writer.write_i32::<LittleEndian>(k as i32)?;
                for row in &self.neighbors {
                    for &vid in row.iter().take(k) {
                        writer.write_i32::<LittleEndian>(vid as i32)?;
                    }
                }
                for i in 0..query_num {
                    if let Some(drow) = self.distances.get(i) {
                        for j in 0..k {
                            let d = drow.get(j).copied().unwrap_or(0.0);
                            writer.write_f32::<LittleEndian>(d)?;
                        }
                    } else {
                        for _ in 0..k {
                            writer.write_f32::<LittleEndian>(0.0)?;
                        }
                    }
                }
            }
            TruthFileType::Undefined => return Err(ErrorCode::FailedParseValue),
        }
        Ok(())
    }

    pub fn save_to_file(&self, path: &Path, file_type: TruthFileType) -> SptagResult<()> {
        let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);
        self.save_to_writer(&mut writer, file_type)?;
        writer.flush()?;
        Ok(())
    }

    /// Writes the auxiliary `<truthFile>.dist.bin` interleaved `(vid: i32, dist: f32)` file
    /// matching `TruthSet::GenerateTruth` in `TruthSet.cpp`.
    pub fn save_dist_bin(&self, path: &Path) -> SptagResult<()> {
        let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);
        let qnum = self.neighbors.len() as i32;
        let k = self.k() as i32;
        writer.write_i32::<LittleEndian>(qnum)?;
        writer.write_i32::<LittleEndian>(k)?;
        for (i, row) in self.neighbors.iter().enumerate() {
            for (j, &vid) in row.iter().take(k as usize).enumerate() {
                let d = self
                    .distances
                    .get(i)
                    .and_then(|dr| dr.get(j))
                    .copied()
                    .unwrap_or(0.0);
                writer.write_i32::<LittleEndian>(vid as i32)?;
                writer.write_f32::<LittleEndian>(d)?;
            }
        }
        writer.flush()?;
        Ok(())
    }

    /// Brute-force exact ground-truth generation matching `TruthSet::GenerateTruth<T>`.
    pub fn generate_truth<T: VectorElement>(
        query_set: &BasicVectorSet,
        vector_set: &BasicVectorSet,
        dist_method: DistCalcMethod,
        k: usize,
        quantizer: Option<&dyn IQuantizer>,
        threads: usize,
    ) -> SptagResult<Self> {
        if k == 0 {
            return Err(ErrorCode::FailedParseValue);
        }
        if quantizer.is_none() && query_set.dimension() != vector_set.dimension() {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
        if quantizer.is_none()
            && (query_set.value_type() != T::VALUE_TYPE
                || vector_set.value_type() != T::VALUE_TYPE)
        {
            return Err(ErrorCode::FailedParseValue);
        }

        let num_queries = query_set.count().max(0) as usize;
        let num_docs = vector_set.count().max(0) as usize;
        let mut neighbors = vec![vec![-1 as SizeType; k]; num_queries];
        let mut distances = vec![vec![MAX_DIST; k]; num_queries];

        if num_queries == 0 {
            return Ok(Self {
                neighbors,
                distances,
                original_k: k,
            });
        }

        let worker_count = if threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            threads
        }
        .min(num_queries)
        .max(1);

        let compute_one_query = |qi: usize| -> (Vec<SizeType>, Vec<f32>) {
            let mut topk = TopKResultSet::new(k);
            let q_bytes = query_set.get_vector(qi as SizeType).unwrap_or(&[]);

            if let Some(qtz) = quantizer {
                let adc = qtz.get_enable_adc();
                let q_buf_len = if adc {
                    qtz.quantize_size()
                } else {
                    qtz.num_subvectors() as usize
                };
                let mut q_encoded = vec![0u8; q_buf_len];
                qtz.quantize_vector(q_bytes, &mut q_encoded, adc);

                for dj in 0..num_docs {
                    let d_bytes = vector_set.get_vector(dj as SizeType).unwrap();
                    let dist = match dist_method {
                        DistCalcMethod::L2 => qtz.l2_distance(&q_encoded, d_bytes),
                        _ => qtz.cosine_distance(&q_encoded, d_bytes),
                    };
                    topk.add_point(dj as SizeType, dist);
                }
            } else {
                let q_typed = query_set.get_vector_typed::<T>(qi as SizeType).unwrap();
                for dj in 0..num_docs {
                    let d_typed = vector_set.get_vector_typed::<T>(dj as SizeType).unwrap();
                    let dist = compute_scalar_distance(q_typed, d_typed, dist_method);
                    topk.add_point(dj as SizeType, dist);
                }
            }

            let sorted = topk.into_sorted_vec();
            let vids = sorted.iter().map(|r| r.vid).collect();
            let dists = sorted.iter().map(|r| r.dist).collect();
            (vids, dists)
        };

        if worker_count == 1 {
            for qi in 0..num_queries {
                let (vids, dists) = compute_one_query(qi);
                neighbors[qi] = vids;
                distances[qi] = dists;
            }
        } else {
            let next_q = AtomicUsize::new(0);
            let partial: Vec<parking_lot::Mutex<Option<(Vec<SizeType>, Vec<f32>)>>> =
                (0..num_queries).map(|_| parking_lot::Mutex::new(None)).collect();

            std::thread::scope(|s| {
                for _ in 0..worker_count {
                    s.spawn(|| loop {
                        let qi = next_q.fetch_add(1, Ordering::Relaxed);
                        if qi >= num_queries {
                            break;
                        }
                        let res = compute_one_query(qi);
                        *partial[qi].lock() = Some(res);
                    });
                }
            });

            for (qi, slot) in partial.into_iter().enumerate() {
                if let Some((vids, dists)) = slot.into_inner() {
                    neighbors[qi] = vids;
                    distances[qi] = dists;
                }
            }
        }

        Ok(Self {
            neighbors,
            distances,
            original_k: k,
        })
    }

    /// Computes `Recall@K` statistics (including distance-tie tolerance when `query_set` and
    /// `vector_set` are supplied), matching `TruthSet::CalculateRecall` in `TruthSet.h`.
    pub fn calculate_recall_stats(
        results: &[QueryResult],
        truth: &[BTreeSet<SizeType>],
        k: usize,
        query_set: Option<&BasicVectorSet>,
        vector_set: Option<&BasicVectorSet>,
        dist_method: DistCalcMethod,
    ) -> RecallStats {
        let num_queries = results.len().min(truth.len());
        if num_queries == 0 || k == 0 {
            return RecallStats::default();
        }

        let compare_distance_ties = match (query_set, vector_set) {
            (Some(qs), Some(vs)) => {
                qs.value_type() != VectorValueType::Undefined
                    && qs.value_type() == vs.value_type()
                    && qs.dimension() == vs.dimension()
            }
            _ => false,
        };

        let mut per_query_recall = vec![0.0f32; num_queries];
        let mut mean_recall = 0.0f32;
        let mut min_recall = MAX_DIST;
        let mut max_recall = 0.0f32;
        let mut mean_mrr = 0.0f32;
        let mut visited = vec![false; k];

        for i in 0..num_queries {
            let mut min_pos = k;
            visited.fill(false);
            let res_slice = &results[i].results;
            let k_eff = k.min(res_slice.len());

            for &truth_id in &truth[i] {
                for j in 0..k_eff {
                    if visited[j] || res_slice[j].vid < 0 {
                        continue;
                    }
                    let cand_vid = res_slice[j].vid;
                    if cand_vid == truth_id {
                        per_query_recall[i] += 1.0;
                        visited[j] = true;
                        if j < min_pos {
                            min_pos = j;
                        }
                        break;
                    } else if compare_distance_ties {
                        let qs = query_set.unwrap();
                        let vs = vector_set.unwrap();
                        if let (Some(qv), Some(cv), Some(tv)) = (
                            qs.get_vector(i as SizeType),
                            vs.get_vector(cand_vid),
                            vs.get_vector(truth_id),
                        ) {
                            let dist =
                                compute_bytes_distance(qv, cv, qs.value_type(), dist_method);
                            let truth_dist =
                                compute_bytes_distance(qv, tv, qs.value_type(), dist_method);
                            let tie = match dist_method {
                                DistCalcMethod::Cosine | DistCalcMethod::InnerProduct => {
                                    (dist - truth_dist).abs() < EPSILON
                                }
                                DistCalcMethod::L2 => {
                                    (dist - truth_dist).abs() < EPSILON * (dist + EPSILON)
                                }
                                DistCalcMethod::Undefined => false,
                            };
                            if tie {
                                per_query_recall[i] += 1.0;
                                visited[j] = true;
                                break;
                            }
                        }
                    }
                }
            }

            if !truth[i].is_empty() {
                per_query_recall[i] /= truth[i].len() as f32;
            }
            mean_recall += per_query_recall[i];
            if per_query_recall[i] < min_recall {
                min_recall = per_query_recall[i];
            }
            if per_query_recall[i] > max_recall {
                max_recall = per_query_recall[i];
            }
            if min_pos < k {
                mean_mrr += 1.0 / ((min_pos + 1) as f32);
            }
        }

        mean_recall /= num_queries as f32;
        let mut variance = 0.0f32;
        for &r in &per_query_recall {
            let d = r - mean_recall;
            variance += d * d;
        }
        let std_recall = (variance / (num_queries as f32)).sqrt();

        RecallStats {
            mean_recall,
            std_recall,
            min_recall,
            max_recall,
            mrr: mean_mrr / (num_queries as f32),
        }
    }
}

/// Convenience helper returning mean `Recall@K` matching `TruthSet::CalculateRecall`.
pub fn calculate_recall(
    results: &[QueryResult],
    truth: &[BTreeSet<SizeType>],
    k: usize,
    query_set: Option<&BasicVectorSet>,
    vector_set: Option<&BasicVectorSet>,
    dist_method: DistCalcMethod,
) -> f32 {
    TruthSet::calculate_recall_stats(results, truth, k, query_set, vector_set, dist_method)
        .mean_recall
}

/// Convenience brute-force truth generator returning `TruthSet`.
pub fn generate_truth<T: VectorElement>(
    query_set: &BasicVectorSet,
    vector_set: &BasicVectorSet,
    dist_method: DistCalcMethod,
    k: usize,
    quantizer: Option<&dyn IQuantizer>,
    threads: usize,
) -> SptagResult<TruthSet> {
    TruthSet::generate_truth::<T>(query_set, vector_set, dist_method, k, quantizer, threads)
}
