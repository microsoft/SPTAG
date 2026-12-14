//! SPANN head selection (`SelectHeadAdjustOptions`, `SelectHeadDynamically`, `SelectHeadInternal`).
//! Owned by Wave 2 `w2-spann-static`.

use crate::Core::SPANN::options::Options;
use byteorder::{LittleEndian, WriteBytesExt};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use crate::Core::{
    BasicVectorSet, Dataset, DistCalcMethod, DimensionType, ErrorCode, IQuantizer, SizeType,
    SptagResult, VectorElement, VectorSetReader, VectorValueType,
};
use crate::Core::Graph::BKTree;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

#[inline]
fn write_size_type(writer: &mut dyn Write, val: SizeType) -> SptagResult<()> {
    writer.write_all(&val.to_le_bytes())?;
    Ok(())
}

/// Adjusts `[SelectHead]` options given `vector_count`, matching `SPANN::Index<T>::SelectHeadAdjustOptions`.
pub fn select_head_adjust_options(opts: &mut Options, vector_count: i32) {
    if vector_count <= 0 {
        return;
    }

    if opts.head_vector_count != 0 {
        opts.ratio = (opts.head_vector_count as f64) / (vector_count as f64);
    }

    let mut head_cnt = (opts.ratio * (vector_count as f64)).round() as i32;
    if head_cnt == 0 {
        let mut min_cnt = 1.0_f64;
        while head_cnt == 0 {
            opts.ratio = min_cnt / (vector_count as f64);
            head_cnt = (opts.ratio * (vector_count as f64)).round() as i32;
            min_cnt += 0.2;
        }
    }

    if opts.bkt_kmeans_k > head_cnt {
        opts.bkt_kmeans_k = head_cnt;
    }

    if opts.select_threshold == 0 {
        let inv_ratio = (1.0 / opts.ratio) as i32;
        opts.select_threshold = (vector_count - 1).min(inv_ratio);
    }

    if opts.split_threshold == 0 {
        opts.split_threshold = (vector_count - 1).min(opts.select_threshold.saturating_mul(2));
    }

    if opts.split_factor == 0 {
        let factor = ((1.0 / opts.ratio).round() + 0.5) as i32;
        opts.split_factor = (vector_count - 1).min(factor);
    }
}

/// Recursive BKT subtree traversal matching `SPANN::Index<T>::SelectHeadDynamicallyInternal`.
pub fn select_head_dynamically_internal(
    tree: &BKTree,
    node_id: SizeType,
    opts: &Options,
    selected: &mut Vec<SizeType>,
) -> i32 {
    if tree.size() <= 0 || node_id < 0 || node_id >= tree.size() {
        return 0;
    }

    let mut children: Vec<(SizeType, i32)> = Vec::new();
    let mut children_size: i32 = 1;
    let node = tree[node_id as usize];

    if node.child_start >= 0 {
        let cap = (node.child_end - node.child_start).max(0) as usize;
        children.reserve(cap);
        for i in node.child_start..node.child_end {
            let cs = select_head_dynamically_internal(tree, i, opts, selected);
            if cs > 0 {
                children.push((i, cs));
                children_size += cs;
            }
        }
    }

    if children_size >= opts.select_threshold {
        if node.centerid < tree[0].centerid {
            selected.push(node.centerid);
        }

        if children_size > opts.split_threshold {
            children.sort_by(|a, b| b.1.cmp(&a.1));
            let split_factor = opts.split_factor.max(1) as f64;
            let select_cnt = (((children_size as f64) / split_factor).ceil() + 0.5) as usize;
            for &(child_idx, _) in children.iter().take(select_cnt) {
                selected.push(tree[child_idx as usize].centerid);
            }
        }

        return 0;
    }

    children_size
}

/// Binary-searches `(select_threshold, split_threshold)` on `tree` to match `opts.ratio`,
/// matching `SPANN::Index<T>::SelectHeadDynamically`.
pub fn select_head_dynamically(tree: &BKTree, vector_count: i32, opts: &Options) -> Vec<SizeType> {
    if vector_count <= 0 {
        return Vec::new();
    }

    let mut selected = Vec::with_capacity(vector_count as usize);
    if (opts.ratio * (vector_count as f64)).round() as i32 >= vector_count {
        for i in 0..vector_count {
            selected.push(i as SizeType);
        }
        return selected;
    }

    if tree.size() <= 0 {
        return selected;
    }

    let mut work_opts = opts.clone();
    let mut best_select_threshold = opts.select_threshold;
    let mut best_split_threshold = opts.split_threshold;
    let mut min_diff = 100.0_f64;

    for select in 2..=opts.select_threshold {
        work_opts.select_threshold = select;
        work_opts.split_threshold = opts.split_threshold;

        let mut l = opts.split_factor;
        let mut r = opts.split_threshold;

        while l < r - 1 {
            work_opts.split_threshold = (l + r) / 2;
            selected.clear();

            select_head_dynamically_internal(tree, 0, &work_opts, &mut selected);
            selected.sort_unstable();
            selected.dedup();

            let diff = (selected.len() as f64) / (vector_count as f64) - opts.ratio;
            if min_diff > diff.abs() {
                min_diff = diff.abs();
                best_select_threshold = work_opts.select_threshold;
                best_split_threshold = work_opts.split_threshold;
            }

            if diff > 0.0 {
                l = (l + r) / 2;
            } else {
                r = (l + r) / 2;
            }
        }
    }

    work_opts.select_threshold = best_select_threshold;
    work_opts.split_threshold = best_split_threshold;

    selected.clear();
    select_head_dynamically_internal(tree, 0, &work_opts, &mut selected);
    selected.sort_unstable();
    selected.dedup();
    selected
}

fn prepare_internal_vectors<InternalT: VectorElement>(
    opts: &Options,
    reader: &dyn VectorSetReader,
    quantizer: Option<&Arc<dyn IQuantizer>>,
) -> SptagResult<(Vec<InternalT>, SizeType, DimensionType)> {
    let mut vectorset = reader.get_all_vectors()?;
    let count = vectorset.count();
    if count <= 0 || vectorset.dimension() <= 0 {
        return Err(ErrorCode::EmptyData);
    }

    let threads = opts.select_head_number_of_threads.max(1) as usize;
    if let Some(q) = quantizer {
        let sub_dim = q.num_subvectors();
        let sub_bytes = sub_dim.max(1) as usize;
        if vectorset.value_type() == VectorValueType::UInt8 && vectorset.dimension() == sub_dim {
            // Already quantized stored codes.
        } else if vectorset.per_vector_data_size() == q.reconstruct_size() {
            if opts.dist_calc_method == DistCalcMethod::Cosine && !reader.is_normalized() {
                vectorset.normalize(threads);
            }
            let n = count as usize;
            let mut codes = vec![0u8; n * sub_bytes];
            for i in 0..n {
                let raw = vectorset.get_vector(i as SizeType).ok_or(ErrorCode::LackOfInputs)?;
                q.quantize_vector(raw, &mut codes[i * sub_bytes..(i + 1) * sub_bytes], false);
            }
            vectorset = BasicVectorSet::from_bytes(codes, VectorValueType::UInt8, sub_dim, count)?;
        } else {
            return Err(ErrorCode::DimensionSizeMismatch);
        }
    } else if opts.dist_calc_method == DistCalcMethod::Cosine && !reader.is_normalized() {
        vectorset.normalize(threads);
    }

    let dim = vectorset.dimension();
    let elem_size = std::mem::size_of::<InternalT>();
    if elem_size == 0 || vectorset.per_vector_data_size() != (dim as usize) * elem_size {
        return Err(ErrorCode::DimensionSizeMismatch);
    }

    let total_elems = (count as usize)
        .checked_mul(dim as usize)
        .ok_or(ErrorCode::MemoryOverFlow)?;
    let raw_bytes = vectorset.data();
    let typed: Vec<InternalT> = match bytemuck::try_cast_slice::<u8, InternalT>(raw_bytes) {
        Ok(slice) => slice[..total_elems].to_vec(),
        Err(_) => {
            let mut out = Vec::with_capacity(total_elems);
            for chunk in raw_bytes.chunks_exact(elem_size).take(total_elems) {
                out.push(bytemuck::pod_read_unaligned::<InternalT>(chunk));
            }
            out
        }
    };

    Ok((typed, count, dim))
}

/// Selects head vectors via `"BKT"` or `"Random"`, optionally writing `HeadVectors` and `HeadVectorIDs`
/// in exact C++ SPTAG `DEFAULT` binary format (`SPANN::Index<T>::SelectHeadInternal`).
pub fn select_head_internal<InternalT: VectorElement>(
    opts: &mut Options,
    reader: &dyn VectorSetReader,
    quantizer: Option<Arc<dyn IQuantizer>>,
) -> SptagResult<Vec<SizeType>> {
    if opts.select_type.trim().eq_ignore_ascii_case("Random")
        && quantizer.is_none()
        && (opts.dist_calc_method != DistCalcMethod::Cosine || reader.is_normalized())
        && opts.vector_type == crate::Core::VectorFileType::DEFAULT
        && !opts.vector_path.is_empty()
        && opts.vector_path != ":memory:"
        && Path::new(&opts.vector_path).is_file()
    {
        if let Some(res) = try_select_head_random_streaming_default::<InternalT>(opts) {
            return res;
        }
    }

    let (typed_data, count, dim) = prepare_internal_vectors::<InternalT>(opts, reader, quantizer.as_ref())?;
    let data = Dataset::<InternalT>::with_shape(
        count,
        dim,
        count.max(1),
        count + 1,
        Some(&typed_data),
    );
    drop(typed_data);

    select_head_adjust_options(opts, data.rows() as i32);

    let mut selected: Vec<SizeType> = Vec::new();
    let n_rows = data.rows();
    if n_rows == 1 {
        selected.push(0);
    } else if opts.select_type.trim().eq_ignore_ascii_case("Random") {
        selected = (0..n_rows).collect();
        let mut rng = ChaCha8Rng::seed_from_u64(5489);
        selected.shuffle(&mut rng);
        let head_cnt = ((opts.ratio * (n_rows as f64)).round() as usize).min(selected.len());
        selected.truncate(head_cnt);
    } else if opts.select_type.trim().eq_ignore_ascii_case("BKT") {
        let mut bkt = BKTree::new();
        bkt.bkt_kmeans_k = opts.bkt_kmeans_k;
        bkt.bkt_leaf_size = opts.bkt_leaf_size;
        bkt.samples = opts.samples;
        bkt.tree_number = opts.tree_number;
        bkt.balance_factor = opts.balance_factor;
        bkt.parallel_build = opts.parallel_bkt_build;
        bkt.quantizer = quantizer;

        bkt.build_trees::<InternalT>(
            &data,
            opts.dist_calc_method,
            opts.select_head_number_of_threads.max(1) as usize,
            None,
            None,
            true,
            None,
        );

        if opts.save_bkt && !opts.vector_path.is_empty() && opts.vector_path != ":memory:" {
            let bkt_path = format!(
                "{}.bkt.{}_{}_{}_{}_{}.bin",
                opts.vector_path,
                opts.bkt_kmeans_k,
                opts.bkt_leaf_size,
                opts.tree_number,
                opts.samples,
                opts.dist_calc_method as u8,
            );
            bkt.save_trees_to_file(Path::new(&bkt_path))?;
        }

        selected = select_head_dynamically(&bkt, n_rows as i32, opts);
        if selected.is_empty() {
            return Err(ErrorCode::Fail);
        }
    } else {
        return Err(ErrorCode::FailedParseValue);
    }

    let is_mem_dir = opts.index_directory.is_empty() || opts.index_directory == ":memory:";
    if !opts.no_output && !is_mem_dir {
        selected.sort_unstable();

        let index_dir = Path::new(&opts.index_directory);
        if !opts.index_directory.is_empty() {
            fs::create_dir_all(index_dir).map_err(|_| ErrorCode::FailedCreateFile)?;
        }

        let head_vec_path = index_dir.join(&opts.head_vector_file);
        let head_id_path = index_dir.join(&opts.head_id_file);

        let vec_file = File::create(&head_vec_path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let id_file = File::create(&head_id_path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut vec_out = BufWriter::new(vec_file);
        let mut id_out = BufWriter::new(id_file);

        let val = selected.len() as SizeType;
        write_size_type(&mut vec_out, val)?;
        write_size_type(&mut id_out, val)?;

        let dt: DimensionType = data.cols();
        vec_out.write_i32::<LittleEndian>(dt)?;
        id_out.write_i32::<LittleEndian>(1)?;

        for &vid in &selected {
            write_size_type(&mut id_out, vid)?;
            let wrote = data.with_row(vid, |row| vec_out.write_all(bytemuck::cast_slice(row)));
            match wrote {
                Some(Ok(())) => {}
                Some(Err(_)) => return Err(ErrorCode::DiskIOFail),
                None => return Err(ErrorCode::VectorNotFound),
            }
        }

        vec_out.flush()?;
        id_out.flush()?;
    }

    Ok(selected)
}

fn try_select_head_random_streaming_default<InternalT: VectorElement>(
    opts: &mut Options,
) -> Option<SptagResult<Vec<SizeType>>> {
    use std::io::{BufReader, Read};

    let elem_size = std::mem::size_of::<InternalT>();
    if elem_size == 0 {
        return None;
    }

    let mut src_file = File::open(&opts.vector_path).ok()?;
    let file_len = src_file.metadata().ok()?.len();
    let header_len = std::mem::size_of::<SizeType>() + std::mem::size_of::<DimensionType>();
    if file_len < header_len as u64 {
        return None;
    }

    let mut hdr = [0u8; 8];
    src_file.read_exact(&mut hdr).ok()?;
    let n_rows = i32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as SizeType;
    let dt = i32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as DimensionType;
    if n_rows <= 0 || dt <= 0 {
        return None;
    }
    let row_bytes = (dt as usize).checked_mul(elem_size)?;
    let total_payload = (n_rows as u64).checked_mul(row_bytes as u64)?;
    if file_len < (header_len as u64).checked_add(total_payload)? {
        return None;
    }

    let run = || -> SptagResult<Vec<SizeType>> {
        select_head_adjust_options(opts, n_rows as i32);

        let mut selected: Vec<SizeType> = if n_rows == 1 {
            vec![0]
        } else {
            let mut v: Vec<SizeType> = (0..n_rows).collect();
            let mut rng = ChaCha8Rng::seed_from_u64(5489);
            v.shuffle(&mut rng);
            let head_cnt = ((opts.ratio * (n_rows as f64)).round() as usize).min(v.len());
            v.truncate(head_cnt);
            v
        };

        let is_mem_dir = opts.index_directory.is_empty() || opts.index_directory == ":memory:";
        if !opts.no_output && !is_mem_dir {
            selected.sort_unstable();

            let index_dir = Path::new(&opts.index_directory);
            if !opts.index_directory.is_empty() {
                fs::create_dir_all(index_dir).map_err(|_| ErrorCode::FailedCreateFile)?;
            }

            let head_vec_path = index_dir.join(&opts.head_vector_file);
            let head_id_path = index_dir.join(&opts.head_id_file);

            let vec_file = File::create(&head_vec_path).map_err(|_| ErrorCode::FailedCreateFile)?;
            let id_file = File::create(&head_id_path).map_err(|_| ErrorCode::FailedCreateFile)?;
            let mut vec_out = BufWriter::with_capacity(8 * 1024 * 1024, vec_file);
            let mut id_out = BufWriter::with_capacity(4 * 1024 * 1024, id_file);

            let val = selected.len() as SizeType;
            write_size_type(&mut vec_out, val)?;
            write_size_type(&mut id_out, val)?;
            vec_out.write_i32::<LittleEndian>(dt)?;
            id_out.write_i32::<LittleEndian>(1)?;

            let mut reader = BufReader::with_capacity(8 * 1024 * 1024, src_file);
            let chunk_rows: usize = (256 * 1024 * 1024 / row_bytes).max(1);
            let mut chunk_buf = vec![0u8; chunk_rows * row_bytes];
            let mut sel_idx = 0usize;
            let mut cur_row: usize = 0;
            let total_rows = n_rows as usize;

            while cur_row < total_rows && sel_idx < selected.len() {
                let take_rows = chunk_rows.min(total_rows - cur_row);
                let slice = &mut chunk_buf[..take_rows * row_bytes];
                reader.read_exact(slice).map_err(|_| ErrorCode::DiskIOFail)?;
                let chunk_end = cur_row + take_rows;
                while sel_idx < selected.len() && (selected[sel_idx] as usize) < chunk_end {
                    let vid = selected[sel_idx];
                    let local = (vid as usize) - cur_row;
                    write_size_type(&mut id_out, vid)?;
                    vec_out
                        .write_all(&slice[local * row_bytes..(local + 1) * row_bytes])
                        .map_err(|_| ErrorCode::DiskIOFail)?;
                    sel_idx += 1;
                }
                cur_row = chunk_end;
            }

            vec_out.flush().map_err(|_| ErrorCode::DiskIOFail)?;
            id_out.flush().map_err(|_| ErrorCode::DiskIOFail)?;
        }

        Ok(selected)
    };

    Some(run())
}
