use approx::assert_relative_eq;
use byteorder::{LittleEndian, ReadBytesExt};
use sptag_common::{
    base64_encode, calculate_recall, create_vector_reader, generate_truth, get_metadata_offsets,
    write_xvec_file, BasicResult, BasicVectorSet, Dataset, DefaultVectorReader, DistCalcMethod,
    ErrorCode, FileMetadataSet, MemMetadataSet, MemoryVectorReader, MetadataSet, QueryResult,
    ReaderOptions, SizeType, TruthFileType, TruthSet, TxtVectorReader, VectorFileType,
    VectorSetReader, VectorValueType, XvecVectorReader,
};
use std::io::Cursor;
use std::sync::Arc;

#[test]
fn test_dataset_binary_roundtrip_and_blocks() {
    let init: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let ds = Dataset::<f32>::with_shape(3, 4, 2, 100, Some(&init));
    assert_eq!(ds.rows(), 3);
    assert_eq!(ds.cols(), 4);

    let extra: Vec<f32> = (12..32).map(|i| i as f32).collect();
    let start_row = ds.add_batch(5, Some(&extra)).unwrap();
    assert_eq!(start_row, 3);
    assert_eq!(ds.rows(), 8);

    let mut buf = Vec::new();
    ds.save_to_writer(&mut buf).unwrap();
    assert_eq!(buf.len() as u64, ds.buffer_size());

    // Verify exact C++ binary header: [R: SizeType][C: i32]
    let mut cur = Cursor::new(&buf);
    #[cfg(not(feature = "large-vid"))]
    let r = cur.read_i32::<LittleEndian>().unwrap();
    #[cfg(feature = "large-vid")]
    let r = cur.read_i64::<LittleEndian>().unwrap();
    let c = cur.read_i32::<LittleEndian>().unwrap();
    assert_eq!(r, 8);
    assert_eq!(c, 4);

    let dir = tempfile::tempdir().unwrap();
    let file_path = dir.path().join("dataset.bin");
    ds.save_to_file(&file_path).unwrap();

    let loaded = Dataset::<f32>::new();
    loaded.load_from_file(&file_path, 2, 100).unwrap();
    assert_eq!(loaded.rows(), 8);
    assert_eq!(loaded.cols(), 4);
    for row_idx in 0..8 {
        assert_eq!(loaded.get_row(row_idx), ds.get_row(row_idx));
    }
}

#[test]
fn test_metadata_set_binary_layout_and_file_roundtrip() {
    let mem = MemMetadataSet::new();
    mem.add(b"alpha");
    mem.add(b"");
    mem.add(b"gamma-payload");

    assert_eq!(mem.count(), 3);
    assert_eq!(mem.byte_size(), 18);

    let mut meta_bytes = Vec::new();
    let mut idx_bytes = Vec::new();
    mem.save_metadata(&mut meta_bytes, &mut idx_bytes).unwrap();

    // Verify exact C++ layout: [count: SizeType][u64 * (count + 1)] and raw concatenated payload
    assert_eq!(&meta_bytes, b"alphagamma-payload");
    let expected_idx_len = std::mem::size_of::<SizeType>() + 4 * std::mem::size_of::<u64>();
    assert_eq!(idx_bytes.len(), expected_idx_len);

    let mut cur = Cursor::new(&idx_bytes);
    #[cfg(not(feature = "large-vid"))]
    let cnt = cur.read_i32::<LittleEndian>().unwrap();
    #[cfg(feature = "large-vid")]
    let cnt = cur.read_i64::<LittleEndian>().unwrap();
    assert_eq!(cnt, 3);
    let offsets: Vec<u64> = (0..4)
        .map(|_| cur.read_u64::<LittleEndian>().unwrap())
        .collect();
    assert_eq!(offsets, vec![0, 5, 5, 18]);

    // Save to files, test partial range load, and test FileMetadataSet + in-place save
    let dir = tempfile::tempdir().unwrap();
    let meta_path = dir.path().join("meta.bin");
    let idx_path = dir.path().join("metaindex.bin");
    mem.save_to_files(&meta_path, &idx_path).unwrap();

    let sub = MemMetadataSet::load_from_files_range(&meta_path, &idx_path, 1, 2).unwrap();
    assert_eq!(sub.count(), 2);
    assert_eq!(sub.get_metadata(0).unwrap(), b"");
    assert_eq!(sub.get_metadata(1).unwrap(), b"gamma-payload");

    let fms = FileMetadataSet::open(&meta_path, &idx_path).unwrap();
    assert_eq!(fms.count(), 3);
    assert_eq!(fms.get_metadata(0).unwrap(), b"alpha");
    assert_eq!(fms.get_metadata(1).unwrap(), b"");
    assert_eq!(fms.get_metadata(2).unwrap(), b"gamma-payload");
    assert!(fms.get_metadata(3).is_none());

    // Append to FileMetadataSet and save in-place on Windows
    fms.add(b"delta");
    assert_eq!(fms.count(), 4);
    assert_eq!(fms.get_metadata(3).unwrap(), b"delta");
    fms.save_to_files(&meta_path, &idx_path).unwrap();

    let reloaded = MemMetadataSet::load_from_files(&meta_path, &idx_path).unwrap();
    assert_eq!(reloaded.count(), 4);
    assert_eq!(reloaded.get_metadata(0).unwrap(), b"alpha");
    assert_eq!(reloaded.get_metadata(3).unwrap(), b"delta");

    // Refine, delimited offsets, and Base64 metadata helpers
    let refined = reloaded.refine_metadata(&[3, 0]);
    assert_eq!(refined.count(), 2);
    assert_eq!(refined.get_metadata(0).unwrap(), b"delta");
    assert_eq!(refined.get_metadata(1).unwrap(), b"alpha");

    let raw_delim = b"one\ntwo\nthree";
    let offs = get_metadata_offsets(raw_delim, 3, b'\n').unwrap();
    assert_eq!(offs, vec![0, 4, 8, 13]);
    let delim_set = MemMetadataSet::from_delimited_bytes(raw_delim, 3, b'\n').unwrap();
    assert_eq!(delim_set.get_metadata(0).unwrap(), b"one\n");
    assert_eq!(delim_set.get_metadata(2).unwrap(), b"three");

    let b64_input = format!(
        "{}\n{}\n",
        base64_encode(b"bin\x00meta1"),
        base64_encode(b"bin\xffmeta2")
    );
    let b64_set = MemMetadataSet::from_base64_lines(&b64_input).unwrap();
    assert_eq!(b64_set.count(), 2);
    assert_eq!(b64_set.get_metadata(0).unwrap(), b"bin\x00meta1");
    assert_eq!(b64_set.get_metadata(1).unwrap(), b"bin\xffmeta2");
}

#[test]
fn test_basic_vector_set_save_append_load_and_normalize() {
    let dir = tempfile::tempdir().unwrap();
    let vec_path = dir.path().join("vectors.bin");

    let mut vs1 = BasicVectorSet::from_slice::<f32>(&[3.0, 4.0, 0.0, 0.0, 5.0, 12.0], 3).unwrap();
    assert_eq!(vs1.count(), 2);
    assert_eq!(vs1.dimension(), 3);
    vs1.append_save(&vec_path).unwrap();

    let vs2 = BasicVectorSet::from_slice::<f32>(&[1.0, 0.0, 0.0], 3).unwrap();
    vs2.append_save(&vec_path).unwrap();

    // Dimension mismatch on append_save must fail cleanly
    let bad_dim = BasicVectorSet::from_slice::<f32>(&[1.0, 2.0], 2).unwrap();
    assert_eq!(
        bad_dim.append_save(&vec_path),
        Err(ErrorCode::DimensionSizeMismatch)
    );

    let full = BasicVectorSet::load(&vec_path, VectorValueType::Float).unwrap();
    assert_eq!(full.count(), 3);
    assert_eq!(full.dimension(), 3);
    assert_eq!(full.get_vector_typed::<f32>(0).unwrap(), &[3.0, 4.0, 0.0]);
    assert_eq!(full.get_vector_typed::<f32>(1).unwrap(), &[0.0, 5.0, 12.0]);
    assert_eq!(full.get_vector_typed::<f32>(2).unwrap(), &[1.0, 0.0, 0.0]);

    let sliced = BasicVectorSet::load_range(&vec_path, VectorValueType::Float, 1, 3).unwrap();
    assert_eq!(sliced.count(), 2);
    assert_eq!(sliced.get_vector_typed::<f32>(0).unwrap(), &[0.0, 5.0, 12.0]);

    // Normalize in parallel
    vs1.normalize(2);
    let r0 = vs1.get_vector_typed::<f32>(0).unwrap();
    assert_relative_eq!(r0[0], 0.6, epsilon = 1e-5);
    assert_relative_eq!(r0[1], 0.8, epsilon = 1e-5);
    assert_relative_eq!(r0[2], 0.0, epsilon = 1e-5);
}

#[test]
fn test_default_xvec_txt_and_memory_readers() {
    let dir = tempfile::tempdir().unwrap();

    // 1. DefaultVectorReader with paired metadata
    let vec_path = dir.path().join("default_vec.bin");
    let meta_path = dir.path().join("default_meta.bin");
    let idx_path = dir.path().join("default_idx.bin");

    let vs = BasicVectorSet::from_slice::<f32>(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2).unwrap();
    vs.save(&vec_path).unwrap();

    let meta = MemMetadataSet::new();
    meta.add(b"doc0");
    meta.add(b"doc1");
    meta.add(b"doc2");
    meta.save_to_files(&meta_path, &idx_path).unwrap();

    let mut def_reader = create_vector_reader(ReaderOptions::new(
        VectorValueType::Float,
        2,
        VectorFileType::DEFAULT,
    ))
    .unwrap();
    let combo = format!(
        "{},{},{}",
        vec_path.display(),
        meta_path.display(),
        idx_path.display()
    );
    def_reader.load_file(&combo).unwrap();
    let loaded_def = def_reader.get_vector_set(1, 3).unwrap();
    assert_eq!(loaded_def.count(), 2);
    assert_eq!(loaded_def.get_vector_typed::<f32>(0).unwrap(), &[3.0, 4.0]);
    let loaded_meta = def_reader.get_metadata_set().unwrap().unwrap();
    assert_eq!(loaded_meta.count(), 3);
    assert_eq!(loaded_meta.get_metadata(2).unwrap(), b"doc2");

    // 2. XvecVectorReader (.fvecs & .bvecs)
    let fvec1 = dir.path().join("part1.fvecs");
    let fvec2 = dir.path().join("part2.fvecs");
    write_xvec_file(&fvec1, &vs.slice_range(0, 2)).unwrap();
    write_xvec_file(&fvec2, &vs.slice_range(2, 3)).unwrap();

    let mut xvec_reader = XvecVectorReader::new(ReaderOptions::new(
        VectorValueType::Float,
        2,
        VectorFileType::XVEC,
    ));
    xvec_reader
        .load_file(&format!("{},{}", fvec1.display(), fvec2.display()))
        .unwrap();
    let xvec_all = xvec_reader.get_all_vectors().unwrap();
    assert_eq!(xvec_all.count(), 3);
    assert_eq!(xvec_all.as_slice::<f32>().unwrap(), vs.as_slice::<f32>().unwrap());

    let mut bad_xvec = XvecVectorReader::new(ReaderOptions::new(
        VectorValueType::Float,
        5,
        VectorFileType::XVEC,
    ));
    assert_eq!(
        bad_xvec.load_path(&fvec1),
        Err(ErrorCode::DimensionSizeMismatch)
    );

    // 3. TxtVectorReader (with metadata & optional tab-less metadata)
    let txt_with_meta = dir.path().join("vecs_meta.txt");
    std::fs::write(
        &txt_with_meta,
        "item_zero\t1.5|2.5|3.5\nitem_one\t-4.0|5.0|6.25\n\t7.0|8.0|9.0\n",
    )
    .unwrap();

    let mut txt_reader = TxtVectorReader::new(ReaderOptions::new(
        VectorValueType::Float,
        3,
        VectorFileType::TXT,
    ));
    txt_reader.load_path(&txt_with_meta).unwrap();
    let txt_vs = txt_reader.get_all_vectors().unwrap();
    assert_eq!(txt_vs.count(), 3);
    assert_eq!(
        txt_vs.get_vector_typed::<f32>(0).unwrap(),
        &[1.5, 2.5, 3.5]
    );
    let txt_meta = txt_reader.get_metadata_set().unwrap().unwrap();
    assert_eq!(txt_meta.get_metadata(0).unwrap(), b"item_zero");
    assert_eq!(txt_meta.get_metadata(1).unwrap(), b"item_one");
    assert_eq!(txt_meta.get_metadata(2).unwrap(), b"");

    let txt_no_meta = dir.path().join("vecs_nometa.txt");
    std::fs::write(&txt_no_meta, "10 20 30\n40 50 60\n").unwrap();
    let mut txt_nometa_reader = TxtVectorReader::new(
        ReaderOptions::new(VectorValueType::Int16, 3, VectorFileType::TXT).with_delimiter(" "),
    );
    txt_nometa_reader.load_path(&txt_no_meta).unwrap();
    let nometa_vs = txt_nometa_reader.get_all_vectors().unwrap();
    assert_eq!(nometa_vs.count(), 2);
    assert_eq!(
        nometa_vs.get_vector_typed::<i16>(1).unwrap(),
        &[40i16, 50, 60]
    );
    assert!(txt_nometa_reader.get_metadata_set().unwrap().is_none());

    // 4. MemoryVectorReader & DefaultVectorReader direct struct
    let mem_opts = ReaderOptions::new(VectorValueType::Float, 2, VectorFileType::DEFAULT)
        .with_normalized(true);
    let mem_reader = MemoryVectorReader::with_metadata(
        mem_opts.clone(),
        vs.clone(),
        Some(Arc::new(MemMetadataSet::new())),
    );
    assert!(mem_reader.is_normalized());
    assert_eq!(mem_reader.get_vector_set(1, 2).unwrap().count(), 1);
    let _ = DefaultVectorReader::new(mem_opts);
}

#[test]
fn test_truth_set_formats_brute_force_and_recall() {
    let docs = BasicVectorSet::from_slice::<f32>(
        &[
            0.0, 0.0, // 0
            1.0, 0.0, // 1
            1.0, 0.0, // 2 (exact distance tie with 1!)
            5.0, 5.0, // 3
            10.0, 10.0, // 4
        ],
        2,
    )
    .unwrap();

    let queries = BasicVectorSet::from_slice::<f32>(
        &[
            0.0, 0.0, // closest: 0 (d=0), then 1 (d=1), 2 (d=1)
            9.5, 9.5, // closest: 4 (d=0.5), then 3 (d=40.5), then 1 (d=162.5)
        ],
        2,
    )
    .unwrap();

    let truth = generate_truth::<f32>(&queries, &docs, DistCalcMethod::L2, 2, None, 2).unwrap();
    assert_eq!(truth.query_count(), 2);
    assert_eq!(truth.neighbors[0], vec![0, 1]); // deterministic tie-break: vid 1 before vid 2
    assert_eq!(truth.neighbors[1], vec![4, 3]);

    // Roundtrip DEFAULT, XVEC, TXT, and .dist.bin
    let dir = tempfile::tempdir().unwrap();
    for (ft, ext) in [
        (TruthFileType::DEFAULT, "truth.default"),
        (TruthFileType::XVEC, "truth.ivecs"),
        (TruthFileType::TXT, "truth.txt"),
    ] {
        let p = dir.path().join(ext);
        truth.save_to_file(&p, ft).unwrap();
        let loaded = TruthSet::load_from_file(&p, ft, 2, 2).unwrap();
        assert_eq!(loaded.neighbors, truth.neighbors);
        if ft == TruthFileType::DEFAULT {
            assert_eq!(loaded.distances.len(), 2);
            assert_relative_eq!(loaded.distances[0][0], 0.0);
            assert_relative_eq!(loaded.distances[0][1], 1.0);
        }
    }

    let dist_bin = dir.path().join("truth.dist.bin");
    truth.save_dist_bin(&dist_bin).unwrap();
    assert_eq!(std::fs::metadata(&dist_bin).unwrap().len(), 8 + 2 * 2 * 8);

    // Recall@2: test distance-tie matching (returning vid 2 instead of vid 1 on query 0)
    let mut qr0 = QueryResult::new(&[0u8; 8], 2, false);
    qr0.results = vec![BasicResult::new(0, 0.0), BasicResult::new(2, 1.0)];

    let mut qr1 = QueryResult::new(&[0u8; 8], 2, false);
    qr1.results = vec![BasicResult::new(4, 0.5), BasicResult::new(-1, 1e9)];

    let truth_sets = truth.to_sets(2);
    // Without vector sets (pure ID match): query 0 gets 1/2 = 0.5, query 1 gets 1/2 = 0.5 -> mean 0.5
    let recall_id_only =
        calculate_recall(&[qr0.clone(), qr1.clone()], &truth_sets, 2, None, None, DistCalcMethod::L2);
    assert_relative_eq!(recall_id_only, 0.5, epsilon = 1e-6);

    // With vector sets (distance-tie aware): query 0 gets 2/2 = 1.0 (vid 2 ties vid 1!), query 1 gets 0.5 -> mean 0.75
    let stats = TruthSet::calculate_recall_stats(
        &[qr0, qr1],
        &truth_sets,
        2,
        Some(&queries),
        Some(&docs),
        DistCalcMethod::L2,
    );
    assert_relative_eq!(stats.mean_recall, 0.75, epsilon = 1e-6);
    assert_relative_eq!(stats.min_recall, 0.5, epsilon = 1e-6);
    assert_relative_eq!(stats.max_recall, 1.0, epsilon = 1e-6);
    assert_relative_eq!(stats.mrr, 1.0, epsilon = 1e-6);
}
