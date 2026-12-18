use sptag::Core::{
    ErrorCode, IVersionMap, KeyValueIO, SizeType, VersionReadPolicy, PAGE_SIZE, VERSION_DELETED,
    VERSION_MASK, VERSION_UNINIT,
};
use sptag::Core::SPANN::{
    Compressor, FileIO, FileIOOptions, LocalVersionMap, MemoryKV, PersistentBuffer, VersionLabel,
};
use std::fs::OpenOptions;
use std::io::{Cursor, Seek, SeekFrom, Write};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;
use tempfile::tempdir;

const TIMEOUT: Duration = Duration::from_secs(30);

// ============================================================================
// 1. LocalVersionMap & VersionLabel Tests
// ============================================================================

#[test]
fn test_local_version_map_basic_and_binary_roundtrip() {
    let vm = LocalVersionMap::new();
    assert_eq!(vm.count(), 0);
    assert_eq!(vm.get_delete_count(), 0);
    assert_eq!(vm.default_version(), VERSION_UNINIT);
    assert!(vm.deleted(42));
    assert_eq!(vm.get_version(42), VERSION_DELETED);
    assert_eq!(vm.inc_version(42, VERSION_UNINIT), None);

    vm.set_version(10, 0);
    vm.set_version(25, 127);
    vm.set_version(100, VERSION_UNINIT);
    assert_eq!(vm.count(), 3);
    assert!(!vm.deleted(10));
    assert!(!vm.deleted(25));
    assert_eq!(vm.get_version(10), 0);
    assert_eq!(vm.get_version(25), 127);

    // 7-bit wraparound: 127 -> 0, 0xff -> 0
    assert_eq!(vm.inc_version(25, 127), Some(0));
    assert_eq!(vm.inc_version(100, VERSION_UNINIT), Some(0));
    // Wrong expected_old fails CAS
    assert_eq!(vm.inc_version(10, 5), None);
    assert_eq!(vm.inc_version(10, 0), Some(1));

    // Delete & sparse batch_get_versions
    assert!(vm.delete(25));
    assert!(!vm.delete(25));
    assert!(vm.deleted(25));
    assert_eq!(vm.count(), 2);

    let versions = vm.batch_get_versions(&[-1, 10, 25, 100, 999], VersionReadPolicy::UseCache);
    assert_eq!(
        versions,
        vec![VERSION_DELETED, 1, VERSION_DELETED, 0, VERSION_DELETED]
    );
    assert_eq!(vm.get_contained_ids().unwrap(), vec![10, 100]);

    // Verify exact C++ binary layout: [CR: SizeType] + CR * (key: SizeType, val: u8)
    let mut raw = Vec::new();
    vm.save_to_writer(&mut raw).unwrap();
    let expected_bytes = std::mem::size_of::<SizeType>()
        + 2 * (std::mem::size_of::<SizeType>() + std::mem::size_of::<u8>());
    assert_eq!(raw.len(), expected_bytes);

    let dir = tempdir().unwrap();
    let file_path = dir.path().join("local_vm.bin");
    vm.save_to_file(&file_path).unwrap();

    let loaded = LocalVersionMap::new();
    loaded.load_from_file(&file_path, 1024, 10_000).unwrap();
    assert_eq!(loaded.count(), 2);
    assert_eq!(loaded.get_version(10), 1);
    assert_eq!(loaded.get_version(100), 0);
    assert!(loaded.deleted(25));
}

#[test]
fn test_version_label_initialize_layers_add_batch_autogrow_and_roundtrip() {
    // Auto-grow on uninitialized VersionLabel via set_version
    let auto_vl = VersionLabel::new();
    assert_eq!(auto_vl.count(), 0);
    auto_vl.set_version(5, 2);
    assert_eq!(auto_vl.count(), 10_005);
    assert_eq!(auto_vl.get_delete_count(), 10_004);
    assert_eq!(auto_vl.get_version(5), 2);
    assert!(auto_vl.deleted(4));

    // Layer 0: default 0x00, all alive
    let vl_l0 = VersionLabel::new();
    vl_l0.initialize(64, 16, 1024, None).unwrap();
    assert_eq!(vl_l0.count(), 64);
    assert_eq!(vl_l0.get_delete_count(), 0);
    for i in 0..64 {
        assert!(!vl_l0.deleted(i));
        assert_eq!(vl_l0.get_version(i), 0x00);
    }

    // AddBatch alive vs deleted across Dataset block boundaries
    vl_l0.add_batch(20, false).unwrap();
    assert_eq!(vl_l0.count(), 84);
    assert_eq!(vl_l0.get_delete_count(), 0);
    assert_eq!(vl_l0.get_version(83), 0x00);

    vl_l0.add_batch(16, true).unwrap();
    assert_eq!(vl_l0.count(), 100);
    assert_eq!(vl_l0.get_delete_count(), 16);
    assert!(vl_l0.deleted(84));
    assert_eq!(vl_l0.get_version(99), VERSION_DELETED);

    // Reviving a deleted slot decrements delete count; deleting an alive slot increments it
    vl_l0.set_version(90, 3);
    assert_eq!(vl_l0.get_delete_count(), 15);
    assert_eq!(vl_l0.get_version(90), 3);

    assert!(vl_l0.delete(0));
    assert!(!vl_l0.delete(0));
    assert_eq!(vl_l0.get_delete_count(), 16);
    assert_eq!(vl_l0.inc_version(0, VERSION_UNINIT), None);

    // Upper layer: default 0xfe, only global_ids alive at 0x00
    let upper = VersionLabel::new();
    let gids = vec![3, 7, 19, 42];
    upper.initialize(50, 16, 1024, Some(&gids)).unwrap();
    assert_eq!(upper.count(), 50);
    assert_eq!(upper.get_delete_count(), 46);
    assert_eq!(upper.get_contained_ids().unwrap(), gids);
    for i in 0..50 {
        if gids.contains(&i) {
            assert!(!upper.deleted(i));
            assert_eq!(upper.get_version(i), 0x00);
        } else {
            assert!(upper.deleted(i));
            assert_eq!(upper.get_version(i), VERSION_DELETED);
        }
    }

    // Binary Save/Load ([deleted: SizeType] + Dataset<u8>)
    let mut buf = Vec::new();
    vl_l0.save_to_writer(&mut buf).unwrap();
    assert_eq!(buf.len() as u64, vl_l0.buffer_size());

    let restored = VersionLabel::new();
    restored
        .load_from_reader(&mut Cursor::new(&buf), 16, 1024)
        .unwrap();
    assert_eq!(restored.count(), 100);
    assert_eq!(restored.get_delete_count(), 16);
    assert!(restored.deleted(0));
    assert_eq!(restored.get_version(90), 3);
    assert_eq!(restored.get_version(83), 0);
}

fn verify_concurrent_cas_single_winner<M: IVersionMap + 'static>(vm: Arc<M>, key: SizeType) {
    let threads = 8usize;
    let steps = 200usize;

    for step in 0..steps {
        let expected_old = (step as u8) & VERSION_MASK;
        let expected_new = ((step + 1) as u8) & VERSION_MASK;
        let barrier = Arc::new(Barrier::new(threads));

        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let vm = Arc::clone(&vm);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    vm.inc_version(key, expected_old)
                })
            })
            .collect();

        let results: Vec<Option<u8>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let winners: Vec<u8> = results.into_iter().flatten().collect();
        assert_eq!(
            winners.len(),
            1,
            "expected exactly 1 CAS winner at step {step} (expected_old={expected_old})"
        );
        assert_eq!(winners[0], expected_new);
        assert_eq!(vm.get_version(key), expected_new);
    }
}

#[test]
fn test_local_version_map_concurrent_inc_version_cas() {
    let vm = Arc::new(LocalVersionMap::new());
    vm.set_version(7, 0);
    verify_concurrent_cas_single_winner(vm, 7);
}

#[test]
fn test_version_label_concurrent_inc_version_cas() {
    let vl = Arc::new(VersionLabel::new());
    vl.initialize(32, 16, 1024, None).unwrap();
    verify_concurrent_cas_single_winner(vl, 15);
}

#[test]
fn test_version_label_concurrent_autogrow_and_delete_counts() {
    let vl = Arc::new(VersionLabel::new());
    let threads = 8usize;
    let barrier = Arc::new(Barrier::new(threads));

    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let vl = Arc::clone(&vl);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                for i in 0..50usize {
                    let vid = ((t * 50 + i) * 37) as SizeType;
                    vl.set_version(vid, (i as u8) & VERSION_MASK);
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }

    let alive_ids = vl.get_contained_ids().unwrap();
    assert_eq!(alive_ids.len(), threads * 50);
    assert_eq!(
        vl.count() - vl.get_delete_count(),
        (threads * 50) as SizeType
    );

    vl.delete_all();
    assert_eq!(vl.get_delete_count(), vl.count());
    assert!(vl.get_contained_ids().unwrap().is_empty());
}

// ============================================================================
// 2. Compressor Tests (with & without trained zstd dictionary)
// ============================================================================

#[test]
fn test_compressor_without_and_with_dict() {
    let comp = Compressor::new(3, 16 * 1024);
    let payload = b"SPTAG posting list sample vector payload ".repeat(128);

    let compressed = comp.compress(&payload, false).unwrap();
    assert!(compressed.len() < payload.len());
    assert_eq!(
        comp.get_compressed_size(&payload, false).unwrap(),
        compressed.len()
    );

    let decompressed = comp.decompress(&compressed, payload.len(), false).unwrap();
    assert_eq!(decompressed, payload);

    let mut slice_out = vec![0u8; payload.len()];
    let written = comp
        .decompress_to_buffer(&compressed, &mut slice_out, false)
        .unwrap();
    assert_eq!(written, payload.len());
    assert_eq!(slice_out, payload);

    // Using use_dict=true before training/loading a dict returns an error
    assert_eq!(comp.compress(&payload, true), Err(ErrorCode::Fail));

    // Train zstd dictionary from structured posting samples
    let mut continuous = Vec::new();
    let mut sample_sizes = Vec::new();
    for i in 0..64u32 {
        let mut sample = Vec::with_capacity(256);
        for j in 0..32u32 {
            sample.extend_from_slice(&(i * 100 + j).to_le_bytes());
            sample.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        }
        sample_sizes.push(sample.len());
        continuous.extend_from_slice(&sample);
    }

    let dict_size = comp.train_dict(&continuous, &sample_sizes).unwrap();
    assert!(dict_size > 0);
    let dict_buf = comp.get_dict_buffer();
    assert_eq!(dict_buf.len(), dict_size);

    let mut test_posting = Vec::new();
    for j in 0..32u32 {
        test_posting.extend_from_slice(&(999 + j).to_le_bytes());
        test_posting.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    }
    let dict_compressed = comp.compress(&test_posting, true).unwrap();

    // Load dictionary into a fresh Compressor instance via SetDictBuffer
    let reader_comp = Compressor::new(3, 16 * 1024);
    reader_comp.set_dict_buffer(&dict_buf).unwrap();
    let dict_decompressed = reader_comp
        .decompress(&dict_compressed, test_posting.len(), true)
        .unwrap();
    assert_eq!(dict_decompressed, test_posting);
}

// ============================================================================
// 3. FileIO Tests (Porting Test/src/KVTest.cpp + multi-page merge, block reuse,
//    checksum verification, zstd compression, checkpoint recovery, concurrency)
// ============================================================================

#[test]
fn test_file_io_kv_test_cpp_port() {
    // Direct port of Test/src/KVTest.cpp::FileTest
    let dir = tempdir().unwrap();
    let internal_result_num: usize = 64;
    let total_num: SizeType = 256;
    let merge_iters = 3;

    let opt = FileIOOptions::new(dir.path())
        .with_mapping_file("test")
        .with_page_limits(8, 4)
        .with_block_pool(512, 512, 8192);
    let db = FileIO::open(opt).unwrap();

    for i in 0..total_num {
        let suffix = i.to_string();
        let initial = vec![b'0'; PAGE_SIZE - suffix.len()];
        db.put(i, &initial, TIMEOUT).unwrap();
    }

    db.force_compaction();

    for i in 0..total_num {
        let suffix = i.to_string();
        for _ in 0..merge_iters {
            let new_len = db.merge(i, suffix.as_bytes(), TIMEOUT).unwrap();
            assert!(new_len >= PAGE_SIZE);
        }
    }

    // Validate multi_get batches just like Search() in KVTest.cpp
    for batch in 0..10usize {
        let head_ids: Vec<SizeType> = (0..internal_result_num)
            .map(|j| ((j + batch * internal_result_num) % (total_num as usize)) as SizeType)
            .collect();
        let values = db.multi_get(&head_ids, TIMEOUT).unwrap();
        assert_eq!(values.len(), internal_result_num);
        for (&hid, val_opt) in head_ids.iter().zip(values.iter()) {
            let val = val_opt.as_ref().expect("posting must exist");
            let suffix = hid.to_string();
            let prefix_len = PAGE_SIZE - suffix.len();
            assert_eq!(val.len(), prefix_len + merge_iters * suffix.len());
            assert!(val[..prefix_len].iter().all(|&b| b == b'0'));
            let expected_tail = suffix.repeat(merge_iters);
            assert_eq!(&val[prefix_len..], expected_tail.as_bytes());
        }
    }

    // Validate no block ID collisions across all postings
    let mut visited = vec![0u8; db.get_num_blocks() as usize];
    for i in 0..total_num {
        db.check(i, Some(&mut visited)).unwrap();
    }

    db.force_compaction();
    db.shut_down();
}

#[test]
fn test_file_io_multipage_merge_overflow_checksum_and_block_reuse() {
    let dir = tempdir().unwrap();
    // disable_checkpoint = true enables immediate block reuse on delete/put/merge
    // page_limits(4, 0) => max_blocks_per_posting = 4
    let opt = FileIOOptions::new(dir.path())
        .with_page_limits(4, 0)
        .with_block_pool(32, 32, 64)
        .with_disable_checkpoint(true);
    let db = FileIO::open(opt).unwrap();

    // Exceeding 4 pages returns PostingOverFlow
    let too_big = vec![0xFFu8; 4 * PAGE_SIZE + 1];
    assert_eq!(db.put(99, &too_big, TIMEOUT), Err(ErrorCode::PostingOverFlow));

    // Cross exact page boundary: 4095 -> 4096 -> 9096 -> 13200 (4 pages)
    let p1 = vec![0x11u8; PAGE_SIZE - 1];
    db.put(1, &p1, TIMEOUT).unwrap();
    assert_eq!(db.merge(1, &[0x22u8], TIMEOUT).unwrap(), PAGE_SIZE);
    let p2 = vec![0x33u8; 5000];
    assert_eq!(db.merge(1, &p2, TIMEOUT).unwrap(), PAGE_SIZE + 5000);
    let p3 = vec![0x44u8; 4104];
    assert_eq!(db.merge(1, &p3, TIMEOUT).unwrap(), PAGE_SIZE + 9104);

    // Merging beyond 4 * 4096 = 16384 triggers PostingOverFlow without corrupting key 1
    assert_eq!(
        db.merge(1, &[0x55u8; 4000], TIMEOUT),
        Err(ErrorCode::PostingOverFlow)
    );

    let got = db.get(1, TIMEOUT).unwrap().unwrap();
    let mut expected = p1;
    expected.push(0x22);
    expected.extend_from_slice(&p2);
    expected.extend_from_slice(&p3);
    assert_eq!(got, expected);

    // Delete & verify block reuse without expanding total block count
    let total_before = db.get_num_blocks();
    let remain_before_delete = db.remain_blocks();
    db.delete(1).unwrap();
    assert_eq!(db.get(1, TIMEOUT).unwrap(), None);
    assert_eq!(db.delete(1), Err(ErrorCode::KeyNotFound));
    let remain_after_delete = db.remain_blocks();
    assert_eq!(remain_after_delete, remain_before_delete + 4);

    for iter in 0..20 {
        let payload = vec![iter as u8; 4 * PAGE_SIZE];
        db.put(10, &payload, TIMEOUT).unwrap();
        assert_eq!(db.get(10, TIMEOUT).unwrap().unwrap(), payload);
        db.delete(10).unwrap();
    }
    assert_eq!(db.get_num_blocks(), total_before);

    // Write one posting, shut down, corrupt 1 byte on disk, verify CRC32 detects corruption!
    db.put(0, &[0xABu8; 1024], TIMEOUT).unwrap();
    db.shut_down();
    drop(db);

    let postings_path = dir.path().join("ssd_mapping_0_postings");
    {
        let mut f = OpenOptions::new().write(true).open(&postings_path).unwrap();
        // Corrupt the first byte of every allocated block so whichever block holds key 0 flips
        for blk in 0..(total_before as u64) {
            f.seek(SeekFrom::Start(blk * (PAGE_SIZE as u64))).unwrap();
            f.write_all(&[0x00]).unwrap();
        }
        f.flush().unwrap();
    }

    let reopened = FileIO::open(FileIOOptions::new(dir.path()).with_page_limits(4, 0)).unwrap();
    assert_eq!(
        reopened.get(0, TIMEOUT),
        Err(ErrorCode::PostingChecksumError)
    );
}

#[test]
fn test_file_io_zstd_compression_with_and_without_dict_and_cache() {
    // 1. Without dictionary + LRU cache enabled
    let dir_nodict = tempdir().unwrap();
    let comp_nodict = Arc::new(Compressor::new(3, 16 * 1024));
    let opt = FileIOOptions::new(dir_nodict.path())
        .with_page_limits(16, 4)
        .with_cache(128 * 1024, 4)
        .with_compression(comp_nodict, false);
    let db = FileIO::open(opt).unwrap();

    let base = b"compressible-posting-entry-0123456789ABCDEF".repeat(250);
    db.put(5, &base, TIMEOUT).unwrap();
    let extra = b"-merged-tail-entry".repeat(100);
    let merged_len = db.merge(5, &extra, TIMEOUT).unwrap();
    assert_eq!(merged_len, base.len() + extra.len());

    let mut expected = base.clone();
    expected.extend_from_slice(&extra);
    assert_eq!(db.get(5, TIMEOUT).unwrap().unwrap(), expected);
    assert_eq!(db.get(5, TIMEOUT).unwrap().unwrap(), expected);
    let stats = db.cache_stats().unwrap();
    assert!(stats.query_hits >= 1);
    db.shut_down();

    // 2. With trained zstd dictionary + reload from disk into fresh Compressor
    let dir_dict = tempdir().unwrap();
    let comp_dict = Arc::new(Compressor::new(3, 16 * 1024));
    let mut samples_buf = Vec::new();
    let mut sample_sizes = Vec::new();
    for s in 0..64u32 {
        let mut item = Vec::new();
        for k in 0..24u32 {
            item.extend_from_slice(&(s * 50 + k).to_le_bytes());
            item.extend_from_slice(b"SPANN_VEC_HEADER");
        }
        sample_sizes.push(item.len());
        samples_buf.extend_from_slice(&item);
    }
    comp_dict.train_dict(&samples_buf, &sample_sizes).unwrap();

    {
        let opt_dict = FileIOOptions::new(dir_dict.path())
            .with_page_limits(16, 4)
            .with_compression(Arc::clone(&comp_dict), true);
        let db_dict = FileIO::open(opt_dict).unwrap();
        for key in 0..16 {
            let mut val = Vec::new();
            for k in 0..20u32 {
                val.extend_from_slice(&((key as u32) * 10 + k).to_le_bytes());
                val.extend_from_slice(b"SPANN_VEC_HEADER");
            }
            db_dict.put(key, &val, TIMEOUT).unwrap();
            db_dict
                .merge(key, b"SPANN_VEC_HEADER_TAIL", TIMEOUT)
                .unwrap();
        }
        db_dict.shut_down();
    }

    // Reopen with an uninitialized Compressor; FileIO reloads saved `<mapping>_dict`
    let fresh_comp = Arc::new(Compressor::new(3, 16 * 1024));
    let reopen_opt = FileIOOptions::new(dir_dict.path())
        .with_page_limits(16, 4)
        .with_compression(fresh_comp, true);
    let reopened = FileIO::open(reopen_opt).unwrap();
    let keys: Vec<SizeType> = (0..16).collect();
    let vals = reopened.multi_get(&keys, TIMEOUT).unwrap();
    for (key, got_opt) in keys.into_iter().zip(vals.into_iter()) {
        let mut expected_val = Vec::new();
        for k in 0..20u32 {
            expected_val.extend_from_slice(&((key as u32) * 10 + k).to_le_bytes());
            expected_val.extend_from_slice(b"SPANN_VEC_HEADER");
        }
        expected_val.extend_from_slice(b"SPANN_VEC_HEADER_TAIL");
        assert_eq!(got_opt.unwrap(), expected_val);
    }
}

#[test]
fn test_file_io_checkpoint_and_point_in_time_recovery() {
    let index_dir = tempdir().unwrap();
    let ckpt_dir = tempdir().unwrap();

    {
        let opt = FileIOOptions::new(index_dir.path())
            .with_page_limits(12, 4)
            .with_block_pool(128, 128, 1024);
        let db = FileIO::open(opt).unwrap();

        for k in 0..32 {
            let v = format!("ckpt-v1-key-{k}-").repeat(200);
            db.put(k, v.as_bytes(), TIMEOUT).unwrap();
        }

        // Save point-in-time checkpoint
        db.checkpoint(ckpt_dir.path().to_str().unwrap()).unwrap();

        // Mutate, merge, and delete after checkpoint (CoW keeps checkpoint blocks intact!)
        for k in 0..10 {
            db.put(k, b"post-checkpoint-overwrite", TIMEOUT).unwrap();
        }
        for k in 10..20 {
            db.merge(k, b"-post-checkpoint-append", TIMEOUT).unwrap();
        }
        db.delete_range(20, 32).unwrap();

        // Simulate crash before next checkpoint
        db.abort_without_saving();
    }

    // Recover from checkpoint directory: must observe exact pre-mutation state for all 32 keys
    let recover_opt = FileIOOptions::new(index_dir.path())
        .with_page_limits(12, 4)
        .with_block_pool(128, 128, 1024)
        .with_recovery(ckpt_dir.path());
    let recovered = FileIO::open(recover_opt).unwrap();

    let mut scanned = Vec::new();
    if let Some(first) = recovered.start_to_scan().unwrap() {
        scanned.push(first);
        while let Some(next) = recovered.next_to_scan().unwrap() {
            scanned.push(next);
        }
    }
    assert_eq!(scanned.len(), 32);
    for (idx, (k, val)) in scanned.into_iter().enumerate() {
        assert_eq!(k, idx as SizeType);
        let expected = format!("ckpt-v1-key-{k}-").repeat(200);
        assert_eq!(val, expected.into_bytes());
    }
}

#[test]
fn test_file_io_multithreaded_concurrent_reads_writes_merges() {
    let dir = tempdir().unwrap();
    let opt = FileIOOptions::new(dir.path())
        .with_page_limits(16, 4)
        .with_block_pool(64, 64, 4096)
        .with_cache(256 * 1024, 8);
    let db = Arc::new(FileIO::open(opt).unwrap());

    let num_keys: SizeType = 32;
    for k in 0..num_keys {
        db.put(k, &[0xAAu8; 512], TIMEOUT).unwrap();
    }

    let writer_threads = 4usize;
    let merges_per_thread = 25usize;
    let chunk = vec![0x55u8; 300]; // Crosses multiple 4096-byte page boundaries per key!
    let barrier = Arc::new(Barrier::new(writer_threads + 4));
    let mut handles = Vec::new();

    // 4 concurrent merger/writer threads
    for t in 0..writer_threads {
        let db = Arc::clone(&db);
        let barrier = Arc::clone(&barrier);
        let chunk = chunk.clone();
        handles.push(thread::spawn(move || {
            barrier.wait();
            for step in 0..merges_per_thread {
                for k in 0..num_keys {
                    db.merge(k, &chunk, TIMEOUT).unwrap();
                }
                let scratch_key = 1000 + ((t * 100 + step) as SizeType);
                db.put(scratch_key, &[0x77u8; 4200], TIMEOUT).unwrap();
            }
        }));
    }

    // 4 concurrent reader (get + multi_get) threads verifying checksum & content integrity
    for t in 0..4usize {
        let db = Arc::clone(&db);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            let batch_keys: Vec<SizeType> = (0..num_keys).collect();
            for iter in 0..40usize {
                let k = ((iter + t) % (num_keys as usize)) as SizeType;
                let single = db.get(k, TIMEOUT).unwrap().unwrap();
                assert!(single.len() >= 512);
                assert_eq!(&single[..512], &[0xAAu8; 512]);
                assert_eq!((single.len() - 512) % 300, 0);
                assert!(single[512..].iter().all(|&b| b == 0x55));

                let multi = db.multi_get(&batch_keys, TIMEOUT).unwrap();
                assert_eq!(multi.len(), num_keys as usize);
                for v in multi {
                    let v = v.unwrap();
                    assert!(v.len() >= 512);
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let expected_final_len = 512 + writer_threads * merges_per_thread * chunk.len();
    for k in 0..num_keys {
        let final_val = db.get(k, TIMEOUT).unwrap().unwrap();
        assert_eq!(final_val.len(), expected_final_len);
        assert_eq!(&final_val[..512], &[0xAAu8; 512]);
        assert!(final_val[512..].iter().all(|&b| b == 0x55));
    }
}

// ============================================================================
// 4. MemoryKV & PersistentBuffer WAL Tests
// ============================================================================

#[test]
fn test_memory_kv_int_str_cas_scan_range_and_checkpoint() {
    let kv = Arc::new(MemoryKV::new());

    // Integer keys: put, merge, merge_with_cas, multi_get, scan, delete_range
    kv.put(20, b"b", TIMEOUT).unwrap();
    kv.put(5, b"a", TIMEOUT).unwrap();
    kv.put(10, b"c", TIMEOUT).unwrap();
    assert_eq!(kv.merge(10, b"_m1", TIMEOUT).unwrap(), 4);
    assert_eq!(kv.merge_with_cas(10, b"_m2", TIMEOUT).unwrap(), 7);
    assert_eq!(kv.merge(30, b"fresh", TIMEOUT).unwrap(), 5);

    let mget = kv.multi_get(&[5, 10, 99, 30], TIMEOUT).unwrap();
    assert_eq!(
        mget,
        vec![
            Some(b"a".to_vec()),
            Some(b"c_m1_m2".to_vec()),
            None,
            Some(b"fresh".to_vec()),
        ]
    );

    // Ordered scan must yield [5, 10, 20, 30]
    let mut scanned = Vec::new();
    if let Some(item) = kv.start_to_scan().unwrap() {
        scanned.push(item.0);
        while let Some(item) = kv.next_to_scan().unwrap() {
            scanned.push(item.0);
        }
    }
    assert_eq!(scanned, vec![5, 10, 20, 30]);

    kv.delete_range(10, 25).unwrap();
    assert_eq!(kv.get(10, TIMEOUT).unwrap(), None);
    assert_eq!(kv.get(20, TIMEOUT).unwrap(), None);
    assert_eq!(kv.get(5, TIMEOUT).unwrap(), Some(b"a".to_vec()));
    assert_eq!(kv.get(30, TIMEOUT).unwrap(), Some(b"fresh".to_vec()));

    // String keys: multi_put_str, multi_get_str, compare_and_swap
    let skeys = vec!["k1".to_string(), "k2".to_string()];
    let svals = vec![b"v1".to_vec(), b"v2".to_vec()];
    assert_eq!(
        kv.multi_put_str(&skeys, &svals, TIMEOUT).unwrap(),
        vec![true, true]
    );
    assert_eq!(
        kv.multi_get_str(
            &["k1".to_string(), "missing".to_string(), "k2".to_string()],
            TIMEOUT
        )
        .unwrap(),
        vec![Some(b"v1".to_vec()), None, Some(b"v2".to_vec())]
    );

    // CAS create-if-not-exist
    let cas1 = kv
        .compare_and_swap("lock:0", b"node_a", true, b"", TIMEOUT)
        .unwrap();
    assert!(cas1.swapped);
    assert!(cas1.actual_not_exist);

    // Second create-if-not-exist fails and observes node_a
    let cas2 = kv
        .compare_and_swap("lock:0", b"node_b", true, b"", TIMEOUT)
        .unwrap();
    assert!(!cas2.swapped);
    assert!(!cas2.actual_not_exist);
    assert_eq!(cas2.actual_value, b"node_a");

    // CAS update with matching previous_value succeeds
    let cas3 = kv
        .compare_and_swap("lock:0", b"node_b", false, b"node_a", TIMEOUT)
        .unwrap();
    assert!(cas3.swapped);
    assert_eq!(
        kv.get_str("lock:0", TIMEOUT).unwrap(),
        Some(b"node_b".to_vec())
    );

    // Checkpoint & reload
    let dir = tempdir().unwrap();
    kv.checkpoint(dir.path().to_str().unwrap()).unwrap();
    let loaded = MemoryKV::load_checkpoint(dir.path().to_str().unwrap()).unwrap();
    assert_eq!(loaded.get(30, TIMEOUT).unwrap(), Some(b"fresh".to_vec()));
    assert_eq!(
        loaded.get_str("lock:0", TIMEOUT).unwrap(),
        Some(b"node_b".to_vec())
    );
}

#[test]
fn test_persistent_buffer_scan_replay_clear_and_stop() {
    let mem_db = Arc::new(MemoryKV::new());
    let pb = PersistentBuffer::new(mem_db.clone());
    assert_eq!(pb.start_to_scan().unwrap(), None);

    // Multi-threaded PutAssignment allocates unique IDs 0..400
    let pb_arc = Arc::new(pb);
    let handles: Vec<_> = (0..4u32)
        .map(|tid| {
            let pb = Arc::clone(&pb_arc);
            thread::spawn(move || {
                let mut ids = Vec::new();
                for seq in 0..100u32 {
                    let record = format!("tid={tid}:seq={seq}");
                    ids.push(pb.put_assignment(record.as_bytes()).unwrap());
                }
                ids
            })
        })
        .collect();

    let mut all_ids: Vec<SizeType> = handles
        .into_iter()
        .flat_map(|h| h.join().unwrap())
        .collect();
    all_ids.sort_unstable();
    assert_eq!(all_ids, (0..400).collect::<Vec<SizeType>>());
    assert_eq!(pb_arc.size(), 400);

    // Simulate recovery into a fresh PersistentBuffer attached to the same KV store
    let replayer = PersistentBuffer::new(mem_db.clone());
    let mut replayed = Vec::new();
    if let Some(first) = replayer.start_to_scan().unwrap() {
        replayed.push(first);
        while let Some(next) = replayer.next_to_scan().unwrap() {
            replayed.push(next);
        }
    }
    assert_eq!(replayed.len(), 400);
    assert_eq!(replayer.size(), 400);
    assert_eq!(replayer.put_assignment(b"post-recovery-op").unwrap(), 400);
    assert_eq!(replayer.size(), 401);

    // Clear previous records & verify empty
    replayer.clear_previous_record().unwrap();
    assert_eq!(replayer.size(), 0);
    assert_eq!(replayer.start_to_scan().unwrap(), None);
    assert_eq!(replayer.put_assignment(b"epoch-2-op-0").unwrap(), 0);

    assert_eq!(replayer.stop_pb(), 0);
    assert!(!mem_db.available());
}

#[test]
fn test_file_io_lru_eviction_expansion_cap_and_empty_postings() {
    let dir = tempdir().unwrap();
    // Tiny initial pool (4 blocks) that auto-expands up to max_blocks = 40, with small 16KB cache
    let opt = FileIOOptions::new(dir.path())
        .with_page_limits(8, 2)
        .with_block_pool(4, 8, 40)
        .with_cache(16 * 1024, 2)
        .with_disable_checkpoint(true);
    let db = FileIO::open(opt).unwrap();

    // Empty posting put + empty merge + non-empty merge
    db.put(0, b"", TIMEOUT).unwrap();
    assert_eq!(db.get(0, TIMEOUT).unwrap(), Some(Vec::new()));
    assert_eq!(db.merge(0, b"", TIMEOUT).unwrap(), 0);
    assert_eq!(db.merge(0, b"hello", TIMEOUT).unwrap(), 5);
    assert_eq!(db.get(0, TIMEOUT).unwrap(), Some(b"hello".to_vec()));

    // Insert 30 keys x 2KB = 60KB > 16KB cache -> forces cache evictions & file pool expansion (4 -> 36 blocks)
    for k in 1..=30 {
        let payload = vec![k as u8; 2048];
        db.put_str(&k.to_string(), &payload, TIMEOUT).unwrap();
    }
    let stats = db.cache_stats().unwrap();
    assert!(stats.evictions > 0);
    assert!(db.get_num_blocks() > 4 && db.get_num_blocks() <= 40);

    for k in 1..=30 {
        let got = db.get_str(&k.to_string(), TIMEOUT).unwrap().unwrap();
        assert_eq!(got, vec![k as u8; 2048]);
    }

    // Exceeding max_blocks (40 cap, 31 blocks in use -> at most 9 free blocks after expanding to 40, so requesting 10 fails cleanly & rolls back all 9)
    assert_eq!(
        db.put(999, &[0xEEu8; 10 * PAGE_SIZE], TIMEOUT),
        Err(ErrorCode::DiskIOFail)
    );
    assert_eq!(db.get_num_blocks(), 40);
    assert_eq!(db.remain_blocks(), 40 - 31);
    assert_eq!(db.get(999, TIMEOUT).unwrap(), None);
}

#[test]
fn test_memory_kv_concurrent_cas_contention() {
    let kv = Arc::new(MemoryKV::new());
    kv.put_str("counter", &0u64.to_le_bytes(), TIMEOUT).unwrap();

    let threads = 8usize;
    let incs_per_thread = 50usize;
    let barrier = Arc::new(Barrier::new(threads));

    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let kv = Arc::clone(&kv);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                for _ in 0..incs_per_thread {
                    let mut cur_bytes = kv.get_str("counter", TIMEOUT).unwrap().unwrap();
                    loop {
                        let cur = u64::from_le_bytes(cur_bytes.as_slice().try_into().unwrap());
                        let next_bytes = (cur + 1).to_le_bytes();
                        let res = kv
                            .compare_and_swap("counter", &next_bytes, false, &cur_bytes, TIMEOUT)
                            .unwrap();
                        if res.swapped {
                            break;
                        }
                        cur_bytes = res.actual_value;
                    }
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }

    let final_bytes = kv.get_str("counter", TIMEOUT).unwrap().unwrap();
    let final_val = u64::from_le_bytes(final_bytes.as_slice().try_into().unwrap());
    assert_eq!(final_val, (threads * incs_per_thread) as u64);
}

#[test]
fn test_persistent_buffer_backed_by_file_io_persistence() {
    let dir = tempdir().unwrap();
    {
        let fopt = FileIOOptions::new(dir.path()).with_mapping_file("wal");
        let fdb = Arc::new(FileIO::open(fopt).unwrap());
        let pb = PersistentBuffer::new(fdb);
        for i in 0..50 {
            let entry = format!("wal-record-{i:04}");
            assert_eq!(pb.put_assignment(entry.as_bytes()).unwrap(), i);
        }
        pb.stop_pb();
    }

    // Reopen FileIO WAL and replay
    let fopt2 = FileIOOptions::new(dir.path()).with_mapping_file("wal");
    let fdb2 = Arc::new(FileIO::open(fopt2).unwrap());
    let pb2 = PersistentBuffer::new(fdb2);
    let mut entries = Vec::new();
    if let Some(first) = pb2.start_to_scan().unwrap() {
        entries.push(String::from_utf8(first).unwrap());
        while let Some(next) = pb2.next_to_scan().unwrap() {
            entries.push(String::from_utf8(next).unwrap());
        }
    }
    assert_eq!(entries.len(), 50);
    for (i, e) in entries.iter().enumerate() {
        assert_eq!(e, &format!("wal-record-{i:04}"));
    }
    assert_eq!(pb2.size(), 50);
    pb2.clear_previous_record().unwrap();
    assert_eq!(pb2.start_to_scan().unwrap(), None);
}

#[test]
fn test_file_io_packed_static_postings_and_cow_merge_delete() {
    let dir = tempdir().unwrap();
    let num_keys = 96usize; // > 64 keys so both multi_get_into (<=64) and Linux AIO multi_get_streaming (>64) run
    let expected_vals: Vec<Vec<u8>> = (0..num_keys)
        .map(|k| {
            // Spans both 1-page (<4KB) and multi-page (4KB + tail) buckets!
            let len = if k % 3 == 0 {
                4096 + 300 + (k * 97) % 1400
            } else {
                350 + (k * 137) % 1600
            };
            (0..len).map(|b| ((k * 31 + b) & 0xff) as u8).collect()
        })
        .collect();
    let unshared_blocks: i64 = expected_vals
        .iter()
        .map(|v| v.len().div_ceil(PAGE_SIZE) as i64)
        .sum();

    {
        let mut opt = FileIOOptions::new(dir.path())
            .with_page_limits(8, 4)
            .with_block_pool(64, 16, 512)
            .with_disable_checkpoint(false);
        opt.enable_checksum = true;
        opt.checksum_in_multiget = true;
        let db = FileIO::open(opt).unwrap();

        let keys: Vec<SizeType> = (0..num_keys as SizeType).collect();
        db.put_packed_batch(&keys[..48], &expected_vals[..48], TIMEOUT)
            .unwrap();
        // Verify tail-page immediate consistency BEFORE finalize_packed_static() via <= 64 multi_get!
        let pre_finalize = db.multi_get(&keys[..48], TIMEOUT).unwrap();
        for (idx, got) in pre_finalize.into_iter().enumerate() {
            assert_eq!(got.unwrap(), expected_vals[idx]);
        }

        // Concurrently pack the remaining 48 keys across 4 threads to stress lock-free batched O_DIRECT writes!
        std::thread::scope(|s| {
            for t in 0..4usize {
                let s_idx = 48 + t * 12;
                let e_idx = s_idx + 12;
                let db_ref = &db;
                let k_slice = &keys[s_idx..e_idx];
                let v_slice = &expected_vals[s_idx..e_idx];
                s.spawn(move || {
                    db_ref.put_packed_batch(k_slice, v_slice, TIMEOUT).unwrap();
                });
            }
        });
        db.finalize_packed_static().unwrap();

        // Zero-straddle tail bin-packing saves >55% of tail blocks with 0 trailing unused blocks!
        let packed_blocks = db.get_num_blocks();
        assert!(
            packed_blocks < (unshared_blocks * 65) / 100,
            "Expected substantial tail-packing savings: packed={packed_blocks} vs unshared={unshared_blocks}"
        );
        assert_eq!(db.remain_blocks(), 0);

        // Verify streaming multi-get (> 64 keys -> Linux AIO streaming path with shared-page dedup)
        let mut streamed: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut scratch_bufs: Vec<Vec<u8>> = vec![Vec::new(); keys.len()];
        let mut scratch_lens: Vec<Option<usize>> = Vec::new();
        KeyValueIO::multi_get_streaming(
            &db,
            &keys,
            &mut scratch_bufs,
            &mut scratch_lens,
            TIMEOUT,
            &mut |idx, bytes: &[u8]| {
                streamed.push((idx, bytes.to_vec()));
            },
        )
        .unwrap();
        streamed.sort_by_key(|x| x.0);
        assert_eq!(streamed.len(), num_keys);
        for (idx, got) in streamed {
            assert_eq!(got, expected_vals[idx]);
        }

        // Copy-on-Write dynamic merge on key 0 (2-page bucket!) and key 7, delete on key 8, and put overwrite on key 9
        // MUST NOT corrupt shared-tail neighbors AND must pass exact ceil(S/4096) zero-straddle check()!
        db.merge(0, b"_MULTI_PAGE_MERGE", TIMEOUT).unwrap();
        db.merge(7, b"_DYNAMIC_TAIL", TIMEOUT).unwrap();
        db.delete(8).unwrap();
        db.put(9, b"OVERWRITTEN_KEY_9", TIMEOUT).unwrap();

        // Also verify mixed shared_tail + CoW-promoted entries through > 64 multi_get_streaming!
        let mut mixed_streamed: Vec<(usize, Vec<u8>)> = Vec::new();
        KeyValueIO::multi_get_streaming(
            &db,
            &keys,
            &mut scratch_bufs,
            &mut scratch_lens,
            TIMEOUT,
            &mut |idx, bytes: &[u8]| {
                mixed_streamed.push((idx, bytes.to_vec()));
            },
        )
        .unwrap();
        assert_eq!(mixed_streamed.len(), num_keys - 1); // key 8 deleted

        let mut visited = vec![0u8; (db.get_num_blocks() as usize) + 16];
        for k in 0..num_keys {
            if k != 8 {
                db.check(k as SizeType, Some(&mut visited)).unwrap();
            }
        }
        db.checkpoint(dir.path().to_str().unwrap()).unwrap();
    }

    // Reopen from disk and verify persistence, rebuilt u8 block refcounts, and zero-straddle check()
    let mut reopen_opt = FileIOOptions::new(dir.path())
        .with_page_limits(8, 4)
        .with_block_pool(64, 16, 512)
        .with_disable_checkpoint(false);
    reopen_opt.enable_checksum = true;
    reopen_opt.checksum_in_multiget = true;
    let reopened = FileIO::open(reopen_opt).unwrap();
    let mut visited = vec![0u8; (reopened.get_num_blocks() as usize) + 16];
    for k in 0..num_keys {
        if k != 8 {
            reopened.check(k as SizeType, Some(&mut visited)).unwrap();
        }
    }

    for k in 0..num_keys {
        let got = reopened.get(k as SizeType, TIMEOUT).unwrap();
        if k == 8 {
            assert_eq!(got, None);
        } else if k == 0 {
            let mut want = expected_vals[0].clone();
            want.extend_from_slice(b"_MULTI_PAGE_MERGE");
            assert_eq!(got.unwrap(), want);
        } else if k == 7 {
            let mut want = expected_vals[7].clone();
            want.extend_from_slice(b"_DYNAMIC_TAIL");
            assert_eq!(got.unwrap(), want);
        } else if k == 9 {
            assert_eq!(got.unwrap(), b"OVERWRITTEN_KEY_9".to_vec());
        } else {
            assert_eq!(got.unwrap(), expected_vals[k]);
        }
    }

    // Verify 100% automatic block reclamation (zero dead space!) via 1B/4KB block refcounts:
    // deleting all remaining entries and checkpointing MUST return EVERY block to `free_blocks`!
    for k in 0..num_keys {
        if k != 8 {
            reopened.delete(k as SizeType).unwrap();
        }
    }
    reopened.checkpoint(dir.path().to_str().unwrap()).unwrap();
    assert_eq!(
        reopened.remain_blocks(),
        reopened.get_num_blocks(),
        "Expected 100% of blocks (both full and shared-tail) to be reclaimed into free_blocks!"
    );
}

