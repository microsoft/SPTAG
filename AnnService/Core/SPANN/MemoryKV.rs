use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::{Mutex, RwLock};
use crate::Core::{CasResult, ErrorCode, KeyValueIO, SizeType, SptagResult};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const MEMORY_KV_MAGIC: u32 = 0x5350_4D4B; // "SPMK"
const CHECKPOINT_FILE_NAME: &str = "memory_kv.ckpt";

struct ScanCursor {
    keys: Vec<SizeType>,
    idx: usize,
}

/// Fast thread-safe in-memory `KeyValueIO` supporting both ordered integer `SizeType`
/// keys (`BTreeMap` under `RwLock` for ordered scan & range delete) and string keys
/// (including atomic `compare_and_swap`), suitable for WAL and unit/integration tests.
pub struct MemoryKV {
    int_map: RwLock<BTreeMap<SizeType, Vec<u8>>>,
    str_map: RwLock<BTreeMap<String, Vec<u8>>>,
    scan_cursor: Mutex<ScanCursor>,
    shutdown: AtomicBool,
}

impl Default for MemoryKV {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryKV {
    pub fn new() -> Self {
        Self {
            int_map: RwLock::new(BTreeMap::new()),
            str_map: RwLock::new(BTreeMap::new()),
            scan_cursor: Mutex::new(ScanCursor {
                keys: Vec::new(),
                idx: 0,
            }),
            shutdown: AtomicBool::new(false),
        }
    }

    pub fn int_len(&self) -> usize {
        self.int_map.read().len()
    }

    pub fn str_len(&self) -> usize {
        self.str_map.read().len()
    }

    pub fn clear(&self) {
        self.int_map.write().clear();
        self.str_map.write().clear();
    }

    #[inline]
    fn check_available(&self) -> SptagResult<()> {
        if self.shutdown.load(Ordering::Acquire) {
            Err(ErrorCode::EmptyDiskIO)
        } else {
            Ok(())
        }
    }

    fn resolve_checkpoint_path(prefix: &str) -> PathBuf {
        let p = Path::new(prefix);
        if p.is_dir() {
            p.join(CHECKPOINT_FILE_NAME)
        } else {
            PathBuf::from(format!("{prefix}_{CHECKPOINT_FILE_NAME}"))
        }
    }

    pub fn save_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        let int_snapshot: Vec<(SizeType, Vec<u8>)> = {
            let g = self.int_map.read();
            g.iter().map(|(&k, v)| (k, v.clone())).collect()
        };
        let str_snapshot: Vec<(String, Vec<u8>)> = {
            let g = self.str_map.read();
            g.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        };

        writer.write_u32::<LittleEndian>(MEMORY_KV_MAGIC)?;
        writer.write_u64::<LittleEndian>(int_snapshot.len() as u64)?;
        for (k, v) in int_snapshot {
            writer.write_i64::<LittleEndian>(k as i64)?;
            writer.write_u64::<LittleEndian>(v.len() as u64)?;
            writer.write_all(&v)?;
        }

        writer.write_u64::<LittleEndian>(str_snapshot.len() as u64)?;
        for (k, v) in str_snapshot {
            let kb = k.as_bytes();
            writer.write_u64::<LittleEndian>(kb.len() as u64)?;
            writer.write_all(kb)?;
            writer.write_u64::<LittleEndian>(v.len() as u64)?;
            writer.write_all(&v)?;
        }
        Ok(())
    }

    pub fn load_from_reader(&self, reader: &mut dyn Read) -> SptagResult<()> {
        let magic = reader.read_u32::<LittleEndian>()?;
        if magic != MEMORY_KV_MAGIC {
            return Err(ErrorCode::Fail);
        }

        let int_count = reader.read_u64::<LittleEndian>()? as usize;
        let mut new_int = BTreeMap::new();
        for _ in 0..int_count {
            let k = reader.read_i64::<LittleEndian>()? as SizeType;
            let len = reader.read_u64::<LittleEndian>()? as usize;
            let mut val = vec![0u8; len];
            reader.read_exact(&mut val)?;
            new_int.insert(k, val);
        }

        let str_count = reader.read_u64::<LittleEndian>()? as usize;
        let mut new_str = BTreeMap::new();
        for _ in 0..str_count {
            let klen = reader.read_u64::<LittleEndian>()? as usize;
            let mut kbuf = vec![0u8; klen];
            reader.read_exact(&mut kbuf)?;
            let k = String::from_utf8(kbuf).map_err(|_| ErrorCode::Fail)?;
            let vlen = reader.read_u64::<LittleEndian>()? as usize;
            let mut val = vec![0u8; vlen];
            reader.read_exact(&mut val)?;
            new_str.insert(k, val);
        }

        *self.int_map.write() = new_int;
        *self.str_map.write() = new_str;
        self.shutdown.store(false, Ordering::Release);
        Ok(())
    }

    pub fn load_checkpoint(prefix: &str) -> SptagResult<Self> {
        let kv = Self::new();
        let dir_candidate = Path::new(prefix).join(CHECKPOINT_FILE_NAME);
        let path = if dir_candidate.exists() {
            dir_candidate
        } else {
            Self::resolve_checkpoint_path(prefix)
        };
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);
        kv.load_from_reader(&mut reader)?;
        Ok(kv)
    }
}

impl KeyValueIO for MemoryKV {
    fn shut_down(&self) {
        self.shutdown.store(true, Ordering::Release);
    }

    fn get_str(&self, key: &str, _timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        self.check_available()?;
        Ok(self.str_map.read().get(key).cloned())
    }

    fn get(&self, key: SizeType, _timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        self.check_available()?;
        Ok(self.int_map.read().get(&key).cloned())
    }

    fn multi_get(&self, keys: &[SizeType], _timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> {
        self.check_available()?;
        let g = self.int_map.read();
        Ok(keys.iter().map(|k| g.get(k).cloned()).collect())
    }

    fn multi_get_str(
        &self,
        keys: &[String],
        _timeout: Duration,
    ) -> SptagResult<Vec<Option<Vec<u8>>>> {
        self.check_available()?;
        let g = self.str_map.read();
        Ok(keys.iter().map(|k| g.get(k.as_str()).cloned()).collect())
    }

    fn put_str(&self, key: &str, value: &[u8], _timeout: Duration) -> SptagResult<()> {
        self.check_available()?;
        self.str_map.write().insert(key.to_string(), value.to_vec());
        Ok(())
    }

    fn put(&self, key: SizeType, value: &[u8], _timeout: Duration) -> SptagResult<()> {
        self.check_available()?;
        self.int_map.write().insert(key, value.to_vec());
        Ok(())
    }

    fn multi_put_str(
        &self,
        keys: &[String],
        values: &[Vec<u8>],
        _timeout: Duration,
    ) -> SptagResult<Vec<bool>> {
        self.check_available()?;
        if keys.len() != values.len() {
            return Err(ErrorCode::Undefined);
        }
        let mut g = self.str_map.write();
        for (k, v) in keys.iter().zip(values.iter()) {
            g.insert(k.clone(), v.clone());
        }
        Ok(vec![true; keys.len()])
    }

    fn compare_and_swap(
        &self,
        key: &str,
        value: &[u8],
        previous_not_exist: bool,
        previous_value: &[u8],
        _timeout: Duration,
    ) -> SptagResult<CasResult> {
        self.check_available()?;
        let mut g = self.str_map.write();
        let (actual_not_exist, actual_value) = match g.get(key) {
            Some(cur) => (false, cur.clone()),
            None => (true, Vec::new()),
        };

        let matched = if previous_not_exist {
            actual_not_exist
        } else {
            !actual_not_exist && actual_value.as_slice() == previous_value
        };

        if matched {
            g.insert(key.to_string(), value.to_vec());
        }

        Ok(CasResult {
            swapped: matched,
            actual_not_exist,
            actual_value,
        })
    }

    fn compare_and_swap_posting(
        &self,
        key: SizeType,
        value: &[u8],
        previous_not_exist: bool,
        previous_value: &[u8],
        _timeout: Duration,
    ) -> SptagResult<CasResult> {
        self.check_available()?;
        let mut g = self.int_map.write();
        let (actual_not_exist, actual_value) = match g.get(&key) {
            Some(cur) => (false, cur.clone()),
            None => (true, Vec::new()),
        };

        let matched = if previous_not_exist {
            actual_not_exist
        } else {
            !actual_not_exist && actual_value.as_slice() == previous_value
        };

        if matched {
            g.insert(key, value.to_vec());
        }

        Ok(CasResult {
            swapped: matched,
            actual_not_exist,
            actual_value,
        })
    }

    fn merge(&self, key: SizeType, value: &[u8], _timeout: Duration) -> SptagResult<usize> {
        self.check_available()?;
        let mut g = self.int_map.write();
        let entry = g.entry(key).or_default();
        entry.extend_from_slice(value);
        Ok(entry.len())
    }

    fn merge_with_cas(
        &self,
        key: SizeType,
        value: &[u8],
        timeout: Duration,
    ) -> SptagResult<usize> {
        self.merge(key, value, timeout)
    }

    fn delete(&self, key: SizeType) -> SptagResult<()> {
        self.check_available()?;
        self.int_map.write().remove(&key);
        Ok(())
    }

    fn delete_str(&self, key: &str, _timeout: Duration) -> SptagResult<()> {
        self.check_available()?;
        self.str_map.write().remove(key);
        Ok(())
    }

    fn multi_delete_str(&self, keys: &[String], _timeout: Duration) -> SptagResult<()> {
        self.check_available()?;
        let mut g = self.str_map.write();
        for k in keys {
            g.remove(k);
        }
        Ok(())
    }

    fn scan_prefix(
        &self,
        prefix: &str,
        limit: usize,
        _timeout: Duration,
    ) -> SptagResult<Vec<(String, Vec<u8>)>> {
        self.check_available()?;
        let g = self.str_map.read();
        let mut out = Vec::new();
        for (k, v) in g.range(prefix.to_string()..) {
            if !k.starts_with(prefix) {
                break;
            }
            out.push((k.clone(), v.clone()));
            if limit > 0 && out.len() >= limit {
                break;
            }
        }
        Ok(out)
    }

    fn delete_range(&self, start: SizeType, end: SizeType) -> SptagResult<()> {
        self.check_available()?;
        if end <= start {
            return Ok(());
        }
        let mut g = self.int_map.write();
        let keys_to_remove: Vec<SizeType> = g.range(start..end).map(|(&k, _)| k).collect();
        for k in keys_to_remove {
            g.remove(&k);
        }
        Ok(())
    }

    fn available(&self) -> bool {
        !self.shutdown.load(Ordering::Acquire)
    }

    fn checkpoint(&self, prefix: &str) -> SptagResult<()> {
        self.check_available()?;
        if prefix.is_empty() {
            return Ok(());
        }
        let path = Self::resolve_checkpoint_path(prefix);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
            }
        }
        let file = File::create(&path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);
        self.save_to_writer(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    fn start_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        self.check_available()?;
        let mut cursor = self.scan_cursor.lock();
        {
            let g = self.int_map.read();
            cursor.keys = g.keys().copied().collect();
            cursor.idx = 0;
        }
        let g = self.int_map.read();
        while cursor.idx < cursor.keys.len() {
            let k = cursor.keys[cursor.idx];
            cursor.idx += 1;
            if let Some(v) = g.get(&k) {
                return Ok(Some((k, v.clone())));
            }
        }
        Ok(None)
    }

    fn next_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        self.check_available()?;
        let mut cursor = self.scan_cursor.lock();
        let g = self.int_map.read();
        while cursor.idx < cursor.keys.len() {
            let k = cursor.keys[cursor.idx];
            cursor.idx += 1;
            if let Some(v) = g.get(&k) {
                return Ok(Some((k, v.clone())));
            }
        }
        Ok(None)
    }
}
