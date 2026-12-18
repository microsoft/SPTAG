use crate::Core::SPANN::compressor::Compressor;
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use crossbeam_queue::SegQueue;
use dashmap::DashMap;
use parking_lot::{Mutex, RwLock};
use crate::Core::{
    ErrorCode, FineGrainedRWLock, KeyValueIO, SizeType, SptagResult, PAGE_SIZE, PAGE_SIZE_EX,
};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub type AddressType = i64;

#[inline]
fn write_size_type(writer: &mut dyn Write, value: SizeType) -> std::io::Result<()> {
    writer.write_all(&value.to_le_bytes())
}

#[inline]
fn read_size_type(reader: &mut dyn Read) -> std::io::Result<SizeType> {
    let mut buf = [0u8; std::mem::size_of::<SizeType>()];
    reader.read_exact(&mut buf)?;
    Ok(SizeType::from_le_bytes(buf))
}

#[cfg(target_os = "linux")]
#[repr(C, align(4096))]
#[derive(Clone, Copy)]
struct AlignedPage([u8; PAGE_SIZE]);

#[cfg(target_os = "linux")]
impl Default for AlignedPage {
    fn default() -> Self {
        Self([0u8; PAGE_SIZE])
    }
}

/// Linux kernel native asynchronous I/O (`io_setup` / `io_submit` / `io_getevents`) for `O_DIRECT`
/// matching `SPTAG::Helper::AsyncFileReader` (`AsyncFileReader.h:638-790`), with zero external C deps.
#[cfg(target_os = "linux")]
mod linux_direct_aio {
    use super::PAGE_SIZE;
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub type AioContext = libc::c_ulong;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct IoEvent {
        pub data: u64,
        pub obj: u64,
        pub res: i64,
        pub res2: i64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct IoCb {
        pub aio_data: u64,
        pub aio_key: u32,
        pub aio_rw_flags: i32,
        pub aio_lio_opcode: u16,
        pub aio_reqprio: i16,
        pub aio_fildes: u32,
        pub aio_buf: u64,
        pub aio_nbytes: u64,
        pub aio_offset: i64,
        pub aio_reserved2: u64,
        pub aio_flags: u32,
        pub aio_resfd: u32,
    }

    pub const IOCB_CMD_PREAD: u16 = 0;
    pub const IOCB_CMD_PWRITE: u16 = 1;

    pub struct AioContextPool {
        contexts: Vec<crate::Core::CachePadded<parking_lot::Mutex<AioContext>>>,
        rr: crate::Core::CachePadded<AtomicUsize>,
        ring_cap: usize,
        batch_size: usize,
    }

    impl AioContextPool {
        pub fn new(
            num_contexts: usize,
            max_events_per_ctx: usize,
            batch_size: usize,
        ) -> Option<Self> {
            let ring_cap = max_events_per_ctx.max(64);
            let mut contexts: Vec<crate::Core::CachePadded<parking_lot::Mutex<AioContext>>> =
                Vec::with_capacity(num_contexts);
            for _ in 0..num_contexts {
                let mut ctx: AioContext = 0;
                let ret = unsafe {
                    libc::syscall(
                        libc::SYS_io_setup,
                        ring_cap as libc::c_uint,
                        &mut ctx as *mut AioContext,
                    )
                };
                if ret < 0 {
                    break;
                }
                contexts.push(crate::Core::CachePadded::new(parking_lot::Mutex::new(ctx)));
            }
            if contexts.is_empty() {
                None
            } else {
                Some(Self {
                    contexts,
                    rr: crate::Core::CachePadded::new(AtomicUsize::new(0)),
                    ring_cap,
                    batch_size: batch_size.max(1).min(ring_cap),
                })
            }
        }

        /// Non-blocking `try_lock` probe across cache-padded contexts, avoiding P99 tail stalls
        /// behind straggler NVMe reads or in-flight `O_DIRECT` page writes.
        #[inline]
        fn lock_nonblocking_context(&self) -> parking_lot::MutexGuard<'_, AioContext> {
            let n = self.contexts.len();
            let start = self.rr.fetch_add(1, Ordering::Relaxed) % n;
            for step in 0..n {
                if let Some(g) = self.contexts[(start + step) % n].try_lock() {
                    return g;
                }
            }
            self.contexts[start].lock()
        }

        pub fn submit_batch(&self, cbs: &mut [IoCb], is_write: bool) -> std::io::Result<()> {
            if cbs.is_empty() {
                return Ok(());
            }
            let ctx_guard = self.lock_nonblocking_context();
            let ctx = *ctx_guard;

            let chunk_cap = if is_write {
                self.batch_size.max(1)
            } else {
                self.ring_cap.max(1)
            };
            for chunk_cbs in cbs.chunks_mut(chunk_cap) {
                let total = chunk_cbs.len();
                let mut stack_ptrs: [std::mem::MaybeUninit<*mut IoCb>; 512] =
                    unsafe { std::mem::MaybeUninit::uninit().assume_init() };
                let mut heap_ptrs: Vec<*mut IoCb>;
                let ptrs: &mut [*mut IoCb] = if total <= 512 {
                    for (dst, cb) in stack_ptrs[..total].iter_mut().zip(chunk_cbs.iter_mut()) {
                        dst.write(cb as *mut IoCb);
                    }
                    unsafe {
                        std::slice::from_raw_parts_mut(
                            stack_ptrs.as_mut_ptr() as *mut *mut IoCb,
                            total,
                        )
                    }
                } else {
                    heap_ptrs = chunk_cbs.iter_mut().map(|cb| cb as *mut IoCb).collect();
                    &mut heap_ptrs[..]
                };
                let mut stack_events: [std::mem::MaybeUninit<IoEvent>; 512] =
                    unsafe { std::mem::MaybeUninit::uninit().assume_init() };
                let mut heap_events: Vec<std::mem::MaybeUninit<IoEvent>>;
                let events_ptr: *mut IoEvent = if total <= 512 {
                    stack_events.as_mut_ptr() as *mut IoEvent
                } else {
                    heap_events = Vec::with_capacity(total);
                    unsafe { heap_events.set_len(total) };
                    heap_events.as_mut_ptr() as *mut IoEvent
                };

                let mut submitted = 0usize;
                while submitted < total {
                    let s = unsafe {
                        libc::syscall(
                            libc::SYS_io_submit,
                            ctx,
                            (total - submitted) as libc::c_long,
                            ptrs.as_mut_ptr().add(submitted),
                        )
                    };
                    if s > 0 {
                        submitted += s as usize;
                    } else {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        return Err(err);
                    }
                }

                let mut done = 0usize;
                while done < total {
                    let wait = (total - done) as libc::c_long;
                    let d = unsafe {
                        libc::syscall(
                            libc::SYS_io_getevents,
                            ctx,
                            wait,
                            wait,
                            events_ptr.add(done),
                            std::ptr::null::<libc::timespec>(),
                        )
                    };
                    if d >= 0 {
                        done += d as usize;
                    } else {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        return Err(err);
                    }
                }

                let events = unsafe { std::slice::from_raw_parts(events_ptr, total) };
                for ev in events.iter() {
                    if ev.res < 0 {
                        return Err(std::io::Error::from_raw_os_error((-ev.res) as i32));
                    }
                    if is_write && (ev.res as usize) != PAGE_SIZE {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::WriteZero,
                            "short O_DIRECT page write in Linux AIO",
                        ));
                    }
                }
            }
            Ok(())
        }

        /// Submits all `cbs` (sliding window up to `ring_cap` in-flight simultaneously — 1 single `io_submit`
        /// when `cbs.len() <= ring_cap`) and harvests completions in streaming sub-batches (`min_nr = 64`),
        /// invoking `on_events` immediately as pages complete while returning pure kernel I/O wait microseconds.
        pub fn submit_streaming(
            &self,
            cbs: &mut [IoCb],
            mut on_events: impl FnMut(&[IoEvent]),
        ) -> std::io::Result<f64> {
            let total = cbs.len();
            if total == 0 {
                return Ok(0.0);
            }
            let t_lock = std::time::Instant::now();
            let ctx_guard = self.lock_nonblocking_context();
            let ctx = *ctx_guard;
            let mut io_wait_us = t_lock.elapsed().as_secs_f64() * 1_000_000.0;

            let mut ptrs: Vec<*mut IoCb> = cbs.iter_mut().map(|cb| cb as *mut IoCb).collect();
            let mut events = [IoEvent {
                data: 0,
                obj: 0,
                res: 0,
                res2: 0,
            }; 256];

            let mut submitted = 0usize;
            let mut completed = 0usize;
            let cap = self.ring_cap.max(64);
            let mut first_err: Option<std::io::Error> = None;

            while (first_err.is_none() && completed < total) || completed < submitted {
                let in_flight = submitted - completed;
                let can_submit = if first_err.is_none() {
                    (total - submitted).min(cap.saturating_sub(in_flight))
                } else {
                    0
                };
                if can_submit > 0 {
                    let t_sub = std::time::Instant::now();
                    let mut pushed = 0usize;
                    while pushed < can_submit {
                        let s = unsafe {
                            libc::syscall(
                                libc::SYS_io_submit,
                                ctx,
                                (can_submit - pushed) as libc::c_long,
                                ptrs.as_mut_ptr().add(submitted + pushed),
                            )
                        };
                        if s > 0 {
                            pushed += s as usize;
                        } else {
                            let err = std::io::Error::last_os_error();
                            if err.kind() == std::io::ErrorKind::Interrupted {
                                continue;
                            }
                            first_err = Some(err);
                            break;
                        }
                    }
                    submitted += pushed;
                    io_wait_us += t_sub.elapsed().as_secs_f64() * 1_000_000.0;
                }

                let cur_in_flight = submitted - completed;
                if cur_in_flight == 0 {
                    break;
                }
                let min_wait = if first_err.is_some() {
                    cur_in_flight.min(events.len()) as libc::c_long
                } else {
                    cur_in_flight.min(64) as libc::c_long
                };
                let max_wait = cur_in_flight.min(events.len()) as libc::c_long;
                let got_res = loop {
                    let t_get = std::time::Instant::now();
                    let d = unsafe {
                        libc::syscall(
                            libc::SYS_io_getevents,
                            ctx,
                            min_wait,
                            max_wait,
                            events.as_mut_ptr(),
                            std::ptr::null::<libc::timespec>(),
                        )
                    };
                    io_wait_us += t_get.elapsed().as_secs_f64() * 1_000_000.0;
                    if d >= 0 {
                        break Ok(d as usize);
                    }
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    break Err(err);
                };

                let got = match got_res {
                    Ok(g) => g,
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                        break;
                    }
                };
                if got == 0 {
                    break;
                }

                for ev in &events[..got] {
                    if ev.res < 0 && first_err.is_none() {
                        first_err = Some(std::io::Error::from_raw_os_error((-ev.res) as i32));
                    }
                }
                completed += got;
                if first_err.is_none() {
                    on_events(&events[..got]);
                }
            }

            if let Some(err) = first_err {
                Err(err)
            } else {
                Ok(io_wait_us)
            }
        }
    }

    impl Drop for AioContextPool {
        fn drop(&mut self) {
            for c_mtx in &self.contexts {
                let c = *c_mtx.lock();
                if c != 0 {
                    unsafe {
                        let _ = libc::syscall(libc::SYS_io_destroy, c);
                    }
                }
            }
        }
    }
}

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut buf = buf;
        let mut offset = offset;
        while !buf.is_empty() {
            let n = file.seek_read(buf, offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF in FileIO positioned read",
                ));
            }
            buf = &mut buf[n..];
            offset += n as u64;
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
}

fn write_all_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut buf = buf;
        let mut offset = offset;
        while !buf.is_empty() {
            let n = file.seek_write(buf, offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "write zero bytes in FileIO positioned write",
                ));
            }
            buf = &buf[n..];
            offset += n as u64;
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, offset)
    }
}

/// Configuration for `FileIO` matching `SPTAG::SPANN::Options` fields used by `ExtraFileController`.
#[derive(Clone)]
pub struct FileIOOptions {
    pub index_directory: PathBuf,
    pub mapping_file: String,
    pub layer: usize,
    pub posting_page_limit: usize,
    pub search_posting_page_limit: usize,
    pub spdk_batch_size: usize,
    pub aio_context_count: usize,
    pub buffer_length: usize,
    pub start_blocks: AddressType,
    pub growth_blocks: AddressType,
    pub max_blocks: AddressType,
    pub growth_threshold: f32,
    pub disable_checkpoint: bool,
    pub recovery: bool,
    pub persistent_buffer_path: Option<PathBuf>,
    pub enable_checksum: bool,
    pub checksum_in_multiget: bool,
    pub cache_capacity_bytes: usize,
    pub cache_shards: usize,
    pub enable_compression: bool,
    pub use_dict: bool,
    pub compressor: Option<Arc<Compressor>>,
}

impl std::fmt::Debug for FileIOOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileIOOptions")
            .field("index_directory", &self.index_directory)
            .field("mapping_file", &self.mapping_file)
            .field("layer", &self.layer)
            .field("posting_page_limit", &self.posting_page_limit)
            .field("search_posting_page_limit", &self.search_posting_page_limit)
            .field("buffer_length", &self.buffer_length)
            .field("start_blocks", &self.start_blocks)
            .field("growth_blocks", &self.growth_blocks)
            .field("max_blocks", &self.max_blocks)
            .field("disable_checkpoint", &self.disable_checkpoint)
            .field("recovery", &self.recovery)
            .field("enable_checksum", &self.enable_checksum)
            .field("cache_capacity_bytes", &self.cache_capacity_bytes)
            .field("enable_compression", &self.enable_compression)
            .field("use_dict", &self.use_dict)
            .finish()
    }
}

impl FileIOOptions {
    pub fn new(index_directory: impl Into<PathBuf>) -> Self {
        Self {
            index_directory: index_directory.into(),
            mapping_file: "ssd_mapping".to_string(),
            layer: 0,
            posting_page_limit: 12,
            search_posting_page_limit: 12,
            spdk_batch_size: 64,
            aio_context_count: 64,
            buffer_length: 4,
            start_blocks: 256,
            growth_blocks: 256,
            max_blocks: 1 << 22,
            growth_threshold: 0.05,
            disable_checkpoint: false,
            recovery: false,
            persistent_buffer_path: None,
            enable_checksum: true,
            checksum_in_multiget: true,
            cache_capacity_bytes: 0,
            cache_shards: 16,
            enable_compression: false,
            use_dict: false,
            compressor: None,
        }
    }

    pub fn with_mapping_file(mut self, mapping_file: impl Into<String>) -> Self {
        self.mapping_file = mapping_file.into();
        self
    }

    pub fn with_layer(mut self, layer: usize) -> Self {
        self.layer = layer;
        self
    }

    pub fn with_page_limits(mut self, posting_limit: usize, buffer_length: usize) -> Self {
        self.posting_page_limit = posting_limit;
        self.search_posting_page_limit = posting_limit;
        self.buffer_length = buffer_length;
        self
    }

    pub fn with_block_pool(
        mut self,
        start_blocks: AddressType,
        growth_blocks: AddressType,
        max_blocks: AddressType,
    ) -> Self {
        self.start_blocks = start_blocks;
        self.growth_blocks = growth_blocks;
        self.max_blocks = max_blocks;
        self
    }

    pub fn with_file_sizes_gb(
        mut self,
        start_gb: u64,
        growth_gb: u64,
        max_gb: u64,
    ) -> Self {
        let blocks_per_gb = 1i64 << (30 - PAGE_SIZE_EX);
        self.start_blocks = (start_gb as i64) * blocks_per_gb;
        self.growth_blocks = (growth_gb as i64) * blocks_per_gb;
        self.max_blocks = (max_gb as i64) * blocks_per_gb;
        self
    }

    pub fn with_cache(mut self, capacity_bytes: usize, shards: usize) -> Self {
        self.cache_capacity_bytes = capacity_bytes;
        self.cache_shards = shards.max(1);
        self
    }

    pub fn with_compression(mut self, compressor: Arc<Compressor>, use_dict: bool) -> Self {
        self.enable_compression = true;
        self.use_dict = use_dict;
        self.compressor = Some(compressor);
        self
    }

    pub fn with_disable_checkpoint(mut self, disable: bool) -> Self {
        self.disable_checkpoint = disable;
        self
    }

    pub fn with_recovery(mut self, checkpoint_dir: impl Into<PathBuf>) -> Self {
        self.recovery = true;
        self.persistent_buffer_path = Some(checkpoint_dir.into());
        self
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CacheStats {
    pub queries: u64,
    pub query_hits: u64,
    pub puts: u64,
    pub evictions: u64,
}

struct LruNode {
    key: SizeType,
    value: Vec<u8>,
    prev: Option<usize>,
    next: Option<usize>,
}

struct LruShard {
    capacity_bytes: usize,
    entry_limit_bytes: usize,
    size_bytes: usize,
    nodes: Vec<Option<LruNode>>,
    free_slots: Vec<usize>,
    index: HashMap<SizeType, usize>,
    head: Option<usize>,
    tail: Option<usize>,
    queries: u64,
    query_hits: u64,
    puts: u64,
    evictions: u64,
}

impl LruShard {
    fn new(capacity_bytes: usize, entry_limit_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            entry_limit_bytes: entry_limit_bytes.min(capacity_bytes),
            size_bytes: 0,
            nodes: Vec::new(),
            free_slots: Vec::new(),
            index: HashMap::new(),
            head: None,
            tail: None,
            queries: 0,
            query_hits: 0,
            puts: 0,
            evictions: 0,
        }
    }

    fn detach(&mut self, slot: usize) {
        let (prev, next) = {
            let node = self.nodes[slot].as_ref().expect("valid LRU slot");
            (node.prev, node.next)
        };
        if let Some(p) = prev {
            self.nodes[p].as_mut().unwrap().next = next;
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            self.nodes[n].as_mut().unwrap().prev = prev;
        } else {
            self.tail = prev;
        }
        let node = self.nodes[slot].as_mut().unwrap();
        node.prev = None;
        node.next = None;
    }

    fn attach_front(&mut self, slot: usize) {
        let old_head = self.head;
        {
            let node = self.nodes[slot].as_mut().expect("valid LRU slot");
            node.prev = None;
            node.next = old_head;
        }
        if let Some(h) = old_head {
            self.nodes[h].as_mut().unwrap().prev = Some(slot);
        } else {
            self.tail = Some(slot);
        }
        self.head = Some(slot);
    }

    fn remove_slot(&mut self, slot: usize) -> LruNode {
        self.detach(slot);
        let node = self.nodes[slot].take().expect("valid LRU slot");
        self.index.remove(&node.key);
        self.size_bytes -= node.value.len();
        self.free_slots.push(slot);
        node
    }

    fn evict_tail(&mut self) -> bool {
        if let Some(tail_slot) = self.tail {
            let _ = self.remove_slot(tail_slot);
            self.evictions += 1;
            true
        } else {
            false
        }
    }

    fn get(&mut self, key: SizeType) -> Option<Vec<u8>> {
        self.queries += 1;
        let &slot = self.index.get(&key)?;
        self.detach(slot);
        self.attach_front(slot);
        self.query_hits += 1;
        Some(self.nodes[slot].as_ref().unwrap().value.clone())
    }

    fn remove(&mut self, key: SizeType) -> bool {
        if let Some(&slot) = self.index.get(&key) {
            let _ = self.remove_slot(slot);
            true
        } else {
            false
        }
    }

    fn put(&mut self, key: SizeType, value: &[u8]) {
        self.puts += 1;
        if value.len() > self.entry_limit_bytes || self.entry_limit_bytes == 0 {
            self.remove(key);
            return;
        }

        if let Some(&slot) = self.index.get(&key) {
            let old_len = self.nodes[slot].as_ref().unwrap().value.len();
            self.detach(slot);
            self.attach_front(slot);
            if value.len() > old_len {
                let delta = value.len() - old_len;
                while self.size_bytes + delta > self.capacity_bytes && self.index.len() > 1 {
                    if let Some(tail_slot) = self.tail {
                        if tail_slot == slot {
                            break;
                        }
                        let _ = self.remove_slot(tail_slot);
                        self.evictions += 1;
                    } else {
                        break;
                    }
                }
                if self.size_bytes + delta > self.capacity_bytes {
                    let _ = self.remove_slot(slot);
                    return;
                }
                self.size_bytes += delta;
            } else {
                self.size_bytes -= old_len - value.len();
            }
            let v = &mut self.nodes[slot].as_mut().unwrap().value;
            v.clear();
            v.extend_from_slice(value);
            return;
        }

        while self.size_bytes + value.len() > self.capacity_bytes {
            if !self.evict_tail() {
                return;
            }
        }

        let node = LruNode {
            key,
            value: value.to_vec(),
            prev: None,
            next: None,
        };
        let slot = if let Some(s) = self.free_slots.pop() {
            self.nodes[s] = Some(node);
            s
        } else {
            let s = self.nodes.len();
            self.nodes.push(Some(node));
            s
        };
        self.size_bytes += value.len();
        self.index.insert(key, slot);
        self.attach_front(slot);
    }

    fn merge_cached(&mut self, key: SizeType, append: &[u8]) {
        let Some(&slot) = self.index.get(&key) else {
            return;
        };
        self.puts += 1;
        let cur_len = self.nodes[slot].as_ref().unwrap().value.len();
        let new_len = cur_len + append.len();
        if new_len > self.entry_limit_bytes {
            let _ = self.remove_slot(slot);
            self.evictions += 1;
            return;
        }
        self.detach(slot);
        self.attach_front(slot);
        while self.size_bytes + append.len() > self.capacity_bytes && self.index.len() > 1 {
            if let Some(tail_slot) = self.tail {
                if tail_slot == slot {
                    break;
                }
                let _ = self.remove_slot(tail_slot);
                self.evictions += 1;
            } else {
                break;
            }
        }
        if self.size_bytes + append.len() > self.capacity_bytes {
            let _ = self.remove_slot(slot);
            return;
        }
        self.nodes[slot]
            .as_mut()
            .unwrap()
            .value
            .extend_from_slice(append);
        self.size_bytes += append.len();
    }
}

struct ShardedLruCache {
    shards: Vec<Mutex<LruShard>>,
}

impl ShardedLruCache {
    fn new(num_shards: usize, total_capacity_bytes: usize, block_limit: usize) -> Self {
        let num_shards = num_shards.max(1);
        let shard_cap = (total_capacity_bytes / num_shards).max(PAGE_SIZE);
        let entry_limit = block_limit.saturating_mul(PAGE_SIZE);
        let mut shards = Vec::with_capacity(num_shards);
        for _ in 0..num_shards {
            shards.push(Mutex::new(LruShard::new(shard_cap, entry_limit)));
        }
        Self { shards }
    }

    #[inline]
    fn shard_idx(&self, key: SizeType) -> usize {
        (key.unsigned_abs() as usize) % self.shards.len()
    }

    fn get(&self, key: SizeType) -> Option<Vec<u8>> {
        self.shards[self.shard_idx(key)].lock().get(key)
    }

    fn put(&self, key: SizeType, value: &[u8]) {
        self.shards[self.shard_idx(key)].lock().put(key, value);
    }

    fn remove(&self, key: SizeType) {
        self.shards[self.shard_idx(key)].lock().remove(key);
    }

    fn merge_cached(&self, key: SizeType, append: &[u8]) {
        self.shards[self.shard_idx(key)]
            .lock()
            .merge_cached(key, append);
    }

    fn stats(&self) -> CacheStats {
        let mut out = CacheStats::default();
        for shard in &self.shards {
            let g = shard.lock();
            out.queries += g.queries;
            out.query_hits += g.query_hits;
            out.puts += g.puts;
            out.evictions += g.evictions;
        }
        out
    }

    fn memory_usage(&self) -> usize {
        self.shards.iter().map(|s| s.lock().size_bytes).sum()
    }
}

/// Page-aligned 4096-byte free-block allocator and positioned disk I/O controller
/// matching `SPTAG::SPANN::FileIO::BlockController`.
struct BlockController {
    file_path: PathBuf,
    file: File,
    #[allow(dead_code)]
    direct_io: bool,
    #[cfg(target_os = "linux")]
    aio_pool: Option<linux_direct_aio::AioContextPool>,
    #[cfg(target_os = "linux")]
    direct_scratch_pool: SegQueue<Vec<AlignedPage>>,
    free_blocks: SegQueue<AddressType>,
    reserved_blocks: SegQueue<AddressType>,
    free_count: AtomicI64,
    reserved_count: AtomicI64,
    available_flags: Mutex<Vec<bool>>,
    total_allocated_blocks: AtomicI64,
    growth_threshold: f32,
    growth_blocks: AddressType,
    max_blocks: AddressType,
    disable_checkpoint: bool,
    expand_lock: Mutex<()>,
    read_blocks_submitted: AtomicU64,
    write_blocks_submitted: AtomicU64,
}

impl BlockController {
    fn open(opt: &FileIOOptions, mapping_stem: &str) -> SptagResult<Self> {
        fs::create_dir_all(&opt.index_directory).map_err(|_| ErrorCode::FailedCreateFile)?;
        let postings_path = opt
            .index_directory
            .join(format!("{mapping_stem}_postings"));

        #[allow(unused_mut)]
        let mut direct_io = false;
        let file = {
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::fs::OpenOptionsExt;
                // Match C++ `AsyncFileReader.h:638`: open `_postings` with `O_DIRECT` on Linux,
                // falling back gracefully only if the underlying filesystem (e.g. tmpfs) rejects `O_DIRECT`.
                match OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(&postings_path)
                {
                    Ok(f) => {
                        direct_io = true;
                        f
                    }
                    Err(_) => OpenOptions::new()
                        .read(true)
                        .write(true)
                        .create(true)
                        .open(&postings_path)
                        .map_err(|_| ErrorCode::FailedCreateFile)?,
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .open(&postings_path)
                    .map_err(|_| ErrorCode::FailedCreateFile)?
            }
        };

        #[cfg(target_os = "linux")]
        let aio_pool = if direct_io {
            let bs = opt.spdk_batch_size.max(1);
            let desired_ctx = opt.aio_context_count.max(64);
            let read_proc_usize = |p: &str| -> Option<usize> {
                std::fs::read_to_string(p).ok()?.trim().parse::<usize>().ok()
            };
            let aio_avail = match (
                read_proc_usize("/proc/sys/fs/aio-max-nr"),
                read_proc_usize("/proc/sys/fs/aio-nr"),
            ) {
                (Some(mx), Some(cur)) => mx.saturating_sub(cur),
                _ => 65_536,
            };
            // Linux io_setup(N) reserves N slots out of fs.aio-max-nr (65536 default).
            // Always keep max_ev >= 512 so 64-posting x 4-page multi_get batches (>256 pages)
            // submit in a single io_submit without sequential chunk barriers.
            let (target_ctx, max_ev) = if aio_avail >= desired_ctx.saturating_mul(1024) {
                (desired_ctx, bs.max(1024))
            } else {
                let ev = bs.max(512);
                let budget = aio_avail.saturating_sub(2_048);
                let ctx_cap = (budget / ev).clamp(16, 64);
                (desired_ctx.min(ctx_cap).max(16), ev)
            };
            linux_direct_aio::AioContextPool::new(target_ctx, max_ev, bs)
                .or_else(|| {
                    let fallback = target_ctx.min(32).max(1);
                    (fallback < target_ctx)
                        .then(|| linux_direct_aio::AioContextPool::new(fallback, bs.max(256), bs))
                        .flatten()
                })
                .or_else(|| linux_direct_aio::AioContextPool::new(8.min(target_ctx), bs.max(128), bs))
        } else {
            None
        };

        let blockpool_prefix = if opt.recovery {
            let recover_dir = opt
                .persistent_buffer_path
                .as_ref()
                .ok_or(ErrorCode::FailedOpenFile)?;
            recover_dir.join(format!("{mapping_stem}_postings"))
        } else {
            postings_path.clone()
        };

        let controller = Self {
            file_path: postings_path,
            file,
            direct_io,
            #[cfg(target_os = "linux")]
            aio_pool,
            #[cfg(target_os = "linux")]
            direct_scratch_pool: SegQueue::new(),
            free_blocks: SegQueue::new(),
            reserved_blocks: SegQueue::new(),
            free_count: AtomicI64::new(0),
            reserved_count: AtomicI64::new(0),
            available_flags: Mutex::new(Vec::new()),
            total_allocated_blocks: AtomicI64::new(0),
            growth_threshold: opt.growth_threshold,
            growth_blocks: opt.growth_blocks.max(1),
            max_blocks: opt.max_blocks.max(opt.start_blocks.max(1)),
            disable_checkpoint: opt.disable_checkpoint,
            expand_lock: Mutex::new(()),
            read_blocks_submitted: AtomicU64::new(0),
            write_blocks_submitted: AtomicU64::new(0),
        };

        controller.load_block_pool(&blockpool_prefix, opt.start_blocks.max(1), !opt.recovery)?;
        Ok(controller)
    }

    fn load_block_pool(
        &self,
        prefix: &Path,
        start_num_blocks: AddressType,
        allow_init: bool,
    ) -> SptagResult<()> {
        let mut os = prefix.as_os_str().to_os_string();
        os.push("_blockpool");
        let blockpool_path = PathBuf::from(os);

        if allow_init && !blockpool_path.exists() {
            let required_bytes = (start_num_blocks as u64) * (PAGE_SIZE as u64);
            let cur_len = self.file.metadata()?.len();
            if cur_len < required_bytes {
                self.file.set_len(required_bytes)?;
            }

            let mut flags = self.available_flags.lock();
            *flags = vec![true; start_num_blocks as usize];
            for i in 0..start_num_blocks {
                self.free_blocks.push(i);
            }
            self.free_count.store(start_num_blocks, Ordering::SeqCst);
            self.total_allocated_blocks
                .store(start_num_blocks, Ordering::SeqCst);
            return Ok(());
        }

        let bp_file = File::open(&blockpool_path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(bp_file);
        let free_blocks = reader.read_i64::<LittleEndian>()?;
        let total_allocated = reader.read_i64::<LittleEndian>()?;
        if free_blocks < 0 || total_allocated < 0 || free_blocks > total_allocated {
            return Err(ErrorCode::Fail);
        }

        let required_bytes = (total_allocated as u64) * (PAGE_SIZE as u64);
        let cur_len = self.file.metadata()?.len();
        if cur_len < required_bytes {
            self.file.set_len(required_bytes)?;
        }

        let mut flags = vec![false; total_allocated as usize];
        let mut loaded_free: AddressType = 0;
        for _ in 0..free_blocks {
            let addr = reader.read_i64::<LittleEndian>()?;
            if addr < 0 || (addr as usize) >= flags.len() {
                return Err(ErrorCode::BlockIDError);
            }
            if !flags[addr as usize] {
                flags[addr as usize] = true;
                self.free_blocks.push(addr);
                loaded_free += 1;
            }
        }

        *self.available_flags.lock() = flags;
        self.free_count.store(loaded_free, Ordering::SeqCst);
        self.total_allocated_blocks
            .store(total_allocated, Ordering::SeqCst);
        Ok(())
    }

    #[inline]
    fn remain_blocks(&self) -> AddressType {
        self.free_count.load(Ordering::Acquire).max(0)
    }

    #[inline]
    fn reserve_blocks(&self) -> AddressType {
        self.reserved_count.load(Ordering::Acquire).max(0)
    }

    #[inline]
    fn total_blocks(&self) -> AddressType {
        self.total_allocated_blocks.load(Ordering::Acquire)
    }

    fn needs_expansion(&self, needed: usize) -> bool {
        let avail = self.remain_blocks();
        let total = self.total_blocks();
        if avail < needed as AddressType {
            return true;
        }
        if total == 0 {
            return true;
        }
        (avail as f32) / (total as f32) < self.growth_threshold
    }

    fn expand_file_locked(&self, blocks_to_add: AddressType) -> SptagResult<()> {
        let current_total = self.total_allocated_blocks.load(Ordering::SeqCst);
        let allowed = blocks_to_add.min(self.max_blocks - current_total);
        if allowed <= 0 {
            return Ok(());
        }
        let new_total = current_total + allowed;
        self.file
            .set_len((new_total as u64) * (PAGE_SIZE as u64))?;

        {
            let mut flags = self.available_flags.lock();
            flags.resize(new_total as usize, true);
        }
        for i in 0..allowed {
            self.free_blocks.push(current_total + i);
        }
        self.free_count.fetch_add(allowed, Ordering::SeqCst);
        self.total_allocated_blocks
            .store(new_total, Ordering::SeqCst);
        Ok(())
    }

    fn get_blocks(&self, count: usize) -> SptagResult<Vec<AddressType>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if self.needs_expansion(count) {
            let _eg = self.expand_lock.lock();
            if self.needs_expansion(count) {
                let cur = self.total_allocated_blocks.load(Ordering::SeqCst);
                if cur < self.max_blocks {
                    let grow_by = self.growth_blocks.max(count as AddressType);
                    self.expand_file_locked(grow_by)?;
                }
            }
        }

        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let mut popped = None;
            for _ in 0..3 {
                if let Some(addr) = self.free_blocks.pop() {
                    popped = Some(addr);
                    break;
                }
            }
            if popped.is_none() {
                // Attempt one more locked expansion if racing consumers drained free_blocks.
                let _eg = self.expand_lock.lock();
                if self.total_allocated_blocks.load(Ordering::SeqCst) < self.max_blocks {
                    let _ = self.expand_file_locked(self.growth_blocks.max(count as AddressType));
                    popped = self.free_blocks.pop();
                }
            }
            match popped {
                Some(addr) => {
                    self.free_count.fetch_sub(1, Ordering::SeqCst);
                    {
                        let mut flags = self.available_flags.lock();
                        if (addr as usize) < flags.len() {
                            flags[addr as usize] = false;
                        }
                    }
                    out.push(addr);
                }
                None => {
                    // Roll back partially popped blocks.
                    {
                        let mut flags = self.available_flags.lock();
                        for &b in &out {
                            if (b as usize) < flags.len() {
                                flags[b as usize] = true;
                            }
                        }
                    }
                    for b in out {
                        self.free_blocks.push(b);
                        self.free_count.fetch_add(1, Ordering::SeqCst);
                    }
                    return Err(ErrorCode::DiskIOFail);
                }
            }
        }
        Ok(out)
    }

    fn release_blocks(&self, blocks: &[AddressType]) {
        if blocks.is_empty() {
            return;
        }
        let mut to_release = Vec::with_capacity(blocks.len());
        {
            let mut flags = self.available_flags.lock();
            for &addr in blocks {
                if addr >= 0 && (addr as usize) < flags.len() && !flags[addr as usize] {
                    flags[addr as usize] = true;
                    to_release.push(addr);
                }
            }
        }
        for addr in to_release {
            if self.disable_checkpoint {
                self.free_blocks.push(addr);
                self.free_count.fetch_add(1, Ordering::SeqCst);
            } else {
                self.reserved_blocks.push(addr);
                self.reserved_count.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn rent_aligned_pages(&self, min_pages: usize) -> Vec<AlignedPage> {
        let mut pages = self.direct_scratch_pool.pop().unwrap_or_default();
        if pages.len() < min_pages {
            pages.resize(min_pages, AlignedPage::default());
        }
        pages
    }

    #[cfg(target_os = "linux")]
    fn return_aligned_pages(&self, pages: Vec<AlignedPage>) {
        if self.direct_scratch_pool.len() < 256 {
            self.direct_scratch_pool.push(pages);
        }
    }

    fn read_blocks(&self, blocks: &[AddressType], total_size: usize) -> SptagResult<Vec<u8>> {
        if total_size == 0 {
            return Ok(Vec::new());
        }
        let expected_blocks = total_size.div_ceil(PAGE_SIZE);
        if blocks.len() < expected_blocks {
            return Err(ErrorCode::BlockIDError);
        }

        #[cfg(target_os = "linux")]
        if self.direct_io {
            use std::os::unix::io::AsRawFd;
            let mut aligned = self.rent_aligned_pages(expected_blocks);
            if let Some(ref pool) = self.aio_pool {
                let fd = self.file.as_raw_fd() as u32;
                let mut cbs = Vec::with_capacity(expected_blocks);
                for (i, &blk) in blocks[..expected_blocks].iter().enumerate() {
                    if blk < 0 {
                        self.return_aligned_pages(aligned);
                        return Err(ErrorCode::BlockIDError);
                    }
                    cbs.push(linux_direct_aio::IoCb {
                        aio_data: i as u64,
                        aio_key: 0,
                        aio_rw_flags: 0,
                        aio_lio_opcode: linux_direct_aio::IOCB_CMD_PREAD,
                        aio_reqprio: 0,
                        aio_fildes: fd,
                        aio_buf: aligned[i].0.as_mut_ptr() as u64,
                        aio_nbytes: PAGE_SIZE as u64,
                        aio_offset: blk * (PAGE_SIZE as i64),
                        aio_reserved2: 0,
                        aio_flags: 0,
                        aio_resfd: 0,
                    });
                }
                if let Err(e) = pool.submit_batch(&mut cbs, false) {
                    self.return_aligned_pages(aligned);
                    return Err(ErrorCode::from(e));
                }
            } else {
                for (i, &blk) in blocks[..expected_blocks].iter().enumerate() {
                    if blk < 0 {
                        self.return_aligned_pages(aligned);
                        return Err(ErrorCode::BlockIDError);
                    }
                    let disk_offset = (blk as u64) * (PAGE_SIZE as u64);
                    if let Err(e) = read_exact_at(&self.file, &mut aligned[i].0, disk_offset) {
                        self.return_aligned_pages(aligned);
                        return Err(ErrorCode::from(e));
                    }
                }
            }

            let mut out = vec![0u8; total_size];
            let mut offset = 0usize;
            for i in 0..expected_blocks {
                let chunk_len = (total_size - offset).min(PAGE_SIZE);
                out[offset..offset + chunk_len].copy_from_slice(&aligned[i].0[..chunk_len]);
                offset += chunk_len;
            }
            self.return_aligned_pages(aligned);
            self.read_blocks_submitted
                .fetch_add(expected_blocks as u64, Ordering::Relaxed);
            return Ok(out);
        }

        let mut out = vec![0u8; total_size];
        let mut offset = 0usize;
        for &blk in &blocks[..expected_blocks] {
            if blk < 0 {
                return Err(ErrorCode::BlockIDError);
            }
            let chunk_len = (total_size - offset).min(PAGE_SIZE);
            let disk_offset = (blk as u64) * (PAGE_SIZE as u64);
            read_exact_at(&self.file, &mut out[offset..offset + chunk_len], disk_offset)?;
            offset += chunk_len;
        }
        self.read_blocks_submitted
            .fetch_add(expected_blocks as u64, Ordering::Relaxed);
        Ok(out)
    }

    fn write_blocks(&self, blocks: &[AddressType], data: &[u8]) -> SptagResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let expected_blocks = data.len().div_ceil(PAGE_SIZE);
        if blocks.len() < expected_blocks {
            return Err(ErrorCode::BlockIDError);
        }

        #[cfg(target_os = "linux")]
        if self.direct_io {
            use std::os::unix::io::AsRawFd;
            let mut aligned = self.rent_aligned_pages(expected_blocks);
            let mut offset = 0usize;
            for i in 0..expected_blocks {
                let chunk_len = (data.len() - offset).min(PAGE_SIZE);
                aligned[i].0[..chunk_len].copy_from_slice(&data[offset..offset + chunk_len]);
                if chunk_len < PAGE_SIZE {
                    aligned[i].0[chunk_len..].fill(0);
                }
                offset += chunk_len;
            }

            if let Some(ref pool) = self.aio_pool {
                let fd = self.file.as_raw_fd() as u32;
                let mut cbs = Vec::with_capacity(expected_blocks);
                for (i, &blk) in blocks[..expected_blocks].iter().enumerate() {
                    if blk < 0 {
                        self.return_aligned_pages(aligned);
                        return Err(ErrorCode::BlockIDError);
                    }
                    cbs.push(linux_direct_aio::IoCb {
                        aio_data: i as u64,
                        aio_key: 0,
                        aio_rw_flags: 0,
                        aio_lio_opcode: linux_direct_aio::IOCB_CMD_PWRITE,
                        aio_reqprio: 0,
                        aio_fildes: fd,
                        aio_buf: aligned[i].0.as_ptr() as u64,
                        aio_nbytes: PAGE_SIZE as u64,
                        aio_offset: blk * (PAGE_SIZE as i64),
                        aio_reserved2: 0,
                        aio_flags: 0,
                        aio_resfd: 0,
                    });
                }
                if let Err(e) = pool.submit_batch(&mut cbs, true) {
                    self.return_aligned_pages(aligned);
                    return Err(ErrorCode::from(e));
                }
            } else {
                for (i, &blk) in blocks[..expected_blocks].iter().enumerate() {
                    if blk < 0 {
                        self.return_aligned_pages(aligned);
                        return Err(ErrorCode::BlockIDError);
                    }
                    let disk_offset = (blk as u64) * (PAGE_SIZE as u64);
                    if let Err(e) = write_all_at(&self.file, &aligned[i].0, disk_offset) {
                        self.return_aligned_pages(aligned);
                        return Err(ErrorCode::from(e));
                    }
                }
            }

            self.return_aligned_pages(aligned);
            self.write_blocks_submitted
                .fetch_add(expected_blocks as u64, Ordering::Relaxed);
            return Ok(());
        }

        let mut offset = 0usize;
        let mut page_buf = [0u8; PAGE_SIZE];
        for &blk in &blocks[..expected_blocks] {
            if blk < 0 {
                return Err(ErrorCode::BlockIDError);
            }
            let chunk_len = (data.len() - offset).min(PAGE_SIZE);
            let disk_offset = (blk as u64) * (PAGE_SIZE as u64);
            if chunk_len == PAGE_SIZE {
                write_all_at(&self.file, &data[offset..offset + PAGE_SIZE], disk_offset)?;
            } else {
                page_buf[..chunk_len].copy_from_slice(&data[offset..offset + chunk_len]);
                page_buf[chunk_len..].fill(0);
                write_all_at(&self.file, &page_buf[..chunk_len], disk_offset)?;
            }
            offset += chunk_len;
        }
        self.write_blocks_submitted
            .fetch_add(expected_blocks as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Saves the free-block pool to `<prefix>_blockpool` using the exact C++ layout:
    /// `[free_blocks: i64][total_blocks: i64][addr_0: i64 ... addr_{free-1}: i64]`,
    /// after returning reserved copy-on-write blocks back to the free pool.
    fn checkpoint(&self, prefix: &Path) -> SptagResult<()> {
        let _eg = self.expand_lock.lock();
        self.file.sync_data()?;

        while let Some(addr) = self.reserved_blocks.pop() {
            self.reserved_count.fetch_sub(1, Ordering::SeqCst);
            self.free_blocks.push(addr);
            self.free_count.fetch_add(1, Ordering::SeqCst);
        }

        // Snapshot free blocks from available_flags so we don't drain live free_blocks.
        let total_blocks = self.total_allocated_blocks.load(Ordering::SeqCst);
        let free_snapshot: Vec<AddressType> = {
            let flags = self.available_flags.lock();
            flags
                .iter()
                .enumerate()
                .filter_map(|(idx, &is_free)| if is_free { Some(idx as AddressType) } else { None })
                .collect()
        };

        let mut os = prefix.as_os_str().to_os_string();
        os.push("_blockpool");
        let blockpool_path = PathBuf::from(os);
        if let Some(parent) = blockpool_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
            }
        }

        let bp_file = File::create(&blockpool_path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(bp_file);
        writer.write_i64::<LittleEndian>(free_snapshot.len() as i64)?;
        writer.write_i64::<LittleEndian>(total_blocks)?;
        for addr in free_snapshot {
            writer.write_i64::<LittleEndian>(addr)?;
        }
        writer.flush()?;
        Ok(())
    }

    fn shut_down(&self) -> SptagResult<()> {
        self.checkpoint(&self.file_path)
    }
}

#[derive(Clone, Debug)]
struct PostingMapping {
    stored_size: usize,
    checksum: u32,
    blocks: Vec<AddressType>,
}

struct ScanState {
    keys: Vec<SizeType>,
    idx: usize,
}

/// Page-based local SSD/disk `KeyValueIO` backend ported from `SPTAG::SPANN::FileIO`
/// (`ExtraFileController.h/.cpp`), with 4096-byte page allocation, copy-on-write
/// checkpointing & recovery, CRC32 checksum verification, optional sharded LRU cache,
/// and optional zstd compression (with or without dictionary).
pub struct FileIO {
    mapping_path: PathBuf,
    mapping_name: String,
    block_limit: RwLock<usize>,
    mapping: DashMap<SizeType, PostingMapping>,
    key_locks: FineGrainedRWLock,
    block_controller: BlockController,
    cache: Option<ShardedLruCache>,
    enable_checksum: bool,
    checksum_in_multiget: bool,
    enable_compression: bool,
    use_dict: bool,
    compressor: Option<Arc<Compressor>>,
    scan_state: Mutex<ScanState>,
    shutdown_called: AtomicBool,
}

impl FileIO {
    pub fn open(opt: FileIOOptions) -> SptagResult<Self> {
        fs::create_dir_all(&opt.index_directory).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mapping_name = format!("{}_{}", opt.mapping_file, opt.layer);
        let mapping_path = opt.index_directory.join(&mapping_name);

        let initial_block_limit = opt
            .posting_page_limit
            .max(opt.search_posting_page_limit)
            + opt.buffer_length
            + 1;

        let cache = if opt.cache_capacity_bytes > 0 {
            Some(ShardedLruCache::new(
                opt.cache_shards,
                opt.cache_capacity_bytes,
                initial_block_limit.saturating_sub(1),
            ))
        } else {
            None
        };

        let compressor = if opt.enable_compression {
            Some(
                opt.compressor
                    .clone()
                    .unwrap_or_else(|| Arc::new(Compressor::default())),
            )
        } else {
            opt.compressor.clone()
        };

        let block_controller = BlockController::open(&opt, &mapping_name)?;

        let file_io = Self {
            mapping_path: mapping_path.clone(),
            mapping_name: mapping_name.clone(),
            block_limit: RwLock::new(initial_block_limit.max(2)),
            mapping: DashMap::new(),
            key_locks: FineGrainedRWLock::new(),
            block_controller,
            cache,
            enable_checksum: opt.enable_checksum,
            checksum_in_multiget: opt.checksum_in_multiget,
            enable_compression: opt.enable_compression,
            use_dict: opt.use_dict,
            compressor,
            scan_state: Mutex::new(ScanState {
                keys: Vec::new(),
                idx: 0,
            }),
            shutdown_called: AtomicBool::new(false),
        };

        if opt.recovery {
            let recover_dir = opt
                .persistent_buffer_path
                .as_ref()
                .ok_or(ErrorCode::FailedOpenFile)?;
            let recover_mapping = recover_dir.join(&mapping_name);
            if !recover_mapping.exists() {
                return Err(ErrorCode::FailedOpenFile);
            }
            file_io.load_mapping(&recover_mapping)?;
        } else if mapping_path.exists() {
            file_io.load_mapping(&mapping_path)?;
        }

        Ok(file_io)
    }

    #[inline]
    fn check_available(&self) -> SptagResult<()> {
        if self.shutdown_called.load(Ordering::Acquire) {
            Err(ErrorCode::EmptyDiskIO)
        } else {
            Ok(())
        }
    }

    #[inline]
    fn max_blocks_per_posting(&self) -> usize {
        self.block_limit.read().saturating_sub(1)
    }

    #[inline]
    fn calc_checksum(&self, data: &[u8]) -> u32 {
        crc32fast::hash(data)
    }

    #[inline]
    fn append_checksum(&self, prev: u32, appended: &[u8]) -> u32 {
        let mut hasher = crc32fast::Hasher::new_with_initial(prev);
        hasher.update(appended);
        hasher.finalize()
    }

    #[inline]
    fn validate_checksum(&self, data: &[u8], expected: u32) -> bool {
        if !self.enable_checksum {
            return true;
        }
        crc32fast::hash(data) == expected
    }

    fn encode_payload(&self, logical: &[u8]) -> SptagResult<Vec<u8>> {
        if !self.enable_compression {
            return Ok(logical.to_vec());
        }
        let comp = self.compressor.as_ref().ok_or(ErrorCode::Fail)?;
        let compressed = comp.compress(logical, self.use_dict)?;
        let raw_len = u32::try_from(logical.len()).map_err(|_| ErrorCode::PostingOverFlow)?;
        let mut framed = Vec::with_capacity(4 + compressed.len());
        framed.extend_from_slice(&raw_len.to_le_bytes());
        framed.extend_from_slice(&compressed);
        Ok(framed)
    }

    fn decode_payload(&self, stored: &[u8]) -> SptagResult<Vec<u8>> {
        if !self.enable_compression {
            return Ok(stored.to_vec());
        }
        if stored.len() < 4 {
            return Err(ErrorCode::PostingSizeError);
        }
        let raw_len = u32::from_le_bytes([stored[0], stored[1], stored[2], stored[3]]) as usize;
        let comp = self.compressor.as_ref().ok_or(ErrorCode::Fail)?;
        comp.decompress(&stored[4..], raw_len, self.use_dict)
    }

    fn read_unlocked(&self, key: SizeType, use_cache: bool) -> SptagResult<Option<Vec<u8>>> {
        if use_cache {
            if let Some(cache) = &self.cache {
                if let Some(hit) = cache.get(key) {
                    return Ok(Some(hit));
                }
            }
        }

        let Some(entry) = self.mapping.get(&key).map(|e| e.value().clone()) else {
            return Ok(None);
        };

        let stored = self
            .block_controller
            .read_blocks(&entry.blocks, entry.stored_size)?;
        if !self.validate_checksum(&stored, entry.checksum) {
            return Err(ErrorCode::PostingChecksumError);
        }
        let logical = self.decode_payload(&stored)?;

        if use_cache {
            if let Some(cache) = &self.cache {
                cache.put(key, &logical);
            }
        }
        Ok(Some(logical))
    }

    fn put_unlocked(&self, key: SizeType, value: &[u8]) -> SptagResult<()> {
        let stored_vec;
        let stored: &[u8] = if self.enable_compression {
            stored_vec = self.encode_payload(value)?;
            &stored_vec
        } else {
            value
        };

        let blocks_needed = stored.len().div_ceil(PAGE_SIZE);
        if blocks_needed > self.max_blocks_per_posting() {
            return Err(ErrorCode::PostingOverFlow);
        }

        let new_blocks = self.block_controller.get_blocks(blocks_needed)?;
        if let Err(err) = self.block_controller.write_blocks(&new_blocks, stored) {
            self.block_controller.release_blocks(&new_blocks);
            return Err(err);
        }

        let checksum = self.calc_checksum(stored);
        let new_entry = PostingMapping {
            stored_size: stored.len(),
            checksum,
            blocks: new_blocks,
        };

        if let Some(old_entry) = self.mapping.insert(key, new_entry) {
            self.block_controller.release_blocks(&old_entry.blocks);
        }

        if let Some(cache) = &self.cache {
            cache.put(key, value);
        }
        Ok(())
    }

    /// Saves the posting-to-block mapping in the exact C++ binary layout:
    /// `[CR: SizeType][CC: SizeType]` followed by `CR` rows of
    /// `[key: i64][meta: i64][blk_1: i64 ... blk_{block_limit-1}: i64]`.
    pub fn save_mapping(&self, path: &Path) -> SptagResult<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|_| ErrorCode::FailedCreateFile)?;
            }
        }

        let block_limit = *self.block_limit.read();
        let addr_slots = block_limit.saturating_sub(1);

        let mut snapshot: Vec<(SizeType, PostingMapping)> = self
            .mapping
            .iter()
            .map(|it| (*it.key(), it.value().clone()))
            .collect();
        snapshot.sort_unstable_by_key(|&(k, _)| k);

        let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);

        let cr = snapshot.len() as SizeType;
        let cc = (block_limit + 1) as SizeType;
        write_size_type(&mut writer, cr)?;
        write_size_type(&mut writer, cc)?;

        for (key, entry) in snapshot {
            writer.write_i64::<LittleEndian>(key as AddressType)?;
            let meta = ((entry.stored_size as u64 & 0xffff_ffff)
                | ((entry.checksum as u64) << 32)) as i64;
            writer.write_i64::<LittleEndian>(meta)?;
            for i in 0..addr_slots {
                let blk = entry.blocks.get(i).copied().unwrap_or(-1);
                writer.write_i64::<LittleEndian>(blk)?;
            }
        }
        writer.flush()?;

        if self.enable_compression && self.use_dict {
            if let Some(comp) = &self.compressor {
                let dict = comp.get_dict_buffer();
                if !dict.is_empty() {
                    let mut dict_os = path.as_os_str().to_os_string();
                    dict_os.push("_dict");
                    fs::write(PathBuf::from(dict_os), &dict)
                        .map_err(|_| ErrorCode::FailedCreateFile)?;
                }
            }
        }
        Ok(())
    }

    pub fn load_mapping(&self, path: &Path) -> SptagResult<()> {
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);

        let cr = read_size_type(&mut reader)?;
        let mycols = read_size_type(&mut reader)?;
        if cr < 0 || mycols < 2 {
            return Err(ErrorCode::Fail);
        }

        let saved_block_limit = (mycols as usize) - 1;
        let saved_addr_slots = saved_block_limit - 1;
        {
            let mut bl = self.block_limit.write();
            if saved_block_limit > *bl {
                *bl = saved_block_limit;
            }
        }

        self.mapping.clear();
        for _ in 0..(cr as usize) {
            let key = reader.read_i64::<LittleEndian>()? as SizeType;
            let meta = reader.read_i64::<LittleEndian>()?;
            let mut raw_blocks = vec![0i64; saved_addr_slots];
            for slot in &mut raw_blocks {
                *slot = reader.read_i64::<LittleEndian>()?;
            }

            let size_i32 = (meta & 0xffff_ffff) as i32;
            if size_i32 < 0 {
                continue;
            }
            let stored_size = size_i32 as usize;
            let checksum = ((meta as u64) >> 32) as u32;
            let num_blocks = stored_size.div_ceil(PAGE_SIZE);
            if num_blocks > raw_blocks.len() {
                return Err(ErrorCode::PostingSizeError);
            }
            self.mapping.insert(
                key,
                PostingMapping {
                    stored_size,
                    checksum,
                    blocks: raw_blocks[..num_blocks].to_vec(),
                },
            );
        }

        if self.enable_compression && self.use_dict {
            if let Some(comp) = &self.compressor {
                if !comp.has_dict() {
                    let mut dict_os = path.as_os_str().to_os_string();
                    dict_os.push("_dict");
                    let dict_path = PathBuf::from(dict_os);
                    if dict_path.exists() {
                        let dict_bytes =
                            fs::read(dict_path).map_err(|_| ErrorCode::FailedOpenFile)?;
                        comp.set_dict_buffer(&dict_bytes)?;
                    }
                }
            }
        }

        Ok(())
    }

    /// Validates that every block referenced by `key` is within `[0, total_blocks)` and
    /// optionally marks `visited` to detect double-used blocks (`FileIO::Check`).
    pub fn check(&self, key: SizeType, visited: Option<&mut [u8]>) -> SptagResult<()> {
        let lock = self.key_locks.get(key);
        let _rg = lock.read();
        let Some(entry) = self.mapping.get(&key) else {
            return Err(ErrorCode::KeyOverFlow);
        };
        let total = self.block_controller.total_blocks();
        let mut visited = visited;
        for &blk in &entry.blocks {
            if blk < 0 || blk >= total {
                return Err(ErrorCode::BlockIDError);
            }
            if let Some(v) = visited.as_deref_mut() {
                let idx = blk as usize;
                if idx < v.len() {
                    if v[idx] > 0 {
                        return Err(ErrorCode::BlockIDError);
                    }
                    v[idx] = 1;
                }
            }
        }
        Ok(())
    }

    pub fn remain_blocks(&self) -> i64 {
        self.block_controller.remain_blocks()
    }

    pub fn reserve_blocks(&self) -> i64 {
        self.block_controller.reserve_blocks()
    }

    pub fn cache_stats(&self) -> Option<CacheStats> {
        self.cache.as_ref().map(|c| c.stats())
    }

    pub fn approximate_memory_usage(&self) -> i64 {
        let bl = *self.block_limit.read();
        let mapping_bytes = self.mapping.len() * bl * std::mem::size_of::<AddressType>();
        let cache_bytes = self.cache.as_ref().map_or(0, |c| c.memory_usage());
        (mapping_bytes + cache_bytes) as i64
    }

    /// Simulates an abrupt shutdown without writing updated mapping/blockpool metadata on drop.
    pub fn abort_without_saving(&self) {
        self.shutdown_called.store(true, Ordering::Release);
    }
}

impl Drop for FileIO {
    fn drop(&mut self) {
        self.shut_down();
    }
}

impl KeyValueIO for FileIO {
    fn shut_down(&self) {
        if self.shutdown_called.swap(true, Ordering::AcqRel) {
            return;
        }
        let _ = self.save_mapping(&self.mapping_path);
        let _ = self.block_controller.shut_down();
    }

    fn get_str(&self, key: &str, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        let parsed: SizeType = key.parse().map_err(|_| ErrorCode::FailedParseValue)?;
        self.get(parsed, timeout)
    }

    fn get(&self, key: SizeType, _timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        self.check_available()?;
        let lock = self.key_locks.get(key);
        let _rg = lock.read();
        self.read_unlocked(key, true)
    }

    fn multi_get(&self, keys: &[SizeType], timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> {
        self.check_available()?;
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut buffers: Vec<Vec<u8>> = Vec::with_capacity(keys.len());
        buffers.resize_with(keys.len(), Vec::new);
        let mut lengths: Vec<Option<usize>> = Vec::with_capacity(keys.len());
        self.multi_get_into(keys, &mut buffers, &mut lengths, timeout)?;
        let mut results = Vec::with_capacity(keys.len());
        for (buf, len_opt) in buffers.into_iter().zip(lengths.into_iter()) {
            match len_opt {
                Some(n) => {
                    let mut b = buf;
                    b.truncate(n);
                    results.push(Some(b));
                }
                None => results.push(None),
            }
        }
        Ok(results)
    }

    fn multi_get_into(
        &self,
        keys: &[SizeType],
        buffers: &mut [Vec<u8>],
        lengths: &mut Vec<Option<usize>>,
        _timeout: Duration,
    ) -> SptagResult<()> {
        self.check_available()?;
        lengths.clear();
        if keys.is_empty() {
            return Ok(());
        }
        lengths.resize(keys.len(), None);

        #[cfg(target_os = "linux")]
        if self.block_controller.direct_io && !self.enable_compression {
            use std::os::unix::io::AsRawFd;
            struct PendingPosting {
                key_idx: usize,
                key: SizeType,
                stored_size: usize,
                checksum: u32,
                first_page: usize,
                num_pages: usize,
            }

            let mut pending: Vec<PendingPosting> = Vec::with_capacity(keys.len());
            let mut all_blocks: Vec<AddressType> = Vec::with_capacity(keys.len() * 4);

            for (i, &key) in keys.iter().enumerate() {
                if let Some(cache) = &self.cache {
                    if let Some(hit) = cache.get(key) {
                        let n = hit.len();
                        if i < buffers.len() {
                            if buffers[i].len() < n {
                                buffers[i].resize(n, 0);
                            }
                            buffers[i][..n].copy_from_slice(&hit);
                        }
                        lengths[i] = Some(n);
                        continue;
                    }
                }

                // Short scoped read guard per key to snapshot `PostingMapping` metadata safely.
                let entry_opt = {
                    let _rg = self.key_locks.read(key);
                    self.mapping.get(&key).map(|e| e.value().clone())
                };
                let Some(entry) = entry_opt else {
                    continue;
                };
                if entry.stored_size == 0 {
                    lengths[i] = Some(0);
                    continue;
                }
                let expected_blocks = entry.stored_size.div_ceil(PAGE_SIZE);
                if entry.blocks.len() < expected_blocks {
                    return Err(ErrorCode::BlockIDError);
                }
                let first_page = all_blocks.len();
                all_blocks.extend_from_slice(&entry.blocks[..expected_blocks]);
                pending.push(PendingPosting {
                    key_idx: i,
                    key,
                    stored_size: entry.stored_size,
                    checksum: entry.checksum,
                    first_page,
                    num_pages: expected_blocks,
                });
            }

            if !pending.is_empty() {
                let total_pages = all_blocks.len();
                let mut aligned = self.block_controller.rent_aligned_pages(total_pages);
                if let Some(ref pool) = self.block_controller.aio_pool {
                    let fd = self.block_controller.file.as_raw_fd() as u32;
                    let mut cbs = Vec::with_capacity(total_pages);
                    for (pi, &blk) in all_blocks.iter().enumerate() {
                        if blk < 0 {
                            self.block_controller.return_aligned_pages(aligned);
                            return Err(ErrorCode::BlockIDError);
                        }
                        cbs.push(linux_direct_aio::IoCb {
                            aio_data: pi as u64,
                            aio_key: 0,
                            aio_rw_flags: 0,
                            aio_lio_opcode: linux_direct_aio::IOCB_CMD_PREAD,
                            aio_reqprio: 0,
                            aio_fildes: fd,
                            aio_buf: aligned[pi].0.as_mut_ptr() as u64,
                            aio_nbytes: PAGE_SIZE as u64,
                            aio_offset: blk * (PAGE_SIZE as i64),
                            aio_reserved2: 0,
                            aio_flags: 0,
                            aio_resfd: 0,
                        });
                    }
                    if let Err(e) = pool.submit_batch(&mut cbs, false) {
                        self.block_controller.return_aligned_pages(aligned);
                        return Err(ErrorCode::from(e));
                    }
                } else {
                    for (pi, &blk) in all_blocks.iter().enumerate() {
                        if blk < 0 {
                            self.block_controller.return_aligned_pages(aligned);
                            return Err(ErrorCode::BlockIDError);
                        }
                        let disk_offset = (blk as u64) * (PAGE_SIZE as u64);
                        if let Err(e) =
                            read_exact_at(&self.block_controller.file, &mut aligned[pi].0, disk_offset)
                        {
                            self.block_controller.return_aligned_pages(aligned);
                            return Err(ErrorCode::from(e));
                        }
                    }
                }

                self.block_controller
                    .read_blocks_submitted
                    .fetch_add(total_pages as u64, Ordering::Relaxed);

                for p in pending {
                    let dst_idx = p.key_idx;
                    if dst_idx < buffers.len() {
                        if buffers[dst_idx].len() < p.stored_size {
                            buffers[dst_idx].resize(p.stored_size, 0);
                        }
                        let mut off = 0usize;
                        for page_i in 0..p.num_pages {
                            let clen = (p.stored_size - off).min(PAGE_SIZE);
                            buffers[dst_idx][off..off + clen]
                                .copy_from_slice(&aligned[p.first_page + page_i].0[..clen]);
                            off += clen;
                        }
                        let slice = &buffers[dst_idx][..p.stored_size];
                        if self.checksum_in_multiget && !self.validate_checksum(slice, p.checksum) {
                            self.block_controller.return_aligned_pages(aligned);
                            return Err(ErrorCode::PostingChecksumError);
                        }
                        if let Some(cache) = &self.cache {
                            cache.put(p.key, slice);
                        }
                    }
                    lengths[dst_idx] = Some(p.stored_size);
                }

                self.block_controller.return_aligned_pages(aligned);
            }

            return Ok(());
        }

        for (i, &key) in keys.iter().enumerate() {
            let _rg = self.key_locks.read(key);
            if let Some(cache) = &self.cache {
                if let Some(hit) = cache.get(key) {
                    let n = hit.len();
                    if i < buffers.len() {
                        if buffers[i].len() < n {
                            buffers[i].resize(n, 0);
                        }
                        buffers[i][..n].copy_from_slice(&hit);
                    }
                    lengths[i] = Some(n);
                    continue;
                }
            }

            let Some(entry) = self.mapping.get(&key).map(|e| e.value().clone()) else {
                continue;
            };

            let stored = self
                .block_controller
                .read_blocks(&entry.blocks, entry.stored_size)?;
            if self.checksum_in_multiget && !self.validate_checksum(&stored, entry.checksum) {
                return Err(ErrorCode::PostingChecksumError);
            }
            let logical = self.decode_payload(&stored)?;
            if let Some(cache) = &self.cache {
                cache.put(key, &logical);
            }
            let n = logical.len();
            if i < buffers.len() {
                if buffers[i].len() < n {
                    buffers[i].resize(n, 0);
                }
                buffers[i][..n].copy_from_slice(&logical);
            }
            lengths[i] = Some(n);
        }

        Ok(())
    }

    fn multi_get_streaming(
        &self,
        keys: &[SizeType],
        buffers: &mut [Vec<u8>],
        lengths: &mut Vec<Option<usize>>,
        timeout: Duration,
        on_posting: &mut dyn FnMut(usize, &[u8]),
    ) -> SptagResult<f64> {
        self.check_available()?;
        #[cfg(target_os = "linux")]
        if self.block_controller.direct_io && !self.enable_compression && self.cache.is_none() {
            struct StreamPosting {
                key_idx: usize,
                stored_size: usize,
                checksum: u32,
                first_page: usize,
                num_pages: usize,
            }

            let use_streaming_harvest = keys.len() > 64;
            let t_prep = std::time::Instant::now();
            let mut pending: Vec<StreamPosting> = Vec::with_capacity(keys.len());
            let mut all_blocks: Vec<AddressType> =
                Vec::with_capacity(keys.len().saturating_mul(2));
            let mut page_to_posting: Vec<u32> = if use_streaming_harvest {
                Vec::with_capacity(keys.len().saturating_mul(2))
            } else {
                Vec::new()
            };
            let mut rem_pages: Vec<u16> = if use_streaming_harvest {
                Vec::with_capacity(keys.len())
            } else {
                Vec::new()
            };

            for (i, &key) in keys.iter().enumerate() {
                let entry_opt = {
                    let _rg = self.key_locks.read(key);
                    self.mapping.get(&key).map(|e| e.value().clone())
                };
                let Some(entry) = entry_opt else {
                    continue;
                };
                if entry.stored_size == 0 {
                    on_posting(i, &[]);
                    continue;
                };
                let expected_blocks = entry.stored_size.div_ceil(PAGE_SIZE);
                if entry.blocks.len() < expected_blocks {
                    return Err(ErrorCode::BlockIDError);
                }
                let p_idx = pending.len() as u32;
                let first_page = all_blocks.len();
                all_blocks.extend_from_slice(&entry.blocks[..expected_blocks]);
                if use_streaming_harvest {
                    page_to_posting.resize(all_blocks.len(), p_idx);
                    rem_pages.push(expected_blocks as u16);
                }
                pending.push(StreamPosting {
                    key_idx: i,
                    stored_size: entry.stored_size,
                    checksum: entry.checksum,
                    first_page,
                    num_pages: expected_blocks,
                });
            }

            if pending.is_empty() {
                return Ok(0.0);
            }

            let total_pages = all_blocks.len();
            let mut aligned = self.block_controller.rent_aligned_pages(total_pages);
            let mut contig_scratch: Vec<u8> = Vec::new();
            let mut checksum_err = false;

            let io_wait_us = if let Some(ref pool) = self.block_controller.aio_pool {
                use std::os::unix::io::AsRawFd;
                let fd = self.block_controller.file.as_raw_fd() as u32;
                let mut cbs = Vec::with_capacity(total_pages);
                for (pi, &blk) in all_blocks.iter().enumerate() {
                    if blk < 0 {
                        self.block_controller.return_aligned_pages(aligned);
                        return Err(ErrorCode::BlockIDError);
                    }
                    cbs.push(linux_direct_aio::IoCb {
                        aio_data: pi as u64,
                        aio_key: 0,
                        aio_rw_flags: 0,
                        aio_lio_opcode: linux_direct_aio::IOCB_CMD_PREAD,
                        aio_reqprio: 0,
                        aio_fildes: fd,
                        aio_buf: aligned[pi].0.as_mut_ptr() as u64,
                        aio_nbytes: PAGE_SIZE as u64,
                        aio_offset: blk * (PAGE_SIZE as i64),
                        aio_reserved2: 0,
                        aio_flags: 0,
                        aio_resfd: 0,
                    });
                }
                if use_streaming_harvest {
                    let prep_us = t_prep.elapsed().as_secs_f64() * 1_000_000.0;
                    let aligned_ref: &[AlignedPage] = &aligned;
                    let wait_res = pool.submit_streaming(&mut cbs, |evs| {
                        for ev in evs {
                            let pi = ev.data as usize;
                            let p_idx = page_to_posting[pi] as usize;
                            rem_pages[p_idx] -= 1;
                            if rem_pages[p_idx] == 0 && !checksum_err {
                                let p = &pending[p_idx];
                                let slice: &[u8] = if p.num_pages == 1 {
                                    &aligned_ref[p.first_page].0[..p.stored_size]
                                } else {
                                    if contig_scratch.len() < p.stored_size {
                                        contig_scratch.resize(p.stored_size, 0);
                                    }
                                    let mut off = 0usize;
                                    for page_i in 0..p.num_pages {
                                        let clen = (p.stored_size - off).min(PAGE_SIZE);
                                        contig_scratch[off..off + clen].copy_from_slice(
                                            &aligned_ref[p.first_page + page_i].0[..clen],
                                        );
                                        off += clen;
                                    }
                                    &contig_scratch[..p.stored_size]
                                };
                                if self.checksum_in_multiget
                                    && !self.validate_checksum(slice, p.checksum)
                                {
                                    checksum_err = true;
                                    continue;
                                }
                                on_posting(p.key_idx, slice);
                            }
                        }
                    });
                    match wait_res {
                        Ok(w_us) => prep_us + w_us,
                        Err(e) => {
                            self.block_controller.return_aligned_pages(aligned);
                            return Err(ErrorCode::from(e));
                        }
                    }
                } else {
                    if let Err(e) = pool.submit_batch(&mut cbs, false) {
                        self.block_controller.return_aligned_pages(aligned);
                        return Err(ErrorCode::from(e));
                    }
                    let w_us = t_prep.elapsed().as_secs_f64() * 1_000_000.0;
                    for p in &pending {
                        let slice: &[u8] = if p.num_pages == 1 {
                            &aligned[p.first_page].0[..p.stored_size]
                        } else {
                            if contig_scratch.len() < p.stored_size {
                                contig_scratch.resize(p.stored_size, 0);
                            }
                            let mut off = 0usize;
                            for page_i in 0..p.num_pages {
                                let clen = (p.stored_size - off).min(PAGE_SIZE);
                                contig_scratch[off..off + clen]
                                    .copy_from_slice(&aligned[p.first_page + page_i].0[..clen]);
                                off += clen;
                            }
                            &contig_scratch[..p.stored_size]
                        };
                        if self.checksum_in_multiget && !self.validate_checksum(slice, p.checksum) {
                            self.block_controller.return_aligned_pages(aligned);
                            return Err(ErrorCode::PostingChecksumError);
                        }
                        on_posting(p.key_idx, slice);
                    }
                    w_us
                }
            } else {
                let t_io = std::time::Instant::now();
                for (pi, &blk) in all_blocks.iter().enumerate() {
                    if blk < 0 {
                        self.block_controller.return_aligned_pages(aligned);
                        return Err(ErrorCode::BlockIDError);
                    }
                    let disk_offset = (blk as u64) * (PAGE_SIZE as u64);
                    if let Err(e) =
                        read_exact_at(&self.block_controller.file, &mut aligned[pi].0, disk_offset)
                    {
                        self.block_controller.return_aligned_pages(aligned);
                        return Err(ErrorCode::from(e));
                    }
                }
                let w_us = t_io.elapsed().as_secs_f64() * 1_000_000.0;
                for p in &pending {
                    let slice: &[u8] = if p.num_pages == 1 {
                        &aligned[p.first_page].0[..p.stored_size]
                    } else {
                        if contig_scratch.len() < p.stored_size {
                            contig_scratch.resize(p.stored_size, 0);
                        }
                        let mut off = 0usize;
                        for page_i in 0..p.num_pages {
                            let clen = (p.stored_size - off).min(PAGE_SIZE);
                            contig_scratch[off..off + clen]
                                .copy_from_slice(&aligned[p.first_page + page_i].0[..clen]);
                            off += clen;
                        }
                        &contig_scratch[..p.stored_size]
                    };
                    if self.checksum_in_multiget && !self.validate_checksum(slice, p.checksum) {
                        self.block_controller.return_aligned_pages(aligned);
                        return Err(ErrorCode::PostingChecksumError);
                    }
                    on_posting(p.key_idx, slice);
                }
                w_us
            };

            self.block_controller
                .read_blocks_submitted
                .fetch_add(total_pages as u64, Ordering::Relaxed);
            self.block_controller.return_aligned_pages(aligned);
            if checksum_err {
                return Err(ErrorCode::PostingChecksumError);
            }
            return Ok(io_wait_us);
        }

        let t0 = std::time::Instant::now();
        self.multi_get_into(keys, buffers, lengths, timeout)?;
        let io_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        for (i, len_opt) in lengths.iter().copied().enumerate() {
            if let Some(n) = len_opt {
                if i < buffers.len() {
                    on_posting(i, &buffers[i][..n]);
                }
            }
        }
        Ok(io_us)
    }

    fn put_str(&self, key: &str, value: &[u8], timeout: Duration) -> SptagResult<()> {
        let parsed: SizeType = key.parse().map_err(|_| ErrorCode::FailedParseValue)?;
        self.put(parsed, value, timeout)
    }

    fn put(&self, key: SizeType, value: &[u8], _timeout: Duration) -> SptagResult<()> {
        self.check_available()?;
        let lock = self.key_locks.get(key);
        let _wg = lock.write();
        self.put_unlocked(key, value)
    }

    fn merge(&self, key: SizeType, value: &[u8], _timeout: Duration) -> SptagResult<usize> {
        self.check_available()?;
        let lock = self.key_locks.get(key);
        let _wg = lock.write();

        let Some(old_entry) = self.mapping.get(&key).map(|e| e.value().clone()) else {
            self.put_unlocked(key, value)?;
            return Ok(value.len());
        };

        if self.enable_compression {
            let mut logical = self.read_unlocked(key, true)?.unwrap_or_default();
            logical.extend_from_slice(value);
            let new_len = logical.len();
            self.put_unlocked(key, &logical)?;
            return Ok(new_len);
        }

        if value.is_empty() {
            return Ok(old_entry.stored_size);
        }

        let new_size = old_entry
            .stored_size
            .checked_add(value.len())
            .ok_or(ErrorCode::PostingOverFlow)?;
        let new_total_blocks = new_size.div_ceil(PAGE_SIZE);
        if new_total_blocks > self.max_blocks_per_posting() {
            return Err(ErrorCode::PostingOverFlow);
        }

        let new_checksum = self.append_checksum(old_entry.checksum, value);
        let old_full_blocks = old_entry.stored_size >> PAGE_SIZE_EX;
        let tail_bytes_len = old_entry.stored_size % PAGE_SIZE;
        let alloc_count = new_total_blocks - old_full_blocks;

        if tail_bytes_len != 0 {
            let old_partial_blk = old_entry.blocks[old_full_blocks];
            let mut tail_and_append = self
                .block_controller
                .read_blocks(&[old_partial_blk], tail_bytes_len)?;
            tail_and_append.extend_from_slice(value);

            let added_blocks = self.block_controller.get_blocks(alloc_count)?;
            if let Err(err) = self
                .block_controller
                .write_blocks(&added_blocks, &tail_and_append)
            {
                self.block_controller.release_blocks(&added_blocks);
                return Err(err);
            }

            let mut new_blocks = Vec::with_capacity(new_total_blocks);
            new_blocks.extend_from_slice(&old_entry.blocks[..old_full_blocks]);
            new_blocks.extend_from_slice(&added_blocks);

            self.mapping.insert(
                key,
                PostingMapping {
                    stored_size: new_size,
                    checksum: new_checksum,
                    blocks: new_blocks,
                },
            );
            self.block_controller.release_blocks(&[old_partial_blk]);
        } else {
            let added_blocks = self.block_controller.get_blocks(alloc_count)?;
            if let Err(err) = self.block_controller.write_blocks(&added_blocks, value) {
                self.block_controller.release_blocks(&added_blocks);
                return Err(err);
            }

            let mut new_blocks = Vec::with_capacity(new_total_blocks);
            new_blocks.extend_from_slice(&old_entry.blocks);
            new_blocks.extend_from_slice(&added_blocks);

            self.mapping.insert(
                key,
                PostingMapping {
                    stored_size: new_size,
                    checksum: new_checksum,
                    blocks: new_blocks,
                },
            );
        }

        if let Some(cache) = &self.cache {
            cache.merge_cached(key, value);
        }

        Ok(new_size)
    }

    fn delete(&self, key: SizeType) -> SptagResult<()> {
        self.check_available()?;
        let lock = self.key_locks.get(key);
        let _wg = lock.write();

        if let Some(cache) = &self.cache {
            cache.remove(key);
        }

        let Some((_, old_entry)) = self.mapping.remove(&key) else {
            return Err(ErrorCode::KeyNotFound);
        };
        self.block_controller.release_blocks(&old_entry.blocks);
        Ok(())
    }

    fn delete_str(&self, key: &str, _timeout: Duration) -> SptagResult<()> {
        let parsed: SizeType = key.parse().map_err(|_| ErrorCode::FailedParseValue)?;
        self.delete(parsed)
    }

    fn delete_range(&self, start: SizeType, end: SizeType) -> SptagResult<()> {
        self.check_available()?;
        if end <= start {
            return Ok(());
        }
        let matching_keys: Vec<SizeType> = self
            .mapping
            .iter()
            .filter_map(|it| {
                let k = *it.key();
                if k >= start && k < end {
                    Some(k)
                } else {
                    None
                }
            })
            .collect();

        for k in matching_keys {
            let _ = self.delete(k);
        }
        Ok(())
    }

    fn force_compaction(&self) {
        if !self.shutdown_called.load(Ordering::Acquire) {
            let _ = self.save_mapping(&self.mapping_path);
        }
    }

    fn get_num_blocks(&self) -> i64 {
        self.block_controller.total_blocks()
    }

    fn available(&self) -> bool {
        !self.shutdown_called.load(Ordering::Acquire)
    }

    fn checkpoint(&self, prefix: &str) -> SptagResult<()> {
        self.check_available()?;
        let target_dir = if prefix.is_empty() {
            self.mapping_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        } else {
            PathBuf::from(prefix)
        };
        fs::create_dir_all(&target_dir).map_err(|_| ErrorCode::FailedCreateFile)?;

        let mapping_file = target_dir.join(&self.mapping_name);
        self.save_mapping(&mapping_file)?;

        let postings_prefix = target_dir.join(format!("{}_postings", self.mapping_name));
        self.block_controller.checkpoint(&postings_prefix)
    }

    fn start_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        self.check_available()?;
        let mut cursor = self.scan_state.lock();
        let mut keys: Vec<SizeType> = self.mapping.iter().map(|it| *it.key()).collect();
        keys.sort_unstable();
        cursor.keys = keys;
        cursor.idx = 0;

        while cursor.idx < cursor.keys.len() {
            let k = cursor.keys[cursor.idx];
            cursor.idx += 1;
            if let Some(val) = self.get(k, Duration::from_secs(60))? {
                return Ok(Some((k, val)));
            }
        }
        Ok(None)
    }

    fn next_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        self.check_available()?;
        let mut cursor = self.scan_state.lock();
        while cursor.idx < cursor.keys.len() {
            let k = cursor.keys[cursor.idx];
            cursor.idx += 1;
            if let Some(val) = self.get(k, Duration::from_secs(60))? {
                return Ok(Some((k, val)));
            }
        }
        Ok(None)
    }
}
