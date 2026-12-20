use crate::Core::Common::fine_grained_lock::FineGrainedLock;
use crate::Core::common_data_structure::{DimensionType, SizeType, MAX_SIZE};
use crate::Core::definition_list::{ErrorCode, SptagResult};
use bytemuck::Pod;
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::Mutex;
use std::cell::UnsafeCell;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{
    AtomicI64, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering,
};

struct DatasetStorage<T: Pod> {
    rows: SizeType,
    cols: DimensionType,
    max_rows: SizeType,
    rows_in_block_ex: usize,
    rows_in_block_mask: usize,
    base_data: Box<[UnsafeCell<T>]>,
    inc_rows: AtomicI64,
    inc_blocks: Box<[AtomicPtr<UnsafeCell<T>>]>,
    block_elems: usize,
}

unsafe impl<T: Pod + Send> Send for DatasetStorage<T> {}
unsafe impl<T: Pod + Send + Sync> Sync for DatasetStorage<T> {}

impl<T: Pod> Drop for DatasetStorage<T> {
    fn drop(&mut self) {
        for blk_ptr in self.inc_blocks.iter() {
            let p = blk_ptr.load(Ordering::Acquire);
            if !p.is_null() {
                unsafe {
                    let slice_ptr = ptr::slice_from_raw_parts_mut(p, self.block_elems);
                    drop(Box::from_raw(slice_ptr));
                }
            }
        }
    }
}

#[inline]
unsafe fn atomic_copy_load<T: Pod>(src: *const T, dst: &mut [T]) {
    let n_elems = dst.len();
    if n_elems == 0 {
        return;
    }
    let byte_len = n_elems * std::mem::size_of::<T>();
    let dst_ptr = dst.as_mut_ptr();
    if std::mem::align_of::<T>() >= 8 && byte_len.is_multiple_of(8) {
        let words = byte_len / 8;
        let s = src as *const u64;
        let d = dst_ptr as *mut u64;
        for i in 0..words {
            *d.add(i) = AtomicU64::from_ptr(s.add(i) as *mut u64).load(Ordering::Relaxed);
        }
    } else if std::mem::align_of::<T>() >= 4 && byte_len.is_multiple_of(4) {
        let words = byte_len / 4;
        let s = src as *const u32;
        let d = dst_ptr as *mut u32;
        for i in 0..words {
            *d.add(i) = AtomicU32::from_ptr(s.add(i) as *mut u32).load(Ordering::Relaxed);
        }
    } else if std::mem::align_of::<T>() >= 2 && byte_len.is_multiple_of(2) {
        let words = byte_len / 2;
        let s = src as *const u16;
        let d = dst_ptr as *mut u16;
        for i in 0..words {
            *d.add(i) = AtomicU16::from_ptr(s.add(i) as *mut u16).load(Ordering::Relaxed);
        }
    } else {
        let s = src as *const u8;
        let d = dst_ptr as *mut u8;
        for i in 0..byte_len {
            *d.add(i) = AtomicU8::from_ptr(s.add(i) as *mut u8).load(Ordering::Relaxed);
        }
    }
}

#[inline]
unsafe fn atomic_copy_store<T: Pod>(src: &[T], dst: *mut T) {
    let n_elems = src.len();
    if n_elems == 0 {
        return;
    }
    let byte_len = n_elems * std::mem::size_of::<T>();
    let src_ptr = src.as_ptr();
    if std::mem::align_of::<T>() >= 8 && byte_len.is_multiple_of(8) {
        let words = byte_len / 8;
        let s = src_ptr as *const u64;
        let d = dst as *mut u64;
        for i in 0..words {
            AtomicU64::from_ptr(d.add(i)).store(*s.add(i), Ordering::Relaxed);
        }
    } else if std::mem::align_of::<T>() >= 4 && byte_len.is_multiple_of(4) {
        let words = byte_len / 4;
        let s = src_ptr as *const u32;
        let d = dst as *mut u32;
        for i in 0..words {
            AtomicU32::from_ptr(d.add(i)).store(*s.add(i), Ordering::Relaxed);
        }
    } else if std::mem::align_of::<T>() >= 2 && byte_len.is_multiple_of(2) {
        let words = byte_len / 2;
        let s = src_ptr as *const u16;
        let d = dst as *mut u16;
        for i in 0..words {
            AtomicU16::from_ptr(d.add(i)).store(*s.add(i), Ordering::Relaxed);
        }
    } else {
        let s = src_ptr as *const u8;
        let d = dst as *mut u8;
        for i in 0..byte_len {
            AtomicU8::from_ptr(d.add(i)).store(*s.add(i), Ordering::Relaxed);
        }
    }
}

/// Lock-free cached snapshot of a `Dataset<T>` acquired once at the start of a query,
/// turning every inner-loop `row_ptr` lookup into pure register arithmetic (`0` atomic loads
/// on the `0..base_rows` fast path, matching C++ `m_pSamples[idx]` / `m_pGraph[idx]`).
pub struct DatasetFastView<'a, T: Pod> {
    st: &'a DatasetStorage<T>,
    base_ptr: *mut T,
    base_rows: SizeType,
    total_rows: SizeType,
    cols: usize,
}

impl<'a, T: Pod> Copy for DatasetFastView<'a, T> {}
impl<'a, T: Pod> Clone for DatasetFastView<'a, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T: Pod> DatasetFastView<'a, T> {
    #[inline]
    pub fn total_rows(&self) -> SizeType {
        self.total_rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    fn row_ptr(&self, index: SizeType) -> Option<*mut T> {
        if index < 0 || index >= self.total_rows {
            return None;
        }
        if index < self.base_rows {
            if self.cols == 0 {
                return Some(ptr::NonNull::<T>::dangling().as_ptr());
            }
            Some(unsafe { self.base_ptr.add((index as usize) * self.cols) })
        } else {
            let inc_idx = (index - self.base_rows) as usize;
            let blk = inc_idx >> self.st.rows_in_block_ex;
            let blk_ptr = self.st.inc_blocks.get(blk)?.load(Ordering::Acquire);
            if blk_ptr.is_null() {
                return None;
            }
            if self.cols == 0 {
                return Some(ptr::NonNull::<T>::dangling().as_ptr());
            }
            let pos = (inc_idx & self.st.rows_in_block_mask) * self.cols;
            Some(unsafe { (*blk_ptr.add(pos)).get() })
        }
    }

    #[inline]
    pub fn row_raw_const(&self, index: SizeType) -> Option<*const T> {
        self.row_ptr(index).map(|p| p as *const T)
    }

    #[inline]
    pub fn with_row<R>(&self, index: SizeType, f: impl FnOnce(&[T]) -> R) -> Option<R> {
        let ptr = self.row_ptr(index)?;
        let slice = unsafe { std::slice::from_raw_parts(ptr as *const T, self.cols) };
        Some(f(slice))
    }

    #[inline]
    pub unsafe fn prefetch_ptr_lines(ptr: *const u8, byte_len: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let p = ptr as *const i8;
            let limit = byte_len.min(256);
            let mut off = 0usize;
            while off < limit {
                _mm_prefetch(p.add(off), _MM_HINT_T0);
                off += 64;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (ptr, byte_len);
        }
    }

    #[inline]
    pub fn prefetch_row(&self, index: SizeType) {
        #[cfg(target_arch = "x86_64")]
        {
            if let Some(ptr) = self.row_ptr(index) {
                let byte_len = self.cols * std::mem::size_of::<T>();
                if byte_len > 0 {
                    unsafe { Self::prefetch_ptr_lines(ptr as *const u8, byte_len) };
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = index;
        }
    }
}

impl<'a> DatasetFastView<'a, SizeType> {
    /// Reads `col` of `row` using a single `Relaxed` atomic load directly in place
    /// (zero stack-buffer copy, 100% ASAN / Rust memory-model race-free with concurrent `AddIndex` updates).
    #[inline]
    pub fn load_size_type(&self, row: SizeType, col: usize) -> Option<SizeType> {
        if col >= self.cols {
            return None;
        }
        let ptr = self.row_ptr(row)?;
        #[cfg(not(feature = "large-vid"))]
        unsafe {
            let cell_ptr = ptr.add(col) as *mut u32;
            Some(AtomicU32::from_ptr(cell_ptr).load(Ordering::Relaxed) as SizeType)
        }
        #[cfg(feature = "large-vid")]
        unsafe {
            let cell_ptr = ptr.add(col) as *mut u64;
            Some(AtomicU64::from_ptr(cell_ptr).load(Ordering::Relaxed) as SizeType)
        }
    }

    /// Returns the raw row base pointer so the caller can load `col` slots directly after a single bounds check.
    #[inline]
    pub fn row_base_ptr(&self, row: SizeType) -> Option<*mut SizeType> {
        self.row_ptr(row)
    }

    /// Unchecked `Relaxed` atomic load from a row base pointer previously obtained from `row_base_ptr`.
    ///
    /// # Safety
    /// `col < self.cols()` and `base_ptr` must come from `self.row_base_ptr(...)`.
    #[inline]
    pub unsafe fn load_at_unchecked(base_ptr: *mut SizeType, col: usize) -> SizeType {
        #[cfg(not(feature = "large-vid"))]
        {
            AtomicU32::from_ptr(base_ptr.add(col) as *mut u32).load(Ordering::Relaxed) as SizeType
        }
        #[cfg(feature = "large-vid")]
        {
            AtomicU64::from_ptr(base_ptr.add(col) as *mut u64).load(Ordering::Relaxed) as SizeType
        }
    }
}

/// Lock-free block-segmented 2D dataset matching `SPTAG::COMMON::Dataset<T>`.
pub struct Dataset<T: Pod> {
    storage: AtomicPtr<DatasetStorage<T>>,
    meta_lock: Mutex<DatasetMeta<T>>,
    row_locks: FineGrainedLock,
}

struct DatasetMeta<T: Pod> {
    name: String,
    default_byte: u8,
    retired: Vec<Box<DatasetStorage<T>>>,
}

impl<T: Pod> Default for Dataset<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Pod> Drop for Dataset<T> {
    fn drop(&mut self) {
        let p = self.storage.swap(ptr::null_mut(), Ordering::AcqRel);
        if !p.is_null() {
            unsafe {
                drop(Box::from_raw(p));
            }
        }
    }
}

#[inline]
pub(crate) fn advise_hugepage_bytes(bytes: &[u8]) {
    #[cfg(target_os = "linux")]
    {
        const TWO_MB: usize = 2 * 1024 * 1024;
        const PAGE_SZ: usize = 4096;
        if bytes.len() >= TWO_MB {
            let start = (bytes.as_ptr() as usize + PAGE_SZ - 1) & !(PAGE_SZ - 1);
            let end = (bytes.as_ptr() as usize + bytes.len()) & !(PAGE_SZ - 1);
            if end > start {
                unsafe {
                    let _ = libc::madvise(
                        start as *mut libc::c_void,
                        end - start,
                        libc::MADV_HUGEPAGE,
                    );
                }
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = bytes;
    }
}

impl<T: Pod> Dataset<T> {
    fn alloc_cells(len: usize, fill_byte: u8) -> Box<[UnsafeCell<T>]> {
        let mut v = vec![T::zeroed(); len];
        advise_hugepage_bytes(bytemuck::cast_slice(&v));
        if fill_byte != 0 {
            bytemuck::cast_slice_mut::<T, u8>(&mut v).fill(fill_byte);
        }
        let boxed: Box<[T]> = v.into_boxed_slice();
        let raw = Box::into_raw(boxed) as *mut [UnsafeCell<T>];
        unsafe { Box::from_raw(raw) }
    }

    fn build_storage(
        rows: SizeType,
        cols: DimensionType,
        rows_in_block: SizeType,
        capacity: SizeType,
        default_byte: u8,
        init_data: Option<&[T]>,
    ) -> Box<DatasetStorage<T>> {
        let eff_rows = rows.max(0);
        let eff_cols = cols.max(0);
        let max_rows = capacity.max(eff_rows);
        let block_rows_f = rows_in_block.max(1) as f64;
        let ex = block_rows_f.log2().ceil().max(0.0) as usize;
        let block_rows = 1usize << ex;
        let mask = block_rows - 1;

        let total_base = (eff_rows as usize) * (eff_cols as usize);
        let mut v = vec![T::zeroed(); total_base];
        advise_hugepage_bytes(bytemuck::cast_slice(&v));
        crate::Core::Common::numa_utils::mbind_bytes_interleave(bytemuck::cast_slice(&v));
        if let Some(src) = init_data {
            let copy_len = total_base.min(src.len());
            v[..copy_len].copy_from_slice(&src[..copy_len]);
            if copy_len < total_base && default_byte != 0 {
                bytemuck::cast_slice_mut::<T, u8>(&mut v[copy_len..]).fill(default_byte);
            }
        } else if default_byte != 0 {
            bytemuck::cast_slice_mut::<T, u8>(&mut v).fill(default_byte);
        }
        let boxed_base: Box<[T]> = v.into_boxed_slice();
        let base_data = unsafe { Box::from_raw(Box::into_raw(boxed_base) as *mut [UnsafeCell<T>]) };

        let max_inc_rows = (max_rows - eff_rows).max(0) as usize;
        let max_blocks = if max_inc_rows == 0 {
            0
        } else {
            (max_inc_rows + block_rows - 1) >> ex
        };
        let mut inc_blocks_vec = Vec::with_capacity(max_blocks);
        for _ in 0..max_blocks {
            inc_blocks_vec.push(AtomicPtr::new(ptr::null_mut()));
        }

        Box::new(DatasetStorage {
            rows: eff_rows,
            cols: eff_cols,
            max_rows,
            rows_in_block_ex: ex,
            rows_in_block_mask: mask,
            base_data,
            inc_rows: AtomicI64::new(0),
            inc_blocks: inc_blocks_vec.into_boxed_slice(),
            block_elems: block_rows * (eff_cols as usize),
        })
    }

    pub fn new() -> Self {
        let init = Self::build_storage(0, 1, 1024, MAX_SIZE, 0xff, None);
        Self {
            storage: AtomicPtr::new(Box::into_raw(init)),
            meta_lock: Mutex::new(DatasetMeta {
                name: "Data".to_string(),
                default_byte: 0xff,
                retired: Vec::new(),
            }),
            row_locks: FineGrainedLock::new(),
        }
    }

    pub fn with_shape(
        rows: SizeType,
        cols: DimensionType,
        rows_in_block: SizeType,
        capacity: SizeType,
        init_data: Option<&[T]>,
    ) -> Self {
        let ds = Self::new();
        ds.initialize(rows, cols, rows_in_block, capacity, init_data);
        ds
    }

    #[inline]
    fn storage_ref(&self) -> &DatasetStorage<T> {
        let p = self.storage.load(Ordering::Acquire);
        debug_assert!(!p.is_null());
        unsafe { &*p }
    }

    #[inline]
    fn row_ptr(st: &DatasetStorage<T>, index: SizeType) -> Option<(*mut T, usize)> {
        if index < 0 {
            return None;
        }
        let inc = st.inc_rows.load(Ordering::Acquire) as SizeType;
        if index >= st.rows + inc {
            return None;
        }
        let cols = st.cols as usize;
        if index < st.rows {
            if cols == 0 {
                return Some((ptr::NonNull::<T>::dangling().as_ptr(), 0));
            }
            let start = (index as usize) * cols;
            let p = st.base_data[start].get();
            Some((p, cols))
        } else {
            let inc_idx = (index - st.rows) as usize;
            let blk = inc_idx >> st.rows_in_block_ex;
            let blk_ptr = st.inc_blocks.get(blk)?.load(Ordering::Acquire);
            if blk_ptr.is_null() {
                return None;
            }
            if cols == 0 {
                return Some((ptr::NonNull::<T>::dangling().as_ptr(), 0));
            }
            let pos = (inc_idx & st.rows_in_block_mask) * cols;
            let p = unsafe { (*blk_ptr.add(pos)).get() };
            Some((p, cols))
        }
    }

    pub fn set_name(&self, name: impl Into<String>) {
        self.meta_lock.lock().name = name.into();
    }

    pub fn name(&self) -> String {
        self.meta_lock.lock().name.clone()
    }

    pub fn set_default_byte(&self, b: u8) {
        self.meta_lock.lock().default_byte = b;
    }

    pub fn initialize(
        &self,
        rows: SizeType,
        cols: DimensionType,
        rows_in_block: SizeType,
        capacity: SizeType,
        init_data: Option<&[T]>,
    ) {
        let mut meta = self.meta_lock.lock();
        let new_box = Self::build_storage(
            rows,
            cols,
            rows_in_block,
            capacity,
            meta.default_byte,
            init_data,
        );
        let old_ptr = self.storage.swap(Box::into_raw(new_box), Ordering::AcqRel);
        if !old_ptr.is_null() {
            unsafe {
                meta.retired.push(Box::from_raw(old_ptr));
            }
        }
    }

    #[inline]
    pub fn fast_view(&self) -> DatasetFastView<'_, T> {
        let st = self.storage_ref();
        let inc = st.inc_rows.load(Ordering::Acquire) as SizeType;
        let base_ptr = if st.base_data.is_empty() {
            ptr::NonNull::<T>::dangling().as_ptr()
        } else {
            st.base_data[0].get()
        };
        DatasetFastView {
            st,
            base_ptr,
            base_rows: st.rows,
            total_rows: st.rows + inc,
            cols: st.cols.max(0) as usize,
        }
    }

    #[inline]
    pub fn rows(&self) -> SizeType {
        let st = self.storage_ref();
        st.rows + (st.inc_rows.load(Ordering::Acquire) as SizeType)
    }

    #[inline]
    pub fn cols(&self) -> DimensionType {
        self.storage_ref().cols
    }

    #[inline]
    pub fn buffer_size(&self) -> u64 {
        let st = self.storage_ref();
        let r = (st.rows + (st.inc_rows.load(Ordering::Acquire) as SizeType)).max(0) as u64;
        let c = st.cols.max(0) as u64;
        (std::mem::size_of::<SizeType>() + std::mem::size_of::<DimensionType>()) as u64
            + r * c * (std::mem::size_of::<T>() as u64)
    }

    #[inline]
    pub fn read_row_into(&self, index: SizeType, dst: &mut [T]) -> bool {
        let st = self.storage_ref();
        let Some((ptr, cols)) = Self::row_ptr(st, index) else {
            return false;
        };
        let n = dst.len().min(cols);
        unsafe {
            atomic_copy_load(ptr, &mut dst[..n]);
        }
        true
    }

    #[inline]
    pub fn get_elem(&self, index: SizeType, col: usize) -> Option<T> {
        let st = self.storage_ref();
        let (ptr, cols) = Self::row_ptr(st, index)?;
        if col >= cols {
            return None;
        }
        let mut val = [T::zeroed(); 1];
        unsafe {
            atomic_copy_load(ptr.add(col), &mut val);
        }
        Some(val[0])
    }

    #[inline]
    pub fn get_row(&self, index: SizeType) -> Option<Vec<T>> {
        let st = self.storage_ref();
        let (ptr, cols) = Self::row_ptr(st, index)?;
        let mut out = vec![T::zeroed(); cols];
        unsafe {
            atomic_copy_load(ptr, &mut out);
        }
        Some(out)
    }

    /// Issues an L1 temporal cache prefetch (`_MM_HINT_T0`) for the start of `row = index`.
    #[inline]
    pub fn prefetch_row(&self, index: SizeType) {
        #[cfg(target_arch = "x86_64")]
        {
            let st = self.storage_ref();
            if let Some((ptr, cols)) = Self::row_ptr(st, index) {
                if cols > 0 {
                    unsafe {
                        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                        let p = ptr as *const i8;
                        _mm_prefetch(p, _MM_HINT_T0);
                        let byte_len = cols * std::mem::size_of::<T>();
                        if byte_len > 64 {
                            _mm_prefetch(p.add(64), _MM_HINT_T0);
                        }
                    }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = index;
        }
    }

    /// Zero-copy slice borrow for immutable / write-once vector datasets (`samples`, `HeadVectors`).
    #[inline]
    pub fn with_row<R>(&self, index: SizeType, f: impl FnOnce(&[T]) -> R) -> Option<R> {
        let st = self.storage_ref();
        let (ptr, cols) = Self::row_ptr(st, index)?;
        let slice = unsafe { std::slice::from_raw_parts(ptr as *const T, cols) };
        Some(f(slice))
    }

    /// Lock-free inline row read into a stack buffer of up to `N` elements without heap allocation.
    #[inline]
    pub fn read_row_stack<const N: usize>(&self, index: SizeType, fill: T) -> Option<([T; N], usize)> {
        let st = self.storage_ref();
        let (ptr, cols) = Self::row_ptr(st, index)?;
        let mut buf = [fill; N];
        let n = cols.min(N);
        unsafe {
            atomic_copy_load(ptr, &mut buf[..n]);
        }
        Some((buf, n))
    }

    /// Sharded per-row atomic read-modify-write (never blocks other rows or readers).
    #[inline]
    pub fn with_row_mut<R>(&self, index: SizeType, f: impl FnOnce(&mut [T]) -> R) -> Option<R> {
        let _row_guard = self.row_locks.get(index).lock();
        let st = self.storage_ref();
        let (ptr, cols) = Self::row_ptr(st, index)?;
        if cols <= 4 {
            let mut inline_buf = [T::zeroed(); 4];
            unsafe {
                atomic_copy_load(ptr, &mut inline_buf[..cols]);
            }
            let res = f(&mut inline_buf[..cols]);
            unsafe {
                atomic_copy_store(&inline_buf[..cols], ptr);
            }
            Some(res)
        } else {
            let mut buf = vec![T::zeroed(); cols];
            unsafe {
                atomic_copy_load(ptr, &mut buf);
            }
            let res = f(&mut buf);
            unsafe {
                atomic_copy_store(&buf, ptr);
            }
            Some(res)
        }
    }

    /// Lock-free atomic row store (caller holds any logical per-node lock such as `FineGrainedLock`).
    #[inline]
    pub fn set_row(&self, index: SizeType, values: &[T]) -> SptagResult<()> {
        let st = self.storage_ref();
        let Some((ptr, cols)) = Self::row_ptr(st, index) else {
            return Err(ErrorCode::VectorNotFound);
        };
        let n = cols.min(values.len());
        unsafe {
            atomic_copy_store(&values[..n], ptr);
        }
        Ok(())
    }

    pub fn add_batch(&self, num: SizeType, data: Option<&[T]>) -> SptagResult<SizeType> {
        if num < 0 {
            return Err(ErrorCode::Fail);
        }
        let meta = self.meta_lock.lock();
        let default_byte = meta.default_byte;
        let st = self.storage_ref();
        let cur_inc = st.inc_rows.load(Ordering::Acquire) as SizeType;
        let cur_total = st.rows + cur_inc;
        if cur_total > st.max_rows - num {
            return Err(ErrorCode::MemoryOverFlow);
        }
        let cols = st.cols as usize;
        let block_rows = st.rows_in_block_mask + 1;
        let mut written: SizeType = 0;

        while written < num {
            let inc_offset = (cur_inc + written) as usize;
            let blk_idx = inc_offset >> st.rows_in_block_ex;
            if blk_idx >= st.inc_blocks.len() {
                return Err(ErrorCode::MemoryOverFlow);
            }
            let mut blk_ptr = st.inc_blocks[blk_idx].load(Ordering::Acquire);
            if blk_ptr.is_null() {
                let new_blk = Self::alloc_cells(st.block_elems, default_byte);
                let raw_slice = Box::into_raw(new_blk);
                blk_ptr = raw_slice as *mut UnsafeCell<T>;
                st.inc_blocks[blk_idx].store(blk_ptr, Ordering::Release);
            }
            let blk_pos = inc_offset & st.rows_in_block_mask;
            let to_write = ((block_rows - blk_pos) as SizeType).min(num - written);
            if let Some(src) = data {
                let dst_start = blk_pos * cols;
                let src_start = (written as usize) * cols;
                let count_elems = (to_write as usize) * cols;
                if count_elems > 0 {
                    unsafe {
                        let dst_ptr = (*blk_ptr.add(dst_start)).get();
                        atomic_copy_store(&src[src_start..src_start + count_elems], dst_ptr);
                    }
                }
            }
            written += to_write;
        }
        st.inc_rows
            .store((cur_inc + written) as i64, Ordering::Release);
        Ok(cur_total)
    }

    /// Exact C++ binary format: `[R: SizeType][C: DimensionType][R * C elements of T]`.
    pub fn save_to_writer(&self, writer: &mut dyn Write) -> SptagResult<()> {
        let _meta = self.meta_lock.lock();
        let st = self.storage_ref();
        let inc_rows_sz = st.inc_rows.load(Ordering::Acquire) as SizeType;
        let total_rows = st.rows + inc_rows_sz;
        #[cfg(not(feature = "large-vid"))]
        writer.write_i32::<LittleEndian>(total_rows)?;
        #[cfg(feature = "large-vid")]
        writer.write_i64::<LittleEndian>(total_rows)?;
        writer.write_i32::<LittleEndian>(st.cols)?;

        let cols = st.cols as usize;
        let mut row_buf = vec![T::zeroed(); cols.max(1)];
        for r in 0..total_rows {
            if cols > 0 {
                let _ = self.read_row_into(r, &mut row_buf[..cols]);
                writer.write_all(bytemuck::cast_slice(&row_buf[..cols]))?;
            }
        }
        Ok(())
    }

    pub fn save_to_file(&self, path: &Path) -> SptagResult<()> {
        let file = File::create(path).map_err(|_| ErrorCode::FailedCreateFile)?;
        let mut writer = BufWriter::new(file);
        self.save_to_writer(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    pub fn load_from_reader(
        &self,
        reader: &mut dyn Read,
        block_size: SizeType,
        capacity: SizeType,
    ) -> SptagResult<()> {
        #[cfg(not(feature = "large-vid"))]
        let rows = reader.read_i32::<LittleEndian>()?;
        #[cfg(feature = "large-vid")]
        let rows = reader.read_i64::<LittleEndian>()?;
        let cols = reader.read_i32::<LittleEndian>()?;

        let eff_rows = rows.max(0);
        let eff_cols = cols.max(0);
        let max_rows = capacity.max(eff_rows);
        let block_rows_f = block_size.max(1) as f64;
        let ex = block_rows_f.log2().ceil().max(0.0) as usize;
        let block_rows = 1usize << ex;
        let mask = block_rows - 1;

        let total_elems = (eff_rows as usize) * (eff_cols as usize);
        let mut buf = vec![T::zeroed(); total_elems];
        advise_hugepage_bytes(bytemuck::cast_slice(&buf));
        crate::Core::Common::numa_utils::mbind_bytes_interleave(bytemuck::cast_slice(&buf));
        reader.read_exact(bytemuck::cast_slice_mut(&mut buf))?;

        let boxed_base: Box<[T]> = buf.into_boxed_slice();
        let base_data = unsafe { Box::from_raw(Box::into_raw(boxed_base) as *mut [UnsafeCell<T>]) };
        let max_inc_rows = (max_rows - eff_rows).max(0) as usize;
        let max_blocks = if max_inc_rows == 0 {
            0
        } else {
            (max_inc_rows + block_rows - 1) >> ex
        };
        let mut inc_blocks_vec = Vec::with_capacity(max_blocks);
        for _ in 0..max_blocks {
            inc_blocks_vec.push(AtomicPtr::new(ptr::null_mut()));
        }
        let new_box = Box::new(DatasetStorage {
            rows: eff_rows,
            cols: eff_cols,
            max_rows,
            rows_in_block_ex: ex,
            rows_in_block_mask: mask,
            base_data,
            inc_rows: AtomicI64::new(0),
            inc_blocks: inc_blocks_vec.into_boxed_slice(),
            block_elems: block_rows * (eff_cols as usize),
        });
        let mut meta = self.meta_lock.lock();
        let old_ptr = self.storage.swap(Box::into_raw(new_box), Ordering::AcqRel);
        if !old_ptr.is_null() {
            unsafe {
                meta.retired.push(Box::from_raw(old_ptr));
            }
        }
        Ok(())
    }

    pub fn load_from_file(
        &self,
        path: &Path,
        block_size: SizeType,
        capacity: SizeType,
    ) -> SptagResult<()> {
        let file = File::open(path).map_err(|_| ErrorCode::FailedOpenFile)?;
        let mut reader = BufReader::new(file);
        self.load_from_reader(&mut reader, block_size, capacity)
    }

    /// Zero-copy raw byte pointer and byte length for `index` (`0` allocations, `1` Acquire load).
    #[inline]
    pub fn raw_row_bytes(&self, index: SizeType) -> Option<(*const u8, usize)> {
        let st = self.storage_ref();
        let (ptr, cols) = Self::row_ptr(st, index)?;
        Some((ptr as *const u8, cols * std::mem::size_of::<T>()))
    }

    /// Clones this `Dataset<T>` onto physical NUMA `node_id` (`MPOL_PREFERRED` + `MADV_HUGEPAGE`),
    /// compacting all base + incremental rows into a contiguous hugepage-backed base array on `node_id`.
    pub fn clone_for_numa_node(&self, node_id: usize) -> Self {
        let (name, default_byte) = {
            let m = self.meta_lock.lock();
            (m.name.clone(), m.default_byte)
        };
        let st = self.storage_ref();
        let inc = st.inc_rows.load(Ordering::Acquire).max(0) as SizeType;
        let total_rows = (st.rows + inc).max(0);
        let cols = st.cols.max(0);
        let cols_u = cols as usize;
        let max_rows = st.max_rows.max(total_rows);
        let ex = st.rows_in_block_ex;
        let block_rows = 1usize << ex;
        let mask = block_rows - 1;

        let total_elems = (total_rows as usize) * cols_u;
        let mut v = vec![T::zeroed(); total_elems];
        advise_hugepage_bytes(bytemuck::cast_slice(&v));
        crate::Core::Common::numa_utils::mbind_bytes_to_node(bytemuck::cast_slice(&v), node_id);

        if cols_u > 0 && total_rows > 0 {
            let base_r = st.rows.max(0) as usize;
            let base_elems = base_r * cols_u;
            if base_elems > 0 && !st.base_data.is_empty() {
                unsafe {
                    atomic_copy_load(st.base_data[0].get(), &mut v[..base_elems]);
                }
            }
            for r in (st.rows.max(0))..total_rows {
                let dst_off = (r as usize) * cols_u;
                let _ = self.read_row_into(r, &mut v[dst_off..dst_off + cols_u]);
            }
        }

        let boxed_base: Box<[T]> = v.into_boxed_slice();
        let base_data = unsafe { Box::from_raw(Box::into_raw(boxed_base) as *mut [UnsafeCell<T>]) };
        let max_inc_rows = (max_rows - total_rows).max(0) as usize;
        let max_blocks = if max_inc_rows == 0 {
            0
        } else {
            (max_inc_rows + block_rows - 1) >> ex
        };
        let mut inc_blocks_vec = Vec::with_capacity(max_blocks);
        for _ in 0..max_blocks {
            inc_blocks_vec.push(AtomicPtr::new(ptr::null_mut()));
        }

        let new_box = Box::new(DatasetStorage {
            rows: total_rows,
            cols,
            max_rows,
            rows_in_block_ex: ex,
            rows_in_block_mask: mask,
            base_data,
            inc_rows: AtomicI64::new(0),
            inc_blocks: inc_blocks_vec.into_boxed_slice(),
            block_elems: block_rows * cols_u,
        });

        Self {
            storage: AtomicPtr::new(Box::into_raw(new_box)),
            meta_lock: Mutex::new(DatasetMeta {
                name,
                default_byte,
                retired: Vec::new(),
            }),
            row_locks: FineGrainedLock::new(),
        }
    }
}
