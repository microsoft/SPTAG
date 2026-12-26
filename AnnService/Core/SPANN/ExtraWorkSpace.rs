//! `ExtraWorkSpace` and `IteratorLayerState` matching `AnnService/inc/Core/SPANN/IExtraSearcher.h`.

use crate::Core::{BasicResult, OptHashPosVector, SizeType, VersionReadPolicy};
use std::sync::Arc;

pub struct IteratorLayerState {
    pub results: Vec<BasicResult>,
    pub cursor: usize,
    pub deduper: OptHashPosVector,
}

impl IteratorLayerState {
    pub fn new(max_check: i32, hash_exp: i32) -> Self {
        let mut deduper = OptHashPosVector::new();
        deduper.init(max_check as SizeType, hash_exp.max(0) as usize);
        Self {
            results: Vec::new(),
            cursor: 0,
            deduper,
        }
    }

    pub fn reset(&mut self, max_check: i32, hash_exp: i32) {
        self.results.clear();
        self.cursor = 0;
        self.deduper.init(max_check as SizeType, hash_exp.max(0) as usize);
    }

    #[inline]
    pub fn available(&self) -> usize {
        self.results.len().saturating_sub(self.cursor)
    }

    pub fn compact_consumed(&mut self) {
        if self.cursor == 0 {
            return;
        }
        if self.cursor >= self.results.len() {
            self.results.clear();
            self.cursor = 0;
            return;
        }
        if self.cursor > 4096 && self.cursor * 2 > self.results.len() {
            self.results.drain(..self.cursor);
            self.cursor = 0;
        }
    }
}

/// Per-query / per-worker scratch workspace for SPANN static & dynamic searchers.
pub struct ExtraWorkSpace {
    pub posting_ids: Vec<SizeType>,
    pub deduper: OptHashPosVector,
    pub active_iterator_layer: Option<usize>,
    pub page_buffers: Vec<Vec<u8>>,
    pub posting_lengths: Vec<Option<usize>>,
    pub block_io: bool,
    pub enable_data_compression: bool,
    pub decompress_buffer: Vec<u8>,
    pub ri: usize,
    pub pi: usize,
    pub offset: usize,
    pub relaxed_mono: bool,
    pub version_read_policy: VersionReadPolicy,
    pub loaded_posting_num: usize,
    pub iterator_head_initialized: bool,
    pub iterator_layer_states: Vec<IteratorLayerState>,
    pub tikv_candidates: Vec<(SizeType, Option<u8>, f32)>,
    pub pending_head_candidates: Vec<BasicResult>,
    pub prefetched_head_versions: Vec<(SizeType, u8)>,
    pub filter_func: Option<Arc<dyn Fn(&[u8]) -> bool + Send + Sync>>,
    pub callback: Option<Box<dyn FnOnce() + Send>>,
}

impl Default for ExtraWorkSpace {
    fn default() -> Self {
        Self {
            posting_ids: Vec::new(),
            deduper: OptHashPosVector::new(),
            active_iterator_layer: None,
            page_buffers: Vec::new(),
            posting_lengths: Vec::new(),
            block_io: false,
            enable_data_compression: false,
            decompress_buffer: Vec::new(),
            ri: 0,
            pi: 0,
            offset: 0,
            relaxed_mono: false,
            version_read_policy: VersionReadPolicy::UseCache,
            loaded_posting_num: 0,
            iterator_head_initialized: false,
            iterator_layer_states: Vec::new(),
            tikv_candidates: Vec::new(),
            pending_head_candidates: Vec::new(),
            prefetched_head_versions: Vec::new(),
            filter_func: None,
            callback: None,
        }
    }
}

impl Drop for ExtraWorkSpace {
    fn drop(&mut self) {
        if let Some(cb) = self.callback.take() {
            cb();
        }
    }
}

impl ExtraWorkSpace {
    pub fn initialize(
        &mut self,
        max_check: i32,
        hash_exp: i32,
        internal_result_num: usize,
        max_page_bytes: usize,
        block_io: bool,
        enable_data_compression: bool,
    ) {
        self.deduper
            .init(max_check as SizeType, hash_exp.max(0) as usize);
        self.clear(
            internal_result_num,
            max_page_bytes,
            block_io,
            enable_data_compression,
        );
        self.relaxed_mono = false;
        self.version_read_policy = VersionReadPolicy::UseCache;
    }

    pub fn clear(
        &mut self,
        internal_result_num: usize,
        max_page_bytes: usize,
        block_io: bool,
        enable_data_compression: bool,
    ) {
        let need_resize = internal_result_num > self.page_buffers.len()
            || self
                .page_buffers
                .first()
                .map(|b| max_page_bytes > b.len())
                .unwrap_or(true);
        if need_resize {
            self.posting_ids.reserve(internal_result_num);
            self.posting_lengths.reserve(internal_result_num);
            self.page_buffers.resize_with(internal_result_num, Vec::new);
            for buf in &mut self.page_buffers {
                if buf.len() < max_page_bytes {
                    buf.resize(max_page_bytes, 0);
                }
            }
            self.block_io = block_io;
        }
        self.deduper.clear();
        self.active_iterator_layer = None;
        self.enable_data_compression = enable_data_compression;
        if enable_data_compression && self.decompress_buffer.len() < max_page_bytes {
            self.decompress_buffer.resize(max_page_bytes, 0);
        }
        self.version_read_policy = VersionReadPolicy::UseCache;
    }

    #[inline]
    pub fn check_and_set(&mut self, vid: SizeType) -> bool {
        if let Some(layer_idx) = self.active_iterator_layer {
            if let Some(state) = self.iterator_layer_states.get_mut(layer_idx) {
                return state.deduper.check_and_set(vid);
            }
        }
        self.deduper.check_and_set(vid)
    }

    pub fn reset_iterator_state(&mut self, layer_count: usize, max_check: i32, hash_exp: i32) {
        self.iterator_layer_states.clear();
        self.iterator_layer_states.reserve(layer_count);
        for _ in 0..layer_count {
            self.iterator_layer_states
                .push(IteratorLayerState::new(max_check, hash_exp));
        }
        self.active_iterator_layer = None;
        self.iterator_head_initialized = false;
        self.loaded_posting_num = 0;
        self.relaxed_mono = false;
    }
}
