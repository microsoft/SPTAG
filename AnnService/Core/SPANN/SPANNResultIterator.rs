//! `SpannResultIterator<T>` stateful monotone/relaxed iterator across SPANN head and posting layers.
//! Owned by Wave 2 `w2-spann-dynamic`.

use crate::Core::SPANN::shared_index_state::SharedIndexState;
use crate::Core::SPANN::iextra_searcher::IExtraSearcher;
use crate::Core::SPANN::extra_workspace::ExtraWorkSpace;
use crate::Core::{
    BasicResult, ErrorCode, QueryResult, SptagResult, VectorElement, VersionReadPolicy, MAX_SIZE,
};
use crate::Core::Graph::{basic_result_less, prepare_query_quantized_target, ResultIterator};
use std::cmp::Ordering as CmpOrdering;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::sync::Arc;

pub struct SpannResultIterator<T: VectorElement> {
    state: Option<Arc<SharedIndexState<T>>>,
    head_iter: Option<ResultIterator>,
    extra_ws: Option<ExtraWorkSpace>,
    pending_heads: VecDeque<BasicResult>,
    target: Vec<u8>,
    quantized_target: Option<Vec<u8>>,
    search_deleted: bool,
    is_first_result: bool,
    relaxed_mono: bool,
    last_error: ErrorCode,
    _marker: PhantomData<T>,
}

impl<T: VectorElement> Drop for SpannResultIterator<T> {
    fn drop(&mut self) {
        self.close();
    }
}

impl<T: VectorElement> SpannResultIterator<T> {
    pub fn stub_empty() -> Self {
        Self {
            state: None,
            head_iter: None,
            extra_ws: None,
            pending_heads: VecDeque::new(),
            target: Vec::new(),
            quantized_target: None,
            search_deleted: false,
            is_first_result: true,
            relaxed_mono: false,
            last_error: ErrorCode::Success,
            _marker: PhantomData,
        }
    }

    pub(crate) fn new(
        state: Arc<SharedIndexState<T>>,
        head_iter: ResultIterator,
        extra_ws: ExtraWorkSpace,
        target: Vec<u8>,
        search_deleted: bool,
    ) -> Self {
        Self {
            state: Some(state),
            head_iter: Some(head_iter),
            extra_ws: Some(extra_ws),
            pending_heads: VecDeque::new(),
            target,
            quantized_target: None,
            search_deleted,
            is_first_result: true,
            relaxed_mono: false,
            last_error: ErrorCode::Success,
            _marker: PhantomData,
        }
    }

    /// Returns up to `batch` next nearest neighbor `BasicResult`s (with metadata populated).
    pub fn next_batch(&mut self, batch: usize) -> Vec<BasicResult> {
        if batch == 0 {
            return Vec::new();
        }
        let qr = self.next(batch);
        qr.results
            .into_iter()
            .filter(|r| r.vid >= 0)
            .collect()
    }

    /// Alias matching C++ `SPANNResultIterator::Next(batch)` returning a `QueryResult`.
    pub fn next(&mut self, batch: usize) -> QueryResult {
        let eff_batch = batch.max(1);
        let mut out_qr = QueryResult::new(&self.target, eff_batch, true);

        let (Some(state), Some(head_iter), Some(extra_ws)) = (
            self.state.clone(),
            self.head_iter.as_mut(),
            self.extra_ws.as_mut(),
        ) else {
            out_qr.results.clear();
            out_qr.result_num = 0;
            return out_qr;
        };

        if !state.ready.load(std::sync::atomic::Ordering::Acquire) {
            self.last_error = ErrorCode::EmptyIndex;
            out_qr.results.clear();
            out_qr.result_num = 0;
            return out_qr;
        }

        let searchers: Vec<Arc<dyn IExtraSearcher>> = state.extra_searchers.read().clone();
        if searchers.is_empty() {
            self.last_error = ErrorCode::EmptyIndex;
            out_qr.results.clear();
            out_qr.result_num = 0;
            return out_qr;
        }

        let opts = state.options.read().clone();
        let internal_num = opts.search_internal_result_num.max(1) as usize;
        let refill_batch = (internal_num / 2).max(1);
        let head_batch = (opts.head_batch.max(1) as usize).max(internal_num);
        let layer_count = searchers.len();

        if !self.is_first_result && extra_ws.iterator_layer_states.len() != layer_count {
            self.last_error = ErrorCode::Fail;
            out_qr.results.clear();
            out_qr.result_num = 0;
            return out_qr;
        }

        if self.is_first_result {
            extra_ws.reset_iterator_state(layer_count, opts.max_check.max(16), opts.hash_exp);
            extra_ws.version_read_policy = VersionReadPolicy::BypassCacheNoFill;
            if let Some(q) = state.quantizer.read().as_ref() {
                prepare_query_quantized_target(&mut out_qr, q);
                self.quantized_target = out_qr.quantized_target.clone();
            }
        } else {
            out_qr.quantized_target = self.quantized_target.clone();
        }

        let mut query_template = QueryResult::new(&self.target, 1, false);
        query_template.quantized_target = self.quantized_target.clone();

        let initial_desired = if self.is_first_result {
            internal_num
        } else {
            1
        };

        if let Err(err) = Self::ensure_layer_queue_filled(
            &state,
            &searchers,
            head_iter,
            &mut self.pending_heads,
            extra_ws,
            &query_template,
            0,
            initial_desired,
            internal_num,
            refill_batch,
            head_batch,
        ) {
            self.last_error = err;
            self.is_first_result = false;
            out_qr.results.clear();
            out_qr.result_num = 0;
            return out_qr;
        }
        self.is_first_result = false;

        let meta_opt = state.metadata.read().clone();
        let filter_arc = extra_ws.filter_func.clone();
        let mut collected: Vec<BasicResult> = Vec::with_capacity(eff_batch);

        while collected.len() < eff_batch {
            let cur_avail = extra_ws.iterator_layer_states[0].available();
            if cur_avail <= refill_batch {
                if let Err(err) = Self::ensure_layer_queue_filled(
                    &state,
                    &searchers,
                    head_iter,
                    &mut self.pending_heads,
                    extra_ws,
                    &query_template,
                    0,
                    cur_avail + refill_batch,
                    internal_num,
                    refill_batch,
                    head_batch,
                ) {
                    self.last_error = err;
                    break;
                }
            }

            if extra_ws.iterator_layer_states[0].available() == 0 {
                break;
            }

            extra_ws.relaxed_mono = extra_ws.loaded_posting_num > internal_num;
            let cursor = extra_ws.iterator_layer_states[0].cursor;
            extra_ws.iterator_layer_states[0].cursor += 1;
            let mut item = extra_ws.iterator_layer_states[0].results[cursor].clone();

            if !self.search_deleted && !state.extra_searchers.read()[0].contain_sample(item.vid) {
                continue;
            }

            if let Some(ref f) = filter_arc {
                let mbytes = meta_opt
                    .as_ref()
                    .and_then(|m| m.get_metadata(item.vid))
                    .unwrap_or_default();
                if !f(&mbytes) {
                    continue;
                }
                if out_qr.with_meta {
                    item.meta = mbytes;
                }
            } else if out_qr.with_meta {
                if let Some(ref m) = meta_opt {
                    item.meta = m.get_metadata(item.vid).unwrap_or_default();
                }
            }

            item.relax_mono = extra_ws.relaxed_mono;
            collected.push(item);
        }

        collected.sort_by(|a, b| {
            if basic_result_less(a, b) {
                CmpOrdering::Less
            } else if basic_result_less(b, a) {
                CmpOrdering::Greater
            } else {
                CmpOrdering::Equal
            }
        });
        self.relaxed_mono = extra_ws.relaxed_mono;
        self.last_error = ErrorCode::Success;
        out_qr.result_num = collected.len();
        out_qr.results = collected;
        out_qr
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_head_candidates(
        state: &SharedIndexState<T>,
        head_iter: &mut ResultIterator,
        pending_heads: &mut VecDeque<BasicResult>,
        extra_ws: &mut ExtraWorkSpace,
        desired_count: usize,
        internal_num: usize,
        head_batch: usize,
    ) -> Vec<BasicResult> {
        let mut out = Vec::with_capacity(desired_count);
        while out.len() < desired_count {
            if let Some(buffered) = pending_heads.pop_front() {
                out.push(buffered);
                continue;
            }
            let pull_batch = if extra_ws.iterator_head_initialized {
                head_batch
            } else {
                internal_num
            };
            let head_qr = head_iter.next_batch(pull_batch);
            extra_ws.iterator_head_initialized = true;
            if head_qr.results.is_empty() {
                break;
            }

            let mut pushed_any = false;
            for res in head_qr.results {
                if res.vid < 0 {
                    continue;
                }
                let Some(global_vid) = state.map_top_local_to_global(res.vid) else {
                    continue;
                };
                if global_vid < 0 || global_vid == MAX_SIZE {
                    continue;
                }
                let mut mapped = res;
                mapped.vid = global_vid;
                pushed_any = true;
                if out.len() < desired_count {
                    out.push(mapped);
                } else {
                    pending_heads.push_back(mapped);
                }
            }
            if !pushed_any {
                break;
            }
        }
        out
    }

    fn append_layer_results(
        searchers: &[Arc<dyn IExtraSearcher>],
        extra_ws: &mut ExtraWorkSpace,
        query_template: &QueryResult,
        layer: usize,
        postings: &[BasicResult],
    ) -> SptagResult<()> {
        if postings.is_empty() {
            return Ok(());
        }
        let Some(searcher) = searchers.get(layer) else {
            return Err(ErrorCode::Fail);
        };

        extra_ws.posting_ids.clear();
        extra_ws.posting_ids.reserve(postings.len());
        for p in postings {
            if p.vid >= 0 {
                extra_ws.posting_ids.push(p.vid);
            }
        }
        if extra_ws.posting_ids.is_empty() {
            return Ok(());
        }

        let mut fetched: Vec<BasicResult> = Vec::new();
        extra_ws.active_iterator_layer = Some(layer);
        let scan_res =
            searcher.search_index_iterative_scan(extra_ws, query_template, &mut fetched, layer == 0);
        extra_ws.active_iterator_layer = None;
        scan_res?;

        let layer_state = &mut extra_ws.iterator_layer_states[layer];
        layer_state.compact_consumed();
        let sort_begin = layer_state.cursor;
        layer_state.results.extend(fetched);
        layer_state.results[sort_begin..].sort_by(|a, b| {
            if basic_result_less(a, b) {
                CmpOrdering::Less
            } else if basic_result_less(b, a) {
                CmpOrdering::Greater
            } else {
                CmpOrdering::Equal
            }
        });

        if layer == 0 {
            extra_ws.loaded_posting_num += extra_ws.posting_ids.len();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn pop_layer_candidates(
        state: &SharedIndexState<T>,
        searchers: &[Arc<dyn IExtraSearcher>],
        head_iter: &mut ResultIterator,
        pending_heads: &mut VecDeque<BasicResult>,
        extra_ws: &mut ExtraWorkSpace,
        query_template: &QueryResult,
        layer: usize,
        count: usize,
        internal_num: usize,
        refill_batch: usize,
        head_batch: usize,
    ) -> SptagResult<Vec<BasicResult>> {
        if layer >= searchers.len() || count == 0 {
            return Ok(Vec::new());
        }
        Self::ensure_layer_queue_filled(
            state,
            searchers,
            head_iter,
            pending_heads,
            extra_ws,
            query_template,
            layer,
            count,
            internal_num,
            refill_batch,
            head_batch,
        )?;
        let st = &mut extra_ws.iterator_layer_states[layer];
        let mut out = Vec::with_capacity(count);
        while out.len() < count && st.cursor < st.results.len() {
            out.push(st.results[st.cursor].clone());
            st.cursor += 1;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_layer_queue_filled(
        state: &SharedIndexState<T>,
        searchers: &[Arc<dyn IExtraSearcher>],
        head_iter: &mut ResultIterator,
        pending_heads: &mut VecDeque<BasicResult>,
        extra_ws: &mut ExtraWorkSpace,
        query_template: &QueryResult,
        layer: usize,
        desired: usize,
        internal_num: usize,
        refill_batch: usize,
        head_batch: usize,
    ) -> SptagResult<()> {
        let layer_count = searchers.len();
        if layer >= layer_count {
            return Err(ErrorCode::Fail);
        }

        while extra_ws.iterator_layer_states[layer].available() < desired {
            let fetch_batch = if extra_ws.iterator_layer_states[layer].results.is_empty()
                && extra_ws.iterator_layer_states[layer].cursor == 0
            {
                internal_num
            } else {
                refill_batch
            };

            let postings = if layer == layer_count - 1 {
                Self::fetch_head_candidates(
                    state,
                    head_iter,
                    pending_heads,
                    extra_ws,
                    fetch_batch,
                    internal_num,
                    head_batch,
                )
            } else {
                Self::pop_layer_candidates(
                    state,
                    searchers,
                    head_iter,
                    pending_heads,
                    extra_ws,
                    query_template,
                    layer + 1,
                    fetch_batch,
                    internal_num,
                    refill_batch,
                    head_batch,
                )?
            };

            if postings.is_empty() {
                break;
            }

            let old_len = extra_ws.iterator_layer_states[layer].results.len();
            Self::append_layer_results(searchers, extra_ws, query_template, layer, &postings)?;
            let new_len = extra_ws.iterator_layer_states[layer].results.len();
            if new_len == old_len && postings.len() < refill_batch {
                break;
            }
        }
        Ok(())
    }

    pub fn get_relaxed_mono(&self) -> bool {
        self.relaxed_mono
    }

    pub fn get_error_code(&self) -> ErrorCode {
        self.last_error
    }

    pub fn get_target(&self) -> &[u8] {
        &self.target
    }

    pub fn close(&mut self) {
        if let Some(mut hi) = self.head_iter.take() {
            hi.close();
        }
        if let (Some(ws), Some(state)) = (self.extra_ws.take(), self.state.take()) {
            state.return_extra_workspace(ws);
        }
        self.pending_heads.clear();
    }
}

