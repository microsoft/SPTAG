use crate::Core::result_iterator::ResultIterator;
use crate::Core::{BasicResult, SizeType, VectorIndex, MAX_DIST};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::sync::Arc;
use std::time::Instant;

pub type RankFn = Arc<dyn Fn(&[f32]) -> f32 + Send + Sync>;

#[derive(Clone, Copy, Debug)]
struct PqItem {
    score: f32,
    vid: SizeType,
}

impl PartialEq for PqItem {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.vid == other.vid
    }
}

impl Eq for PqItem {}

impl PartialOrd for PqItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PqItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| self.vid.cmp(&other.vid))
    }
}

/// Multi-attribute / multi-stream threshold scan matching `SPTAG::MultiIndexScan`.
pub struct MultiIndexScan {
    index_iters: Vec<Option<ResultIterator>>,
    fwd_luts: Vec<Arc<dyn VectorIndex>>,
    eval_targets: Vec<Vec<u8>>,
    seen_set: HashSet<SizeType>,
    weights: Vec<f32>,
    rank_fn: Option<RankFn>,
    k: usize,
    use_timer: bool,
    term_cond_val: u64,
    search_limit: usize,
    t_start: Instant,
    consecutive_drops: usize,
    terminate: bool,
    pq: BinaryHeap<PqItem>,
    output_stk: Vec<PqItem>,
}

impl Default for MultiIndexScan {
    fn default() -> Self {
        Self::empty()
    }
}

impl MultiIndexScan {
    pub fn empty() -> Self {
        Self {
            index_iters: Vec::new(),
            fwd_luts: Vec::new(),
            eval_targets: Vec::new(),
            seen_set: HashSet::new(),
            weights: Vec::new(),
            rank_fn: None,
            k: 0,
            use_timer: false,
            term_cond_val: 0,
            search_limit: 0,
            t_start: Instant::now(),
            consecutive_drops: 0,
            terminate: true,
            pq: BinaryHeap::new(),
            output_stk: Vec::new(),
        }
    }

    pub fn new(
        indices: Vec<Arc<dyn VectorIndex>>,
        targets: Vec<Vec<u8>>,
        k: usize,
        rank_fn: Option<RankFn>,
        use_timer: bool,
        term_cond_val: u64,
        search_limit: usize,
    ) -> Self {
        let mut scan = Self::empty();
        scan.setup(
            indices,
            targets,
            Vec::new(),
            rank_fn,
            k,
            use_timer,
            term_cond_val,
            search_limit,
        );
        scan
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_weights(
        indices: Vec<Arc<dyn VectorIndex>>,
        targets: Vec<Vec<u8>>,
        weights: Vec<f32>,
        k: usize,
        use_timer: bool,
        term_cond_val: u64,
        search_limit: usize,
    ) -> Self {
        let mut scan = Self::empty();
        scan.init(
            indices,
            targets,
            weights,
            k,
            use_timer,
            term_cond_val,
            search_limit,
        );
        scan
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init(
        &mut self,
        indices: Vec<Arc<dyn VectorIndex>>,
        targets: Vec<Vec<u8>>,
        weights: Vec<f32>,
        k: usize,
        use_timer: bool,
        term_cond_val: u64,
        search_limit: usize,
    ) {
        self.setup(
            indices,
            targets,
            weights,
            None,
            k,
            use_timer,
            term_cond_val,
            search_limit,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn setup(
        &mut self,
        indices: Vec<Arc<dyn VectorIndex>>,
        targets: Vec<Vec<u8>>,
        weights: Vec<f32>,
        rank_fn: Option<RankFn>,
        k: usize,
        use_timer: bool,
        term_cond_val: u64,
        search_limit: usize,
    ) {
        self.close();
        let n = indices.len().min(targets.len());
        self.fwd_luts = indices.into_iter().take(n).collect();
        self.eval_targets.clear();
        self.index_iters.clear();

        for i in 0..n {
            let idx = &self.fwd_luts[i];
            let raw_t = &targets[i];
            let eval_t = if let Some(q) = idx.get_quantizer() {
                let mut qbuf = vec![0u8; q.quantize_size()];
                q.quantize_vector(raw_t, &mut qbuf, q.get_enable_adc());
                qbuf
            } else {
                raw_t.clone()
            };
            self.eval_targets.push(eval_t);
            self.index_iters
                .push(ResultIterator::from_index(idx, raw_t, true, None, 0));
        }

        self.seen_set.clear();
        self.weights = weights;
        self.rank_fn = rank_fn;
        self.k = k;
        self.use_timer = use_timer;
        self.term_cond_val = term_cond_val;
        self.search_limit = search_limit;
        self.t_start = Instant::now();
        self.consecutive_drops = 0;
        self.pq.clear();
        self.output_stk.clear();
        self.terminate = n == 0 || k == 0 || self.index_iters.iter().any(|it| it.is_none());
    }

    #[inline]
    fn compute_rank_score(&self, dists: &[f32]) -> f32 {
        if let Some(f) = &self.rank_fn {
            f(dists)
        } else if !self.weights.is_empty() {
            dists
                .iter()
                .zip(self.weights.iter())
                .map(|(d, w)| d * w)
                .sum()
        } else {
            dists.iter().copied().sum()
        }
    }

    #[inline]
    fn forward_distance(&self, col: usize, vid: SizeType) -> f32 {
        let idx = &self.fwd_luts[col];
        match idx.get_sample_bytes(vid) {
            Some(sample) => idx.compute_distance(&self.eval_targets[col], &sample),
            None => MAX_DIST,
        }
    }

    /// Pulls the next top-ranked `BasicResult` in ascending fused score order.
    pub fn next_item(&mut self) -> Option<BasicResult> {
        let num_cols = self.index_iters.len();
        while !self.terminate {
            for i in 0..num_cols {
                let Some(iter) = self.index_iters[i].as_mut() else {
                    self.terminate = true;
                    break;
                };
                let results = iter.next_batch(1);
                if results.result_num == 0 || results.results.is_empty() || results.results[0].vid < 0 {
                    self.terminate = true;
                    break;
                }
                let vid = results.results[0].vid;
                let dist = results.results[0].dist;

                if !self.seen_set.contains(&vid) {
                    let mut dists = vec![0.0_f32; num_cols];
                    dists[i] = dist;
                    for (j, slot) in dists.iter_mut().enumerate() {
                        if j != i {
                            *slot = self.forward_distance(j, vid);
                        }
                    }
                    let score = self.compute_rank_score(&dists);

                    if self.pq.len() == self.k
                        && self.pq.peek().is_some_and(|top| top.score <= score)
                    {
                        self.consecutive_drops += 1;
                    } else {
                        self.consecutive_drops = 0;
                        if self.pq.len() == self.k {
                            self.pq.pop();
                        }
                        self.pq.push(PqItem { score, vid });
                    }
                    self.seen_set.insert(vid);
                }
            }

            if self.use_timer {
                if self.t_start.elapsed().as_millis() >= self.term_cond_val as u128 {
                    self.terminate = true;
                }
            } else if self.consecutive_drops >= self.term_cond_val as usize {
                self.terminate = true;
            } else if self.search_limit > 0 && self.seen_set.len() >= self.search_limit {
                self.terminate = true;
            }
        }

        while let Some(top) = self.pq.pop() {
            self.output_stk.push(top);
        }

        let item = self.output_stk.pop()?;
        Some(BasicResult::new(item.vid, item.score))
    }

    /// Out-parameter signature matching C++ `bool MultiIndexScan::Next(BasicResult& result)`.
    pub fn next_result(&mut self, result: &mut BasicResult) -> bool {
        if let Some(item) = self.next_item() {
            *result = item;
            true
        } else {
            false
        }
    }

    pub fn close(&mut self) {
        for slot in &mut self.index_iters {
            if let Some(mut it) = slot.take() {
                it.close();
            }
        }
    }
}

impl Iterator for MultiIndexScan {
    type Item = BasicResult;
    fn next(&mut self) -> Option<Self::Item> {
        self.next_item()
    }
}

impl Drop for MultiIndexScan {
    fn drop(&mut self) {
        self.close();
    }
}
