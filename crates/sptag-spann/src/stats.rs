//! SPANN `SearchStats` and `IndexStats` matching `AnnService/inc/Core/SPANN/IExtraSearcher.h`.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

pub const SEARCH_LATENCY_BREAKDOWN_LAYERS: usize = 16;
pub const HIST_BUCKETS: usize = 22;

#[derive(Debug, Clone)]
pub struct SearchStats {
    pub check: i32,
    pub ex_check: i32,
    pub total_list_elements_count: i32,
    pub disk_io_count: i32,
    pub disk_access_count: i32,
    pub total_search_latency: f64,
    pub total_latency: f64,
    pub ex_latency: f64,
    pub async_latency0: f64,
    pub async_latency1: f64,
    pub async_latency2: f64,
    pub queue_latency: f64,
    pub sleep_latency: f64,
    pub comp_latency: f64,
    pub disk_read_latency: f64,
    pub version_map_latency: f64,
    pub ex_set_up_latency: f64,
    pub layer_setup_latency: [f64; SEARCH_LATENCY_BREAKDOWN_LAYERS],
    pub layer_posting_read_latency: [f64; SEARCH_LATENCY_BREAKDOWN_LAYERS],
    pub layer_comp_latency: [f64; SEARCH_LATENCY_BREAKDOWN_LAYERS],
    pub layer_version_map_latency: [f64; SEARCH_LATENCY_BREAKDOWN_LAYERS],
    pub layer_total_latency: [f64; SEARCH_LATENCY_BREAKDOWN_LAYERS],
    pub layer_posting_count: [i32; SEARCH_LATENCY_BREAKDOWN_LAYERS],
    pub layer_list_elements_count: [i32; SEARCH_LATENCY_BREAKDOWN_LAYERS],
    pub layer_version_check_count: [i32; SEARCH_LATENCY_BREAKDOWN_LAYERS],
    pub layer_disk_access_count: [i32; SEARCH_LATENCY_BREAKDOWN_LAYERS],
    pub search_request_time: Option<Instant>,
    pub thread_id: i32,
}

impl Default for SearchStats {
    fn default() -> Self {
        Self {
            check: 0,
            ex_check: 0,
            total_list_elements_count: 0,
            disk_io_count: 0,
            disk_access_count: 0,
            total_search_latency: 0.0,
            total_latency: 0.0,
            ex_latency: 0.0,
            async_latency0: 0.0,
            async_latency1: 0.0,
            async_latency2: 0.0,
            queue_latency: 0.0,
            sleep_latency: 0.0,
            comp_latency: 0.0,
            disk_read_latency: 0.0,
            version_map_latency: 0.0,
            ex_set_up_latency: 0.0,
            layer_setup_latency: [0.0; SEARCH_LATENCY_BREAKDOWN_LAYERS],
            layer_posting_read_latency: [0.0; SEARCH_LATENCY_BREAKDOWN_LAYERS],
            layer_comp_latency: [0.0; SEARCH_LATENCY_BREAKDOWN_LAYERS],
            layer_version_map_latency: [0.0; SEARCH_LATENCY_BREAKDOWN_LAYERS],
            layer_total_latency: [0.0; SEARCH_LATENCY_BREAKDOWN_LAYERS],
            layer_posting_count: [0; SEARCH_LATENCY_BREAKDOWN_LAYERS],
            layer_list_elements_count: [0; SEARCH_LATENCY_BREAKDOWN_LAYERS],
            layer_version_check_count: [0; SEARCH_LATENCY_BREAKDOWN_LAYERS],
            layer_disk_access_count: [0; SEARCH_LATENCY_BREAKDOWN_LAYERS],
            search_request_time: None,
            thread_id: 0,
        }
    }
}

impl SearchStats {
    pub fn reset_breakdown(&mut self) {
        self.layer_setup_latency.fill(0.0);
        self.layer_posting_read_latency.fill(0.0);
        self.layer_comp_latency.fill(0.0);
        self.layer_version_map_latency.fill(0.0);
        self.layer_total_latency.fill(0.0);
        self.layer_posting_count.fill(0);
        self.layer_list_elements_count.fill(0);
        self.layer_version_check_count.fill(0);
        self.layer_disk_access_count.fill(0);
    }

    #[inline]
    pub fn is_valid_breakdown_layer(layer: usize) -> bool {
        layer < SEARCH_LATENCY_BREAKDOWN_LAYERS
    }
}

fn new_hist() -> [AtomicU64; HIST_BUCKETS] {
    std::array::from_fn(|_| AtomicU64::new(0))
}

/// SPFresh background task & diagnostic metrics (`IndexStats` in `IExtraSearcher.h`).
pub struct IndexStats {
    pub head_miss: AtomicU32,
    pub append_task_num: AtomicU32,
    pub split_num: AtomicU32,
    pub the_same_head_num: AtomicU32,
    pub reassign_num: AtomicU32,
    pub garbage_num: AtomicU32,
    pub reassign_scan_num: AtomicU64,
    pub merge_num: AtomicU32,

    pub append_lock_wait_us: [AtomicU64; HIST_BUCKETS],
    pub append_get_us: [AtomicU64; HIST_BUCKETS],
    pub append_put_us: [AtomicU64; HIST_BUCKETS],
    pub append_posting_bytes: [AtomicU64; HIST_BUCKETS],
    pub split_lock_wait_us: [AtomicU64; HIST_BUCKETS],
    pub append_lock_wait_total_us: AtomicU64,
    pub append_get_total_us: AtomicU64,
    pub append_put_total_us: AtomicU64,
    pub append_posting_bytes_total: AtomicU64,
    pub split_lock_wait_total_us: AtomicU64,
    pub append_rmw_sample_count: AtomicU64,
    pub split_lock_sample_count: AtomicU64,

    pub reassign_job_latency_us: [AtomicU64; HIST_BUCKETS],
    pub reassign_job_latency_total_us: AtomicU64,
    pub reassign_job_sample_count: AtomicU64,
    pub reassign_submitted_from_merge: AtomicU64,
    pub reassign_submitted_from_split_batch: AtomicU64,

    pub append_pre_bytes: [AtomicU64; HIST_BUCKETS],
    pub append_pre_bytes_total: AtomicU64,
    pub append_triggered_split: AtomicU64,
    pub append_near_threshold: AtomicU64,
    pub append_get_fail: AtomicU64,

    pub mc_append_us: [AtomicU64; HIST_BUCKETS],
    pub mc_get_count_miss_us: [AtomicU64; HIST_BUCKETS],
    pub mc_split_del_us: [AtomicU64; HIST_BUCKETS],
    pub mc_split_put_base_us: [AtomicU64; HIST_BUCKETS],
    pub mc_split_set_count_us: [AtomicU64; HIST_BUCKETS],
    pub mc_append_total_us: AtomicU64,
    pub mc_get_count_miss_total_us: AtomicU64,
    pub mc_split_del_total_us: AtomicU64,
    pub mc_split_put_base_total_us: AtomicU64,
    pub mc_split_set_count_total_us: AtomicU64,
    pub mc_append_sample_count: AtomicU64,
    pub mc_get_count_cache_hit: AtomicU64,
    pub mc_get_count_cache_miss: AtomicU64,
    pub mc_split_write_sample_count: AtomicU64,
}

impl Default for IndexStats {
    fn default() -> Self {
        Self {
            head_miss: AtomicU32::new(0),
            append_task_num: AtomicU32::new(0),
            split_num: AtomicU32::new(0),
            the_same_head_num: AtomicU32::new(0),
            reassign_num: AtomicU32::new(0),
            garbage_num: AtomicU32::new(0),
            reassign_scan_num: AtomicU64::new(0),
            merge_num: AtomicU32::new(0),
            append_lock_wait_us: new_hist(),
            append_get_us: new_hist(),
            append_put_us: new_hist(),
            append_posting_bytes: new_hist(),
            split_lock_wait_us: new_hist(),
            append_lock_wait_total_us: AtomicU64::new(0),
            append_get_total_us: AtomicU64::new(0),
            append_put_total_us: AtomicU64::new(0),
            append_posting_bytes_total: AtomicU64::new(0),
            split_lock_wait_total_us: AtomicU64::new(0),
            append_rmw_sample_count: AtomicU64::new(0),
            split_lock_sample_count: AtomicU64::new(0),
            reassign_job_latency_us: new_hist(),
            reassign_job_latency_total_us: AtomicU64::new(0),
            reassign_job_sample_count: AtomicU64::new(0),
            reassign_submitted_from_merge: AtomicU64::new(0),
            reassign_submitted_from_split_batch: AtomicU64::new(0),
            append_pre_bytes: new_hist(),
            append_pre_bytes_total: AtomicU64::new(0),
            append_triggered_split: AtomicU64::new(0),
            append_near_threshold: AtomicU64::new(0),
            append_get_fail: AtomicU64::new(0),
            mc_append_us: new_hist(),
            mc_get_count_miss_us: new_hist(),
            mc_split_del_us: new_hist(),
            mc_split_put_base_us: new_hist(),
            mc_split_set_count_us: new_hist(),
            mc_append_total_us: AtomicU64::new(0),
            mc_get_count_miss_total_us: AtomicU64::new(0),
            mc_split_del_total_us: AtomicU64::new(0),
            mc_split_put_base_total_us: AtomicU64::new(0),
            mc_split_set_count_total_us: AtomicU64::new(0),
            mc_append_sample_count: AtomicU64::new(0),
            mc_get_count_cache_hit: AtomicU64::new(0),
            mc_get_count_cache_miss: AtomicU64::new(0),
            mc_split_write_sample_count: AtomicU64::new(0),
        }
    }
}

impl IndexStats {
    #[inline]
    pub fn hist_bucket_of(v: u64) -> usize {
        if v == 0 {
            return 0;
        }
        let b = (63 - v.leading_zeros()) as usize;
        b.min(HIST_BUCKETS - 1)
    }

    #[inline]
    pub fn hist_add(hist: &[AtomicU64; HIST_BUCKETS], v: u64) {
        hist[Self::hist_bucket_of(v)].fetch_add(1, Ordering::Relaxed);
    }

    pub fn format_hist(
        label: &str,
        hist: &[AtomicU64; HIST_BUCKETS],
        total_sum: u64,
        sample_count: u64,
        unit: &str,
    ) -> String {
        let avg = if sample_count > 0 {
            total_sum as f64 / sample_count as f64
        } else {
            0.0
        };
        let mut s = format!(
            "  {}: count={} avg={:.2}{} histo[bucket=count]:",
            label, sample_count, avg, unit
        );
        for (i, bucket) in hist.iter().enumerate() {
            let c = bucket.load(Ordering::Relaxed);
            if c == 0 {
                continue;
            }
            let lo = if i == 0 { 0u64 } else { 1u64 << i };
            let cmp = if i + 1 == HIST_BUCKETS { ">=" } else { "" };
            s.push_str(&format!(" {}{}+:{}", lo, cmp, c));
        }
        s
    }

    pub fn reset_counters(&self) {
        self.split_num.store(0, Ordering::Relaxed);
        self.head_miss.store(0, Ordering::Relaxed);
        self.the_same_head_num.store(0, Ordering::Relaxed);
        self.reassign_num.store(0, Ordering::Relaxed);
        self.reassign_scan_num.store(0, Ordering::Relaxed);
        self.merge_num.store(0, Ordering::Relaxed);
        self.garbage_num.store(0, Ordering::Relaxed);
        self.append_task_num.store(0, Ordering::Relaxed);
    }
}
