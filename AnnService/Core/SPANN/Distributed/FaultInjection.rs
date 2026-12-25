//! Deterministic execution-boundary fault-injection framework (`FaultController`, `FaultRule`,
//! `FaultRuleHandle`, `FaultStorage`) ported from C++ `Test/inc/FailureTestAPI.h` &
//! `Test/inc/FailureTestStorage.h` and extended for both in-process unit tests and
//! multi-container daemon fault injection (`/v1/fault/*`).

use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::Core::{CasResult, ErrorCode, KeyValueIO, SizeType, SptagResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaultAction {
    /// Fail immediately with default or mapped error code.
    Fail,
    /// Block execution at the boundary until `resume()` or `clear()` is called.
    Pause,
    /// Simulate deadline / timeout error (`ErrorCode::SocketTimeout` or `DiskIOFail`).
    Timeout,
    /// Simulate worker admission / memory exhaustion (`ErrorCode::MemoryOverFlow`).
    ResourceExhausted,
}

impl Default for FaultAction {
    fn default() -> Self {
        Self::Fail
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaultRule {
    /// Execution flow graph boundary name (e.g. `"storage.put.before"`, `"worker.split.after_child1"`).
    pub point: String,
    /// `-1` matches any subject (HeadID / VID / ShardID / NodeIndex); `>= 0` matches exact subject.
    #[serde(default = "default_subject")]
    pub subject: i64,
    /// 1-based occurrence index to start triggering on (`1` = first matching hit).
    #[serde(default = "default_occurrence")]
    pub occurrence: u64,
    /// Number of hits to inject (`1` = one-shot, `u64::MAX` = persistent until cleared).
    #[serde(default = "default_count")]
    pub count: u64,
    #[serde(default)]
    pub action: FaultAction,
}

fn default_subject() -> i64 {
    -1
}
fn default_occurrence() -> u64 {
    1
}
fn default_count() -> u64 {
    1
}

impl FaultRule {
    pub fn one_shot(point: impl Into<String>, subject: i64, occurrence: u64, action: FaultAction) -> Self {
        Self {
            point: point.into(),
            subject,
            occurrence: occurrence.max(1),
            count: 1,
            action,
        }
    }

    pub fn persistent(point: impl Into<String>, subject: i64, action: FaultAction) -> Self {
        Self {
            point: point.into(),
            subject,
            occurrence: 1,
            count: u64::MAX,
            action,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaultEvent {
    pub sequence: u64,
    pub point: String,
    pub subject: i64,
    pub injected: bool,
    pub action: Option<FaultAction>,
    pub rule_id: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultWaitResult {
    Paused,
    FinishedWithoutHit,
    Cancelled,
    TimedOut,
}

struct ActiveRuleState {
    id: u64,
    rule: FaultRule,
    scoped: bool,
    seen_matches: u64,
    injected_hits: u64,
    paused_threads: usize,
    resumed: bool,
    cancelled: bool,
    finished: bool,
}

struct ControllerInner {
    rules: Vec<Arc<Mutex<ActiveRuleState>>>,
    next_rule_id: u64,
    next_seq: u64,
    events: Vec<FaultEvent>,
}

thread_local! {
    static SCOPED_RULE_ID: Cell<u64> = const { Cell::new(0) };
}

/// Deterministic fault-injection controller with zero-overhead fast path when unarmed.
pub struct FaultController {
    armed_count: AtomicUsize,
    inner: Mutex<ControllerInner>,
    cv: Condvar,
}

impl FaultController {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            armed_count: AtomicUsize::new(0),
            inner: Mutex::new(ControllerInner {
                rules: Vec::new(),
                next_rule_id: 1,
                next_seq: 1,
                events: Vec::new(),
            }),
            cv: Condvar::new(),
        })
    }

    #[inline]
    pub fn is_armed(&self) -> bool {
        self.armed_count.load(Ordering::Relaxed) > 0
    }

    pub fn arm(self: &Arc<Self>, rule: FaultRule) -> u64 {
        let mut g = self.inner.lock();
        let id = g.next_rule_id;
        g.next_rule_id += 1;
        g.rules.push(Arc::new(Mutex::new(ActiveRuleState {
            id,
            rule,
            scoped: false,
            seen_matches: 0,
            injected_hits: 0,
            paused_threads: 0,
            resumed: false,
            cancelled: false,
            finished: false,
        })));
        self.armed_count.store(g.rules.len(), Ordering::Release);
        id
    }

    pub fn arm_scoped(self: &Arc<Self>, rule: FaultRule) -> FaultRuleHandle {
        let mut g = self.inner.lock();
        let id = g.next_rule_id;
        g.next_rule_id += 1;
        let st = Arc::new(Mutex::new(ActiveRuleState {
            id,
            rule,
            scoped: true,
            seen_matches: 0,
            injected_hits: 0,
            paused_threads: 0,
            resumed: false,
            cancelled: false,
            finished: false,
        }));
        g.rules.push(Arc::clone(&st));
        self.armed_count.store(g.rules.len(), Ordering::Release);
        FaultRuleHandle {
            controller: Arc::clone(self),
            state: st,
        }
    }

    /// Evaluates boundary `(point, subject)`. Returns `Some(FaultAction)` if a fault was injected
    /// (`Fail`, `Timeout`, `ResourceExhausted`), or `None` if execution should proceed normally
    /// (including after a `Pause` rule is resumed).
    #[inline]
    pub fn hit(&self, point: &str, subject: i64) -> Option<FaultAction> {
        if !self.is_armed() {
            return None;
        }
        self.hit_slow(point, subject)
    }

    fn hit_slow(&self, point: &str, subject: i64) -> Option<FaultAction> {
        let thread_rule_id = SCOPED_RULE_ID.with(|c| c.get());
        let mut matched_state: Option<(Arc<Mutex<ActiveRuleState>>, FaultAction, u64)> = None;

        {
            let mut g = self.inner.lock();
            let seq = g.next_seq;
            g.next_seq += 1;

            let mut recorded_rule_id = 0u64;
            let mut recorded_injected = false;
            let mut recorded_action = None;

            for st_arc in &g.rules {
                let mut st = st_arc.lock();
                if st.cancelled || st.finished {
                    continue;
                }
                if st.scoped && st.id != thread_rule_id {
                    continue;
                }
                if recorded_rule_id == 0 && (!st.scoped || st.id == thread_rule_id) {
                    recorded_rule_id = st.id;
                }
                // Prefix wildcard support (`"storage.put.*"` matches `"storage.put.before"`).
                let point_matches = if let Some(prefix) = st.rule.point.strip_suffix('*') {
                    point.starts_with(prefix)
                } else {
                    st.rule.point == point
                };
                if !point_matches {
                    continue;
                }
                if st.rule.subject != -1 && st.rule.subject != subject {
                    continue;
                }
                st.seen_matches += 1;
                if st.seen_matches < st.rule.occurrence {
                    continue;
                }
                if st.injected_hits >= st.rule.count {
                    continue;
                }
                st.injected_hits += 1;
                recorded_rule_id = st.id;
                recorded_injected = true;
                recorded_action = Some(st.rule.action);
                if st.rule.action == FaultAction::Pause && !st.resumed {
                    st.paused_threads += 1;
                }
                matched_state = Some((Arc::clone(st_arc), st.rule.action, st.id));
                break;
            }

            if g.events.len() < 4096 {
                g.events.push(FaultEvent {
                    sequence: seq,
                    point: point.to_string(),
                    subject,
                    injected: recorded_injected,
                    action: recorded_action,
                    rule_id: recorded_rule_id,
                });
            }
            if matched_state.is_some() {
                self.cv.notify_all();
            }
        }

        let Some((st_arc, action, _rid)) = matched_state else {
            return None;
        };

        if action == FaultAction::Pause {
            let mut guard = self.inner.lock();
            loop {
                let done = {
                    let st = st_arc.lock();
                    st.resumed || st.cancelled
                };
                if done {
                    let mut st = st_arc.lock();
                    st.paused_threads = st.paused_threads.saturating_sub(1);
                    self.cv.notify_all();
                    break;
                }
                self.cv.wait(&mut guard);
            }
            return None;
        }

        Some(action)
    }

    pub fn resume_rule(&self, rule_id: u64) -> bool {
        let g = self.inner.lock();
        let mut found = false;
        for st_arc in &g.rules {
            let mut st = st_arc.lock();
            if st.id == rule_id {
                st.resumed = true;
                found = true;
            }
        }
        if found {
            self.cv.notify_all();
        }
        found
    }

    pub fn resume_all(&self) {
        let g = self.inner.lock();
        for st_arc in &g.rules {
            st_arc.lock().resumed = true;
        }
        self.cv.notify_all();
    }

    pub fn remove_rule(&self, rule_id: u64) -> bool {
        let mut g = self.inner.lock();
        let mut removed = false;
        g.rules.retain(|st_arc| {
            let mut st = st_arc.lock();
            if st.id == rule_id {
                st.cancelled = true;
                st.resumed = true;
                removed = true;
                false
            } else {
                true
            }
        });
        self.armed_count.store(g.rules.len(), Ordering::Release);
        self.cv.notify_all();
        removed
    }

    /// Clears all rules, wakes any paused threads safely, and resets recorded events.
    pub fn clear(&self) {
        let mut g = self.inner.lock();
        for st_arc in &g.rules {
            let mut st = st_arc.lock();
            st.cancelled = true;
            st.resumed = true;
        }
        g.rules.clear();
        g.events.clear();
        self.armed_count.store(0, Ordering::Release);
        self.cv.notify_all();
    }

    pub fn events(&self) -> Vec<FaultEvent> {
        self.inner.lock().events.clone()
    }

    pub fn snapshot_json(&self) -> serde_json::Value {
        let g = self.inner.lock();
        let rules_json: Vec<serde_json::Value> = g
            .rules
            .iter()
            .map(|r| {
                let st = r.lock();
                serde_json::json!({
                    "id": st.id,
                    "point": st.rule.point,
                    "subject": st.rule.subject,
                    "occurrence": st.rule.occurrence,
                    "count": st.rule.count,
                    "action": st.rule.action,
                    "seen_matches": st.seen_matches,
                    "injected_hits": st.injected_hits,
                    "paused_threads": st.paused_threads,
                    "resumed": st.resumed,
                })
            })
            .collect();
        serde_json::json!({
            "armed_rules": rules_json,
            "events": g.events,
        })
    }
}

pub struct FaultRuleHandle {
    controller: Arc<FaultController>,
    state: Arc<Mutex<ActiveRuleState>>,
}

impl FaultRuleHandle {
    pub fn id(&self) -> u64 {
        self.state.lock().id
    }

    pub fn triggered(&self) -> bool {
        self.state.lock().injected_hits > 0
    }

    pub fn bind<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        let rid = self.id();
        struct ResetGuard(u64);
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                SCOPED_RULE_ID.with(|c| c.set(self.0));
            }
        }
        let prev = SCOPED_RULE_ID.with(|c| {
            let p = c.get();
            c.set(rid);
            p
        });
        let _g = ResetGuard(prev);
        f()
    }

    pub fn track<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        struct FinishGuard<'a>(&'a FaultRuleHandle);
        impl Drop for FinishGuard<'_> {
            fn drop(&mut self) {
                self.0.finish();
            }
        }
        let _fg = FinishGuard(self);
        self.bind(f)
    }

    pub fn finish(&self) {
        let _g = self.controller.inner.lock();
        self.state.lock().finished = true;
        self.controller.cv.notify_all();
    }

    pub fn resume(&self) {
        let _g = self.controller.inner.lock();
        self.state.lock().resumed = true;
        self.controller.cv.notify_all();
    }

    pub fn cancel(&self) {
        self.controller.remove_rule(self.id());
    }

    pub fn wait_for_paused_or_finished(&self, timeout: Duration) -> FaultWaitResult {
        let deadline = Instant::now() + timeout;
        let mut g = self.controller.inner.lock();
        loop {
            {
                let st = self.state.lock();
                if st.paused_threads > 0 {
                    return FaultWaitResult::Paused;
                }
                if st.cancelled {
                    return FaultWaitResult::Cancelled;
                }
                if st.finished {
                    return FaultWaitResult::FinishedWithoutHit;
                }
            }
            let now = Instant::now();
            if now >= deadline {
                return FaultWaitResult::TimedOut;
            }
            let _ = self.controller.cv.wait_for(&mut g, deadline - now);
        }
    }
}

impl Drop for FaultRuleHandle {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Process-global `FaultController` used by daemon containers (`/v1/fault/*`) and execution hooks.
pub fn global_faults() -> &'static Arc<FaultController> {
    static GLOBAL: OnceLock<Arc<FaultController>> = OnceLock::new();
    GLOBAL.get_or_init(FaultController::new)
}

#[inline]
pub fn hit_fault(point: &str, subject: i64) -> Option<FaultAction> {
    global_faults().hit(point, subject)
}

/// Transparent `KeyValueIO` fault-injection decorator (1:1 with C++ `SPTAG::FailureTest::FaultStorage`).
/// Retains the inner backend's exact atomicity, batching, and error semantics when unarmed.
pub struct FaultStorage {
    inner: Arc<dyn KeyValueIO>,
    controller: Arc<FaultController>,
    injected_errors: AtomicU64,
}

impl FaultStorage {
    pub fn new(inner: Arc<dyn KeyValueIO>, controller: Arc<FaultController>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            controller,
            injected_errors: AtomicU64::new(0),
        })
    }

    pub fn with_global(inner: Arc<dyn KeyValueIO>) -> Arc<Self> {
        Self::new(inner, Arc::clone(global_faults()))
    }

    #[inline]
    pub fn controller(&self) -> &Arc<FaultController> {
        &self.controller
    }

    #[inline]
    pub fn injected_errors(&self) -> u64 {
        self.injected_errors.load(Ordering::Relaxed)
    }

    #[inline]
    fn map_action(&self, action: FaultAction) -> ErrorCode {
        self.injected_errors.fetch_add(1, Ordering::Relaxed);
        match action {
            FaultAction::Fail | FaultAction::Timeout => ErrorCode::DiskIOFail,
            FaultAction::ResourceExhausted => ErrorCode::MemoryOverFlow,
            FaultAction::Pause => ErrorCode::Success,
        }
    }

    fn invoke<R, F>(&self, op_name: &str, subject: i64, call: F) -> SptagResult<R>
    where
        F: FnOnce() -> SptagResult<R>,
    {
        if !self.controller.is_armed() {
            return call();
        }
        let before = format!("storage.{op_name}.before");
        if let Some(act) = self.controller.hit(&before, subject) {
            return Err(self.map_action(act));
        }
        let res = call()?;
        let after = format!("storage.{op_name}.after");
        if let Some(act) = self.controller.hit(&after, subject) {
            return Err(self.map_action(act));
        }
        Ok(res)
    }
}

impl KeyValueIO for FaultStorage {
    fn shut_down(&self) {
        self.inner.shut_down();
    }

    fn available(&self) -> bool {
        if self.controller.is_armed()
            && self.controller.hit("storage.available", -1).is_some()
        {
            return false;
        }
        self.inner.available()
    }

    fn checkpoint(&self, prefix: &str) -> SptagResult<()> {
        self.invoke("checkpoint", -1, || self.inner.checkpoint(prefix))
    }

    fn get_str(&self, key: &str, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        self.invoke("get-string", -1, || self.inner.get_str(key, timeout))
    }

    fn get(&self, key: SizeType, timeout: Duration) -> SptagResult<Option<Vec<u8>>> {
        self.invoke("get", key as i64, || self.inner.get(key, timeout))
    }

    fn multi_get(&self, keys: &[SizeType], timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> {
        let subj = keys.first().copied().map_or(-1, |k| k as i64);
        self.invoke("multiget", subj, || self.inner.multi_get(keys, timeout))
    }

    fn multi_get_into(
        &self,
        keys: &[SizeType],
        buffers: &mut [Vec<u8>],
        lengths: &mut Vec<Option<usize>>,
        timeout: Duration,
    ) -> SptagResult<()> {
        let subj = keys.first().copied().map_or(-1, |k| k as i64);
        self.invoke("multiget", subj, || {
            self.inner.multi_get_into(keys, buffers, lengths, timeout)
        })
    }

    fn multi_get_streaming(
        &self,
        keys: &[SizeType],
        buffers: &mut [Vec<u8>],
        lengths: &mut Vec<Option<usize>>,
        timeout: Duration,
        on_posting: &mut dyn FnMut(usize, &[u8]),
    ) -> SptagResult<f64> {
        let subj = keys.first().copied().map_or(-1, |k| k as i64);
        self.invoke("multiget", subj, || {
            self.inner
                .multi_get_streaming(keys, buffers, lengths, timeout, on_posting)
        })
    }

    fn multi_get_str(&self, keys: &[String], timeout: Duration) -> SptagResult<Vec<Option<Vec<u8>>>> {
        self.invoke("multiget-string", -1, || self.inner.multi_get_str(keys, timeout))
    }

    fn put_str(&self, key: &str, value: &[u8], timeout: Duration) -> SptagResult<()> {
        self.invoke("put-string", -1, || self.inner.put_str(key, value, timeout))
    }

    fn put(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<()> {
        self.invoke("put", key as i64, || self.inner.put(key, value, timeout))
    }

    fn multi_put(&self, keys: &[SizeType], values: &[Vec<u8>], timeout: Duration) -> SptagResult<()> {
        let subj = keys.first().copied().map_or(-1, |k| k as i64);
        self.invoke("multiput", subj, || self.inner.multi_put(keys, values, timeout))
    }

    fn multi_put_str(&self, keys: &[String], values: &[Vec<u8>], timeout: Duration) -> SptagResult<Vec<bool>> {
        self.invoke("multiput-string", -1, || {
            self.inner.multi_put_str(keys, values, timeout)
        })
    }

    fn compare_and_swap(
        &self,
        key: &str,
        value: &[u8],
        previous_not_exist: bool,
        previous_value: &[u8],
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        self.invoke("cas", -1, || {
            self.inner
                .compare_and_swap(key, value, previous_not_exist, previous_value, timeout)
        })
    }

    fn multi_compare_and_swap(
        &self,
        keys: &[String],
        values: &[Vec<u8>],
        previous_not_exist: &[bool],
        previous_values: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<Vec<CasResult>> {
        if !self.controller.is_armed() {
            return self.inner.multi_compare_and_swap(
                keys,
                values,
                previous_not_exist,
                previous_values,
                timeout,
            );
        }
        if keys.len() != values.len()
            || keys.len() != previous_not_exist.len()
            || keys.len() != previous_values.len()
        {
            return Err(ErrorCode::Undefined);
        }
        let mut out = Vec::with_capacity(keys.len());
        for i in 0..keys.len() {
            out.push(self.compare_and_swap(
                &keys[i],
                &values[i],
                previous_not_exist[i],
                &previous_values[i],
                timeout,
            )?);
        }
        Ok(out)
    }

    fn compare_and_swap_posting(
        &self,
        key: SizeType,
        value: &[u8],
        previous_not_exist: bool,
        previous_value: &[u8],
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        self.invoke("cas-posting", key as i64, || {
            self.inner
                .compare_and_swap_posting(key, value, previous_not_exist, previous_value, timeout)
        })
    }

    fn commit_posting(
        &self,
        control: &dyn KeyValueIO,
        head: SizeType,
        record: &str,
        expected: Option<&[u8]>,
        next: &[u8],
        timeout: Duration,
    ) -> SptagResult<CasResult> {
        self.invoke("cas-posting", head as i64, || {
            self.inner.commit_posting(control, head, record, expected, next, timeout)
        })
    }

    fn commit_postings(
        &self,
        control: &dyn KeyValueIO,
        heads: &[SizeType],
        records: &[String],
        expected: &[Option<Vec<u8>>],
        next: &[Vec<u8>],
        timeout: Duration,
    ) -> SptagResult<Vec<CasResult>> {
        if !self.controller.is_armed() {
            return self
                .inner
                .commit_postings(control, heads, records, expected, next, timeout);
        }
        if heads.len() != records.len()
            || records.len() != expected.len()
            || records.len() != next.len()
        {
            return Err(ErrorCode::Undefined);
        }
        let mut out = Vec::with_capacity(records.len());
        for i in 0..records.len() {
            out.push(self.commit_posting(
                control,
                heads[i],
                &records[i],
                expected[i].as_deref(),
                &next[i],
                timeout,
            )?);
        }
        Ok(out)
    }

    fn merge(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
        self.invoke("merge", key as i64, || self.inner.merge(key, value, timeout))
    }

    fn merge_with_cas(&self, key: SizeType, value: &[u8], timeout: Duration) -> SptagResult<usize> {
        self.invoke("merge-cas", key as i64, || {
            self.inner.merge_with_cas(key, value, timeout)
        })
    }

    fn multi_merge(&self, keys: &[SizeType], values: &[Vec<u8>], timeout: Duration) -> SptagResult<Vec<usize>> {
        let subj = keys.first().copied().map_or(-1, |k| k as i64);
        self.invoke("multimerge", subj, || {
            if self.controller.is_armed()
                && keys.len() >= 2
                && keys.len() == values.len()
                && self.controller.hit("storage.multimerge.partial", subj).is_some()
            {
                let _ = self.inner.merge(keys[0], &values[0], timeout)?;
                let _ = self
                    .controller
                    .hit("storage.multimerge.partial-written", keys[0] as i64);
                self.injected_errors.fetch_add(1, Ordering::Relaxed);
                return Err(ErrorCode::Fail);
            }
            self.inner.multi_merge(keys, values, timeout)
        })
    }

    fn delete(&self, key: SizeType) -> SptagResult<()> {
        self.invoke("delete", key as i64, || self.inner.delete(key))
    }

    fn delete_str(&self, key: &str, timeout: Duration) -> SptagResult<()> {
        self.invoke("delete-string", -1, || self.inner.delete_str(key, timeout))
    }

    fn multi_delete_str(&self, keys: &[String], timeout: Duration) -> SptagResult<()> {
        self.invoke("multidelete", -1, || self.inner.multi_delete_str(keys, timeout))
    }

    fn scan_prefix(
        &self,
        prefix: &str,
        limit: usize,
        timeout: Duration,
    ) -> SptagResult<Vec<(String, Vec<u8>)>> {
        self.invoke("scan-prefix", -1, || self.inner.scan_prefix(prefix, limit, timeout))
    }

    fn delete_range(&self, start: SizeType, end: SizeType) -> SptagResult<()> {
        self.invoke("delete-range", start as i64, || {
            self.inner.delete_range(start, end)
        })
    }

    fn start_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        self.inner.start_to_scan()
    }

    fn next_to_scan(&self) -> SptagResult<Option<(SizeType, Vec<u8>)>> {
        self.inner.next_to_scan()
    }

    fn force_compaction(&self) {
        self.inner.force_compaction();
    }

    fn get_num_blocks(&self) -> i64 {
        self.inner.get_num_blocks()
    }
}
