use crate::Core::Common::workspace::{FilterFn, WorkSpace};
use dashmap::DashMap;
use crate::Core::{ErrorCode, QueryResult, SptagResult, VectorIndex};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

pub const INTERNAL_ITER_ID_PARAM: &str = "__sptag_iter_id";

/// Internal stateful iterative search contract implemented by `BktIndex<T>` and `KdtIndex<T>`.
pub trait IterativeSearchBackend: Send + Sync {
    fn is_ready(&self) -> bool;
    fn rent_workspace(
        &self,
        batch: usize,
        filter: Option<FilterFn>,
        max_check: i32,
    ) -> Box<WorkSpace>;
    fn return_workspace(&self, ws: Box<WorkSpace>);
    fn search_iterative_next(
        &self,
        query: &mut QueryResult,
        ws: &mut WorkSpace,
        batch: usize,
        is_first: bool,
        search_deleted: bool,
    ) -> SptagResult<usize>;
}

static NEXT_BACKEND_ID: AtomicU64 = AtomicU64::new(1);
static ITER_REGISTRY: OnceLock<DashMap<u64, Weak<dyn IterativeSearchBackend>>> = OnceLock::new();

fn registry() -> &'static DashMap<u64, Weak<dyn IterativeSearchBackend>> {
    ITER_REGISTRY.get_or_init(DashMap::new)
}

pub(crate) fn register_iterative_backend(backend: Weak<dyn IterativeSearchBackend>) -> u64 {
    let id = NEXT_BACKEND_ID.fetch_add(1, Ordering::Relaxed);
    registry().insert(id, backend);
    id
}

pub(crate) fn unregister_iterative_backend(id: u64) {
    registry().remove(&id);
}

pub(crate) fn lookup_iterative_backend(id: u64) -> Option<Arc<dyn IterativeSearchBackend>> {
    registry().get(&id).and_then(|entry| entry.value().upgrade())
}

/// Stateful incremental nearest-neighbor iterator matching `SPTAG::ResultIterator`.
pub struct ResultIterator {
    backend: Arc<dyn IterativeSearchBackend>,
    target: Vec<u8>,
    quantized_target: Option<Vec<u8>>,
    workspace: Option<Box<WorkSpace>>,
    search_deleted: bool,
    is_first_result: bool,
    with_meta: bool,
    last_error: ErrorCode,
}

impl ResultIterator {
    pub(crate) fn new(
        backend: Arc<dyn IterativeSearchBackend>,
        target: &[u8],
        search_deleted: bool,
        workspace_batch: usize,
        filter: Option<FilterFn>,
        max_check: i32,
    ) -> Self {
        let ws = backend.rent_workspace(workspace_batch.max(1), filter, max_check);
        Self {
            backend,
            target: target.to_vec(),
            quantized_target: None,
            workspace: Some(ws),
            search_deleted,
            is_first_result: true,
            with_meta: true,
            last_error: ErrorCode::Success,
        }
    }

    /// Creates a stateful `ResultIterator` from any `Arc<dyn VectorIndex>` backed by `BktIndex` or `KdtIndex`.
    pub fn from_index(
        index: &Arc<dyn VectorIndex>,
        target: &[u8],
        search_deleted: bool,
        filter: Option<FilterFn>,
        max_check: i32,
    ) -> Option<Self> {
        let id_str = index.get_parameter(INTERNAL_ITER_ID_PARAM, None);
        let id: u64 = id_str.parse().ok()?;
        let backend = lookup_iterative_backend(id)?;
        if !backend.is_ready() {
            return None;
        }
        Some(Self::new(
            backend,
            target,
            search_deleted,
            1,
            filter,
            max_check,
        ))
    }

    /// Yields up to `batch` next nearest neighbors in ascending distance order.
    pub fn next_batch(&mut self, batch: usize) -> QueryResult {
        let batch = batch.max(1);
        let mut qr = QueryResult::new(&self.target, batch, self.with_meta);
        qr.quantized_target = self.quantized_target.clone();

        let Some(ws) = self.workspace.as_mut() else {
            qr.results.clear();
            qr.result_num = 0;
            return qr;
        };

        match self.backend.search_iterative_next(
            &mut qr,
            ws,
            batch,
            self.is_first_result,
            self.search_deleted,
        ) {
            Ok(result_count) => {
                self.last_error = ErrorCode::Success;
                self.is_first_result = false;
                if self.quantized_target.is_none() {
                    self.quantized_target = qr.quantized_target.clone();
                }
                let relaxed = ws.relaxed_mono;
                let count = result_count.min(qr.results.len());
                qr.results.truncate(count);
                qr.result_num = count;
                for item in &mut qr.results {
                    item.relax_mono = relaxed;
                }
            }
            Err(err) => {
                self.last_error = err;
                qr.results.clear();
                qr.result_num = 0;
            }
        }
        qr
    }

    /// Alias matching C++ `ResultIterator::Next(batch)`.
    #[inline]
    pub fn next(&mut self, batch: usize) -> QueryResult {
        self.next_batch(batch)
    }

    #[inline]
    pub fn get_relaxed_mono(&self) -> bool {
        self.workspace.as_ref().is_some_and(|ws| ws.relaxed_mono)
    }

    #[inline]
    pub fn get_error_code(&self) -> ErrorCode {
        self.last_error
    }

    #[inline]
    pub fn get_target(&self) -> &[u8] {
        &self.target
    }

    #[inline]
    pub fn workspace(&self) -> Option<&WorkSpace> {
        self.workspace.as_deref()
    }

    #[inline]
    pub fn workspace_mut(&mut self) -> Option<&mut WorkSpace> {
        self.workspace.as_deref_mut()
    }

    pub fn close(&mut self) {
        if let Some(ws) = self.workspace.take() {
            self.backend.return_workspace(ws);
        }
    }
}

impl Drop for ResultIterator {
    fn drop(&mut self) {
        self.close();
    }
}
