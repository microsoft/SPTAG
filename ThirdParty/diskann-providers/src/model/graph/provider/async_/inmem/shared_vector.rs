/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    ops::Deref,
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
};

use diskann::{ANNError, ANNResult, utils::VectorRepr};

use crate::model::graph::{
    provider::async_::{
        FastMemoryVectorProviderAsync,
        common::{SetElementHelper, VectorStore},
    },
    traits::AdHoc,
};
use crate::storage::{
    AsyncIndexMetadata, AsyncQuantLoadContext, LoadWith, SaveWith, StorageReadProvider,
    StorageWriteProvider,
};

/// Shared full-precision vector store backed by a single allocation.
///
/// This enables multiple graph providers to share one vector store.
#[derive(Clone)]
pub struct SharedVectorStore<T: VectorRepr> {
    inner: Arc<FastMemoryVectorProviderAsync<AdHoc<T>>>,
    present: Arc<Vec<AtomicU8>>,
}

impl<T: VectorRepr> SharedVectorStore<T> {
    /// Create a shared vector store with capacity for `total_points` vectors.
    pub fn new(
        total_points: usize,
        dim: usize,
        metric: diskann_vector::distance::Metric,
        prefetch_cache_line_level: Option<
            crate::model::graph::provider::async_::common::PrefetchCacheLineLevel,
        >,
        prefetch_lookahead: Option<usize>,
    ) -> Self {
        let inner = Arc::new(FastMemoryVectorProviderAsync::<AdHoc<T>>::new(
            total_points,
            dim,
            metric,
            prefetch_cache_line_level,
            prefetch_lookahead,
        ));
        let present = (0..total_points).map(|_| AtomicU8::new(0)).collect();
        Self {
            inner,
            present: Arc::new(present),
        }
    }

    pub(crate) fn mark_present(&self, id: usize) {
        if let Some(flag) = self.present.get(id) {
            flag.store(1, Ordering::Release);
        }
    }
}

impl<T: VectorRepr> SaveWith<AsyncIndexMetadata> for SharedVectorStore<T> {
    type Ok = usize;
    type Error = ANNError;

    async fn save_with<P>(&self, provider: &P, auxiliary: &AsyncIndexMetadata) -> ANNResult<usize>
    where
        P: StorageWriteProvider,
    {
        self.inner.save_with(provider, auxiliary).await
    }
}

impl<T: VectorRepr> LoadWith<AsyncQuantLoadContext> for SharedVectorStore<T> {
    type Error = ANNError;

    async fn load_with<P>(provider: &P, ctx: &AsyncQuantLoadContext) -> ANNResult<Self>
    where
        P: StorageReadProvider,
    {
        let inner = FastMemoryVectorProviderAsync::<AdHoc<T>>::load_with(provider, ctx).await?;
        let total = inner.total();
        let present = (0..total).map(|_| AtomicU8::new(1)).collect();
        Ok(Self {
            inner: Arc::new(inner),
            present: Arc::new(present),
        })
    }
}

impl<T: VectorRepr> Deref for SharedVectorStore<T> {
    type Target = FastMemoryVectorProviderAsync<AdHoc<T>>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<T: VectorRepr> VectorStore for SharedVectorStore<T> {
    fn total(&self) -> usize {
        self.inner.total()
    }

    fn count_for_get_vector(&self) -> usize {
        self.inner.count_for_get_vector()
    }
}

impl<T: VectorRepr> SetElementHelper<T> for SharedVectorStore<T> {
    fn set_element(&self, id: &u32, element: &[T]) -> ANNResult<()> {
        let idx = *id as usize;

        unsafe { self.inner.set_vector_sync(idx, element) }?;
        self.mark_present(idx);
        Ok(())
    }
}

impl<T: VectorRepr> SharedVectorStore<T> {
    /// Get the raw shared store handle.
    pub fn inner(&self) -> Arc<FastMemoryVectorProviderAsync<AdHoc<T>>> {
        Arc::clone(&self.inner)
    }

    /// Returns true if the vector has been set at least once.
    pub fn is_present(&self, id: usize) -> bool {
        self.present
            .get(id)
            .map(|flag| flag.load(Ordering::Acquire) != 0)
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::graph::provider::async_::common::SetElementHelper;
    use diskann_vector::distance::Metric;

    fn make_store(capacity: usize, dim: usize) -> SharedVectorStore<i8> {
        SharedVectorStore::new(capacity, dim, Metric::L2, None, None)
    }

    #[test]
    fn new_store_has_correct_capacity() {
        let store = make_store(100, 4);
        assert_eq!(store.total(), 100);
    }

    #[test]
    fn initially_no_vectors_present() {
        let store = make_store(10, 4);
        for i in 0..10 {
            assert!(!store.is_present(i), "slot {i} should not be present");
        }
    }

    #[test]
    fn set_element_marks_present() {
        let store = make_store(10, 4);
        let vec = vec![1i8, 2, 3, 4];
        store.set_element(&3, &vec).unwrap();
        assert!(store.is_present(3));
        assert!(!store.is_present(0));
        assert!(!store.is_present(9));
    }

    #[test]
    fn set_multiple_elements() {
        let store = make_store(10, 4);
        for id in [0u32, 5, 9] {
            let vec = vec![id as i8; 4];
            store.set_element(&id, &vec).unwrap();
        }
        assert!(store.is_present(0));
        assert!(!store.is_present(1));
        assert!(store.is_present(5));
        assert!(!store.is_present(7));
        assert!(store.is_present(9));
    }

    #[test]
    fn is_present_out_of_bounds_returns_false() {
        let store = make_store(5, 4);
        assert!(!store.is_present(5));
        assert!(!store.is_present(100));
    }

    #[test]
    fn clone_shares_same_data() {
        let store = make_store(10, 4);
        let cloned = store.clone();

        let vec = vec![10i8, 20, 30, 40];
        store.set_element(&2, &vec).unwrap();

        // Clone should see the same present flag (Arc-shared)
        assert!(cloned.is_present(2));
    }

    #[test]
    fn inner_returns_shared_arc() {
        let store = make_store(10, 4);
        let arc1 = store.inner();
        let arc2 = store.inner();
        assert!(Arc::ptr_eq(&arc1, &arc2));
    }
}
