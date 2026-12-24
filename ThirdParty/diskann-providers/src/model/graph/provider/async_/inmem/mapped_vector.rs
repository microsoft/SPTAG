/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

// RwLock::read/write only fail on poison (unrecoverable), and mapping lookups use expect()
// with descriptive messages for invariants that must hold by construction.
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! MappedDataProvider: Use local IDs (0-N) while reading vectors by global ID.

use std::{
    collections::HashMap,
    sync::{
        Arc, LazyLock, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

use diskann::{
    ANNError, ANNResult,
    graph::glue::{
        self, ExpandBeam, FillSet, FilterStartPoints, InplaceDeleteStrategy, InsertStrategy,
        PruneStrategy, SearchExt, SearchStrategy,
    },
    provider::{
        Accessor, BuildDistanceComputer, BuildQueryComputer, DataProvider, DefaultContext,
        DelegateNeighbor, Delete, ElementStatus, ExecutionContext, HasId, NoopGuard, SetElement,
    },
    utils::{IntoUsize, VectorRepr},
};
use diskann_utils::future::AsyncFriendly;

use super::full_precision::GetFullPrecision;
use crate::model::graph::provider::async_::{
    FastMemoryVectorProviderAsync, SimpleNeighborProviderAsync,
    common::{FullPrecision, Internal, NoDeletes, NoStore, Panics, SetElementHelper},
    inmem::{DefaultProvider, SetStartPoints, SharedVectorStore},
    postprocess::{AsDeletionCheck, DeletionCheck, RemoveDeletedIdsAndCopy},
};
use crate::model::graph::traits::AdHoc;
use crate::storage::{AsyncIndexMetadata, DiskGraphOnly, SaveWith, StorageWriteProvider};

/// A mapped provider that stores local IDs in the graph and translates to global IDs
/// when accessing the shared vector store.
pub struct MappedDataProvider<T, Q = NoStore, D = NoDeletes, Ctx = DefaultContext>
where
    T: VectorRepr,
{
    inner: DefaultProvider<SharedVectorStore<T>, Q, D, Ctx>,
    frozen_vectors: FastMemoryVectorProviderAsync<AdHoc<T>>,
    local_to_global: Arc<RwLock<Vec<u32>>>,
    global_to_local: Arc<RwLock<HashMap<u32, u32>>>,
    max_points: usize,
    debug_log_count: AtomicU64,
}

impl<T, Q, D, Ctx> MappedDataProvider<T, Q, D, Ctx>
where
    T: VectorRepr,
{
    pub fn new(inner: DefaultProvider<SharedVectorStore<T>, Q, D, Ctx>, max_points: usize) -> Self {
        let frozen_vectors = FastMemoryVectorProviderAsync::new(
            inner.num_start_points(),
            inner.base_vectors.dim(),
            inner.metric,
            None,
            None,
        );
        Self {
            inner,
            frozen_vectors,
            local_to_global: Arc::new(RwLock::new(Vec::with_capacity(max_points))),
            global_to_local: Arc::new(RwLock::new(HashMap::with_capacity(max_points))),
            max_points,
            debug_log_count: AtomicU64::new(0),
        }
    }

    fn map_local_to_global(&self, local_id: u32) -> ANNResult<u32> {
        let local_to_global = self.local_to_global.read().unwrap();
        if let Some(&global_id) = local_to_global.get(local_id as usize) {
            return Ok(global_id);
        }

        let max_len = local_to_global.len();
        Err(ANNError::log_index_error(format!(
            "local id {} out of range (max: {})",
            local_id, max_len,
        )))
    }

    pub fn inner(&self) -> &DefaultProvider<SharedVectorStore<T>, Q, D, Ctx> {
        &self.inner
    }

    fn vector(&self, local_id: u32) -> &[T] {
        if (self.inner.capacity()..self.inner.total_points()).contains(&local_id.into_usize()) {
            // SAFETY: the frozen ID range maps exactly to the private frozen vector store.
            return unsafe {
                self.frozen_vectors
                    .get_vector_sync(local_id.into_usize() - self.inner.capacity())
            };
        }
        let global_id = self
            .map_local_to_global(local_id)
            .expect("local id missing in mapping");
        // SAFETY: mapped global IDs are validated against the shared vector store.
        unsafe {
            self.inner
                .base_vectors
                .get_vector_sync(global_id.into_usize())
        }
    }

    fn prefetch_vector(&self, local_id: u32) {
        if (self.inner.capacity()..self.inner.total_points()).contains(&local_id.into_usize()) {
            return;
        }
        let global_id = self
            .map_local_to_global(local_id)
            .expect("local id missing in mapping");
        self.inner
            .base_vectors
            .prefetch_hint(global_id.into_usize());
    }

    /// Inject a pre-built local->global mapping (and derive global->local).
    /// Used when loading a tenant subgraph from disk so that the provider
    /// can translate local IDs to global IDs in the shared vector store.
    ///
    /// Returns an error if any global ID is outside the shared store's valid range,
    /// preventing undefined behavior in later `unsafe` vector accesses.
    pub fn set_mapping(&self, new_local_to_global: Vec<u32>) -> ANNResult<()> {
        let store_total = self.inner.base_vectors.total();
        let mut g2l = self.global_to_local.write().unwrap();
        g2l.clear();
        for (local_id, global_id) in new_local_to_global.iter().enumerate() {
            if (*global_id as usize) >= store_total {
                return Err(ANNError::log_index_error(format!(
                    "set_mapping: global id {} at local index {} is out of range (shared store size: {})",
                    global_id, local_id, store_total,
                )));
            }
            g2l.insert(*global_id, local_id as u32);
        }
        let mut l2g = self.local_to_global.write().unwrap();
        *l2g = new_local_to_global;
        Ok(())
    }
}

impl<T, Q, D, Ctx> SetStartPoints<[T]> for MappedDataProvider<T, Q, D, Ctx>
where
    T: VectorRepr,
{
    fn set_start_points<'a, Itr>(&self, itr: Itr) -> ANNResult<()>
    where
        Itr: ExactSizeIterator<Item = &'a [T]> + 'a,
    {
        if itr.len() != self.frozen_vectors.total() {
            return Err(ANNError::log_async_index_error(format!(
                "expected {} frozen vectors, got {}",
                self.frozen_vectors.total(),
                itr.len(),
            )));
        }
        for (offset, vector) in itr.enumerate() {
            self.frozen_vectors.set_element(&(offset as u32), vector)?;
        }
        Ok(())
    }
}

static TENANT_ID_DEBUG: LazyLock<bool> =
    LazyLock::new(|| std::env::var("DISKANN_TENANT_ID_DEBUG").is_ok());

impl<T, Q, D, Ctx> DataProvider for MappedDataProvider<T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    type Context = Ctx;
    type InternalId = u32; // Local ID
    type ExternalId = u32; // Global ID
    type Error = ANNError;

    fn to_internal_id(
        &self,
        _context: &Self::Context,
        gid: &Self::ExternalId,
    ) -> Result<Self::InternalId, Self::Error> {
        self.global_to_local
            .read()
            .unwrap()
            .get(gid)
            .copied()
            .ok_or_else(|| {
                ANNError::log_index_error(format!("global id {} not found in tenant", gid))
            })
    }

    fn to_external_id(
        &self,
        _context: &Self::Context,
        id: Self::InternalId,
    ) -> Result<Self::ExternalId, Self::Error> {
        self.map_local_to_global(id)
    }
}

impl<T, Q, D, Ctx> SetElement<[T]> for MappedDataProvider<T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly + SetElementHelper<T>,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    type SetError = ANNError;
    type Guard = NoopGuard<u32>;

    #[allow(clippy::manual_async_fn)]
    fn set_element(
        &self,
        context: &Self::Context,
        id: &u32,
        element: &[T],
    ) -> impl std::future::Future<Output = Result<Self::Guard, Self::SetError>> + Send {
        async move {
            // Allocate or reuse local ID for this global ID.
            // Check capacity BEFORE writing to the shared vector store so that
            // a capacity-exceeded error does not leave a partially applied write.
            //
            // Write guards are scoped in a block so they are dropped before the
            // async set_element call — std::sync::RwLockWriteGuard is !Send and
            // cannot be held across an .await point.
            let local_id = {
                let mut global_to_local = self.global_to_local.write().unwrap();
                if let Some(&local_id) = global_to_local.get(id) {
                    if *TENANT_ID_DEBUG {
                        let logged = self.debug_log_count.fetch_add(1, Ordering::Relaxed);
                        if logged < 20 {
                            let len = self.local_to_global.read().unwrap().len();
                            tracing::debug!(
                                "[TENANT-ID-DEBUG] set_element reuse: global_id={} local_id={} size={}",
                                id,
                                local_id,
                                len
                            );
                        }
                    }
                    return Ok(NoopGuard::new(local_id));
                }

                let mut local_to_global = self.local_to_global.write().unwrap();
                let local_id = local_to_global.len() as u32;
                if local_id as usize >= self.max_points {
                    return Err(ANNError::log_index_error(format!(
                        "tenant local id capacity exceeded: {} >= {}",
                        local_id, self.max_points
                    )));
                }
                local_to_global.push(*id);
                global_to_local.insert(*id, local_id);

                if *TENANT_ID_DEBUG {
                    let logged = self.debug_log_count.fetch_add(1, Ordering::Relaxed);
                    if logged < 20 {
                        let len = local_to_global.len();
                        tracing::debug!(
                            "[TENANT-ID-DEBUG] set_element new: global_id={} local_id={} size={}",
                            id,
                            local_id,
                            len
                        );
                    }
                }

                local_id
            }; // guards dropped here — safe to .await below

            // Write to shared vector store using global ID.
            self.inner.set_element(context, id, element).await?;

            Ok(NoopGuard::new(local_id))
        }
    }
}

/// Delete support with global<->local ID translation.
///
/// **Why this translation is critical:**
/// `MappedDataProvider` wraps an inner `DefaultProvider` whose
/// `TableDeleteProviderAsync` is allocated for the *tenant's local* capacity
/// (e.g., ~100K slots for a 64K-vector tenant), NOT the global index capacity
/// (1.1M). The delete table is a fixed-size array indexed by local IDs (0..N).
///
/// If a global ID (e.g., 800,000) were passed directly to the inner provider,
/// it would index out of bounds on the delete table, causing a panic or silent
/// corruption. Therefore:
///
/// - **`delete(gid)`** and **`status_by_external_id(gid)`** receive *global* IDs
///   from the caller and must translate global -> local via `to_internal_id()`
///   before delegating to the inner provider.
/// - **`release(id)`** and **`status_by_internal_id(id)`** receive *local* IDs
///   (already translated by the graph traversal layer) and pass them directly
///   to the inner provider -- no further translation needed.
impl<T, Q, D, Ctx> Delete for MappedDataProvider<T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
    DefaultProvider<SharedVectorStore<T>, Q, D, Ctx>:
        Delete<Context = Ctx, ExternalId = u32, InternalId = u32, Error = ANNError>,
{
    fn delete(
        &self,
        context: &Self::Context,
        gid: &Self::ExternalId,
    ) -> impl std::future::Future<Output = Result<(), Self::Error>> + Send {
        // Translate global -> local before delegating to the inner provider,
        // whose delete table is indexed by local IDs.
        let local = self.to_internal_id(context, gid);
        async move {
            let local = local?;
            self.inner.delete(context, &local).await
        }
    }

    fn release(
        &self,
        context: &Self::Context,
        id: Self::InternalId,
    ) -> impl std::future::Future<Output = Result<(), Self::Error>> + Send {
        // id is already a local ID -- pass directly to inner provider.
        self.inner.release(context, id)
    }

    fn status_by_internal_id(
        &self,
        context: &Self::Context,
        id: Self::InternalId,
    ) -> impl std::future::Future<Output = Result<ElementStatus, Self::Error>> + Send {
        // id is already a local ID -- pass directly to inner provider.
        self.inner.status_by_internal_id(context, id)
    }

    fn status_by_external_id(
        &self,
        context: &Self::Context,
        gid: &Self::ExternalId,
    ) -> impl std::future::Future<Output = Result<ElementStatus, Self::Error>> + Send {
        // Translate global -> local before checking status.
        let local = self.to_internal_id(context, gid);
        async move {
            let local = local?;
            self.inner.status_by_internal_id(context, local).await
        }
    }
}

/// Save the mapped provider by delegating to the inner provider.
impl<T, Q, D, Ctx> SaveWith<(u32, AsyncIndexMetadata)> for MappedDataProvider<T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly + SaveWith<AsyncIndexMetadata>,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
    ANNError: From<<Q as SaveWith<AsyncIndexMetadata>>::Error>,
    DefaultProvider<SharedVectorStore<T>, Q, D, Ctx>:
        SaveWith<(u32, AsyncIndexMetadata), Error = ANNError, Ok = ()>,
{
    type Ok = ();
    type Error = ANNError;

    async fn save_with<P>(
        &self,
        provider: &P,
        auxiliary: &(u32, AsyncIndexMetadata),
    ) -> Result<Self::Ok, Self::Error>
    where
        P: StorageWriteProvider,
    {
        self.inner.save_with(provider, auxiliary).await
    }
}

impl<T, Q, D, Ctx> SaveWith<(u32, u32, DiskGraphOnly)> for MappedDataProvider<T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
    DefaultProvider<SharedVectorStore<T>, Q, D, Ctx>:
        SaveWith<(u32, u32, DiskGraphOnly), Error = ANNError, Ok = ()>,
{
    type Ok = ();
    type Error = ANNError;

    async fn save_with<P>(
        &self,
        provider: &P,
        auxiliary: &(u32, u32, DiskGraphOnly),
    ) -> Result<Self::Ok, Self::Error>
    where
        P: StorageWriteProvider,
    {
        self.inner.save_with(provider, auxiliary).await
    }
}

/// An accessor that translates local IDs to global IDs for vector access.
pub struct MappedSharedFullAccessor<'a, T, Q, D, Ctx>
where
    T: VectorRepr,
{
    provider: &'a MappedDataProvider<T, Q, D, Ctx>,
    id_buffer: Vec<u32>,
}

impl<'a, T, Q, D, Ctx> MappedSharedFullAccessor<'a, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    pub fn new(provider: &'a MappedDataProvider<T, Q, D, Ctx>) -> Self {
        Self {
            provider,
            id_buffer: Vec::new(),
        }
    }
}

impl<T, Q, D, Ctx> HasId for MappedSharedFullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
{
    type Id = u32;
}

impl<T, Q, D, Ctx> SearchExt for MappedSharedFullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    fn starting_points(&self) -> impl std::future::Future<Output = ANNResult<Vec<u32>>> {
        std::future::ready(self.provider.inner.starting_points())
    }
}

impl<'a, T, Q, D, Ctx> DelegateNeighbor<'a> for MappedSharedFullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    type Delegate = &'a SimpleNeighborProviderAsync<u32>;

    fn delegate_neighbor(&'a mut self) -> Self::Delegate {
        self.provider.inner.neighbors()
    }
}

impl<'a, T, Q, D, Ctx> Accessor for MappedSharedFullAccessor<'a, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    type Extended = &'a [T];
    type Element<'b>
        = &'a [T]
    where
        Self: 'b;
    type ElementRef<'b> = &'b [T];
    type GetError = Panics;

    fn get_element(
        &mut self,
        id: Self::Id,
    ) -> impl std::future::Future<Output = Result<Self::Element<'_>, Self::GetError>> + Send {
        std::future::ready(Ok(self.provider.vector(id)))
    }

    fn on_elements_unordered<Itr, F>(
        &mut self,
        itr: Itr,
        mut f: F,
    ) -> impl std::future::Future<Output = Result<(), Self::GetError>> + Send
    where
        Self: Sync,
        Itr: Iterator<Item = Self::Id> + Send,
        F: Send + for<'b> FnMut(Self::ElementRef<'b>, Self::Id),
    {
        let id_buffer = &mut self.id_buffer;
        id_buffer.clear();
        id_buffer.extend(itr);

        let len = id_buffer.len();
        let lookahead = self.provider.inner.base_vectors.prefetch_lookahead();

        for id in id_buffer.iter().take(lookahead) {
            self.provider.prefetch_vector(*id);
        }

        for (i, id) in id_buffer.iter().enumerate() {
            if lookahead > 0 && i + lookahead < len {
                self.provider.prefetch_vector(id_buffer[i + lookahead]);
            }

            f(self.provider.vector(*id), *id)
        }

        std::future::ready(Ok(()))
    }
}

impl<T, Q, D, Ctx> BuildDistanceComputer for MappedSharedFullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    type DistanceComputerError = Panics;
    type DistanceComputer = T::Distance;

    fn build_distance_computer(
        &self,
    ) -> Result<Self::DistanceComputer, Self::DistanceComputerError> {
        Ok(T::distance(
            self.provider.inner.metric,
            Some(self.provider.inner.base_vectors.dim()),
        ))
    }
}

impl<T, Q, D, Ctx> BuildQueryComputer<[T]> for MappedSharedFullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    type QueryComputerError = Panics;
    type QueryComputer = T::QueryDistance;

    fn build_query_computer(
        &self,
        from: &[T],
    ) -> Result<Self::QueryComputer, Self::QueryComputerError> {
        Ok(T::query_distance(from, self.provider.inner.metric))
    }
}

impl<T, Q, D, Ctx> ExpandBeam<[T]> for MappedSharedFullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
}

impl<T, Q, D, Ctx> FillSet for MappedSharedFullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    async fn fill_set<Itr>(
        &mut self,
        set: &mut HashMap<Self::Id, Self::Extended>,
        itr: Itr,
    ) -> Result<(), Self::GetError>
    where
        Itr: Iterator<Item = Self::Id> + Send + Sync,
    {
        for i in itr {
            set.entry(i).or_insert_with(|| self.provider.vector(i));
        }
        Ok(())
    }
}

impl<'a, T, Q, D, Ctx> AsDeletionCheck for MappedSharedFullAccessor<'a, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly + DeletionCheck,
    Ctx: ExecutionContext,
{
    type Checker = D;
    fn as_deletion_check(&self) -> &D {
        &self.provider.inner.deleted
    }
}

impl<'a, T, Q, D, Ctx> glue::AsElement<&'a [T]> for MappedSharedFullAccessor<'a, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    type Error = diskann::error::Infallible;
    fn as_element(
        &mut self,
        vector: &'a [T],
        _id: Self::Id,
    ) -> impl std::future::Future<Output = Result<Self::Element<'a>, Self::Error>> + Send {
        std::future::ready(Ok(vector))
    }
}

impl<T, Q, D, Ctx> SearchStrategy<MappedDataProvider<T, Q, D, Ctx>, [T]> for Internal<FullPrecision>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly + DeletionCheck,
    Ctx: ExecutionContext,
{
    type QueryComputer = T::QueryDistance;
    type SearchAccessor<'a> = MappedSharedFullAccessor<'a, T, Q, D, Ctx>;
    type SearchAccessorError = Panics;
    type PostProcessor = RemoveDeletedIdsAndCopy;

    fn search_accessor<'a>(
        &'a self,
        provider: &'a MappedDataProvider<T, Q, D, Ctx>,
        _context: &'a Ctx,
    ) -> Result<Self::SearchAccessor<'a>, Self::SearchAccessorError> {
        Ok(MappedSharedFullAccessor::new(provider))
    }

    fn post_processor(&self) -> Self::PostProcessor {
        Default::default()
    }
}

impl<T, Q, D, Ctx> SearchStrategy<MappedDataProvider<T, Q, D, Ctx>, [T]> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly + DeletionCheck,
    Ctx: ExecutionContext,
{
    type QueryComputer = T::QueryDistance;
    type SearchAccessor<'a> = MappedSharedFullAccessor<'a, T, Q, D, Ctx>;
    type SearchAccessorError = Panics;
    type PostProcessor = glue::Pipeline<FilterStartPoints, RemoveDeletedIdsAndCopy>;

    fn search_accessor<'a>(
        &'a self,
        provider: &'a MappedDataProvider<T, Q, D, Ctx>,
        _context: &'a Ctx,
    ) -> Result<Self::SearchAccessor<'a>, Self::SearchAccessorError> {
        Ok(MappedSharedFullAccessor::new(provider))
    }

    fn post_processor(&self) -> Self::PostProcessor {
        Default::default()
    }
}

impl<T, Q, D, Ctx> PruneStrategy<MappedDataProvider<T, Q, D, Ctx>> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    type DistanceComputer = T::Distance;
    type PruneAccessor<'a> = MappedSharedFullAccessor<'a, T, Q, D, Ctx>;
    type PruneAccessorError = diskann::error::Infallible;

    fn prune_accessor<'a>(
        &'a self,
        provider: &'a MappedDataProvider<T, Q, D, Ctx>,
        _context: &'a Ctx,
    ) -> Result<Self::PruneAccessor<'a>, Self::PruneAccessorError> {
        Ok(MappedSharedFullAccessor::new(provider))
    }
}

impl<T, Q, D, Ctx> InsertStrategy<MappedDataProvider<T, Q, D, Ctx>, [T]> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly + DeletionCheck,
    Ctx: ExecutionContext,
{
    type PruneStrategy = Self;
    fn prune_strategy(&self) -> Self::PruneStrategy {
        *self
    }
}

impl<T, Q, D, Ctx> InplaceDeleteStrategy<MappedDataProvider<T, Q, D, Ctx>> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly + DeletionCheck,
    Ctx: ExecutionContext,
{
    type DeleteElementError = Panics;
    type DeleteElement<'a> = [T];
    type DeleteElementGuard = Box<[T]>;
    type PruneStrategy = Self;
    type SearchStrategy = Internal<Self>;

    fn search_strategy(&self) -> Self::SearchStrategy {
        Internal(Self)
    }

    fn prune_strategy(&self) -> Self::PruneStrategy {
        Self
    }

    async fn get_delete_element<'a>(
        &'a self,
        provider: &'a MappedDataProvider<T, Q, D, Ctx>,
        _context: &'a Ctx,
        id: u32,
    ) -> Result<Self::DeleteElementGuard, Self::DeleteElementError> {
        Ok(provider.vector(id).into())
    }
}

impl<T, Q, D, Ctx> GetFullPrecision for MappedSharedFullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
{
    type Repr = T;
    fn as_full_precision(&self) -> &FastMemoryVectorProviderAsync<AdHoc<T>> {
        &self.provider.inner.base_vectors
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::graph::provider::async_::common::NoDeletes;
    use crate::model::graph::provider::async_::inmem::{
        DefaultProviderParameters, SharedVectorStore,
    };
    use diskann::provider::{DataProvider, DefaultContext, Guard};
    use diskann_vector::distance::Metric;
    use std::num::NonZeroUsize;

    type TestProvider = MappedDataProvider<i8, NoStore, NoDeletes, DefaultContext>;

    fn make_mapped_provider(
        global_capacity: usize,
        local_capacity: usize,
        dim: usize,
    ) -> TestProvider {
        let shared = SharedVectorStore::<i8>::new(global_capacity, dim, Metric::L2, None, None);
        let params = DefaultProviderParameters {
            max_points: local_capacity,
            frozen_points: NonZeroUsize::new(1).unwrap(),
            dim,
            metric: Metric::L2,
            prefetch_lookahead: None,
            prefetch_cache_line_level: None,
            max_degree: 32,
        };
        let inner = DefaultProvider::new_with_stores(params, shared, NoStore, NoDeletes).unwrap();
        MappedDataProvider::new(inner, local_capacity)
    }

    #[test]
    fn set_mapping_populates_both_directions() {
        let provider = make_mapped_provider(1000, 10, 4);
        provider.set_mapping(vec![100, 200, 300]).unwrap();

        let ctx = DefaultContext;
        // local 0 -> global 100
        assert_eq!(provider.to_external_id(&ctx, 0).unwrap(), 100);
        // local 1 -> global 200
        assert_eq!(provider.to_external_id(&ctx, 1).unwrap(), 200);
        // local 2 -> global 300
        assert_eq!(provider.to_external_id(&ctx, 2).unwrap(), 300);

        // global 100 -> local 0
        assert_eq!(provider.to_internal_id(&ctx, &100).unwrap(), 0);
        // global 200 -> local 1
        assert_eq!(provider.to_internal_id(&ctx, &200).unwrap(), 1);
        // global 300 -> local 2
        assert_eq!(provider.to_internal_id(&ctx, &300).unwrap(), 2);
    }

    #[test]
    fn set_mapping_replaces_previous() {
        let provider = make_mapped_provider(1000, 10, 4);
        provider.set_mapping(vec![10, 20]).unwrap();

        let ctx = DefaultContext;
        assert_eq!(provider.to_external_id(&ctx, 0).unwrap(), 10);

        // Replace with new mapping
        provider.set_mapping(vec![50, 60, 70]).unwrap();
        assert_eq!(provider.to_external_id(&ctx, 0).unwrap(), 50);
        assert_eq!(provider.to_external_id(&ctx, 2).unwrap(), 70);

        // Old global IDs should no longer resolve
        assert!(provider.to_internal_id(&ctx, &10).is_err());
    }

    #[test]
    fn to_internal_id_unknown_global_returns_error() {
        let provider = make_mapped_provider(1000, 10, 4);
        provider.set_mapping(vec![100]).unwrap();

        let ctx = DefaultContext;
        let result = provider.to_internal_id(&ctx, &999);
        assert!(result.is_err());
    }

    #[test]
    fn to_external_id_out_of_range_returns_error() {
        let provider = make_mapped_provider(1000, 10, 4);
        // Empty mapping
        let ctx = DefaultContext;
        let result = provider.to_external_id(&ctx, 0);
        assert!(result.is_err());
    }

    #[test]
    fn unmapped_ids_do_not_alias_documents() {
        let provider = make_mapped_provider(1000, 10, 4);
        provider.set_mapping(vec![100, 200]).unwrap();
        assert!(provider.map_local_to_global(5).is_err());
        assert!(provider.to_external_id(&DefaultContext, 10).is_err());
    }

    #[tokio::test]
    async fn frozen_vectors_are_private_and_used_by_all_accessor_paths() {
        let provider = make_mapped_provider(1000, 10, 4);
        let frozen = [7i8, 8, 9, 10];
        provider
            .set_start_points(std::iter::once(frozen.as_slice()))
            .unwrap();
        provider
            .set_element(&DefaultContext, &100, &[1, 2, 3, 4])
            .await
            .unwrap();
        provider
            .set_element(&DefaultContext, &10, &[5, 6, 7, 8])
            .await
            .unwrap();

        let mut accessor = MappedSharedFullAccessor::new(&provider);
        assert_eq!(accessor.starting_points().await.unwrap(), vec![10]);
        assert_eq!(accessor.get_element(10).await.unwrap(), frozen);
        assert_eq!(accessor.get_element(0).await.unwrap(), [1, 2, 3, 4]);
        assert_eq!(accessor.get_element(1).await.unwrap(), [5, 6, 7, 8]);

        let mut vectors = Vec::new();
        accessor
            .on_elements_unordered([10, 0, 1].into_iter(), |v, id| {
                vectors.push((id, v.to_vec()));
            })
            .await
            .unwrap();
        assert_eq!(vectors[0], (10, frozen.to_vec()));
        let mut set = HashMap::new();
        accessor
            .fill_set(&mut set, [0, 10].into_iter())
            .await
            .unwrap();
        assert_eq!(set[&10], frozen);
    }

    #[test]
    fn frozen_vectors_validate_count_and_dimension() {
        let provider = make_mapped_provider(1000, 10, 4);
        assert!(
            provider
                .set_start_points(std::iter::empty::<&[i8]>())
                .is_err()
        );
        assert!(
            provider
                .set_start_points(std::iter::once(&[1i8; 3][..]))
                .is_err()
        );
    }

    #[test]
    fn set_mapping_rejects_out_of_range_global_id() {
        let provider = make_mapped_provider(1000, 10, 4); // global capacity = 1000
        // global_id 1000 is out of range (valid: 0..999)
        let result = provider.set_mapping(vec![100, 1000, 200]);
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn set_element_allocates_local_id() {
        let provider = make_mapped_provider(1000, 10, 4);
        let ctx = DefaultContext;
        let vec = vec![1i8, 2, 3, 4];

        // Insert global_id=500, should get local_id=0
        let guard = provider.set_element(&ctx, &500, &vec).await.unwrap();
        assert_eq!(guard.id(), 0);

        // Insert global_id=700, should get local_id=1
        let guard = provider.set_element(&ctx, &700, &vec).await.unwrap();
        assert_eq!(guard.id(), 1);

        // Verify mapping
        assert_eq!(provider.to_internal_id(&ctx, &500).unwrap(), 0);
        assert_eq!(provider.to_internal_id(&ctx, &700).unwrap(), 1);
        assert_eq!(provider.to_external_id(&ctx, 0).unwrap(), 500);
        assert_eq!(provider.to_external_id(&ctx, 1).unwrap(), 700);
    }

    #[tokio::test]
    async fn set_element_reuses_existing_local_id() {
        let provider = make_mapped_provider(1000, 10, 4);
        let ctx = DefaultContext;
        let vec = vec![1i8, 2, 3, 4];

        let guard1 = provider.set_element(&ctx, &500, &vec).await.unwrap();
        assert_eq!(guard1.id(), 0);

        // Same global_id again should reuse local_id=0
        let guard2 = provider.set_element(&ctx, &500, &vec).await.unwrap();
        assert_eq!(guard2.id(), 0);

        // Next new global_id should get local_id=1 (not 2)
        let guard3 = provider.set_element(&ctx, &600, &vec).await.unwrap();
        assert_eq!(guard3.id(), 1);
    }

    #[tokio::test]
    async fn set_element_exceeding_capacity_returns_error() {
        let provider = make_mapped_provider(1000, 2, 4); // only 2 local slots
        let ctx = DefaultContext;
        let vec = vec![1i8, 2, 3, 4];

        provider.set_element(&ctx, &100, &vec).await.unwrap();
        provider.set_element(&ctx, &200, &vec).await.unwrap();

        // Third insert should fail — capacity exhausted
        let result = provider.set_element(&ctx, &300, &vec).await;
        assert!(result.is_err());
    }
}
