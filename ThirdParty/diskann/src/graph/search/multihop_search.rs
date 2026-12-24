/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Label-filtered search using multi-hop expansion.

use diskann_utils::Reborrow;
use diskann_utils::future::{AssertSend, SendFuture};
use diskann_vector::PreprocessedDistanceFunction;
use hashbrown::HashSet;

use super::{Knn, Search, record::SearchRecord, rerank_candidates, scratch::SearchScratch};
use crate::{
    ANNResult,
    error::{ErrorExt, IntoANNResult},
    graph::{
        glue::{
            self, ExpandBeam, HybridPredicate, Predicate, PredicateMut, SearchExt,
            SearchPostProcess, SearchStrategy,
        },
        index::{
            DiskANNIndex, InternalSearchStats, QueryLabelProvider, QueryVisitDecision, SearchStats,
        },
        search::record::NoopSearchRecord,
        search_output_buffer::SearchOutputBuffer,
    },
    neighbor::Neighbor,
    provider::{Accessor, BuildQueryComputer, DataProvider},
    utils::VectorId,
};

/// Parameters for label-filtered search using multi-hop expansion.
///
/// This search extends standard graph search by expanding through non-matching
/// nodes to find matching neighbors. More efficient than flat search when the
/// matching subset is reasonably large.
#[derive(Debug)]
pub struct MultihopSearch<'q, InternalId> {
    /// Base graph search parameters.
    pub inner: Knn,
    /// Label evaluator for determining node matches.
    pub label_evaluator: &'q dyn QueryLabelProvider<InternalId>,
}

impl<'q, InternalId> MultihopSearch<'q, InternalId> {
    /// Create new multihop search parameters.
    pub fn new(inner: Knn, label_evaluator: &'q dyn QueryLabelProvider<InternalId>) -> Self {
        Self {
            inner,
            label_evaluator,
        }
    }
}

impl<'q, DP, S, T, O, OB> Search<DP, S, T, O, OB> for MultihopSearch<'q, DP::InternalId>
where
    DP: DataProvider,
    T: Sync + ?Sized,
    S: SearchStrategy<DP, T, O>,
    O: Send,
    OB: SearchOutputBuffer<O> + Send,
{
    type Output = SearchStats;

    fn search(
        self,
        index: &DiskANNIndex<DP>,
        strategy: &S,
        context: &DP::Context,
        query: &T,
        output: &mut OB,
    ) -> impl SendFuture<ANNResult<Self::Output>> {
        async move {
            let mut accessor = strategy
                .search_accessor(&index.data_provider, context)
                .into_ann_result()?;
            let computer = accessor.build_query_computer(query).into_ann_result()?;

            let start_ids = accessor.starting_points().await?;

            let mut scratch = index.search_scratch(self.inner.l_value().get(), start_ids.len());

            let stats = multihop_search_internal(
                index.max_degree_with_slack(),
                &self.inner,
                &mut accessor,
                &computer,
                &mut scratch,
                &mut NoopSearchRecord::new(),
                self.label_evaluator,
            )
            .await?;

            let candidates = rerank_candidates(
                scratch.best.iter().take(self.inner.l_value().get()),
                self.label_evaluator,
            );
            let result_count = strategy
                .post_processor()
                .post_process(
                    &mut accessor,
                    query,
                    &computer,
                    candidates.into_iter(),
                    output,
                )
                .send()
                .await
                .into_ann_result()?;

            Ok(stats.finish(result_count as u32))
        }
    }
}

/////////////////////////////
// Internal Implementation //
/////////////////////////////

/// A predicate that checks if an item is not in the visited set AND matches the label filter.
///
/// Used during two-hop expansion to filter neighbors based on both visitation
/// status and label matching criteria.
pub struct NotInMutWithLabelCheck<'a, K>
where
    K: VectorId,
{
    visited_set: &'a mut HashSet<K>,
    query_label_evaluator: &'a dyn QueryLabelProvider<K>,
}

impl<'a, K> NotInMutWithLabelCheck<'a, K>
where
    K: VectorId,
{
    /// Construct a new `NotInMutWithLabelCheck` around `visited_set`.
    pub fn new(
        visited_set: &'a mut HashSet<K>,
        query_label_evaluator: &'a dyn QueryLabelProvider<K>,
    ) -> Self {
        Self {
            visited_set,
            query_label_evaluator,
        }
    }
}

impl<K> Predicate<K> for NotInMutWithLabelCheck<'_, K>
where
    K: VectorId,
{
    fn eval(&self, item: &K) -> bool {
        !self.visited_set.contains(item) && self.query_label_evaluator.is_match(*item)
    }

    fn prefetch_lookahead(&self) -> usize {
        self.query_label_evaluator.prefetch_lookahead()
    }

    fn prefetch(&self, item: &K) {
        if !self.visited_set.contains(item) {
            self.query_label_evaluator.prefetch(*item);
        }
    }
}

impl<K> PredicateMut<K> for NotInMutWithLabelCheck<'_, K>
where
    K: VectorId,
{
    fn eval_mut(&mut self, item: &K) -> bool {
        // No need to call is_match() here — eval() already filtered out
        // non-matching nodes via retain(). Just insert into the visited set.
        self.visited_set.insert(*item)
    }
}

impl<K> HybridPredicate<K> for NotInMutWithLabelCheck<'_, K> where K: VectorId {}

/// Internal multihop search implementation.
///
/// Performs label-filtered search by expanding through non-matching nodes
/// to find matching neighbors within two hops.
pub(crate) async fn multihop_search_internal<I, A, T, SR>(
    max_degree_with_slack: usize,
    search_params: &Knn,
    accessor: &mut A,
    computer: &A::QueryComputer,
    scratch: &mut SearchScratch<I>,
    search_record: &mut SR,
    query_label_evaluator: &dyn QueryLabelProvider<I>,
) -> ANNResult<InternalSearchStats>
where
    I: VectorId,
    A: ExpandBeam<T, Id = I> + SearchExt,
    T: ?Sized,
    SR: SearchRecord<I> + ?Sized,
{
    let beam_width = search_params.beam_width().get();

    // Helper to build the final stats from scratch state.
    let make_stats = |scratch: &SearchScratch<I>| InternalSearchStats {
        cmps: scratch.cmps,
        hops: scratch.hops,
        range_search_second_round: false,
    };

    // Initialize search state if not already initialized.
    // This allows paged search to call multihop_search_internal multiple times
    if scratch.visited.is_empty() {
        let start_ids = accessor.starting_points().await?;

        for id in start_ids {
            scratch.visited.insert(id);
            let element = accessor
                .get_element(id)
                .await
                .escalate("start point retrieval must succeed")?;
            let dist = computer.evaluate_similarity(element.reborrow());
            scratch.best.insert(Neighbor::new(id, dist));
        }
    }

    // Pre-allocate with good capacity to avoid repeated allocations
    let mut one_hop_neighbors = Vec::with_capacity(max_degree_with_slack);
    let mut two_hop_neighbors = Vec::with_capacity(max_degree_with_slack);
    let mut candidates_two_hop_expansion = Vec::with_capacity(max_degree_with_slack);

    // Exploration queue: maintains rejected nodes for continued graph traversal
    // when scratch.best has no more unvisited nodes (important for low match rate scenarios)
    // Only enabled when we receive RejectAndNeedExpand signals
    let l_search = search_params.l_value().get();
    let exploration_queue_capacity = l_search;
    let mut exploration_queue: Vec<Neighbor<I>> = Vec::with_capacity(exploration_queue_capacity);
    // Track which nodes are already in exploration_queue to avoid duplicates
    let mut exploration_set: HashSet<I> = HashSet::with_capacity(exploration_queue_capacity);
    // Flag to track if exploration mode is enabled (set when we receive RejectAndNeedExpand)
    let mut exploration_mode_enabled = false;

    loop {
        // Check termination conditions
        if accessor.terminate_early() {
            break;
        }

        scratch.beam_nodes.clear();
        one_hop_neighbors.clear();
        candidates_two_hop_expansion.clear();
        two_hop_neighbors.clear();

        // Fill beam from scratch.best first (matching nodes have priority)
        while scratch.beam_nodes.len() < beam_width {
            let Some(closest_node) = scratch.best.closest_notvisited() else {
                break;
            };
            search_record.record(closest_node, scratch.hops, scratch.cmps);
            scratch.beam_nodes.push(closest_node.id);
        }

        // If beam not full and exploration mode is enabled, use exploration nodes
        // (These are non-matching nodes used for graph traversal only)
        if exploration_mode_enabled {
            while scratch.beam_nodes.len() < beam_width {
                let Some(node) = exploration_queue.pop() else {
                    break;
                };
                scratch.beam_nodes.push(node.id);
            }
        }

        // Exit if no nodes to process
        if scratch.beam_nodes.is_empty() {
            break;
        }

        // compute distances from query to one-hop neighbors, and mark them visited
        accessor
            .expand_beam(
                scratch.beam_nodes.iter().copied(),
                computer,
                glue::NotInMut::new(&mut scratch.visited),
                |distance, id| one_hop_neighbors.push(Neighbor::new(id, distance)),
            )
            .await?;

        // Process one-hop neighbors based on on_visit() decision
        let lookahead = query_label_evaluator
            .prefetch_lookahead()
            .min(one_hop_neighbors.len());
        for neighbor in one_hop_neighbors.iter().take(lookahead) {
            query_label_evaluator.prefetch(neighbor.id);
        }
        for (i, neighbor) in one_hop_neighbors.iter().copied().enumerate() {
            if lookahead > 0
                && let Some(next) = one_hop_neighbors.get(i + lookahead)
            {
                query_label_evaluator.prefetch(next.id);
            }
            match query_label_evaluator.on_visit(neighbor) {
                QueryVisitDecision::Accept(accepted) => {
                    scratch.best.insert(accepted);
                }
                QueryVisitDecision::Reject => {
                    // Rejected nodes: still add to two-hop expansion so we can traverse through them
                    candidates_two_hop_expansion.push(neighbor);
                }
                QueryVisitDecision::RejectAndNeedExpand => {
                    // Low match rate detected: enable exploration mode and add to expansion
                    exploration_mode_enabled = true;
                    candidates_two_hop_expansion.push(neighbor);
                }
                QueryVisitDecision::Terminate => {
                    scratch.cmps += one_hop_neighbors.len() as u32;
                    scratch.hops += scratch.beam_nodes.len() as u32;
                    return Ok(make_stats(scratch));
                }
            }
        }

        scratch.cmps += one_hop_neighbors.len() as u32;
        scratch.hops += scratch.beam_nodes.len() as u32;

        // sort the candidates for two-hop expansion by distance to query point
        candidates_two_hop_expansion.sort_unstable_by(|a, b| {
            a.distance
                .partial_cmp(&b.distance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // limit the number of two-hop candidates to avoid too many expansions
        candidates_two_hop_expansion.truncate(max_degree_with_slack / 2);

        // Expand each two-hop candidate: if its neighbor is a match, compute its distance
        // to the query and insert into `scratch.visited`
        // If it is not a match, do nothing
        let two_hop_expansion_candidate_ids: Vec<I> =
            candidates_two_hop_expansion.iter().map(|n| n.id).collect();

        accessor
            .expand_beam(
                two_hop_expansion_candidate_ids.iter().copied(),
                computer,
                NotInMutWithLabelCheck::new(&mut scratch.visited, query_label_evaluator),
                |distance, id| {
                    two_hop_neighbors.push(Neighbor::new(id, distance));
                },
            )
            .await?;

        // Next, insert the new matches into `scratch.best` and increment stats counters
        two_hop_neighbors
            .iter()
            .for_each(|neighbor| scratch.best.insert(*neighbor));

        scratch.cmps += two_hop_neighbors.len() as u32;
        scratch.hops += two_hop_expansion_candidate_ids.len() as u32;

        // Only add to exploration queue if exploration mode is enabled
        // This enables the search to continue exploring the graph even when no matching
        // nodes are in scratch.best (critical for low match rate scenarios)
        if exploration_mode_enabled {
            for candidate in candidates_two_hop_expansion.iter() {
                if exploration_set.insert(candidate.id) {
                    exploration_queue.push(*candidate);
                }
            }

            // Sort exploration queue by distance (descending order, farthest first)
            // so pop() returns the closest node (greedy search behavior)
            exploration_queue.sort_unstable_by(|a, b| {
                b.distance
                    .partial_cmp(&a.distance)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            exploration_queue.truncate(exploration_queue_capacity);
        }
    }

    Ok(make_stats(scratch))
}

/////////////////////////////////////
// MultihopSearchWithStartPoints   //
/////////////////////////////////////

/// Multihop search with custom start points.
///
/// Uses specified start IDs instead of the index's default starting points
/// (the global frozen/navigating point). This is essential for **tenant subgraph
/// searches** where each tenant has its own small graph with independently
/// calculated entry points.
///
/// # What are "computed medoids"?
///
/// A **medoid** is the most centrally located point in a cluster — the vector
/// whose average distance to all other vectors in the group is minimized.
/// When a tenant subgraph is built (or rebuilt), the system computes one or
/// more medoids from the tenant's vectors to serve as optimal entry points
/// for nearest-neighbor traversal within that subgraph. These are analogous
/// to the frozen point in the main graph, but scoped to a single tenant's
/// vector set.
///
/// Using tenant-specific medoids instead of the global frozen point ensures
/// the search starts close to the relevant portion of the vector space,
/// avoiding wasted hops through unrelated regions of the main graph.
#[derive(Debug)]
pub struct MultihopSearchWithStartPoints<'q, InternalId> {
    /// Base graph search parameters.
    pub inner: Knn,
    /// Custom starting point IDs for the search.
    pub start_ids: Vec<InternalId>,
    /// Label evaluator for determining node matches.
    pub label_evaluator: &'q dyn QueryLabelProvider<InternalId>,
}

impl<'q, InternalId> MultihopSearchWithStartPoints<'q, InternalId> {
    /// Create new multihop search parameters with custom start points.
    pub fn new(
        inner: Knn,
        start_ids: Vec<InternalId>,
        label_evaluator: &'q dyn QueryLabelProvider<InternalId>,
    ) -> Self {
        Self {
            inner,
            start_ids,
            label_evaluator,
        }
    }
}

impl<'q, DP, S, T, O, OB> Search<DP, S, T, O, OB>
    for MultihopSearchWithStartPoints<'q, DP::InternalId>
where
    DP: DataProvider,
    T: Sync + ?Sized,
    S: SearchStrategy<DP, T, O>,
    O: Send,
    OB: SearchOutputBuffer<O> + Send,
{
    type Output = SearchStats;

    fn search(
        self,
        index: &DiskANNIndex<DP>,
        strategy: &S,
        context: &DP::Context,
        query: &T,
        output: &mut OB,
    ) -> impl SendFuture<ANNResult<Self::Output>> {
        async move {
            let mut accessor = strategy
                .search_accessor(&index.data_provider, context)
                .into_ann_result()?;
            let computer = accessor.build_query_computer(query).into_ann_result()?;

            let mut scratch =
                index.search_scratch(self.inner.l_value().get(), self.start_ids.len());

            // Pre-populate scratch with custom start points
            for &id in &self.start_ids {
                scratch.visited.insert(id);
                let element = accessor
                    .get_element(id)
                    .await
                    .escalate("start point retrieval must succeed")?;
                let dist = computer.evaluate_similarity(element.reborrow());
                scratch.best.insert(Neighbor::new(id, dist));
            }

            let stats = multihop_search_internal(
                index.max_degree_with_slack(),
                &self.inner,
                &mut accessor,
                &computer,
                &mut scratch,
                &mut NoopSearchRecord::new(),
                self.label_evaluator,
            )
            .await?;

            let candidates = rerank_candidates(
                scratch.best.iter().take(self.inner.l_value().get()),
                self.label_evaluator,
            );
            let result_count = strategy
                .post_processor()
                .post_process(
                    &mut accessor,
                    query,
                    &computer,
                    candidates.into_iter(),
                    output,
                )
                .send()
                .await
                .into_ann_result()?;

            Ok(stats.finish(result_count as u32))
        }
    }
}
