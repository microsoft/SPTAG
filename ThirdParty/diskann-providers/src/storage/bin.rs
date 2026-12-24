/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::io::{BufReader, BufWriter, Seek, SeekFrom, Write};

use super::{StorageReadProvider, StorageWriteProvider};
use byteorder::{LittleEndian, ReadBytesExt};
use diskann::{
    ANNError, ANNResult,
    utils::{IntoUsize, VectorRepr},
};

use diskann_utils::io::Metadata;

use crate::{model::graph::traits::AdHoc, utils::load_metadata_from_file};

/// Controls the serialization strategy used by [`save_graph_with_mode`].
///
/// This enum allows switching between the original and optimized implementations
/// for side-by-side comparison of memory usage and latency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SaveGraphMode {
    /// Original implementation using per-vertex allocation and default BufWriter (8 KB).
    ///
    /// Characteristics:
    /// - Allocates a new `AdjacencyList` for each vertex via `get_adjacency_list`
    /// - Uses `BufWriter::new()` with default 8 KB buffer
    /// - Writes each neighbor ID individually in a loop
    Original,

    /// Optimized implementation with buffer reuse and larger write buffer (16 MB).
    ///
    /// Characteristics:
    /// - Reuses a single `Vec<u32>` buffer across all vertices via `get_adjacency_list_into`
    /// - Uses `BufWriter::with_capacity(16 MB)` to reduce system calls
    /// - Writes neighbors in bulk using `bytemuck` for zero-copy conversion
    #[default]
    Optimized,
}

/// An simplified adaptor interface for allowing providers to use and [`load_graph`].
///
/// These traits are meant for IO purposes and are not meant as general access traits for
/// types that implement them.
///
/// Furthermore, these are meant for data structures that use the identity mapping between
/// internal and external IDs.
pub(crate) trait SetData {
    /// The element type of input slices.
    type Item;

    /// Set the data contained in `element` to position `i` in `self`.
    ///
    /// Upon failure, return an error.
    fn set_data(&mut self, i: usize, element: &[Self::Item]) -> ANNResult<()>;
}

/// An simplified adaptor interface for allowing providers to use [`save_to_bin`].
///
/// These traits are meant for IO purposes and are not meant as general access traits for
/// types that implement them.
///
/// Furthermore, these are meant for data structures that use the identity mapping between
/// internal and external IDs.
pub(crate) trait GetData {
    /// The element type of output slices.
    type Element;

    /// Types that implement this trait may return their data as slices directly, or may
    /// use some proxy object to hold the slice.
    ///
    /// The alias `Item` allows this heterogeneous behavior.
    type Item<'a>: std::ops::Deref<Target = [Self::Element]>
    where
        Self: 'a;

    /// Retrieve the data stored at index `i`.
    fn get_data(&self, i: usize) -> ANNResult<Self::Item<'_>>;

    /// Return the total number of elements contained in `self`.
    fn total(&self) -> usize;

    /// Return the dimension of each element in self.
    fn dim(&self) -> usize;
}

/// An simplified adaptor interface for allowing providers to use [`load_graph`].
///
/// These traits are meant for IO purposes and are not meant as general access traits for
/// types that implement them.
///
/// Furthermore, these are meant for data structures that use the identity mapping between
/// internal and external IDs.
pub(crate) trait SetAdjacencyList {
    /// The element type of input slices.
    type Item;

    /// Set the out-bound adjacency list for node `i`.
    ///
    /// Upon failure, return an error.
    fn set_adjacency_list(&mut self, i: usize, element: &[Self::Item]) -> ANNResult<()>;
}

/// An simplified adaptor interface for allowing providers to use [`save_graph`].
///
/// These traits are meant for IO purposes and are not meant as general access traits for
/// types that implement them.
///
/// Furthermore, these are meant for data structures that use the identity mapping between
/// internal and external IDs.
pub(crate) trait GetAdjacencyList {
    /// The element type of output slices.
    type Element;

    /// Types that implement this trait may return their data as slices directly, or may
    /// use some proxy object to hold the slice.
    ///
    /// The alias `Item` allows this heterogeneous behavior.
    type Item<'a>: std::ops::Deref<Target = [Self::Element]>
    where
        Self: 'a;

    /// Retrieve the data stored at index `i`.
    fn get_adjacency_list(&self, i: usize) -> ANNResult<Self::Item<'_>>;

    /// Retrieve the data stored at index `i` into a pre-allocated buffer.
    ///
    /// This method allows callers to reuse a buffer across multiple calls,
    /// avoiding per-call memory allocation overhead. The buffer is cleared
    /// before being populated with the adjacency list data.
    ///
    /// Default implementation falls back to `get_adjacency_list` and copies.
    fn get_adjacency_list_into(&self, i: usize, buffer: &mut Vec<Self::Element>) -> ANNResult<()>
    where
        Self::Element: Clone,
    {
        buffer.clear();
        let list = self.get_adjacency_list(i)?;
        buffer.extend_from_slice(&list);
        Ok(())
    }

    /// Return the total number of elements contained in `self`.
    fn total(&self) -> usize;

    /// Return number of additional points
    fn additional_points(&self) -> u64;

    /// Returns the maximum allowed degree of the graph.
    ///
    /// - None: Use observed maximum degree from the actual graph data.
    /// - Some(value): Use this configured value, which is critical for partial graphs
    ///   where observed degrees may be smaller than intended.
    fn max_degree(&self) -> Option<u32>;
}

//////////////////
// Data Loading //
//////////////////

/// Load data from a `.bin` formatted file at path `path` and use that data to initialize
/// a `SetData` compatible object `S.
///
/// The number of points and dimension of each vector will be determined from the file
/// metadata and passed to the closure `create` as `(num_points, dim)`.
///
/// After creation, this method will call `SetData::set_data` for all i in `0..num_points`
/// along with the vectors of length `dim`.
///
/// See also [`save_to_bin`] for a description of the `.bin` file format.
pub(crate) fn load_from_bin<T, P, F, S>(provider: &P, path: &str, create: F) -> ANNResult<S>
where
    P: StorageReadProvider,
    F: FnOnce(usize, usize) -> ANNResult<S>,
    S: SetData<Item = T>,
    T: VectorRepr,
{
    let metadata = load_metadata_from_file(provider, path).map_err(|err| {
        ANNError::log_index_error(format_args!(
            "failed to load data file \"{}\" due to the following error: {}",
            path, err
        ))
    })?;

    tracing::info!(
        "Loading {} vectors with dimension {} from storage system {} into dataset...",
        metadata.npoints(),
        metadata.ndims(),
        path
    );

    let mut data = create(metadata.npoints(), metadata.ndims())?;
    let itr = crate::utils::VectorDataIterator::<_, AdHoc<T>>::new(path, None, provider)?;
    for (i, (vector, _)) in itr.enumerate() {
        data.set_data(i.into_usize(), &vector)?;
    }

    tracing::info!("Dataset loaded.");
    Ok(data)
}

/// Save `data` into a `.bin` file format at the filepath `path`.
///
/// After file creation, this method will call `GetData::get_data` for all `i` in
/// `0..data.total()`, serializing the data to disk.
///
/// See also: [`load_from_bin`].
///
/// # File Layout
///
/// The `.bin` layout consists of the following:
///
/// * `total_points` as `u32` in little-endian.
/// * `dim` as `u32` in little-endian.
/// * Vector data in a dense layout with each element store in its canonical binary
///   encoding using little-endian.
pub(crate) fn save_to_bin<S, T, P>(data: &S, provider: &P, path: &str) -> ANNResult<usize>
where
    S: GetData<Element = T>,
    T: bytemuck::Pod,
    P: StorageWriteProvider,
{
    let total = data.total();
    let dim = data.dim();

    tracing::info!(path, "[SAVE] Creating data file");
    let file = provider.create_for_write(path)?;
    tracing::info!(path, "[SAVE] Data file created successfully");
    // Use 16 MB buffer for efficient I/O
    let mut writer = BufWriter::with_capacity(SAVE_BUFFER_SIZE, file);
    let mut points_written: u32 = 0;
    Metadata::new(points_written, dim)?.write(&mut writer)?;
    for i in 0..total {
        // The binding provides a stable address for the return item of `get_data`,
        // regardless of if `get_data` returns a borrowed slice or a copy.
        let binding = data.get_data(i)?;
        let slice = &*binding;

        let len = slice.len();
        if len != dim {
            return Err(ANNError::log_index_error(
                "data provider returned a vector with a dimension other than advertised",
            ));
        }

        // The type `VectorElement` implements `bytemuck::Pod`, meaning
        // that we can safely inspect the contents through a byte lens.
        // Casting Pod type to bytes always succeeds (u8 has alignment of 1)
        let reinterpret: &[u8] = bytemuck::must_cast_slice(slice);

        writer.write_all(reinterpret)?;
        points_written += 1;
    }
    writer.seek(std::io::SeekFrom::Start(0_u64))?;
    writer.write_all(&points_written.to_le_bytes())?;
    writer.flush()?;
    let bytes_written = 2 * std::mem::size_of::<u32>()
        + points_written.into_usize() * dim * std::mem::size_of::<T>();
    Ok(bytes_written)
}

///////////////////
// Graph Loading //
///////////////////

/// Load data from a canonical graph formatted file at path `path` and use that data to
/// initialize a `SetAdjacencyList` compatible object `S.
///
/// The number of points and maximum degree of the stored graph will be determined from the
/// file and passed to the closure `create` as `(num_points, max_degree, num_start_points)`.
///
/// After creation, this method will call `SetAdjacencyList::set_adjacency_list` for all
/// i in `0..num_points`. The adjacency list give to `set_data` will vary in length
/// between `0` and `max_degree` and reflect the actual length of the saved adjacency list.
///
/// See also [`save_graph`] for a description of the file format.
pub(crate) fn load_graph<P, S, F>(provider: &P, path: &str, create: F) -> ANNResult<S>
where
    P: StorageReadProvider,
    S: SetAdjacencyList<Item = u32>,
    F: FnOnce(usize, usize, usize) -> ANNResult<S>,
{
    // The number of bytes consumed by the header.
    const METADATA_SIZE: usize = 24;

    // First, we open the file and read the metadata.
    let mut file = BufReader::new(provider.open_reader(path)?);

    let file_size = file.read_u64::<LittleEndian>()?.into_usize();
    let max_degree = file.read_u32::<LittleEndian>()?.into_usize();
    let start = file.read_u32::<LittleEndian>()?;
    let num_start_points = file.read_u64::<LittleEndian>()?.into_usize();

    // The position in the file after reading the metadata.
    let mut position = METADATA_SIZE;

    // Now that we've parsed the header, we need to figure out how many points are actually
    // in the saved dataset.
    //
    // Since this isn't stored directly in the header, we need to inspect the file directly.
    //
    // After we determine the number of points, we seek back to the beginning of the header
    // to actually load the data.
    let mut num_points: usize = 0;
    while position < file_size {
        num_points += 1;
        let num_neighbors: i64 = file.read_u32::<LittleEndian>()?.into();
        // Seek forward this amount.
        let seek_amount: i64 = num_neighbors * (std::mem::size_of::<u32>() as i64);

        file.seek_relative(seek_amount)?;
        position += std::mem::size_of::<u32>() + (seek_amount as usize);
    }

    tracing::info!("Num points: {}, max degree: {}", num_points, max_degree);

    // We've reached the end of the file.
    // Seek back to the just after the metadata, create the neighbor provider, and actually
    // begin populating adjacency lists.
    file.seek_relative(-((position - METADATA_SIZE) as i64))?;
    let mut graph = create(num_points, max_degree, num_start_points)?;

    position = METADATA_SIZE;
    let mut buffer: Vec<u32> = vec![0; max_degree];
    num_points = 0;

    let mut num_edges = 0;
    while position < file_size {
        let num_neighbors = file.read_u32::<LittleEndian>()?;
        // very noisy logging.
        //       if num_neighbors == 0 {
        //           tracing::debug!("Point found with no out-neighbors, point# {}", num_points);
        //        }

        let buffer = &mut buffer[..num_neighbors.into_usize()];
        file.read_u32_into::<LittleEndian>(buffer)?;
        graph.set_adjacency_list(num_points, buffer)?;

        position += std::mem::size_of::<u32>() * (1 + num_neighbors.into_usize());
        num_edges += num_neighbors.into_usize();
        num_points += 1;
    }

    tracing::info!(
        "Done. Index has {} nodes and {} out-edges, _start is set to {}",
        num_points,
        num_edges,
        start
    );

    Ok(graph)
}

/// Default buffer size for optimized saving (16 MB).
///
/// This larger buffer reduces the number of system calls during serialization,
/// improving write throughput especially for large graphs and data files.
const SAVE_BUFFER_SIZE: usize = 16 * 1024 * 1024;

/// Save `data` into a canonical graph layout at `path` using the default optimized mode.
///
/// This is a convenience wrapper around [`save_graph_with_mode`] that uses
/// [`SaveGraphMode::Optimized`] by default.
///
/// See [`save_graph_with_mode`] for full documentation.
pub(crate) fn save_graph<S, P>(
    graph: &S,
    provider: &P,
    start_point: u32,
    path: &str,
) -> ANNResult<usize>
where
    S: GetAdjacencyList<Element = u32>,
    P: StorageWriteProvider,
{
    save_graph_with_mode(graph, provider, start_point, path, SaveGraphMode::default())
}

/// Save `data` into a canonical graph layout at `path` with configurable serialization mode.
///
/// After file creation, this method will call `GetAdjacencyList::get_adjacency_list` for
/// all `i` in `0..data.total()`, serializing the graph to disk.
///
/// See also: [`load_graph`].
///
/// # File Layout
///
/// The graph layout consists of a 24-byte header containing:
///
/// * The file size as a `u64` in little-endian.
/// * The maximum degree as `u32` in little-endian.
/// * The ID of the start point as `u32` little-endian.
/// * The number of start points as `u64` in little-endian.
///
/// After the header, each adjacency list in stored densely, consisting of a `u32` encoding
/// the length `L` of the adjacency list followed by `L` u32-values containing the
/// out-neighbors of this node. These adjacency lists are stored in-order.
///
/// # Mode Selection
///
/// - [`SaveGraphMode::Original`]: Uses per-vertex allocation with 8 KB BufWriter
/// - [`SaveGraphMode::Optimized`]: Uses buffer reuse with 16 MB BufWriter and bulk writes
///
/// Both modes produce byte-identical output files, but differ in memory and CPU usage.
pub(crate) fn save_graph_with_mode<S, P>(
    graph: &S,
    provider: &P,
    start_point: u32,
    path: &str,
    mode: SaveGraphMode,
) -> ANNResult<usize>
where
    S: GetAdjacencyList<Element = u32>,
    P: StorageWriteProvider,
{
    match mode {
        SaveGraphMode::Original => save_graph_original(graph, provider, start_point, path),
        SaveGraphMode::Optimized => save_graph_optimized(graph, provider, start_point, path),
    }
}

/// Original implementation of save_graph with per-vertex allocation.
///
/// This implementation is preserved for comparison and regression testing.
fn save_graph_original<S, P>(
    graph: &S,
    provider: &P,
    start_point: u32,
    path: &str,
) -> ANNResult<usize>
where
    S: GetAdjacencyList<Element = u32>,
    P: StorageWriteProvider,
{
    let file = provider.create_for_write(path)?;

    // Original: Uses default 8 KB buffer
    let mut out = BufWriter::new(file);

    let mut index_size: u64 = 24;
    let mut observed_max_degree: u32 = 0;

    out.write_all(&index_size.to_le_bytes())?;
    out.write_all(&observed_max_degree.to_le_bytes())?;
    out.write_all(&start_point.to_le_bytes())?;
    out.write_all(&graph.additional_points().to_le_bytes())?;

    let total = graph.total();

    for i in 0..total {
        // Original: Allocates new AdjacencyList per vertex
        let binding = graph.get_adjacency_list(i)?;
        let neighbors: &[u32] = &binding;
        let num_neighbors: u32 = neighbors.len() as u32;

        out.write_all(&num_neighbors.to_le_bytes())?;

        // Original: Per-element write loop
        neighbors
            .iter()
            .copied()
            .try_for_each(|n| out.write_all(&n.to_le_bytes()))?;

        observed_max_degree = observed_max_degree.max(num_neighbors);
        index_size += (std::mem::size_of::<u32>() * (1 + neighbors.len())) as u64;
    }

    let max_degree = graph.max_degree().unwrap_or(observed_max_degree);

    out.seek(SeekFrom::Start(0))?;
    out.write_all(&index_size.to_le_bytes())?;
    out.write_all(&max_degree.to_le_bytes())?;
    out.flush()?;
    Ok(index_size.into_usize())
}

/// Optimized implementation of save_graph with buffer reuse and bulk writes.
///
/// Performance improvements over the original:
/// - 16 MB write buffer to reduce system calls
/// - Single reusable Vec<u32> buffer across all vertices
/// - Bulk byte conversion using bytemuck
fn save_graph_optimized<S, P>(
    graph: &S,
    provider: &P,
    start_point: u32,
    path: &str,
) -> ANNResult<usize>
where
    S: GetAdjacencyList<Element = u32>,
    P: StorageWriteProvider,
{
    let file = provider.create_for_write(path)?;

    // Optimized: Use larger buffer (16 MB) to reduce system call overhead
    let mut out = BufWriter::with_capacity(SAVE_BUFFER_SIZE, file);

    let mut index_size: u64 = 24;
    let mut observed_max_degree: u32 = 0;

    out.write_all(&index_size.to_le_bytes())?;
    out.write_all(&observed_max_degree.to_le_bytes())?;
    out.write_all(&start_point.to_le_bytes())?;
    out.write_all(&graph.additional_points().to_le_bytes())?;

    let total = graph.total();

    // Optimized: Pre-allocate a reusable buffer for adjacency lists
    let initial_capacity = graph.max_degree().map(|d| d as usize).unwrap_or(128);
    let mut neighbor_buffer: Vec<u32> = Vec::with_capacity(initial_capacity);

    for i in 0..total {
        // Optimized: Reuse buffer to avoid allocation overhead
        graph.get_adjacency_list_into(i, &mut neighbor_buffer)?;
        let num_neighbors: u32 = neighbor_buffer.len() as u32;

        out.write_all(&num_neighbors.to_le_bytes())?;

        // Optimized: Bulk write using bytemuck for zero-copy conversion
        let neighbor_bytes: &[u8] = bytemuck::must_cast_slice(&neighbor_buffer);
        out.write_all(neighbor_bytes)?;

        observed_max_degree = observed_max_degree.max(num_neighbors);
        index_size += (std::mem::size_of::<u32>() * (1 + neighbor_buffer.len())) as u64;
    }
    let max_degree = graph.max_degree().unwrap_or(observed_max_degree);

    // Finish up by writing the observed index size and max degree.
    out.seek(SeekFrom::Start(0))?;
    out.write_all(&index_size.to_le_bytes())?;
    out.write_all(&max_degree.to_le_bytes())?;
    out.flush()?;
    Ok(index_size.into_usize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::file_storage_provider::FileStorageProvider;
    use tempfile::TempDir;

    /// A simple mock graph for testing save_graph implementations.
    ///
    /// This struct provides a controlled test case with predictable adjacency lists
    /// that can be used to verify both serialization modes produce identical output.
    struct MockGraph {
        adjacency_lists: Vec<Vec<u32>>,
        max_degree: Option<u32>,
    }

    impl MockGraph {
        /// Create a new mock graph with the specified adjacency lists.
        fn new(adjacency_lists: Vec<Vec<u32>>) -> Self {
            Self {
                adjacency_lists,
                max_degree: None,
            }
        }

        /// Create a mock graph with `num_vertices` vertices, each having `degree` random neighbors.
        fn with_random_neighbors(num_vertices: usize, max_degree: usize) -> Self {
            let adjacency_lists: Vec<Vec<u32>> = (0..num_vertices)
                .map(|i| {
                    // Use deterministic "random" neighbors based on vertex index
                    let degree = (i % (max_degree + 1)).min(num_vertices - 1);
                    (0..degree)
                        .map(|j| ((i + j + 1) % num_vertices) as u32)
                        .collect()
                })
                .collect();
            Self {
                adjacency_lists,
                max_degree: Some(max_degree as u32),
            }
        }
    }

    impl GetAdjacencyList for MockGraph {
        type Element = u32;
        type Item<'a> = Vec<u32>;

        fn get_adjacency_list(&self, i: usize) -> ANNResult<Self::Item<'_>> {
            Ok(self.adjacency_lists[i].clone())
        }

        fn get_adjacency_list_into(&self, i: usize, buffer: &mut Vec<u32>) -> ANNResult<()> {
            buffer.clear();
            buffer.extend_from_slice(&self.adjacency_lists[i]);
            Ok(())
        }

        fn total(&self) -> usize {
            self.adjacency_lists.len()
        }

        fn additional_points(&self) -> u64 {
            1 // Typical value for start points
        }

        fn max_degree(&self) -> Option<u32> {
            self.max_degree
        }
    }

    /// Helper to read file contents from disk.
    fn read_file_contents(path: &std::path::Path) -> Vec<u8> {
        std::fs::read(path).expect("Failed to read file")
    }

    #[test]
    fn test_save_graph_modes_produce_identical_output() {
        // Create a mock graph with predictable data
        let graph = MockGraph::new(vec![
            vec![1, 2, 3],
            vec![0, 2],
            vec![0, 1, 3, 4],
            vec![2],
            vec![0, 1, 2, 3],
        ]);

        // Create temp directories for disk-based output
        let temp_dir_original =
            TempDir::with_prefix("test_original").expect("Failed to create temp directory");
        let temp_dir_optimized =
            TempDir::with_prefix("test_optimized").expect("Failed to create temp directory");

        let path_original = temp_dir_original.path().join("graph.bin");
        let path_optimized = temp_dir_optimized.path().join("graph.bin");
        let storage = FileStorageProvider;
        let start_point = 0u32;

        // Save with original mode
        let size_original = save_graph_with_mode(
            &graph,
            &storage,
            start_point,
            path_original.to_str().unwrap(),
            SaveGraphMode::Original,
        )
        .expect("Original save failed");

        // Save with optimized mode
        let size_optimized = save_graph_with_mode(
            &graph,
            &storage,
            start_point,
            path_optimized.to_str().unwrap(),
            SaveGraphMode::Optimized,
        )
        .expect("Optimized save failed");

        // Verify sizes are identical
        assert_eq!(
            size_original, size_optimized,
            "File sizes should be identical"
        );

        // Read and compare file contents byte-by-byte
        let contents_original = read_file_contents(&path_original);
        let contents_optimized = read_file_contents(&path_optimized);

        assert_eq!(
            contents_original.len(),
            contents_optimized.len(),
            "File content lengths should match"
        );
        assert_eq!(
            contents_original, contents_optimized,
            "File contents should be byte-identical"
        );
    }

    #[test]
    fn test_save_graph_default_uses_optimized() {
        let graph = MockGraph::new(vec![vec![1, 2], vec![0], vec![0, 1]]);

        let temp_dir_default =
            TempDir::with_prefix("test_default").expect("Failed to create temp directory");
        let temp_dir_optimized =
            TempDir::with_prefix("test_optimized").expect("Failed to create temp directory");

        let path_default = temp_dir_default.path().join("graph.bin");
        let path_optimized = temp_dir_optimized.path().join("graph.bin");
        let storage = FileStorageProvider;
        let start_point = 0u32;

        // Use default save_graph (should use optimized internally)
        let size_default = save_graph(
            &graph,
            &storage,
            start_point,
            path_default.to_str().unwrap(),
        )
        .expect("Default save failed");

        // Explicitly use optimized mode
        let size_optimized = save_graph_with_mode(
            &graph,
            &storage,
            start_point,
            path_optimized.to_str().unwrap(),
            SaveGraphMode::Optimized,
        )
        .expect("Optimized save failed");

        assert_eq!(size_default, size_optimized);

        let contents_default = read_file_contents(&path_default);
        let contents_optimized = read_file_contents(&path_optimized);

        assert_eq!(
            contents_default, contents_optimized,
            "Default mode should produce same output as optimized"
        );
    }

    #[test]
    fn test_save_graph_mode_enum_default() {
        assert_eq!(
            SaveGraphMode::default(),
            SaveGraphMode::Optimized,
            "Default mode should be Optimized"
        );
    }

    /// Benchmark helper for comparing performance of both modes.
    ///
    /// This test demonstrates how to measure and compare the performance
    /// characteristics of both save modes. In production benchmarks,
    /// you would use criterion or similar for more accurate measurements.
    #[test]
    fn test_save_graph_performance_comparison() {
        // Create a moderately sized graph for performance testing
        let graph = MockGraph::with_random_neighbors(10_000, 64);

        let temp_dir = TempDir::with_prefix("test_perf").expect("Failed to create temp directory");
        let path_original = temp_dir.path().join("perf_original.bin");
        let path_optimized = temp_dir.path().join("perf_optimized.bin");
        let storage = FileStorageProvider;
        let start_point = 0u32;

        // Measure original mode
        let start_original = std::time::Instant::now();
        let _size_original = save_graph_with_mode(
            &graph,
            &storage,
            start_point,
            path_original.to_str().unwrap(),
            SaveGraphMode::Original,
        )
        .expect("Original save failed");
        let duration_original = start_original.elapsed();

        // Measure optimized mode
        let start_optimized = std::time::Instant::now();
        let _size_optimized = save_graph_with_mode(
            &graph,
            &storage,
            start_point,
            path_optimized.to_str().unwrap(),
            SaveGraphMode::Optimized,
        )
        .expect("Optimized save failed");
        let duration_optimized = start_optimized.elapsed();

        // Log timing for manual inspection (in real benchmarks, use criterion)
        println!("Performance comparison (10k vertices, max degree 64):");
        println!("  Original mode:  {:?}", duration_original);
        println!("  Optimized mode: {:?}", duration_optimized);

        // Verify outputs are identical
        let contents_original = read_file_contents(&path_original);
        let contents_optimized = read_file_contents(&path_optimized);
        assert_eq!(
            contents_original, contents_optimized,
            "Performance test outputs should be identical"
        );
    }

    /// Comprehensive benchmark using real SimpleNeighborProviderAsync.
    ///
    /// This test:
    /// 1. Creates a real graph index structure (not just mock data)
    /// 2. Populates it with realistic random adjacency lists
    /// 3. Measures latency for both modes
    /// 4. Verifies byte-identical output
    #[test]
    fn test_real_index_save_performance() {
        use crate::model::graph::provider::async_::SimpleNeighborProviderAsync;

        // Configuration for realistic index
        const NUM_VERTICES: usize = 100_000;
        const MAX_DEGREE: u32 = 64;
        const NUM_START_POINTS: usize = 1;
        const GRAPH_SLACK_FACTOR: f32 = 1.2;

        // Create a real SimpleNeighborProviderAsync
        let provider = SimpleNeighborProviderAsync::<u32>::new(
            NUM_VERTICES,
            NUM_START_POINTS,
            MAX_DEGREE,
            GRAPH_SLACK_FACTOR,
        );

        // Populate with realistic random neighbors (deterministic based on vertex ID)
        for vertex_id in 0..(NUM_VERTICES + NUM_START_POINTS) {
            let degree = ((vertex_id * 7 + 13) % (MAX_DEGREE as usize)).max(1);
            let neighbors: Vec<u32> = (0..degree)
                .map(|j| {
                    let neighbor = (vertex_id + j + 1) % (NUM_VERTICES + NUM_START_POINTS);
                    neighbor as u32
                })
                .collect();
            provider
                .set_neighbors_sync(vertex_id, &neighbors)
                .expect("Failed to set neighbors");
        }

        // Create temp directories for disk-based output
        let temp_dir_original = TempDir::with_prefix("save_graph_original")
            .expect("Failed to create temp directory for original");
        let temp_dir_optimized = TempDir::with_prefix("save_graph_optimized")
            .expect("Failed to create temp directory for optimized");

        let path_original = temp_dir_original.path().join("graph.bin");
        let path_optimized = temp_dir_optimized.path().join("graph.bin");
        let path_original_str = path_original.to_str().unwrap();
        let path_optimized_str = path_optimized.to_str().unwrap();

        let storage = FileStorageProvider;
        let start_point = 0u32;

        // Test Original Mode
        let start_original = std::time::Instant::now();
        let size_original = save_graph_with_mode(
            &provider,
            &storage,
            start_point,
            path_original_str,
            SaveGraphMode::Original,
        )
        .expect("Original save failed");
        let duration_original = start_original.elapsed();

        // Test Optimized Mode
        let start_optimized = std::time::Instant::now();
        let size_optimized = save_graph_with_mode(
            &provider,
            &storage,
            start_point,
            path_optimized_str,
            SaveGraphMode::Optimized,
        )
        .expect("Optimized save failed");
        let duration_optimized = start_optimized.elapsed();

        // Verify byte-identical output
        let contents_original =
            std::fs::read(&path_original).expect("Failed to read original file");
        let contents_optimized =
            std::fs::read(&path_optimized).expect("Failed to read optimized file");

        assert_eq!(
            size_original, size_optimized,
            "File sizes must be identical"
        );
        assert_eq!(
            contents_original, contents_optimized,
            "File contents must be byte-identical"
        );

        // Report results
        let speedup = duration_original.as_secs_f64() / duration_optimized.as_secs_f64();

        println!(
            "\n╔══════════════════════════════════════════════════════════════════════════════════╗"
        );
        println!(
            "║       SAVE_GRAPH PERFORMANCE COMPARISON                                          ║"
        );
        println!(
            "╠══════════════════════════════════════════════════════════════════════════════════╣"
        );
        println!(
            "║ Configuration:                                                                   ║"
        );
        println!(
            "║   Vertices:     {:>10}                                                        ║",
            NUM_VERTICES
        );
        println!(
            "║   Max Degree:   {:>10}                                                        ║",
            MAX_DEGREE
        );
        println!(
            "║   Index Size:   {:>10} bytes ({:.2} MB)                                      ║",
            size_original,
            size_original as f64 / (1024.0 * 1024.0)
        );
        println!(
            "╠══════════════════════════════════════════════════════════════════════════════════╣"
        );
        println!(
            "║ LATENCY:                                                                         ║"
        );
        println!(
            "║   Original mode:  {:>14.3} ms (8 KB BufWriter, per-vertex alloc)             ║",
            duration_original.as_secs_f64() * 1000.0
        );
        println!(
            "║   Optimized mode: {:>14.3} ms (16 MB BufWriter, buffer reuse)                ║",
            duration_optimized.as_secs_f64() * 1000.0
        );
        println!(
            "║   Speedup:        {:>14.2}x  ✓                                                ║",
            speedup
        );
        println!(
            "╚══════════════════════════════════════════════════════════════════════════════════╝\n"
        );
    }
}
