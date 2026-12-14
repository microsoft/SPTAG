# C++ and Python SDK contracts

[Quick start](QuickStart.md) | [Parameters](Parameters.md) | [Support matrix](SupportMatrix.md)

The SDK exposes the vector search engine to applications; it is not limited
to the first in-memory tutorial. The developer checks cover BKT/KDT and a small,
single-layer STATIC SPANN build/search/save/load workflow on the documented
Linux configuration. The engine is embedded, not an embedding generator or a
hosted database. Broader capability and readiness are tracked separately in the
[support matrix](SupportMatrix.md).

## Choose an index

Start with BKT to follow the executable examples. KDT uses the same SDK
build/search/persistence API: use `"KDT"` in Python or `IndexAlgoType::KDT`
in C++. Compare recall, latency, build time, and memory on representative
data before choosing; neither is universally best.
For disk-backed postings, continue to the
[small SPANN example](QuickStart.md#spann-disk-backed-search) and then its
[configuration guide](GettingStart.md). SPFresh dynamic maintenance, storage
backends, quantizers, and multi-layer construction are engine components,
not mutually exclusive alternatives to the SDK.

## Python API

Build the `_SPTAG` CMake target and import the generated `SPTAG` module from
the build output as shown in [installation](LinuxInstallation.md).
Use the Python interpreter matching CMake's discovered development files.
`import SPTAG` in this source workflow is not an instruction to install an
unrelated or older package from PyPI.

| Operation | Public API | What to check |
| --- | --- | --- |
| Create | `SPTAG.AnnIndex("BKT", "Float", dimension)` | Valid algorithm, positive dimension; construct before setting parameters |
| Configure | `SetBuildParam(name, value, "Index")` | Names and values are strings; this legacy setter returns no status |
| Build | `Build(vectors, count, False)` | Boolean return must be true |
| Search | `Search(query, k)` | Four lists: row IDs, distances, metadata, relaxed-monotonicity flags |
| Save | `Save(directory)` | Boolean return must be true; use a new destination |
| Load | `SPTAG.AnnIndex.Load(directory)` | Check `ReadyToServe()` before searching |
| Build with binary metadata | `BuildWithMetaData(vectors, meta_blob, offsets, count, False, False)` | `offsets` is `count + 1` contiguous `uint64` byte offsets into `meta_blob` |
| Search metadata | `SearchWithMetaData(query, k)` | Use an index built with metadata; metadata entries are bytes |
| Search with filter | `SearchWithFilter(query, k, with_meta, filter_func, max_check=0, max_posting_limit=0)` | `filter_func(raw_bytes) -> bool` runs before inserting into results; supported on BKT and SPANN |

For ordinary `Search`, metadata entries are `None`; they are not business IDs.
The fourth list is an advanced search flag, not a confidence or probability.
The baseline example sets L2 explicitly; the in-memory index default is Cosine.

```python
if not index.Save("my-index"):
    raise RuntimeError("Index save failed")
loaded = SPTAG.AnnIndex.Load("my-index")
if not loaded.ReadyToServe():
    raise RuntimeError("Index load failed")
row_ids, distances, metadata, relaxed = loaded.Search(query, 3)
```

The native wrapper consumes the Python buffer protocol, not NumPy's semantic
dtype information. Before calling it directly, validate:

- Vectors are a finite, C-contiguous `np.float32` matrix of shape `(count, dimension)`.
- Each `Search` query is a finite, contiguous `np.float32` vector of shape `(dimension,)`.
- Count and dimension agree with the buffer; `1 <= k <= count` for the static example.

`np.ascontiguousarray` fixes strides, **not** a wrong dtype or dimension.
The executable example validates these conditions before crossing into native
code. Do not assume every invalid buffer causes a Python exception; several
legacy methods only return false or log errors. The binding is not a general
validation layer for untrusted input.

## C++ API and CMake integration

Use the [standalone consumer](../Examples/cpp/CMakeLists.txt) as the integration
template. With SPTAG added as a source subdirectory:

```cmake
add_subdirectory(path/to/SPTAG sptag-build EXCLUDE_FROM_ALL)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE SPTAG::SPTAG)
```

Include `inc/Core/VectorIndex.h` and use:

| Operation | Public API |
| --- | --- |
| Create | `VectorIndex::CreateInstance(IndexAlgoType::BKT, VectorValueType::Float)` |
| Configure | `index->SetParameter("DistCalcMethod", "L2")` |
| Build | `index->BuildIndex(data, count, dimension)` |
| Search | `QueryResult result(query, k, false); index->SearchIndex(result)` |
| Save | `index->SaveIndex(directory)` |
| Load | `VectorIndex::LoadIndex(directory, index)` |

Check a non-null factory result and compare each operation's return value to
`SPTAG::ErrorCode::Success`. Read neighbors through `result.GetResult(rank)`:
`VID` is the internal row ID; `Dist` is the distance.

For the raw-buffer overload, `BuildIndex` defaults to copying input storage
(`p_shareOwnership=false`). The input must contain `count * dimension` values.
Keep query storage alive through the search call and while using a query result
that refers to it. The example uses one query result per query. Do not turn on
shared ownership without reviewing the concrete index's lifetime requirements.

This source-based CMake target is not an installed package/export or a stable
binary ABI. Keep compiler, feature definitions, and linked dependencies matched;
in particular, `LARGEVID` changes ID types.

## SPANN, quantizers, and iterative search

For SPANN, use `"SPANN"` in `AnnIndex` or `IndexAlgoType::SPANN` in C++.
Configure the `Base`, `SelectHead`, `BuildHead`, and `BuildSSDIndex` sections
before building, as the executable example does. The BKT/KDT `"Index"` section
alone is not an equivalent configuration.

The Python API has two build entry points: `Build(vectors, count, normalized)`
for an in-memory input buffer, and `BuildSPANN(normalized)` for configured
file-based input. The latter needs valid `Base.VectorPath`, format, value type,
dimension, and build sections. It is not a deployment operation.

Advanced public entry points include:

| Task | Entry point | Contract / validation |
| --- | --- | --- |
| Attach a quantizer | Python `LoadQuantizer`; C++ `LoadQuantizer` / `SetQuantizer` | Check load status; model, encoded vectors, value type, and dimension must match |
| Select ADC query scoring | `SetQuantizerADC(true)` in C++; `SetQuantizerADC(True)` in Python | Persist the SPANN mode with the index; see [quantizer compatibility](development/RaBitQ.md) |
| Request iterative results | `GetIterator(query)` / `GetIterator(query, filter_func, max_check, max_posting_limit)` and `ResultIterator::Next(batch)` | Retain valid index lifetimes and close the iterator; the [iterator interface](../AnnService/inc/Core/ResultIterator.h) exposes error and relaxed-monotonicity state |
| Push down metadata predicates | Python `SearchWithFilter`; C++ `SearchIndexWithFilter` | Engine treats metadata as opaque `ByteArray` / `bytes` and evaluates the caller's predicate on leaf candidates before inserting into results; `maxCheck` bounds in-memory graph node checks, while SPANN layer-0 posting reads are bounded separately by `maxPostingLimit` or `[BuildSSDIndex] FilterPostingLimit` |
| Maintain changing data | Build/update/delete APIs and SPFresh workflows | Requires backend-specific consistency and persistence tests; known visibility failures remain blocking for affected stable-use claims |

Top-K, iterator exhaustion, relaxed-monotonicity signals, and concurrent-update
visibility are distinct behaviors. The small SPANN Top-K test does not establish
multi-layer iterator correctness. See the [engine architecture](Architecture.md)
and [SPANN reference](GettingStart.md) before composing these features.

## IDs, distances, and approximation

- IDs in the baseline are zero-based vector rows, not external document IDs.
  Save a row-ordered business-ID sidecar with the index, as the examples do.
- Back up, move, and version the ID mapping with the entire index directory.
  The Python example also retains vectors/queries for demonstration and validation;
  those `.npy` files are not required by the underlying `AnnIndex.Load` API.
- The sidecar approach is demonstrated for static indexes. Deletion, refinement,
  or rebuilding can require remapping; do not apply a stale sidecar to a changed index.
- For Float/L2, distance is **squared Euclidean distance**; smaller is closer.
  It is not a similarity score or a probability.
- Results are approximate. Exact self-match checks establish persistence and API
  wiring, not recall on arbitrary queries. Tune `MaxCheck` and evaluate against
  ground truth for your workload.

## Errors and concurrency

Fail the application operation when build/save/load fails; do not search an
unready index or report successful initialization based only on process exit.
C++ status codes, Python booleans, and diagnostic logs are not interchangeable.
The Python parameter setters do not report status, so use documented keys and
verify behavior through tests rather than treating a setter call as acceptance.

The SDK examples are sequential. They do not establish simultaneous mutation,
search/save consistency, Python thread parallelism, or a latency SLA. Serialize
build/update/delete/save operations in an application until its concurrency
requirements have been validated. Do not share mutable query/result buffers.

Dynamic search has a known deleted/live visibility correctness regression.
It is **outside the static developer baseline and blocks treating the affected
update/delete paths as stable SDK capabilities**. See
[known validation limits](SupportMatrix.md#known-validation-limits).

## Versions and persistence

This is a development snapshot, not a published SDK release with a package or
ABI compatibility policy. Record the source commit, feature flags, compiler,
Python/NumPy versions, and embedding model/dimension with your artifacts.
Use a matching build when loading them; retain source vectors and business IDs
so indexes can be rebuilt when changing incompatible versions or formats.
No cross-version or cross-`LARGEVID` interchangeability is promised.

Before a versioned SDK release, the remaining delivery work includes tested
Python packages, installable CMake exports, a supported-platform/version matrix,
upgrade compatibility tests, and release gates for every advertised capability.
See [actual validation](Validation.md); source examples alone are not completion
of those release requirements.
