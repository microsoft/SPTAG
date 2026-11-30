# Distributed job routing design

The dispatcher assigns requests to ready compute nodes. The hash ring maps each posting to the owner that coordinates its writes. Independent queries from a hot tenant can run on different nodes, while appends to the same head share one owner's local lock. The goal is to scale throughput with compute capacity; the gain depends on storage capacity, posting skew and cross-owner traffic.

The [editable diagrams](figures/original.excalidraw) show the architecture and operation flows. The separate [fault specification](FAULT_INJECTION.md) defines the required outcomes when these flows are interrupted.

## Multi-machine fault model

The unit of failure is a **host**. A dispatcher or compute host can stop at any instruction and lose its local disk permanently. Its replacement can run on another host. Recovery itself can be interrupted. Links can partition asymmetrically: the former owner can lose contact with the control plane while retaining access to TiKV. Messages can be delayed, lost, duplicated or reordered, including replies to successful writes.

| Condition | Safety during the fault | When progress resumes |
|---|---|---|
| Dispatcher or compute host is lost | An acknowledged write survives in replicated storage. Request identity, ownership grants and decisions needed for recovery survive the host. A caller that loses its reply sees an unknown outcome. | A replacement reads the durable state and resumes the same operation. |
| An owner is partitioned or paused | The storage commit enforces the active grant. A delayed request carrying an obsolete grant is rejected even if the old owner can still reach storage. | The control plane completes a fenced handover, or the current owner reconnects with a valid grant. |
| A control-plane quorum is unavailable | New grants and transfers wait. Existing writes may proceed only while storage can validate their current authorization at commit. | The authoritative quorum recovers its durable decisions and resumes granting ownership. |
| A required TiKV region loses quorum | An operation awaiting that region's durable commit returns an error or reaches its deadline with outcome unknown. | Once the quorum is restored, recovery resolves the operation by its durable identity. |

These guarantees assume crash faults, independent placement of voting replicas across the host failures to be tolerated, and intact durable state on a recoverable quorum. Timeouts bound a caller's wait; authority comes from durable grants. Convergence assumes eventual connectivity, available quorums and a worker able to run recovery. Byzantine replicas, storage corruption and permanent loss of the replicated data require a separate disaster-recovery policy.

**Visibility for all clients is eventual.** Write success means that every acknowledged record is durable and reachable through the *committed, authoritative head topology*. Reachable means a live head references a posting containing the record's current version and payload. Immediately after success, any client, including the writer, may query a worker with older topology. As workers reconcile they can route through the updated heads. This guarantee concerns access to the posting; inclusion in an approximate top-K result also depends on candidate selection and scoring.

## Architecture and state

![Dispatcher, compute workers and shared storage](figures/fig1-annotated.png)

| Component | Responsibility |
|---|---|
| Dispatcher | Registers workers, distributes the ring, assigns queries or insert slices to compute nodes, and collects results by dispatch ID. |
| Compute node | Loads a local BKT head index for routing. Uses the ring to identify the writer for each HeadID. Maintains local version information, posting locks and maintenance queues. |
| Shared TiKV cluster | Stores postings and durable version information. Every compute node can read a posting; its owner coordinates mutations. |
| Membership control plane | Authorizes membership and ownership changes. Publishes the authoritative ring epoch so dispatchers and workers can reconcile their routing views. |

HeadSync distributes **head topology**: workers apply head additions and deletions to their local BKT. Remote fetches and appends carry **record versions** so workers can filter stale records. The dispatcher distributes **membership** through versioned routing rings when ownership changes.

## Search

![Search from worker admission to result aggregation](figures/fig2-annotated.png)

1. Assign the query to a ready worker. The figure's *SearchHeadCandidates* step corresponds to [`Index<T>::SearchHeadIndex`](../../AnnService/src/Core/SPANN/SPANNIndex.cpp), which selects candidate HeadIDs from the local head index.
2. Read those postings from shared storage. The figure's *FetchPostings* step corresponds to [`TiKVIO::MultiGet`](../../AnnService/inc/Core/SPANN/ExtraTiKVController.h); it calls `MultiScanPostings` for multi-chunk postings. Apply the version information returned by remote fetchers.
3. Filter deleted and stale-version records, deduplicate VIDs, compute distances and maintain top-K. The dispatcher matches the worker response to the request. The caller receives the ranking on success or a storage error, resource rejection or timeout on failure. Search retries are read-only.

## Insert, reassign and delete

![Local and remote insert paths](figures/fig3-annotated.png)

The dispatcher partitions an incoming batch into slices that coordinating workers can process independently. Under a fixed worker configuration, each worker allocates VIDs from its own stripe:

```text
globalVID = initialVectorSize + localCounter * numWorkers + workerIndex
```

The stripe identifies the worker that allocated the VID. For each vector, RNG selection chooses replica heads from the local BKT. `GetOwner(HeadID)` resolves the posting owner for each target:

- **Local owner:** lock the head, append the record to the posting and release the lock.
- **Remote owner:** collect requests by target node. `FlushRemoteAppends` sends bounded chunks through `SendBatchRemoteAppendChunk`. The receiver executes the append under its posting lock. In the post-apply path it returns success/failure counts; the sender matches the reply to its pending request. A receiver configured with a WAL can instead acknowledge durable admission before applying the append.

Head selection reads replicated state and may race with structural maintenance. If a target has retired or the receiver is still waiting for its head update, Append can invoke Reassign to select a live target. Reassign preserves the logical record across the version change and the new appends. Delete marks the VID deleted in the VersionMap; repeating Delete preserves that state. Queries and compaction filter deleted or superseded versions.

**Completion contract:** queue admission records pending work. A receiver WAL ACK confirms that the receiver has durably logged the request. Client success confirms that **every record in the request is durable and reachable**, including records rerouted after a head miss. After an error or timeout, any subset of the writes may already be durable. A retry preserves each record's logical identity across physical duplicates.

**Retry across dispatchers.** The client supplies a stable request ID scoped to its tenant. Key each batch item by that ID and its ordinal. Before dispatching work, durably bind the request to its payload and the assigned VIDs. Concurrent retries resolve the same binding; conflicting payloads for one request ID are rejected. A replacement dispatcher reads the binding and recorded progress, verifies uncertain writes and resumes outstanding items with the original VIDs. Persist the final outcome before replying. Retain the binding throughout the supported retry window; expired identities must yield an explicit expiration outcome on retry.

**VID allocation across membership changes.** Persist allocation reservations before issuing VIDs. A restarted allocator may abandon unused reservations. A new worker configuration obtains a fresh range above the durable high-water mark of all prior reservations; its workers may stripe that range using the formula above with the range start as the offset. Existing mappings and reservations retain their original identities.

## Split

![Source, child writes, retirement and cascade](figures/fig4-annotated.png)

Append overflow, a cascade from an oversized child, or a refinement scan can enqueue a Split. Only the source head's owner should execute it.

1. Lock and read the live source. Check VID bounds before filtering deleted or stale versions. Stop the scan and preserve the source if a VID exceeds the durable capacity watermark. AddIndex grows that watermark during allocation.
2. Compact the posting. If it now fits, write it back under the same head. Otherwise cluster the surviving vectors. A single-cluster result follows the configured `oneClusterCutMax` policy; a two-child result needs posting updates for both heads.
3. Acquire the required child locks, including a remote lease where ownership differs. On contention, release the acquired child locks and retry after backoff.
4. Write both children before retiring the source. Record enough durable progress to reconcile the source and child postings after restart. Recovery completes or reverses the partial split, preserves previously reachable data, removes orphan postings and clears the resolved log entries.
5. Publish the resulting head changes through HeadSync. Enqueue another split for a child that still exceeds the limit.

### Structural commit and takeover

Split and Merge share one recovery rule. Before modifying topology, persist a job ID, the source and target posting generations, and the intended head changes. Prepare new posting contents under distinguishable generations while retaining a readable path through the old topology. Once those contents are durable, atomically record the commit decision and switch the authoritative live references, conditional on the expected source generations and valid grants. The decision also records each affected shard's pending HeadSync event under a stable ID. Peers can lag this decision.

After host loss, the designated recovery worker acquires a durable, fenced recovery grant for the job. A pre-decision job may be completed or its staged generations reclaimed. A committed job is completed forward: publish any pending topology events, then reclaim retired generations when safe for concurrent readers and writers. A reader encountering a retired generation refreshes and retries, or returns an explicit failure. Every recovery mutation checks the job grant and expected generation at commit. Repeating recovery after another crash therefore preserves both the committed decision and subsequent writes.

## Merge

![Candidate selection, survivor write and loser retirement](figures/fig5-annotated.png)

A search that observes an underfull posting, a refinement scan, or a previous merge can enqueue a Merge. The source owner locks and reads the posting, filters dead records and checks `mergeThreshold`. If compaction alone is appropriate, it writes the compacted source without changing a neighbor.

For an underfull source, discover nearby heads and examine candidates. Acquire a local candidate lock or request a lease from its owner, then read the posting. If the deduplicated union would reach `postingSizeLimit`, skip that candidate and examine the next. If the lock is busy, end the scan and requeue the same source with bounded backoff.

The larger posting becomes the survivor. Write the union to the survivor before deleting the loser, release the locks and publish the loser deletion through HeadSync. If deletion fails, retain the survivor and retry cleanup. Background maintenance uses the durable posting state to resume interrupted work.

## HeadSync: which heads exist?

![Publishing a head change and recovering the peer's applied state](figures/fig6-annotated.png)

Figure 6 defines the recovery contract. The topology log records head additions and retirements for peers to replay. The split write-ahead log records the progress of a structural job so recovery can reconcile source and child postings. The two logs track different units of work.

HeadSync distributes topology changes such as a Split adding children or a Merge retiring its loser. Each logical shard keeps its identity across ownership transfers and has an ordered log in TiKV. The **committed version** identifies the latest durable change in that log. A worker's **applied cursor** identifies the latest version through which its local head index contains every change.

1. **Publish.** Once the posting data is durable, commit the head metadata, log entry and next shard version atomically. If the reply is lost, the publisher retries with the same event ID and receives the version assigned to the original change.
2. **Replay.** Each notification and each periodic poll prompts the peer to compare its cursor with the committed version. A peer at 5 that discovers version 7 applies entry 6 and then entry 7. If entry 6 fails, its cursor stays at 5 and it retries 6. Reapplying an entry preserves the same head state.
3. **Restart.** Restore the head index and the shard versions recorded with that checkpoint. If the index is at 5 and a separately saved cursor says 7, the next entry to replay is 6. When the checkpoint's version is unknown, rebuild from a versioned snapshot. Resume serving from the fully restored index.
4. **Compact.** Before discarding entries through version `v`, make a complete shard snapshot at `v` durable and discoverable. A peer whose next entry has been compacted installs the snapshot and its version together, then replays entries after `v`. After an interrupted installation, use the previous complete checkpoint or restart installation before serving.

TiKV holds the authoritative versioned head state; the local BKT is a rebuildable query index. A new worker, or one whose local index version is unknown, starts from a complete database snapshot. Keep a replay path from the selected snapshot during catch-up. If compaction overtakes a slow installation, select a newer complete snapshot and restart from its version.

A lagging peer converges by applying each committed change in order. A retired head stays retired when an older Add is replayed. Senders select candidate heads from this topology; the membership protocol below determines which owner may write.

## Membership: who may write?

![Ownership transfer from A to B across a durable write fence](figures/fig7-annotated.png)

The control plane authorizes membership changes and publishes a versioned ring. Gossip reports suspected failures and advertises newer epochs. A dispatcher or worker that sees a newer epoch fetches the authoritative ring. Each data RPC carries the sender's routing epoch. On a stale-route rejection, the sender refreshes the ring, resolves the owner again and retries under the request's completion contract.

**Single-writer rule:** for each posting, at most one owner holds a valid write grant. Every mutation, including a queued append or a structural write, requires a valid grant at commit. Revoking A's grant establishes the **cut**: writes that commit before it are included in handover; later commit attempts under A's grant are rejected.

Serialize the storage-side grant check and posting mutation with revocation, for example by checking the durable grant generation and updating the posting in the same transaction. An RPC admission check or a lease timer can reject stale work early; the storage commit determines the order of writes racing the fence.

| Handover state | Who may write? | Condition for advancing |
|---|---|---|
| A owns the posting | A holds the active grant. | The control plane durably records the intended transfer to B. |
| Revoke A | A may commit until the cut; writes pause at the cut. | Make the fence durable so it rejects A's old grant across partitions and restarts. |
| Prepare B | Writes remain paused. | B confirms access to the posting and metadata in shared storage, including every pre-cut write. |
| Activate B | Only B, under a new grant. | Commit B's ownership and new grant before advertising the new route. Delayed requests using A's grant remain invalid. |

If either participant crashes, resume from the durable transfer state. After a timeout, B waits for confirmation of both the fence and its readiness before activation. A returning A refreshes its assignment and routes queued work to the current owner.

**Posting leases.** The current owner can grant a remote structural operation a renewable, time-limited lease. Each new lease carries a newer fencing token. Protected writes require both current ownership and a valid lease token. The owner rejects writes and unlocks with expired or superseded tokens, including after restart.
