# Fault scenarios and required behavior

The [routing design](DISTRIBUTED_JOB_ROUTING_DESIGN.md) defines normal execution. Each badge below identifies a boundary at which an operation can fail or race with another operation. Each row names the fault, the required outcome and the mechanism that produces it. Read the rows in flow order; branch-specific boundaries apply only when that branch is taken.

The [editable annotated diagrams](figures/annotated.excalidraw) use the same IDs as the tables. For a write, distinguish what is durable from what the client knows: a lost response leaves the outcome unknown even if the write succeeded. A receiver ACK describes progress at the receiver; client success confirms durability and reachability for the whole request. A record is reachable if a live posting contains its current, non-deleted version; retries may produce physical duplicates with the same logical identity.

## Figure 1. Membership and ownership

![Membership distribution, routed jobs and ownership transfer, marked G1 through G3](figures/fig1-annotated.png)

| ID | Boundary and fault | Expected outcome | Required mechanism |
|---|---|---|---|
| G1 | Delay the healthy-node update; the dispatcher still sends to a departed worker. | The request times out at its deadline. Membership eventually converges. | Treat the timeout as a signal to reconcile with the control plane, which authorizes eviction. |
| G2 | Deliver an old-ring write to the former owner, or resume a queued write after revocation. | The commit rejects the revoked grant. The sender can refresh the ring and retry. | Check the routing epoch on receipt and enforce the grant at commit, including at a partitioned owner. |
| G3 | Partition the source or crash either participant during handover. | At most one owner can commit. B waits for confirmation of revocation and target readiness. | Recover the durable transfer state; fence the source, confirm the target includes every pre-fence commit, then grant ownership. |

## Figure 2. Search

![Worker admission, posting fetch, result delivery and dispatcher aggregation, marked S1 through S4](figures/fig2-annotated.png)

| ID | Boundary and fault | Expected outcome | Required mechanism |
|---|---|---|---|
| S1 | Exhaust worker query threads at admission, or kill the worker during execution. | The worker reports resource exhaustion. If it dies, the dispatcher returns a timeout. | Handle thread creation failure at admission and enforce a deadline at the dispatcher. |
| S2 | Fail the posting read, disconnect TiKV or lose the reply after a successful read. | A failed fetch produces an error. Query retries are read-only. | Propagate the storage error from the search executor into the worker response. |
| S3 | Drop the completed result before it is sent to the dispatcher. | That request times out; retrying the same query yields the baseline ranking. | Match delivery to a received result with the same dispatch ID; expire the request at its deadline. |
| S4 | Aggregate replies with one failed or missing worker. | Count successful workers separately. Report resource, storage and timeout outcomes to the caller. | Handle result status separately from latency and membership maintenance. |

## Figure 3. Insert

![Insert routing, local and remote append branches and final barrier, marked I1 through I8](figures/fig3-annotated.png)

After routing (I1), I2 is the local path and I3–I7 are the remote path. The branches join at I8.

| ID | Boundary and fault | Expected outcome | Required mechanism |
|---|---|---|---|
| I1 | Delay application of a Split/Merge Delete so the sender selects a retired head. | Persist the record in a live posting or report failure. | Recheck the head at the receiver; reassign on a miss and include the derived work at I8. |
| I2 | Fail a local append before writing, after one target, or after a successful write. | Preserve prior data. Report an incomplete batch as failed; a subset of its writes may already be durable. | Propagate write results and preserve logical identity across retries; query/GC may remove physical duplicates. |
| I3 | Lose an outbound `SendBatchRemoteAppendChunk` request or crash the sender. | Keep the chunk pending until confirmation or retry exhaustion. | Track in-flight chunks, bound retransmission and report failure or an unknown outcome on exhaustion. |
| I4 | Publish a child to the sender before its owner applies the Add. | **On an actual receiver head miss**, reroute and persist the record. | Inspect the receiver's head state and reassign against live heads; HeadSync later converges. |
| I5 | Run Reassign while the remote owner appends to the same head. | Both effective records remain readable. | Serialize posting updates under the same owner lock and respect current versions. |
| I6 | Crash the receiver before, during or after apply. | Distinguish unwritten, partly written and fully written data from what the caller knows. Retry must be safe. | Inspect durable keys and replay the receiver WAL where enabled. Its ACK confirms durable admission. |
| I7 | Drop `BatchAppendResponse` after the write succeeds. | The sender may time out. The committed record remains reachable across retransmissions. | Match responses by request ID and tolerate at-least-once delivery. |
| I8 | Finish the local slice while remote or fallback-generated appends are still queued. | A success response means **every record in the request** is durable and reachable. Otherwise report an error or unknown outcome. | Wait for local work, remote flushes and their derived work before returning the final result. |

## Figure 4. Split

![Split source checks, child locks and writes, source retirement, HeadSync and cascade, marked P1 through P8](figures/fig4-annotated.png)

| ID | Boundary and fault | Expected outcome | Required mechanism |
|---|---|---|---|
| P1 | Fail the locked source read or find that the head is retired. | On read failure, preserve the source. On retirement, end the split. | Check liveness under lock. Distinguish absence from transient I/O failure before retrying. |
| P2 | Fail to publish the VersionMap high-water mark needed for a new VID. | Report allocation failure and retain existing records. | Propagate the growth CAS error at allocation; stop the Split scan on an out-of-range VID. |
| P3 | Two owners hold source locks and need one another's child locks. | One contender yields its child locks so the other can proceed. The yielding source can run again. | Bound acquisition, release acquired child locks and requeue with backoff; use leases for remote locks. |
| P4 | Fail the first or second child Put. | Source data remains reachable until both child writes succeed. | Track which child writes succeeded, compensate on error and retire the source only after both writes. |
| P5 | Crash after one remote child is durable but before the other completes. | On restart, finish or undo the partial split, remove orphan postings and clear its WAL entry. | Reconcile source and child keys against the SplitWAL phase before completing or cleaning up. |
| P6 | Fail source deletion, lose its reply, or crash before cleanup after both child writes. | Both children stay durable and reachable throughout source cleanup. | Write children before retiring the source; retry cleanup against physical key state. |
| P7 | Lose a Split notification; restart a peer with a checkpoint older than its last reported cursor. | The peer replays every missing child Add after the restored heads' version. | Publish metadata, entry and version atomically. Restore a matching checkpoint/version pair and replay in order; install a versioned snapshot if a required entry has been compacted. |
| P8 | Fail the first source Get for an oversized child enqueued by a cascade. | The product retries the **same child** successfully; its triggering record stays reachable. | The child job retries its own failed pre-write read. |

## Figure 5. Merge

![Merge source and candidate checks, survivor write, loser deletion, unlock and HeadSync, marked M1 through M7](figures/fig5-annotated.png)

| ID | Boundary and fault | Expected outcome | Required mechanism |
|---|---|---|---|
| M1 | Find a retired source or fail its posting read. | End the attempt with the original postings intact. | Check and read under the source lock, then stop on I/O error. |
| M2 | Contend for a local or remote candidate lock. | End this candidate scan and retry the same source. | Release locks and requeue with bounded backoff. An oversized candidate, by contrast, may be skipped. |
| M3 | Fail the candidate Get after acquiring its lock. | On I/O failure, end the attempt with both original postings reachable. | Distinguish a missing candidate from an I/O failure; stop and release locks on the latter. |
| M4 | Fail the survivor Put before writing, or lose its successful reply. | Keep the loser on pre-write failure. After a lost reply, retain it until the survivor write is confirmed. | Write the survivor first. Inspect both postings to resolve an uncertain write outcome. |
| M5 | Fail loser deletion or lose the reply after deletion. | The survivor retains both sets of live records, including while a stale loser awaits cleanup. | Retry loser cleanup against durable state and preserve the acknowledged survivor. |
| M6 | Crash a remote lease holder after a write/delete and before unlock. | A new holder can eventually write. The owner rejects writes and unlocks carrying the old token. | Expire the lease and validate fencing tokens at protected operations and unlock. Fencing must survive owner restart. |
| M7 | Delay, duplicate or reorder HeadSync Delete. | Peers eventually remove the loser and keep it retired across stale notifications. | Apply the durable log in order. Use stable event IDs for retries and a snapshot when retained history is insufficient. |

## Figure 6. HeadSync publication and replay

![HeadSync publish, discovery, restart, snapshot fallback, replay and checkpoint, H1 through H6](figures/fig6-annotated.png)

P7 and M7 are the Split and Merge entry points into this protocol. Read the top row left to right, then the lower row right to left. H4 is required only when the base is untrusted or the next entry is no longer retained.

| ID | Boundary and fault | Expected outcome | Required mechanism |
|---|---|---|---|
| H1 | Crash during publication, or lose the commit reply. | Readers see the complete change after commit. A retry resolves to the same committed version. | Commit head metadata, entry and version together. Resolve retries by stable event ID. |
| H2 | Drop, duplicate or reorder a notification. | The peer discovers the durable version and applies changes from the log. | Poll periodically; use notifications only to trigger an earlier check. |
| H3 | Restart with heads from version 5 and a separately saved cursor of 7. | The first entry replayed is 6. The peer resumes serving from a fully restored index. | Use the version paired with the installed heads. If that version is unknown, take H4. |
| H4 | The next entry was compacted; interrupt snapshot installation. | After interruption, use the previous complete base or finish installing a matching snapshot and version. | Retain a discoverable snapshot covering the gap; install its contents and version together. |
| H5 | Entry 6 fails to read or apply while version 7 is available. | The cursor stays at 5. Successfully apply entry 6, including any Delete it contains, before applying 7. | Read a contiguous sequence; advance only after successful application. Make reapplication harmless. |
| H6 | Crash while checkpointing applied heads and shard versions. | Restart from the last complete pair, even if it is behind the in-memory state. | Publish only complete checkpoints; return to H3 on restart. |

## Figure 7. Membership and ownership transfer

![Suspicion, authoritative decision, fencing, target readiness, grant and route refresh, E1 through E6](figures/fig7-annotated.png)

G1–G3 in the architecture overview identify where membership affects requests. E1–E6 follow one transfer in detail. A retains its grant while the control plane investigates suspicion at E1. An authorized transfer begins at E2.

| ID | Boundary and fault | Expected outcome | Required mechanism |
|---|---|---|---|
| E1 | Lose a heartbeat or receive stale gossip about A. | A retains its grant while the control plane evaluates the report. | Reconcile with the authoritative membership view. |
| E2 | Crash after deciding to transfer but before revoking A. | B waits for its grant. Recovery resumes from the recorded transfer intent. | Persist the intended transfer and recover its phase from the control plane. |
| E3 | Partition A or resume an old queued append as A is fenced. | A pre-cut commit is included in handover. The fence rejects later commits under the old grant. B stays inactive until revocation is confirmed. | Enforce revocation when each mutation commits. |
| E4 | B cannot read the posting or metadata through the cut; its readiness reply is lost. | Writes remain paused until B confirms it can read the durable state through the cut. | Confirm access to all pre-fence commits before granting ownership. |
| E5 | Crash while committing B's new grant or lose the commit reply. | At most one grant is valid. Both participants resolve an unknown outcome from the durable grant. | Resolve the durable grant before retrying or advertising the new route. |
| E6 | A sender retains the old ring, or A restarts with queued mutations. | A's old grant remains invalid. The sender refreshes the ring and may retry at B. | Validate the routing epoch and commit-time grant; on restart resolve current ownership before draining work. |

## Cross-host acceptance cases

These cases combine the numbered boundaries above under the [multi-machine fault model](DISTRIBUTED_JOB_ROUTING_DESIGN.md#multi-machine-fault-model). Place the failing process and its replacement on different hosts. Keep an independent caller and durable-state observer alive across the fault.

| Boundaries | Fault sequence | Required observation |
|---|---|---|
| E3–E5, M6 | Pause A after admission, partition it from the control plane while preserving its TiKV link, fence A, activate B and resume A. | Storage rejects A's delayed write and unlock. B's data and grant survive; every pre-cut write is accounted for. |
| I6–I8 | Lose the success reply and the dispatcher host. Retry the same batch through another dispatcher while an old chunk remains in flight. Repeat across worker reconfiguration. | The retry resolves the same item-to-VID mapping and outcome. Verify each logical record and prior data, including that newly allocated VIDs do not collide. |
| P4–P7, M4–M7 | Lose the job host just before the structural decision, then in a separate run just after it but before HeadSync publication. Interrupt the replacement during cleanup. | Recover using only shared durable state. The old or new committed topology remains reachable; a second takeover honors the decision, completes publication and reclaims only retired or abandoned generations. |
| I8, H2–H5 | Hold back a peer's HeadSync, acknowledge a write through another worker and query from both clients. Then release synchronization. | At ACK, inspect the current payload through the authoritative topology. The lagging peer may use its old view; after replay it can route through the new heads. Use reachability rather than top-K rank as the oracle. |
| H3–H6 | Replace a host with an empty local disk. Compact the log while it installs a snapshot; crash it and resume on another host. | Install a complete versioned base and replay a contiguous suffix, choosing a newer snapshot if necessary. The restored heads and cursor converge together. |
| G3, E2–E5, I8 | Remove the control-plane quorum during handover; separately interrupt a required TiKV region's quorum during a write. | Grant changes wait for authority. Unconfirmed writes return failure or unknown at deadline. After quorum recovery, resolve the original transfer or request identity and account for every acknowledged write. |
