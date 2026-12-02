# Membership fault suite

**The configured replacement and the partitioned source both wrote the same posting.** The checkout has a dispatcher-distributed startup ring, not an authoritative grant-transfer protocol. A live owner's structural lease *did* reject an expired holder. Those are different properties.

## Observations on `sdr`

Dispatch evidence: [verdict](evidence/dispatch/verdict.json), [controller](evidence/dispatch/controller.jsonl). Reconfiguration: [verdict](evidence/reconfigure/verdict.json), [controller](evidence/reconfigure/controller.jsonl). Full native logs, per-process receipts, private data and image manifests: `~/membership-f6d0254e/run-04` and `run-05`, respectively. Source based on working tree at `598af33f5b76793146080686cd48b15a085fed05`, including uncommitted changes. Each phase had its own single-host internal network(s), PD, TiKV, seed, prefix and worker disks; no published ports.

| Row | What executed | Blocker / interpretation |
|---|---|---|
| G1 | Searches 1 and 5 got all three replies. **After** A's verified exit 137, the *same* dispatcher sent searches 6 and 7 to three slots. B and C replied; both product deadlines expired with `nodes=[1]` at 3.000193340 and 3.000189834 s. The second broadcast followed a further 5 s wait. Ring `[1,2,3]`, `AllWorkersAcked=true` throughout. | Deadline branch established. No healthy-node update producer, timeout-to-reconciliation path or eviction. A bounded wait alone does not disprove eventual convergence. |
| G2 | An admitted local batch at A stopped immediately before real TiKV `MultiMerge`. A lost its dispatcher link, retained its TiKV link, and resumed *after* replacement B committed. A returned success (`code=0`); the independent observer saw A's late record. | Stale in-flight write accepted after operator reconfiguration. There was **no grant revocation**, so this is not a test of rejection under a real revoked grant. |
| G3 | Original dispatcher was killed while A was partitioned at the commit boundary. Replacement dispatcher cold-started with B, received its v1 ACK and B wrote. A later wrote too. | Demonstrates non-exclusive writes under cold replacement, not recovery of a transfer. Neither dispatcher consulted durable transfer state or confirmed A was fenced. |
| E1 | Dropped only heartbeat 3 to A; B/C received 3, A received 2 and later 4. In between, head 18 still routed to A; a real lease-protected append via A changed the posting from 518 to exactly 555 bytes as read by B. | The actual heartbeat goes **dispatcher → worker**. Continued routing/writing is observed, not authoritative suspicion evaluation or grant retention. |
| E2 | Old dispatcher died and new dispatcher restarted from configuration. | No decision-before-revocation cut, durable intent or phase to recover; the startup exercise is not this row. |
| E3 | Independent read on head 0: baseline 740 bytes, pre-cut A append to 777, B's 37-byte append, then resumed A's 37-byte append: **851 bytes exactly**, including all three markers in order. | Pre-cut accounting and post-replacement stale commit witnessed. B did not wait for confirmed revocation. No actual ownership fence exists to exercise. |
| E4 | B's v1 ACK and exact data write were observed. | ACK is for installing the ring, not for reading all data/metadata through a cut. No target-readiness request/reply or read-through-cut gate to fail. |
| E5 | Both old and new dispatchers advertised v1; network slot 1 referred to **different endpoints**. Both wrote. | No durable grant commit, decision identity or reply to lose/resolve. |
| E6 | A used its still-installed local route while disconnected from the route network and committed after B. | No stale-epoch rejection or sender refresh. This is the retained-view/in-flight branch, **not** an A restart with WAL replay under a new grant. |

**E3–E5/M6:** The separate live-owner control suspended lease holder B after its first successful write on head 18. C got 85 denials, then token 2 (B held 1) and wrote. Resumed B's write returned code 1, bytes unchanged; unlock returned 0; C wrote again, released with 1; exact final length 629. The lease issuer A remained alive. This does not overturn the existing M6 owner-restart violation or demonstrate storage-enforced owner takeover.

**Control-plane quorum loss:** No SPTAG membership quorum exists on this path. Killing the only dispatcher tested dispatcher loss, not a quorum decision. PD's TiKV region/store membership, per-head HeadSync and structural leases are not SPTAG ownership grants. The TiKV region-quorum test is separate.

## Why these are the limits

Paths below are relative to `AnnService/inc/Core/SPANN/` unless indicated.

* `Distributed/DispatcherNode.h:24–54,153–203,234–255`: construct ring from configured worker slots, set version **1**, broadcast on registration, retry unacknowledged installations. `Distributed/NetworkNode.h:130–145` exits the background connection loop once settled. `Distributed/DispatchCoordinator.h:97–145,189–216`: enumerate configured slots and expire the request; no ownership transition on timeout.
* `Distributed/WorkerNode.h:235–255,639–657,690–711`: route using the local ring; install an incoming membership packet and ACK its supplied version. `Test/src/SPFreshTest.cpp:2918–2924,2966` handles heartbeats separately from the fixed worker stop wait.
* `Distributed/DistributedProtocol.h:22–47,124–144`: appends carry a layer and optional **structural lease token**, not an owning grant/routing epoch. `ExtraDynamicSearcher.h:916–955,3129–3230` routes once and then writes under local posting locks via `db->MultiMerge`. In this single-key fixture `ExtraTiKVController.h:1280–1386` builds the new value and issues a batched put. There is no storage-side ownership condition. `Distributed/RemotePostingOps.h:911–928`, `ExtraDynamicSearcher.h:856–865`, and `Distributed/RemoteLeaseTable.h:91–130,157` implement nonzero-token checks against the live issuer's in-memory bucket table.

## Reproduce (Linux, local Docker)

From the repository root with the three private build/runtime/seed images already present:

```sh
suite=evaluation/failure_recovery_20261116/membership
img=membership-$(cat /proc/sys/kernel/random/uuid):probe
docker build --network none -f "$suite/Dockerfile" -t "$img" .
python3 -B "$suite/run.py" --image "$img" --phase dispatch --output "$PWD/dispatch-new"
python3 -B "$suite/run.py" --image "$img" --phase reconfigure --output "$PWD/reconfigure-new"
```

Output directories must not exist. `dispatch` checks available branches only; exit 0 does not imply the complete G/E contracts passed. `reconfigure` returns nonzero on the witnessed violation; consult `verdict.json` to distinguish it from a harness failure. A pass-through storage hook pauses A without replacing its backing store or fabricating a result. The seed binary only builds fixture data. All membership packets, leases, writes and reads are native. The reconfiguration observer is a separate process that stays alive across the partition and uses TiKV rather than either writer's receipt.
