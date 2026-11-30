"""One indexed worker and one dispatcher on real sockets; no simulated PeerNetwork.

S1 includes real store unavailability and gRPC deadlines, with pre/post
DiskIOFail as controls. S2 caps the isolated worker's PID cgroup or kills
it inside a query. S3 drops a serialized DispatchResult at outbound send.
The benchmark dispatch protocol transmits timings and status, not IDs; retry
IDs below come from the worker. No claim about public client classification.
"""
import json
import errno
import subprocess


SUBCLASSES = {
    "S1.storage-read": ("search_s1_store_error", "search_s1_store_reply_lost",
                        "search_s1_store_disconnect", "search_s1_store_deadline"),
    "S2.compute": ("search_s2_resource_rejection", "search_s2_node_crash"),
    "S3.dispatcher-response-loss": ("search_s3_dispatch_result_lost",),
}
CASES = tuple(case for group in SUBCLASSES.values() for case in group)
CRASH = "search_s2_node_crash"
DROP = "search_s3_dispatch_result_lost"
RESOURCE = "search_s2_resource_rejection"
DISCONNECT = "search_s1_store_disconnect"
DEADLINE = "search_s1_store_deadline"
POINTS = {
    "search_s1_store_error": "storage.multiget.before",
    "search_s1_store_reply_lost": "storage.multiget.after",
    CRASH: "search.tikv.before-posting-rpc",
    DROP: "search.dispatch.before-send-result",
    RESOURCE: "search.executor.before-thread",
    DISCONNECT: "search.tikv.before-posting-rpc",
    DEADLINE: "search.tikv.before-posting-rpc",
}


def _read(path):
    return json.loads(path.read_text())


def _events(root, role):
    return [json.loads(line) for line in (root / f"{role}-events.jsonl").read_text().splitlines(keepends=True)
            if line.endswith("\n")]
