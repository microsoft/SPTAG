"""Long-lived client process. Mailbox is the test transport, not a product client API."""
import json
import struct
import sys
import time
from pathlib import Path

b = Path("/bus")


def wait(name):
    until = time.monotonic() + 120
    while not (b / name).is_file():
        if time.monotonic() > until:
            raise TimeoutError(name)
        time.sleep(.04)
    return json.loads((b / name).read_text())


def send(name, data=True):
    tmp = b / (name + ".new")
    tmp.write_text(json.dumps(data))
    tmp.rename(b / name)


case = sys.argv[1]
if len(sys.argv) > 2:
    wi = sys.argv[2]
    wait("reply1")
    send("read-ack" + wi)
    wait("ack-query" + wi)
    wait("release")
    send("read-final" + wi)
    wait("final-query" + wi)
    sys.exit(0)
wait("ready1-0")
wait("ready1-1")
if case == "former-owner-restart":
    batch = wait("input")
    key = struct.pack("<i", batch["key"]).hex()
    def snap(i):
        send("scan"+str(i))
        return wait("snapshot"+str(i))
    baseline = snap(0)
    send("request1", batch)
    wait("completed1")
    wal, = wait("paused")["wal"]
    wk = f"wal/rappend/1/{wal['id']}".encode().hex()
    record = wal["items"][0]["record"]
    pending = snap(1)
    if record not in pending[wk] or pending[key] != baseline[key]:
        raise ValueError("intended bytes not exclusively pending before kill")
    send("kill-permitted")
    wait("owner-exited")
    if snap(2) != pending:
        raise ValueError("state changed across owner exit")
    replacement = dict(batch, vector=list(batch["vector"]))
    replacement["vector"][1] += .001
    replacement["payload"] = struct.pack("<8f", *replacement["vector"]).hex()
    send("activate", replacement)
    b_ack = wait("activated")
    active = snap(3)
    if (active[wk] != pending[wk] or record in active[key] or
            b_ack["payload"] == batch["payload"] or b_ack["payload"] not in active[key]):
        raise ValueError("cannot attribute a subsequent stale mutation")
    send("restart-permitted")
    wait("restart-finished")
    snap(4)
    send("caller-done")
    sys.exit(0)
elif case in ("retry", "reconfigure", "peer"):
    batch = wait("input")
    send("scan0")
    wait("snapshot0")
    send("request1", batch)
    if case == "peer":
        wait("reply1")
        for i in range(2):
            wait("ack-query" + str(i))
        send("scan1")
        wait("snapshot1")
        send("release")
        for i in range(2):
            wait("final-query" + str(i))
    else:
        wait("lost")
        assert not (b / "reply1").exists()
        send("scan1")
        wait("snapshot1")
        send("request2", batch)
        wait("reply2")
        send("release")
        wait("drained")
else:
    send("scan0")
    wait("snapshot0")
    send("request1")
    wait("lost")
    send("scan1")
    wait("snapshot1")
    until = time.monotonic() + 120
    while not (b / "reopened2").exists() and not (b / "cleanup-cut").exists():
        if time.monotonic() > until:
            raise TimeoutError("replacement did not reach cleanup or finish startup")
        time.sleep(.04)
    if (b / "cleanup-cut").exists():
        wait("reopened3")
send("scan2")
wait("snapshot2")
send("caller-done")
