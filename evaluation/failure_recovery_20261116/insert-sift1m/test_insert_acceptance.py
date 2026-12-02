import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import unittest
import uuid
from unittest.mock import patch

import insert_data
import cold
from insert_oracle import BASE, DIM, RECORD, evaluate, outbound_deadline
from pair_oracle import conflict_readback, effective


class Acceptance(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / (".insert-test-" + uuid.uuid4().hex)
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)

    def save(self, path, value):
        (self.root / path).write_text(json.dumps(value))

    def control(self):
        aliases = ["pd", "tikv", "worker0", "worker1", "worker2", "dispatcher", "inspector"]
        self.save("topology.json", {x: dict(id=x, network="n", image_id="image") for x in aliases})
        self.save("mapping.json", [dict(head=h, key=h) for h in range(20)])
        rows, samples, records, base, tail = [], [], [], [], []
        logs = {k: [] for k in ("worker0", "worker1", "worker2", "driver")}
        def ev(role, point, subject):
            logs[role].append(dict(sequence=len(logs[role])+1, point=point, subject=subject,
                                   injected=False, process_epoch=1))
        ev("worker0", "insert.attempt.begin", 1)
        for i, owner in enumerate([0, 1, 1, 2, 2]):
            src = bytes([i]) * (DIM * 4)
            new = bytes([i+10]) * (DIM * 4)
            vid = BASE + i
            row = dict(head=i, owner=owner, input_offset=i, vid=vid, vector_hex=new.hex())
            rows.append(row)
            base.extend([src, src])
            tail.append(new)
            samples.extend([dict(head=i, vid=j, record=(struct.pack("<iB", j, 255)+src).hex())
                            for j in (2*i, 2*i+1)])
            records.append(dict(head=i, vid=vid, version=255, current_version=255, deleted=False,
                explicit_version=False, record=(struct.pack("<iB", vid, 255)+new).hex()))
            if owner:
                ev("worker0", f"insert.routed.{i}", vid)
        for peer, rid in (("worker1", 10), ("worker2", 11)):
            ev("worker0", "remote.before-send", rid)
            for name, subject in (("insert.rpc.received", rid), ("remote.before-apply", 0),
                                  ("storage.multimerge.after", -1), ("remote.before-response", rid)):
                ev(peer, name, subject)
        ev("worker0", "insert.attempt.end", 1)
        for i in range(3):
            (self.root / f"worker-{i}").mkdir()
            self.save(f"worker-{i}/ready.json", dict(worker=i, ring_nodes=3))
            self.save(f"worker-{i}/result-1.json", dict(round=1, dispatch=1, worker=i, add_code=0,
              flush_code=0, packet_code=0, packet_status=0, local_size_before=BASE,
              local_size_after=BASE+(0 if i else 5), metadata_count_before=-1, metadata_count_after=-1))
            ev("driver", f"insert.dispatch.received.{i+1}.0.0", 1)
        for role, log in logs.items():
            (self.root / f"sift-insert-{role}-events.jsonl").write_text(
                "".join(json.dumps(e) + "\n" for e in log))
        d = dict(round=1, id=1, ring_nodes=3, all_acked=True, deadline_sec=120, wait_sec=1,
                 worker_times=[1, 1, 1], receipts=[{k: e[k] for k in ("sequence", "point", "injected")}
                                                  for e in logs["driver"]])
        self.save("round-1.json", d)
        self.save("driver.json", dict(scenario="control", rounds=[d]))
        for name, vectors in (("base", base), ("insert", tail)):
            (self.root / f"{name}.fbin").write_bytes(struct.pack("<ii", len(vectors), DIM)+b"".join(vectors))
        self.save("ledger-1.json", dict(round=1, dispatch=1, add_code=0, queued=4, rows=rows))
        self.save("base-samples.json", samples)
        heads = [dict(head=i, old_count=25000, old_fnv64=111, byte_count=25000*RECORD) for i in range(20)]
        state = dict(heads=heads, vm=BASE-1, vc=BASE, vi=BASE, records=[])
        self.save("before-1.json", state)
        for h in heads[:5]:
            h["byte_count"] += RECORD
        state.update(vm=BASE+4, records=records)
        self.save("after-1.json", state)
        return state

    def test_control_and_wrong_raw_vector(self):
        state = self.control()
        self.assertTrue(evaluate("control", self.root, self.root)[0])
        raw = bytearray.fromhex(state["records"][3]["record"])
        raw[-1] ^= 0xff
        state["records"][3]["record"] = raw.hex()
        self.save("after-1.json", state)
        passed, detail = evaluate("control", self.root, self.root)
        self.assertFalse(passed)
        self.assertFalse(detail["checks"]["round1.raw_payload_vid_version_placement"])

    def test_missing_head_and_missing_inspector_output(self):
        state = self.control()
        state["heads"].pop()
        self.save("after-1.json", state)
        with self.assertRaisesRegex(ValueError, "incomplete raw posting scan"):
            evaluate("control", self.root, self.root)
        (self.root / "after-1.json").unlink()
        with self.assertRaises(FileNotFoundError):
            evaluate("control", self.root, self.root)

    def test_loss_requires_deadline_and_retry_on_original_owner(self):
        wait = "BatchAppendChunk -> node {} (resID={}, attempt={}, items=2) wait_start\n"
        log = wait.format(2, 11, 1) + wait.format(3, 12, 1)
        log += "Timeout waiting for batch response from node 2 (chunk=2 items, attempt=1, waited=4001ms)\n"
        self.assertEqual(outbound_deadline(log, 11, {11,12}, False)["attempts"], [1])
        self.assertEqual(outbound_deadline(log+wait.format(2,13,2),11,{11,12,13},True)["node"],2)
        with self.assertRaisesRegex(ValueError,"wrong bounded attempt"):
            outbound_deadline(log+wait.format(3,13,2),11,{11,12,13},True)

    def test_sender_crash_is_not_a_completed_send_or_receiver_kill(self):
        self.control()
        def events(role):
            return self.root/f"sift-insert-{role}-events.jsonl"
        def load(role):
            return list(map(json.loads,events(role).read_text().splitlines()))
        def store(role,items):
            events(role).write_text("".join(json.dumps(e)+"\n" for e in items))
        origin=load("worker0")
        store("worker0",origin[:-1])  # actual flush never returned
        receiver=load("worker1")
        receiver[1]["injected"]=True
        store("worker1",receiver)
        log=load("driver")[1:]
        log.append(dict(log[-1],sequence=4,point="insert.dispatch.timeout"))
        store("driver",log)
        d=json.loads((self.root/"round-1.json").read_text())
        d.update(worker_times=[],deadline_sec=20,wait_sec=20,
                 receipts=[{k:e[k] for k in ("sequence","point","injected")} for e in log])
        self.save("round-1.json",d)
        self.save("driver.json",dict(scenario="sender_crash",rounds=[d]))
        (self.root/"worker-0/result-1.json").unlink()
        cut=json.loads((self.root/"before-1.json").read_text())
        cut["heads"]=cut["heads"][1:3]
        paused=dict(worker=1,dispatch=1,target_state=cut)
        self.save("worker-1/paused.json",paused)
        kill=dict(paused=paused,container_id="worker0",origin_finished=False,
                  dispatcher_finished=False,exit=137,oom=False)
        self.save("kill.json",kill)
        self.assertTrue(evaluate("sender_crash",self.root,self.root)[0])
        self.save("kill.json",dict(kill,container_id="worker1"))
        with self.assertRaisesRegex(ValueError,"wrong worker"):
            evaluate("sender_crash",self.root,self.root)
        store("worker0",origin)
        with self.assertRaisesRegex(ValueError,"finished before"):
            evaluate("sender_crash",self.root,self.root)

    def test_fallback_requires_effective_record_on_observed_live_route(self):
        state = self.control()
        rows = json.loads((self.root/"ledger-1.json").read_text())["rows"]
        live = set(range(1,20))
        routed = {r["vid"]:{r["head"]} for r in rows}
        routed[BASE] = {17}
        self.assertFalse(effective(state,live,rows,routed))
        state["records"][0]["head"] = 16
        self.assertFalse(effective(state,live,rows,routed))
        state["records"][0]["head"] = 17
        self.assertTrue(effective(state,live,rows,routed))
        state["records"][0]["current_version"] = 0
        self.assertFalse(effective(state,live,rows,routed))

    def test_contention_requires_new_current_record_without_clobber(self):
        self.control()
        vector = bytes(DIM*4)
        record = struct.pack("<iB",0,255)+vector
        moved = struct.pack("<iB",0,0)+vector
        setup = dict(head=1,source=2,vid=0,record=record.hex(),destination_before=record.hex())
        observed = dict(head=1,current=0,records=[record.hex(),moved.hex()])
        self.assertTrue(conflict_readback(setup,observed,self.root))
        observed["records"].pop(0)
        self.assertFalse(conflict_readback(setup,observed,self.root))

    def test_restart_rejects_duplicate_live_vids_even_after_success(self):
        state = self.control()
        prior = self.root/"first"
        prior.mkdir()
        for name in ("after-1.json","mapping.json","ledger-1.json"):
            shutil.copyfile(self.root/name,prior/name)
        self.save("before-1.json",state)
        # A fresh dispatch can allocate new VIDs yet return three success packets.
        ledger = json.loads((self.root/"ledger-1.json").read_text())
        log_path=self.root/"sift-insert-worker0-events.jsonl"
        log=[json.loads(line) for line in log_path.read_text().splitlines()]
        for row,rec in zip(ledger["rows"],list(state["records"])):
            row["vid"]+=5
            for e in log:
                if e["point"]==f"insert.routed.{row['head']}":
                    e["subject"]=row["vid"]
            state["records"].append(dict(rec,vid=row["vid"],record=(struct.pack("<iB",row["vid"],255)+
                bytes.fromhex(row["vector_hex"])).hex()))
            state["heads"][row["head"]]["byte_count"]+=RECORD
        state["vm"]+=5
        self.save("ledger-1.json",ledger)
        self.save("after-1.json",state)
        log_path.write_text("".join(json.dumps(e)+"\n" for e in log))
        ok,detail=evaluate("control",self.root,self.root,prior)
        self.assertFalse(ok)
        self.assertTrue(detail["checks"]["round1.reopen_preserved_postings"])
        self.assertFalse(detail["checks"]["round1.one_live_identity_per_retried_input"])

    def test_split_reconstructed_not_just_trusted(self):
        parts = {}
        src = hashlib.sha256(struct.pack("<ii", 2, 1))
        for i, name in enumerate(("base.fbin", "insert.fbin")):
            data = struct.pack("<f", i)
            contents = struct.pack("<ii", 1, 1) + data
            (self.root / name).write_bytes(contents)
            parts[name] = dict(first=i, end_exclusive=i+1, sha256=hashlib.sha256(contents).hexdigest())
            src.update(data)
        split = dict(source_sha256=src.hexdigest(), dimension=1, parts=parts)
        self.save("split.json", split)
        with patch.multiple(insert_data, BASE=1, INSERT=1, DIM=1):
            self.assertEqual(insert_data.verify(self.root, src.hexdigest()), split)
            new = struct.pack("<iif", 1, 1, 100)
            (self.root / "insert.fbin").write_bytes(new)
            parts["insert.fbin"]["sha256"] = hashlib.sha256(new).hexdigest()
            self.save("split.json", split)
            with self.assertRaises(ValueError):
                insert_data.verify(self.root, src.hexdigest())

    @unittest.skipUnless(sys.platform == "linux", "runner uses GNU cp on Linux")
    def test_isolated_cold_restore(self):
        source, dest = self.root / "source", self.root / "copy"
        source.mkdir()
        with (source / "store").open("wb") as f:
            f.seek(16 << 20)
            f.write(b"sentinel")
        proof = cold.copy_verify(source, dest, 60)
        self.assertEqual(proof["logical_bytes"], (16 << 20) + 8)
        (dest / "store").write_bytes(b"mutated")
        with (source / "store").open("rb") as f:
            f.seek(16 << 20)
            self.assertEqual(f.read(), b"sentinel")
        with self.assertRaisesRegex(ValueError, "empty"):
            cold.copy_verify(source, dest, 60)


if __name__ == "__main__":
    unittest.main()
