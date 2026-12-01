"""Private (never hard-linked) copies of an offline Insert fixture."""
import hashlib
import json
import os
import stat
import subprocess


def build_manifest(root, prefix):
    build = json.loads((root / "index/build.json").read_text())
    required = dict(base_count=900000, dimension=128, pd="pd:2379", prefix=prefix,
                    storage="TIKVIO", index_path="/index/index")
    if not prefix or any(build.get(k) != v for k, v in required.items()):
        raise ValueError(f"unexpected Insert build identity: {build}")
    if not (root / "index/index/indexloader.ini").is_file():
        raise ValueError("missing persisted SPANN index")
    return build


def validate(root, split):
    seal = json.loads((root / "cold.json").read_text())
    if seal["split"] != split or seal["build"] != build_manifest(root, seal["prefix"]):
        raise ValueError("cold fixture identity does not match the verified matrices/native build")
    if not all(isinstance(seal[k], str) and seal[k] for k in ("image", "run_id", "prefix")):
        raise ValueError("missing cold builder identity")
    events = [json.loads(line) for line in (root / "controller.jsonl").read_text().splitlines()]
    for role in ("pd", "tikv"):
        name = f"{seal['run_id']}-{role}"
        if not (root / "infrastructure" / role / "data").is_dir():
            raise ValueError(f"no cold {role} data")
        # A cold.json alone is not evidence that the services had stopped.
        exits = [e for e in events if e.get("action") == "exit" and e.get("name") == name]
        if len(exits) != 1:
            raise ValueError(f"missing clean-stop receipt for {name}")
        state = exits[0].get("state", {})
        code = state.get("ExitCode", exits[0].get("exit_code"))
        if str(code) not in ("0", "143") or state.get("Running") or state.get("OOMKilled"):
            raise ValueError(f"unclean cold service: {name} ({code})")
    return seal


def files(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"expected regular directory: {root}")
    data = {}
    for p in root.rglob("*"):
        mode = p.lstat().st_mode
        if stat.S_ISREG(mode):
            data[p.relative_to(root)] = p
        elif not stat.S_ISDIR(mode):
            raise ValueError(f"refusing special file in cold fixture: {p}")
    if not data:
        raise ValueError(f"empty cold fixture subtree: {root}")
    return data


def copy_verify(source, dest, timeout):
    source_files = files(source)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"restore destination must be empty: {dest}")
    dest.mkdir(exist_ok=True)
    subprocess.run(["cp", "--sparse=always", "-a", "--", str(source) + "/.",
                    str(dest)], check=True, timeout=timeout)
    copied = files(dest)
    if source_files.keys() != copied.keys():
        raise ValueError("incomplete cold fixture restore")
    h = hashlib.sha256()
    size = 0
    for key in sorted(copied):
        src, dst = source_files[key], copied[key]
        if os.path.samefile(src, dst) or src.stat().st_size != dst.stat().st_size:
            raise ValueError(f"linked or incomplete cold copy: {key}")
        with src.open("rb") as a, dst.open("rb") as b:
            fh = hashlib.sha256()
            for block in iter(lambda: a.read(4 << 20), b""):
                if block != b.read(len(block)):
                    raise ValueError(f"cold restore content mismatch: {key}")
                fh.update(block)
                size += len(block)
            if b.read(1):
                raise ValueError(f"cold restore trailing bytes: {key}")
        h.update(str(key).encode() + b"\0" + fh.digest())
    return {"files": len(copied), "logical_bytes": size, "tree_sha256": h.hexdigest()}
