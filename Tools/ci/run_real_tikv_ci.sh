#!/usr/bin/env bash
# Single-host, isolated RawKV integration. The test binary runs on the same
# private bridge as PD and three Raft stores. No existing cluster is touched.
set -euo pipefail
cd "$(dirname "$0")/../.."
export RUSTFLAGS="${RUSTFLAGS:--D warnings}"
test_bin=$(cargo test --locked --release --no-run --test DistributedFaultRecoveryTest --message-format=json |
  python3 -c 'import json,sys
binary, = [r["executable"] for r in map(json.loads,sys.stdin)
           if r.get("executable") and r["target"]["name"] == "DistributedFaultRecoveryTest"]
print(binary)')
network="sptag-raft-$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
ids=()
docker network create "$network" >/dev/null
cleanup() {
  if ((${#ids[@]})); then
    docker rm -fv "${ids[@]}" >/dev/null
  fi
  docker network rm "$network" >/dev/null
}
trap cleanup EXIT
start() {
  local name=$1 id
  shift
  id=$(docker run -d --network "$network" --network-alias "$name" "$@")
  ids+=("$id")
}
start pd -p 127.0.0.1::2379 pingcap/pd:v8.5.5 --name=pd \
  --client-urls=http://0.0.0.0:2379 --advertise-client-urls=http://pd:2379 \
  --peer-urls=http://0.0.0.0:2380 --advertise-peer-urls=http://pd:2380 \
  --initial-cluster=pd=http://pd:2380 --data-dir=/data/pd
pd=$(docker port "${ids[0]}" 2379/tcp)
for i in 1 2 3; do
  # TiKV 8.5.5 needs at least 123880 descriptors; hosted runners default to 65536.
  start "kv$i" --cpus=2 --memory=2g --ulimit nofile=131072:131072 \
    pingcap/tikv:v8.5.5 --pd-endpoints=pd:2379 \
    --addr=0.0.0.0:20160 --advertise-addr="kv$i:20160" --data-dir=/data/tikv
done
for i in {1..90}; do
  if curl --max-time 2 -fs "http://$pd/pd/api/v1/regions" |
      python3 -c 'import sys,json
raw=sys.stdin.read()
regions=json.loads(raw)["regions"] if raw else []
sys.exit(not regions or any(len(r["peers"]) != 3 or r.get("pending_peers") or not r.get("leader") for r in regions))'; then
    docker run --rm --network "$network" -e SPTAG_REAL_TIKV_PD=pd:2379 \
      -v "$test_bin:/probe:ro" ubuntu:24.04 /probe --ignored --exact test_optional_real_tikv_cluster_end_to_end --nocapture |
      awk '{print} /^test result: ok\. 1 passed; 0 failed; 0 ignored;/ {ran=1} END {exit !ran}'
    exit 0
  fi
  sleep 1
done
for id in "${ids[@]}"; do docker logs --tail=8 "$id"; done
echo "PD did not report three ready peers per region" >&2
exit 1
