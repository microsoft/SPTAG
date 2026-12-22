## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9574 | 0.9580 | +0.0006 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 63.511 | 63.779 | 1.004x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 53.515 | 53.325 | 0.996x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 103.677 | 103.562 | 0.999x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 108.196 | 108.763 | 1.005x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.20 / 61.33 / 0.95 | 1.18 / 61.44 / 1.13 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 377.5 | 376.1 | 0.996x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 26.4 | 26.2 | 0.993x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.004x (2/11 slower) · 0.999x · 0.996x (1/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 0.994x (3/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9503 | 0.9496 | -0.0007 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 118.018 | 117.072 | 0.992x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 110.041 | 109.787 | 0.998x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 156.817 | 156.192 | 0.996x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 192.772 | 191.580 | 0.994x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.19 / 114.84 / 1.91 | 1.25 / 113.94 / 1.82 | - |
| `sift10m-fileio-layer2` | Final QPS | 203.2 | 204.9 | 1.008x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 23.5 | 23.2 | 0.987x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.999x (1/11 slower) · 0.998x · 1.002x (1/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 1.008x (2/10 lower) |
