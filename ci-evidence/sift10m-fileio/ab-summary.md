## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9583 | 0.9583 | +0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.536 | 5.532 | 0.999x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.539 | 5.546 | 1.001x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.693 | 6.593 | 0.985x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.183 | 7.008 | 0.976x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.76 / 3.37 / 0.34 | 1.76 / 3.36 / 0.35 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5728.2 | 5720.1 | 0.999x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 6083.6 | 6009.5 | 0.988x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.002x (0/11 slower) · 1.004x · 0.999x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 0.995x (5/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9519 | 0.9519 | +0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.311 | 10.314 | 1.000x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.352 | 10.366 | 1.001x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.709 | 11.746 | 1.003x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.322 | 12.339 | 1.001x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.74 / 7.74 / 0.71 | 1.71 / 7.72 / 0.76 | - |
| `sift10m-fileio-layer2` | Final QPS | 3061.8 | 3077.0 | 1.005x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1656.2 | 1655.4 | 1.000x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.999x (0/11 slower) · 1.003x · 0.996x (1/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 1.003x (2/10 lower) |
