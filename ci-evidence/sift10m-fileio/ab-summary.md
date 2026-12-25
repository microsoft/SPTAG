## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9583 | 0.9583 | +0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.544 | 5.537 | 0.999x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.570 | 5.549 | 0.996x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.598 | 6.674 | 1.011x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.040 | 7.224 | 1.026x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.82 / 3.31 / 0.35 | 1.78 / 3.35 / 0.35 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5726.1 | 5717.4 | 0.998x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 6069.6 | 6133.8 | 1.011x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.999x (0/11 slower) · 0.999x · 1.001x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.026x (3/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9519 | 0.9519 | -0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.310 | 10.293 | 0.998x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.366 | 10.354 | 0.999x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.728 | 11.739 | 1.001x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.379 | 12.411 | 1.003x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.72 / 7.70 / 0.76 | 1.68 / 7.79 / 0.70 | - |
| `sift10m-fileio-layer2` | Final QPS | 3066.4 | 3045.0 | 0.993x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1660.6 | 1651.8 | 0.995x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.999x (0/11 slower) · 1.001x · 0.993x (2/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.992x (4/10 lower) |
