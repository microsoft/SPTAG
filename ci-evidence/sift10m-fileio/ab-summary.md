## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9583 | 0.9583 | +0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.531 | 5.541 | 1.002x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.553 | 5.549 | 0.999x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.611 | 6.732 | 1.018x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.036 | 7.289 | 1.036x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.76 / 3.38 / 0.34 | 1.75 / 3.39 / 0.34 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5727.6 | 5716.9 | 0.998x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 6043.5 | 5975.9 | 0.989x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.000x (0/11 slower) · 1.000x · 1.001x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 0.996x (3/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9519 | 0.9519 | -0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.299 | 10.307 | 1.001x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.367 | 10.376 | 1.001x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.774 | 11.771 | 1.000x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.432 | 12.372 | 0.995x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.74 / 7.66 / 0.77 | 1.75 / 7.64 / 0.79 | - |
| `sift10m-fileio-layer2` | Final QPS | 3031.8 | 3048.1 | 1.005x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1660.7 | 1653.9 | 0.996x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.000x (0/11 slower) · 1.000x · 0.998x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.996x (4/10 lower) |
