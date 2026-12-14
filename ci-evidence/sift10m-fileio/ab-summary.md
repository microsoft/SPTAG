## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9585 | 0.9569 | -0.0016 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 32.190 | 4.829 | 0.150x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 31.528 | 4.662 | 0.148x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 59.093 | 6.442 | 0.109x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 70.999 | 6.862 | 0.097x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 2.34 / 1.55 / 28.26 | 1.93 / 1.44 / 1.41 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 993.1 | 6610.8 | 6.656x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 3261.0 | 3800.4 | 1.165x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.167x (0/11 slower) · 0.124x · 5.978x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 0.958x (6/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9530 | 0.9519 | -0.0011 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 27.164 | 7.272 | 0.268x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 25.798 | 7.136 | 0.277x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 47.075 | 9.959 | 0.212x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 61.346 | 10.883 | 0.177x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.94 / 2.89 / 22.27 | 1.73 / 2.82 / 2.65 | - |
| `sift10m-fileio-layer2` | Final QPS | 1176.7 | 4390.1 | 3.731x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 853.1 | 2274.5 | 2.666x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.252x (0/11 slower) · 0.192x · 3.970x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 2.434x (0/10 lower) |
