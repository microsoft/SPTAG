## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9583 | 0.9583 | -0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.548 | 5.533 | 0.997x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.560 | 5.548 | 0.998x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.644 | 6.701 | 1.009x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.173 | 7.184 | 1.002x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.78 / 3.37 / 0.34 | 1.76 / 3.36 / 0.34 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5720.4 | 5716.9 | 0.999x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 6082.1 | 6049.0 | 0.995x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.001x (0/11 slower) · 1.008x · 0.999x (1/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 0.995x (3/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9519 | 0.9519 | +0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.316 | 10.335 | 1.002x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.364 | 10.394 | 1.003x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.807 | 11.816 | 1.001x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.491 | 12.380 | 0.991x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.76 / 7.61 / 0.80 | 1.77 / 7.64 / 0.78 | - |
| `sift10m-fileio-layer2` | Final QPS | 3061.9 | 3057.2 | 0.998x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1664.3 | 1649.7 | 0.991x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.001x (0/11 slower) · 1.003x · 0.999x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.989x (5/10 lower) |
