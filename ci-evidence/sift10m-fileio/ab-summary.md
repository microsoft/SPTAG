## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9583 | 0.9583 | -0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.552 | 5.530 | 0.996x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.568 | 5.550 | 0.997x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.676 | 6.699 | 1.004x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.130 | 7.201 | 1.010x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.79 / 3.35 / 0.34 | 1.73 / 3.39 / 0.35 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5709.3 | 5711.8 | 1.000x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 6098.0 | 6135.5 | 1.006x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.001x (0/11 slower) · 1.000x · 1.000x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.002x (1/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9519 | 0.9520 | +0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.312 | 10.316 | 1.000x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.377 | 10.356 | 0.998x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.699 | 11.772 | 1.006x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.306 | 12.379 | 1.006x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.75 / 7.69 / 0.73 | 1.76 / 7.66 / 0.75 | - |
| `sift10m-fileio-layer2` | Final QPS | 3065.9 | 3059.3 | 0.998x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1661.8 | 1655.7 | 0.996x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.999x (0/11 slower) · 1.000x · 0.999x (1/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.996x (4/10 lower) |
