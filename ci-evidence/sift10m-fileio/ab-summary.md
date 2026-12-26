## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9584 | 0.9583 | -0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.537 | 5.530 | 0.999x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.545 | 5.546 | 1.000x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.704 | 6.719 | 1.002x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.178 | 7.235 | 1.008x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.75 / 3.39 / 0.34 | 1.75 / 3.38 / 0.34 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5729.0 | 5723.0 | 0.999x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 6222.3 | 6010.9 | 0.966x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.999x (0/11 slower) · 1.002x · 1.000x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 0.973x (8/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9520 | 0.9519 | -0.0001 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.324 | 10.324 | 1.000x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.367 | 10.364 | 1.000x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.748 | 11.753 | 1.000x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.368 | 12.375 | 1.001x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.66 / 7.85 / 0.68 | 1.71 / 7.71 / 0.75 | - |
| `sift10m-fileio-layer2` | Final QPS | 3052.8 | 3068.5 | 1.005x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1658.0 | 1658.5 | 1.000x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.998x (0/11 slower) · 0.997x · 1.003x (1/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.999x (2/10 lower) |
