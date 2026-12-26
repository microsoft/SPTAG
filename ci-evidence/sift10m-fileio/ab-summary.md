## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9583 | 0.9583 | -0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.538 | 5.553 | 1.003x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.548 | 5.560 | 1.002x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.684 | 6.642 | 0.994x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.210 | 7.151 | 0.992x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.78 / 3.34 / 0.35 | 1.78 / 3.38 / 0.34 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5725.5 | 5710.1 | 0.997x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 5970.7 | 6094.3 | 1.021x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.001x (0/11 slower) · 1.000x · 0.999x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.010x (1/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9519 | 0.9519 | -0.0001 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.309 | 10.320 | 1.001x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.365 | 10.375 | 1.001x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.807 | 11.825 | 1.002x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.400 | 12.452 | 1.004x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.76 / 7.60 / 0.81 | 1.79 / 7.57 / 0.80 | - |
| `sift10m-fileio-layer2` | Final QPS | 3055.6 | 3053.4 | 0.999x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1662.9 | 1665.1 | 1.001x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.000x (0/11 slower) · 1.002x · 1.000x (3/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 1.003x (3/10 lower) |
