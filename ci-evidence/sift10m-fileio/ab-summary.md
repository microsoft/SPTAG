## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9583 | 0.9583 | +0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.529 | 5.537 | 1.001x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.546 | 5.544 | 1.000x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.653 | 6.613 | 0.994x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.143 | 7.083 | 0.992x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.76 / 3.37 / 0.34 | 1.79 / 3.34 / 0.34 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5703.1 | 5731.3 | 1.005x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 6076.2 | 6125.2 | 1.008x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.000x (0/11 slower) · 1.000x · 1.000x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.001x (1/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9519 | 0.9519 | -0.0001 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.327 | 10.298 | 0.997x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.373 | 10.349 | 0.998x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.765 | 11.770 | 1.000x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.337 | 12.339 | 1.000x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.72 / 7.71 / 0.75 | 1.72 / 7.69 / 0.75 | - |
| `sift10m-fileio-layer2` | Final QPS | 3071.9 | 3064.5 | 0.998x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1657.4 | 1648.8 | 0.995x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.001x (0/11 slower) · 1.002x · 1.005x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.998x (4/10 lower) |
