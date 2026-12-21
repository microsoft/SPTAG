## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9583 | 0.9583 | +0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.534 | 5.543 | 1.002x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.558 | 5.555 | 0.999x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.644 | 6.661 | 1.003x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.188 | 7.103 | 0.988x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.77 / 3.37 / 0.33 | 1.82 / 3.31 / 0.35 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5728.7 | 5716.0 | 0.998x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 6052.5 | 6084.2 | 1.005x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.002x (0/11 slower) · 1.003x · 0.998x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.005x (3/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9519 | 0.9519 | -0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.314 | 10.311 | 1.000x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.367 | 10.370 | 1.000x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.717 | 11.723 | 1.001x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.349 | 12.395 | 1.004x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.68 / 7.76 / 0.73 | 1.69 / 7.77 / 0.71 | - |
| `sift10m-fileio-layer2` | Final QPS | 3070.2 | 3083.3 | 1.004x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1667.6 | 1657.8 | 0.994x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.000x (0/11 slower) · 1.001x · 0.997x (2/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.996x (4/10 lower) |
