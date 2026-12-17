## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9582 | 0.9581 | -0.0001 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 4.131 | 3.735 | 0.904x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 4.015 | 3.556 | 0.886x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 5.591 | 5.331 | 0.954x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 6.732 | 6.707 | 0.996x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.97 / 1.71 / 0.44 | 2.14 / 0.96 / 0.55 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 7085.8 | 7483.9 | 1.056x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 3531.4 | 3805.5 | 1.078x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.904x (2/11 slower) · 0.954x · 1.091x (2/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.103x (1/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9518 | 0.9517 | -0.0001 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 5.854 | 4.528 | 0.773x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 5.832 | 4.380 | 0.751x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 7.336 | 6.130 | 0.836x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 8.228 | 7.076 | 0.860x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.38 / 3.66 / 0.80 | 1.46 / 1.92 / 1.01 | - |
| `sift10m-fileio-layer2` | Final QPS | 5190.1 | 6259.8 | 1.206x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1526.0 | 1428.2 | 0.936x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.862x (0/11 slower) · 0.836x · 1.126x (1/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.938x (9/10 lower) |
