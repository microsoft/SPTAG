## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9583 | 0.9583 | -0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.547 | 5.561 | 1.003x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.561 | 5.568 | 1.001x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.696 | 6.709 | 1.002x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.136 | 7.239 | 1.014x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.78 / 3.36 / 0.34 | 1.77 / 3.37 / 0.35 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5729.2 | 5696.2 | 0.994x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 5988.2 | 6079.4 | 1.015x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.002x (0/11 slower) · 1.002x · 0.998x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.010x (3/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9519 | 0.9519 | -0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.335 | 10.332 | 1.000x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.381 | 10.373 | 0.999x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.825 | 11.732 | 0.992x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.474 | 12.382 | 0.993x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.74 / 7.71 / 0.74 | 1.66 / 7.85 / 0.69 | - |
| `sift10m-fileio-layer2` | Final QPS | 3040.8 | 3064.7 | 1.008x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1665.2 | 1659.5 | 0.997x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.000x (0/11 slower) · 0.999x · 0.999x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.992x (5/10 lower) |
