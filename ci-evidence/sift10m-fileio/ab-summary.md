## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9583 | 0.9583 | +0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.536 | 5.533 | 0.999x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.536 | 5.544 | 1.001x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.706 | 6.653 | 0.992x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.182 | 7.068 | 0.984x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.77 / 3.37 / 0.34 | 1.72 / 3.40 / 0.35 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5730.5 | 5711.5 | 0.997x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 6115.2 | 5936.1 | 0.971x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.000x (0/11 slower) · 0.997x · 1.001x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 0.961x (7/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9519 | 0.9519 | -0.0001 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.290 | 10.333 | 1.004x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.360 | 10.375 | 1.001x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.732 | 11.774 | 1.004x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.266 | 12.364 | 1.008x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.76 / 7.59 / 0.81 | 1.70 / 7.72 / 0.78 | - |
| `sift10m-fileio-layer2` | Final QPS | 3062.2 | 3059.0 | 0.999x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1676.6 | 1662.6 | 0.992x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.000x (0/11 slower) · 0.999x · 1.000x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.988x (6/10 lower) |
