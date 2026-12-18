## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9582 | 0.9582 | +0.0001 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.637 | 5.664 | 1.005x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.618 | 5.646 | 1.005x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.944 | 6.943 | 1.000x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.559 | 7.529 | 0.996x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.83 / 3.45 / 0.35 | 1.81 / 3.49 / 0.36 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5615.9 | 5599.0 | 0.997x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 2937.9 | 2799.2 | 0.953x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.005x (5/11 slower) · 1.012x · 0.997x (5/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.062x (3/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9517 | 0.9517 | +0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.618 | 10.528 | 0.992x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.670 | 10.606 | 0.994x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 12.225 | 12.436 | 1.017x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 13.019 | 13.462 | 1.034x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.74 / 7.84 / 1.01 | 2.08 / 7.59 / 0.83 | - |
| `sift10m-fileio-layer2` | Final QPS | 2977.7 | 3008.7 | 1.010x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1091.8 | 1312.0 | 1.202x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.993x (0/11 slower) · 1.020x · 1.008x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 1.110x (0/10 lower) |
