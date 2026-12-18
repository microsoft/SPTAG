## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9582 | 0.9581 | -0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.637 | 5.612 | 0.996x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.618 | 5.598 | 0.996x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.944 | 6.922 | 0.997x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.559 | 7.680 | 1.016x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.83 / 3.45 / 0.35 | 1.99 / 3.21 / 0.36 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5615.9 | 5639.2 | 1.004x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 2937.9 | 3311.8 | 1.127x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.996x (0/11 slower) · 1.009x · 1.004x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.127x (1/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9517 | 0.9517 | +0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.618 | 10.530 | 0.992x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.670 | 10.578 | 0.991x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 12.225 | 12.625 | 1.033x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 13.019 | 13.817 | 1.061x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.74 / 7.84 / 1.01 | 2.09 / 7.45 / 0.86 | - |
| `sift10m-fileio-layer2` | Final QPS | 2977.7 | 2999.1 | 1.007x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1091.8 | 1289.8 | 1.181x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.993x (0/11 slower) · 1.016x · 1.008x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 1.094x (0/10 lower) |
