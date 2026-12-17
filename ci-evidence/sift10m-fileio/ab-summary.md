## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9582 | 0.9582 | +0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.637 | 5.629 | 0.999x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.618 | 5.601 | 0.997x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.944 | 7.073 | 1.019x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.559 | 8.482 | 1.122x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.83 / 3.45 / 0.35 | 1.91 / 3.33 / 0.37 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5615.9 | 5588.7 | 0.995x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 2937.9 | 2835.4 | 0.965x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.998x (2/11 slower) · 0.999x · 0.995x (3/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.108x (3/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9518 | 0.9518 | +0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 20.006 | 10.546 | 0.527x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 21.407 | 10.335 | 0.483x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 27.698 | 13.519 | 0.488x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 30.860 | 15.141 | 0.491x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 2.07 / 16.85 / 1.06 | 2.01 / 7.67 / 0.84 | - |
| `sift10m-fileio-layer2` | Final QPS | 1579.0 | 2999.7 | 1.900x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1113.0 | 981.2 | 0.882x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.991x (0/11 slower) · 1.059x · 1.009x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.843x (6/10 lower) |
