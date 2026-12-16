## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9574 | 0.9564 | -0.0010 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 65.030 | 63.533 | 0.977x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 53.681 | 53.330 | 0.993x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 104.686 | 103.500 | 0.989x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 138.728 | 108.045 | 0.779x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.22 / 62.82 / 0.95 | 1.26 / 61.31 / 0.93 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 368.6 | 377.7 | 1.025x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 26.9 | 25.8 | 0.958x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.004x (3/11 slower) · 1.005x · 0.995x (3/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 0.981x (5/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9507 | 0.9502 | -0.0005 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 117.054 | 116.479 | 0.995x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 109.570 | 109.348 | 0.998x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 156.502 | 155.775 | 0.995x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 190.926 | 191.454 | 1.003x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.19 / 114.06 / 1.73 | 1.13 / 113.51 / 1.77 | - |
| `sift10m-fileio-layer2` | Final QPS | 204.9 | 205.8 | 1.004x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 22.9 | 23.1 | 1.010x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.997x (0/11 slower) · 0.998x · 1.004x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.996x (4/10 lower) |
