## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9567 | 0.9567 | +0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 64.893 | 63.801 | 0.983x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 53.230 | 53.534 | 1.006x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 104.528 | 103.970 | 0.995x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 112.460 | 108.489 | 0.965x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.43 / 62.25 / 1.18 | 1.28 / 61.41 / 1.08 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 369.8 | 376.0 | 1.017x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 27.0 | 26.8 | 0.992x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.002x (2/11 slower) · 1.002x · 0.998x (2/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 0.988x (6/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9500 | 0.9501 | +0.0001 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 117.555 | 124.049 | 1.055x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 109.977 | 109.756 | 0.998x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 157.254 | 157.508 | 1.002x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 197.507 | 257.807 | 1.305x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.15 / 114.18 / 2.15 | 1.35 / 120.36 / 2.27 | - |
| `sift10m-fileio-layer2` | Final QPS | 204.1 | 193.4 | 0.948x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 24.3 | 24.7 | 1.017x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.999x (2/11 slower) · 0.998x · 1.001x (2/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.999x (5/10 lower) |
