## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9583 | 0.9583 | +0.0001 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.549 | 5.561 | 1.002x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.556 | 5.567 | 1.002x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.701 | 6.733 | 1.005x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.241 | 7.206 | 0.995x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.77 / 3.38 / 0.34 | 1.79 / 3.36 / 0.35 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5711.9 | 5704.2 | 0.999x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 5932.2 | 5954.1 | 1.004x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.999x (0/11 slower) · 1.003x · 0.999x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.002x (5/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9520 | 0.9519 | -0.0001 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.339 | 10.294 | 0.996x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.384 | 10.359 | 0.998x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.718 | 11.808 | 1.008x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.372 | 12.445 | 1.006x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.68 / 7.77 / 0.74 | 1.77 / 7.58 / 0.79 | - |
| `sift10m-fileio-layer2` | Final QPS | 3066.9 | 3034.8 | 0.990x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1659.4 | 1644.6 | 0.991x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.000x (0/11 slower) · 1.004x · 0.999x (1/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.988x (6/10 lower) |
