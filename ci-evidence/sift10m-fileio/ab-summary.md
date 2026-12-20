## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9581 | 0.9583 | +0.0002 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.634 | 5.536 | 0.983x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.607 | 5.555 | 0.991x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 7.098 | 6.666 | 0.939x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.836 | 7.156 | 0.913x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 2.00 / 3.23 / 0.36 | 1.78 / 3.35 / 0.35 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5602.8 | 5712.8 | 1.020x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 3424.0 | 6000.9 | 1.753x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.987x (0/11 slower) · 0.963x · 1.014x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.278x (0/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9517 | 0.9519 | +0.0003 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.540 | 10.314 | 0.979x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.569 | 10.376 | 0.982x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 12.292 | 11.857 | 0.965x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 13.166 | 12.545 | 0.953x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.97 / 7.56 / 0.87 | 1.72 / 7.68 / 0.76 | - |
| `sift10m-fileio-layer2` | Final QPS | 3017.5 | 3065.8 | 1.016x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1285.4 | 1688.8 | 1.314x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.978x (0/11 slower) · 0.951x · 1.016x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 1.106x (0/10 lower) |
