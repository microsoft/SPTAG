## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9582 | 0.9582 | +0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 3.833 | 4.255 | 1.110x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 3.701 | 4.024 | 1.088x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 5.378 | 6.429 | 1.195x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 6.749 | 7.190 | 1.065x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 2.08 / 1.24 / 0.45 | 2.44 / 1.29 / 0.46 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 7262.9 | 6887.0 | 0.948x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 4045.4 | 3846.3 | 0.951x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.014x (6/11 slower) · 1.004x · 0.994x (5/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 0.990x (5/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9517 | 0.9517 | -0.0001 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 4.824 | 4.819 | 0.999x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 4.680 | 4.658 | 0.995x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 6.412 | 6.432 | 1.003x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 7.884 | 7.879 | 0.999x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.46 / 2.40 / 0.86 | 1.49 / 2.34 / 0.88 | - |
| `sift10m-fileio-layer2` | Final QPS | 6030.5 | 5840.3 | 0.968x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1840.0 | 1708.2 | 0.928x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.028x (6/11 slower) · 1.026x · 0.969x (6/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.951x (8/10 lower) |
