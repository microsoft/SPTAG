## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9571 | 0.9575 | +0.0004 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 28.917 | 7.582 | 0.262x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 30.322 | 7.420 | 0.245x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 42.012 | 11.055 | 0.263x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 54.026 | 15.076 | 0.279x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 3.26 / 2.27 / 23.35 | 3.40 / 1.91 / 2.22 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 1105.3 | 4208.4 | 3.807x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 2635.0 | 2601.0 | 0.987x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.262x (0/11 slower) · 0.261x · 3.807x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 0.934x (7/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9504 | 0.9512 | +0.0008 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 34.262 | 10.579 | 0.309x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 32.668 | 10.490 | 0.321x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 54.957 | 14.770 | 0.269x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 71.130 | 19.546 | 0.275x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 3.36 / 3.18 / 27.64 | 3.07 / 3.39 / 4.04 | - |
| `sift10m-fileio-layer2` | Final QPS | 932.7 | 3016.3 | 3.234x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 679.6 | 1546.9 | 2.276x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.370x (0/11 slower) · 0.289x · 2.704x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 2.160x (0/10 lower) |
