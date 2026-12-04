## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9563 | 0.9582 | +0.0019 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 18.706 | 5.148 | 0.275x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 19.338 | 5.221 | 0.270x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 31.610 | 6.164 | 0.195x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 38.953 | 6.666 | 0.171x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 0.97 / 2.61 / 15.10 | 3.06 / 0.57 / 1.51 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 1709.1 | 6056.9 | 3.544x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 458.7 | 1899.1 | 4.140x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.250x (0/11 slower) · 0.179x · 3.902x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 5.507x (0/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9502 | 0.9517 | +0.0015 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 20.897 | 4.047 | 0.194x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 21.359 | 4.128 | 0.193x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 33.692 | 4.834 | 0.143x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 45.763 | 5.274 | 0.115x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 0.82 / 2.16 / 17.86 | 1.36 / 0.80 / 1.87 | - |
| `sift10m-fileio-layer2` | Final QPS | 1529.8 | 7777.5 | 5.084x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 295.7 | 1749.3 | 5.917x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.211x (0/11 slower) · 0.150x · 4.514x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 7.123x (0/10 lower) |
