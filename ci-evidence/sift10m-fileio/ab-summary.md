## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `FAIL` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9582 | 0.9582 | +0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.628 | 4.773 | 0.848x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.698 | 4.769 | 0.837x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.857 | 5.763 | 0.840x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.613 | 6.127 | 0.805x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 3.45 / 0.63 / 1.54 | 2.91 / 0.46 / 1.40 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5502.8 | 6632.0 | 1.205x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 2060.0 | 2716.0 | 1.318x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.964x (5/11 slower) · 0.954x · 1.039x (5/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.299x (2/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9516 | 0.9517 | +0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 7.985 | 7.983 | 1.000x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 8.170 | 8.250 | 1.010x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.574 | 11.619 | 1.004x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.761 | 12.805 | 1.003x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 5.69 / 0.77 / 1.52 | 5.87 / 0.62 / 1.48 | - |
| `sift10m-fileio-layer2` | Final QPS | 3729.1 | 3742.4 | 1.004x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1548.4 | 2300.3 | 1.486x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.883x (2/11 slower) · 0.861x · 1.137x (2/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 1.387x (2/10 lower) |

### Gate Failures
- [sift10m-fileio-layer1-matched] Worst-batch P95 search latency ratio 1.781x (13.685ms vs 7.685ms) > 1.35x
