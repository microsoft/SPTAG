## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `WARN` (perf gate: `warn`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9582 | 0.9582 | -0.0001 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 4.773 | 5.660 | 1.186x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 4.769 | 5.644 | 1.184x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 5.763 | 7.023 | 1.219x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 6.127 | 7.650 | 1.249x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 2.91 / 0.46 / 1.40 | 1.80 / 3.49 / 0.36 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 6632.0 | 5601.1 | 0.845x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 2716.0 | 2906.2 | 1.070x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.970x (5/11 slower) · 0.998x · 1.049x (5/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 0.928x (6/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9517 | 0.9516 | -0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 7.983 | 10.512 | 1.317x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 8.250 | 10.550 | 1.279x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 11.619 | 12.384 | 1.066x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 12.805 | 13.336 | 1.041x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 5.87 / 0.62 / 1.48 | 2.13 / 7.38 / 0.99 | - |
| `sift10m-fileio-layer2` | Final QPS | 3742.4 | 3007.7 | 0.804x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 2300.3 | 1062.5 | 0.462x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 1.708x (11/11 slower) · 1.302x · 0.590x (11/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.460x (10/10 lower) |

### Performance Warnings
- [sift10m-fileio-layer1-matched] QPS ratio 0.845x (5601.1 vs 6632.0) < 0.85x
- [sift10m-fileio-layer1-matched] P95 search latency ratio 1.219x (7.023ms vs 5.763ms) > 1.20x
- [sift10m-fileio-layer2] QPS ratio 0.804x (3007.7 vs 3742.4) < 0.85x
- [sift10m-fileio-layer2] Mean search latency ratio 1.317x (10.512ms vs 7.983ms) > 1.20x
- [sift10m-fileio-layer2] P50 search latency ratio 1.279x (10.550ms vs 8.250ms) > 1.20x
- [sift10m-fileio-layer2] Worst-batch P95 search latency ratio 2.072x (27.951ms vs 13.491ms) > 1.35x
- [sift10m-fileio-layer2] Insert vectors/s ratio 0.462x (1062.5 vs 2300.3) < 0.80x
