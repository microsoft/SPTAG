## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9582 | 0.9583 | +0.0001 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.637 | 5.573 | 0.989x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.618 | 5.509 | 0.981x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.944 | 7.688 | 1.107x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.559 | 9.197 | 1.217x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.83 / 3.45 / 0.35 | 1.73 / 3.33 / 0.45 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5615.9 | 5631.5 | 1.003x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 2937.9 | 2933.9 | 0.999x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.994x (2/11 slower) · 1.126x · 1.003x (3/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.054x (4/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9518 | 0.9517 | -0.0001 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 20.006 | 10.566 | 0.528x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 21.407 | 10.198 | 0.476x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 27.698 | 13.871 | 0.501x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 30.860 | 15.642 | 0.507x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 2.07 / 16.85 / 1.06 | 2.03 / 7.43 / 0.94 | - |
| `sift10m-fileio-layer2` | Final QPS | 1579.0 | 2994.5 | 1.896x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1113.0 | 930.8 | 0.836x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.987x (0/11 slower) · 1.098x · 1.014x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 0.789x (9/10 lower) |
