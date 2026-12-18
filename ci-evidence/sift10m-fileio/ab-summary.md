## Same-Host Pre-PR (Base) vs Post-PR SIFT10M FILEIO Layer-1 & Layer-2 Evidence — `PASS` (perf gate: `hard`)

| Profile | Metric | Base | Candidate (PR) | Delta / Ratio |
| --- | --- | ---: | ---: | ---: |
| `sift10m-fileio-layer1-matched` | Final Recall@5 | 0.9582 | 0.9582 | +0.0000 |
| `sift10m-fileio-layer1-matched` | Search Mean Latency (ms) | 5.637 | 5.623 | 0.997x |
| `sift10m-fileio-layer1-matched` | Search P50 Latency (ms) | 5.618 | 5.603 | 0.997x |
| `sift10m-fileio-layer1-matched` | Search P95 Latency (ms) | 6.944 | 7.014 | 1.010x |
| `sift10m-fileio-layer1-matched` | Search P99 Latency (ms) | 7.559 | 7.846 | 1.038x |
| `sift10m-fileio-layer1-matched` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.83 / 3.45 / 0.35 | 2.01 / 3.20 / 0.36 | - |
| `sift10m-fileio-layer1-matched` | Final QPS | 5615.9 | 5631.1 | 1.003x |
| `sift10m-fileio-layer1-matched` | Insert (vec/s) | 2937.9 | 3503.6 | 1.193x |
| `sift10m-fileio-layer1-matched` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.995x (0/11 slower) · 1.010x · 1.003x (0/11 lower) |
| `sift10m-fileio-layer1-matched` | De-noised 10-Batch Median Insert | - | - | 1.184x (2/10 lower) |
| `sift10m-fileio-layer2` | Final Recall@5 | 0.9517 | 0.9517 | +0.0000 |
| `sift10m-fileio-layer2` | Search Mean Latency (ms) | 10.618 | 10.512 | 0.990x |
| `sift10m-fileio-layer2` | Search P50 Latency (ms) | 10.670 | 10.562 | 0.990x |
| `sift10m-fileio-layer2` | Search P95 Latency (ms) | 12.225 | 12.365 | 1.011x |
| `sift10m-fileio-layer2` | Search P99 Latency (ms) | 13.019 | 13.186 | 1.013x |
| `sift10m-fileio-layer2` | Latency Breakdown: Head / DiskRead / Comp (ms) | 1.74 / 7.84 / 1.01 | 2.04 / 7.43 / 0.91 | - |
| `sift10m-fileio-layer2` | Final QPS | 2977.7 | 3000.9 | 1.008x |
| `sift10m-fileio-layer2` | Insert (vec/s) | 1091.8 | 1298.1 | 1.189x |
| `sift10m-fileio-layer2` | De-noised 11-Phase Median (MeanLat / P95 / QPS) | - | - | 0.993x (0/11 slower) · 1.013x · 1.008x (0/11 lower) |
| `sift10m-fileio-layer2` | De-noised 10-Batch Median Insert | - | - | 1.101x (0/10 lower) |
