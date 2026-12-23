# Audit and verification costs

Run [the benchmark](run_benchmarks.py) from the repository root. Use Python
with assertions enabled so the workload checks run.

```sh
python benchmarks/run_benchmarks.py
```

The runner builds the inputs before timing. Each workload gets one untimed
warmup and 15 measurements per column by default. Pass `--json` for the
medians and interpolated 95th percentiles.

- **Cold audit** calls `clear_caches()` before each timed `audit_schedule`.
  Input construction and cache clearing are outside the timer.
- **Warm audit** repeats the same schedule in the same process with caches
  populated. Both audit columns include certificate construction.
- **Cert verify** times `verify_certificate` on each cold result. This measures
  the in-memory check separately from JSON parsing, file I/O and process startup.

## One local run

Python 3.14.6 on AMD64 (Intel64 Family 6 Model 186 Stepping 2, GenuineIntel).
The table reports medians in milliseconds.

| Workload | Width | Streams | Cold Audit (ms) | Warm Audit (ms) | Cert Verify (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. IEEE P1619 XTS-AES / GCM 128-bit poly | 128 | 0 | 5.15 | 3.66 | 11.06 |
| 2. 127-bit Mersenne primitive poly | 127 | 0 | 6.87 | 0.34 | 1.16 |
| 3. 64-bit primitive 4-stream collision | 64 | 4 | 42.71 | 33.98 | 11.34 |
| 4. 96-bit primitive 4-stream collision | 96 | 4 | 107.80 | 86.25 | 41.56 |
| 5. 104-bit equal-degree CRT (32+32+40) | 104 | 5 | 56.33 | 104.36 | 33.39 |
| 6. 124-bit repeated-factor Hensel (44^2+36) | 124 | 5 | 83.75 | 57.17 | 160.92 |
| 7. 128-bit singular Fibonacci (x^4*62+62) | 128 | 4 | 1486.01 | 1533.95 | 55.70 |
| 8. 256-bit composite domain-sep (64x4) | 256 | 4 | 389.94 | 289.90 | 134.49 |

The first two workloads have no streams. They isolate polynomial claims and
their proofs. Workloads 3–8 also check per-stream periods and all stream pairs.

Width alone is a poor predictor of the split between solving and checking.
For the singular Fibonacci register (7), checking the supplied witnesses
took a fraction of the solver time. For the repeated factor (6), the reference
checker took longer than either audit. The checker uses separate arithmetic
even when the solver has cached a result.

These are observations from one run. Cold and warm passes run in sequence,
so their difference also includes machine load and clock variation. The runner
checks certificate validity and workload invariants independently of the timings.

[Back to the project](../README.md)
