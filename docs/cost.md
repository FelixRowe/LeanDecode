[Research tree](../README.md) / Cost and reuse

# How many transfers pay for one packing pass?

For layer 7 with one input row, the original scaled FP8 path took 0.539696 ms and the ranked path took 0.503056 ms per transfer plus projection. Computing the dictionary and packing once took 12.31906 ms. Saving 0.03664 ms per use pays back that initial work at **337 loads of the same slice**.

Run the [calculator](../tools/cost.py) from the repository root. It reads [the measured medians](../results/deepseek_pairs.csv) and needs no third-party packages.

```sh
python tools/cost.py --layer 7 --m 1 --uses 1000 --share 0.25 --hourly-usd 1.50
```

| Quantity | Value | Basis |
| --- | ---: | --- |
| Baseline time for 1,000 uses | 539.696 ms | 1,000 × FP8 device median |
| Candidate time for 1,000 uses | 515.375 ms | 1,000 × packed median plus one packing pass |
| Net saving | 24.321 ms | Assumes one saved interval per use |
| Modeled overall speedup | 1.0114× | Assumes this operation took 25% of original serial time |
| Modeled spending reduction | 1.13% | Assumes both workloads pay the same hourly rate continuously |

`--layer` selects 1, 7, 31 or 59. `--m` selects 1, 16 or 128 rows. `--uses` counts reloads, which may differ from generated token count. `--share` is the assumed baseline time fraction in (0, 1]. The optional hourly price is a scenario input. No invoice, measured energy or service-level token throughput was used.

For baseline time B, packed time P, setup E, load count N and share f, all in compatible units:

```text
break_even = ceil(E / (B - P))            if B > P
old_total  = N * B / f
new_total  = old_total - N * (B - P) + E
speedup    = old_total / new_total
```

When P is at least B, recurring use cannot repay a positive setup cost. Each measured speedup in the four-way study is a median of paired ratios. This calculator instead uses the two time medians so the estimated difference has units of milliseconds.

## What would change the answer?

- A hot weight that stays on the GPU avoids most loads. Count misses at the actual cache size.
- Disk I/O and initial FP8 expansion are outside the setup estimate. Include them if the service must do that work on startup.
- Background packing can overlap other work. Likewise, a transfer hidden behind compute may save no wall time. The serial model charges the full time for both.
- Fixed monthly leases or billing increments can turn a small time saving into zero cash savings. For serving, measure total spend divided by successful generated tokens at a fixed latency target and comparable quality.
