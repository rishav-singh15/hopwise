# Release checks

The two long golden tests need the networks saved by notebook 14, so they are run by hand:

```bash
HOPWISE_NETWORKS=path/to/networks pytest -m study
```

## Version 1.0.0, 26 December 2026

17 test patients, 3 training seeds, 4 sparsity levels: 204 networks. Python 3.13, numba 0.68.1, Mt-KaHyPar 1.7.1.

| Test | Expected | Result |
|---|---|---|
| Loop against the simple rule, median energy gain | 15.8 / 22.6 / 36.8 / 58.9 % | the same |
| Loop against Mt-KaHyPar, best of 5, median energy gain | 16.5 / 16.5 / 13.0 / 8.2 % | the same |
| Patients better, at every level | 17 of 17 | the same |
| Energy of every network with every method, against `benchmark_runs.csv` | equal | largest difference 0 |
| Same core for every neuron as the notebook code, on the 14 older networks and the examples | equal | equal |

The study ran on Google Colab. This run was on another computer.
