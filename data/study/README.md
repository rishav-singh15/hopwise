# Where every number comes from

These tables hold the results of the study. Every headline number in the app comes from one of them, and
`tests/test_numbers.py` recalculates each one on every push.

| File | From | What is in it |
|---|---|---|
| `benchmark_runs.csv` | [snn-mapping-study](https://github.com/rishav-singh15/snn-mapping-study), notebook 15 | Every mapping of the 17 test patients: energy, latency, ELP, messages |
| `benchmark_answers.csv` | the same | The seven questions with gains and p values |
| `benchmark_14_networks.csv` | the same | The check on the 14 older networks, which include motor imagery |
| `sweep_accuracy.csv` | the same, notebook 14 | Test AUC and firing rate of every network |
| `stacked_savings.csv` | `scripts/make_stacked_savings.py` in this repo | Pruning and mapping together, against the dense network with the simple rule |

The first four are copied from commit `3ed5eec` without changes.

## The headline numbers

A patient's value is the mean over the 3 training seeds. "Median" is the median over the patients.

| # | What the app says | Value | File and column |
|---|---|---|---|
| 1 | Pruning to 90 % and our mapping, against dense with the simple rule | 73 % less energy, 65 to 77 % across 17 patients | `stacked_savings.csv`: median of 1 - `energy_hop_loop` / dense `energy_simple_rule` |
| 2 | Accuracy at that point | mean test AUC 0.968, dense 0.970, 15 patients | `stacked_savings.csv`: `test_auc`, patients with at least 5 seizure windows in the test file |
| 3 | Loop against the best of 5 Mt-KaHyPar runs | 8 to 16 % less energy, 17 of 17 patients at every level | `benchmark_answers.csv`: Q2, `energy_gain` |
| 4 | Loop against the simple rule | 16 / 23 / 37 / 59 % less energy | `benchmark_runs.csv`: `hop-aware loop` and `simple rule`, input `step` |
| 5 | Loop against the same loop without distances | 7 to 15 % less energy | `benchmark_answers.csv`: Q5, `energy_gain` |
| 6 | Send on change | a further 7 to 20 % less energy | `benchmark_answers.csv`: Q7, `energy_gain` |
| 7 | Second task | lower energy on 13 of 14 older networks, tied on 1, against the best of the other methods | `benchmark_14_networks.csv`: `energy` |
| 8 | Speed | about 3 s per network on a 2-core Colab CPU | `benchmark_runs.csv`: median `seconds` of `hop-aware loop` |

Win 9 of the blueprint, "checkable", is not a number. It is `src/hopwise/verify.py`.

**About number 1.** At 90 % sparsity the hidden neurons fire about 60 % less than in the dense network, and fewer
spikes cost less energy with any mapping. This explains almost all of the first drop, from 100 to 44. The columns
that end in `dense_firing` show the same pruned networks with the firing rates of their dense parents: pruning and
mapping would then save 35 % instead of 73 %.

All energies are modelled. Nothing was measured on a chip.
