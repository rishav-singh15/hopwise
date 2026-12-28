# Hopwise

![tests](https://github.com/rishav-singh15/hopwise/actions/workflows/tests.yml/badge.svg)

Hopwise places a spiking neural network on a many-core chip so that its messages travel less.

![Replay of the hop-aware loop on a 4 x 4 grid of cores](docs/images/replay.gif)

*A pruned seizure network, first with the simple rule, then round by round with the hop-aware loop. The thicker a line,
the more messages cross it.*

**Live app:** not online yet. The steps are in [docs/deploy.md](docs/deploy.md).

## Try it

```bash
pip install .
hopwise map data/examples/seizure_90.npz --per-core 32 --seed 44
```

```
seizure_90: 417 neurons (64-128-128-64-32-1), 3,488 connections
Input from outside, every step. 12 cores on a 4 x 4 grid, up to 32 neurons each.

                            energy      against         ELP   messages  distance   time
                                pJ  simple rule               per step      hops      s
simple rule                  913.3                   12,599       92.1      1.58    0.3
greedy                       858.5       -6.0 %      12,272       83.6      1.65    0.0
Mt-KaHyPar hypergraph        654.7      -28.3 %       9,155       65.1      1.61    0.5
hop-aware loop               578.0      -36.7 %       6,956       66.6      1.34    1.9

The hop-aware mapping uses 37 % less energy, mainly because it sends 67 messages per step instead of 92.
Checked: a second scorer got the same cost, and every mapping keeps the rules of the chip.
Simulated with a cost model. Not measured on a chip.
```

The very first run takes about 8 seconds longer, because the fast parts are compiled once.

Add `--save results` to get the mapping as JSON and CSV, and a one-page report. Your own network goes in as `.npz` or
`.json`, see [docs/file_format.md](docs/file_format.md).

To start the app on your computer:

```bash
pip install -r requirements.txt
streamlit run app/main.py
```

It works without internet.

## Main result

How much less modelled energy the hop-aware loop uses. Median over 17 test patients, by share of connections removed. The
loop was better for 17 of 17 patients in every cell.

| Compared with | Dense | 75 % | 90 % | 95 % |
|---|---|---|---|---|
| The simple rule | 16 % | 23 % | 37 % | 59 % |
| Mt-KaHyPar, best of 5 runs | 16 % | 16 % | 13 % | 8 % |
| The same loop without distances | 14 % | 15 % | 10 % | 7 % |

**Simulated with a cost model. Not measured on a chip.**

Pruning a network to 90 % and mapping it with the loop takes 73 % less modelled energy than the dense network with the
simple rule. Mean test AUC is 0.968 after pruning and 0.970 before. Much of this is not the mapping: pruned networks also
fire less. If they fired as often as the dense ones, the two steps together would save 35 %.

[data/study/README.md](data/study/README.md) says where each number comes from.

## How it works

1. Start from three mappings: a simple rule, a greedy method and [Mt-KaHyPar](https://github.com/kahypar/mt-kahypar).
2. Move neurons between cores, using the real distances between the placed cores.
3. Place the cores again.
4. Repeat for four rounds, and keep the mapping with the lowest energy.

The steps are known. The work here is combining them, testing them fairly and turning them into a tool.

## Limits

- Energy and latency are modelled with published cost constants. Nothing was measured on hardware.
- All outside input enters through one port, and congestion is not modelled.
- Limits on axons and synapses per core are not enforced.
- Sending input on change needs a small memory in each receiving core. That memory is not costed.
- The study used one main network size and 32 neurons per core.
- The seizure networks are there to study mapping. They are not a clinical tool.

## Use it from Python

```python
from hopwise import Chip, read_network, solve

net = read_network("network.npz")
results = solve(net, Chip(neurons_per_core=32), input_mode="step", seed=0)
best = results["hop-aware loop"]
print(best.energy, best.core_of, best.position)
```

## Tests

```bash
pip install -r requirements.txt pytest
pytest
```

The golden tests check that Hopwise reproduces the study. The mapping code comes from notebook 15, and the tests compare
it with the unchanged notebook code, neuron by neuron. The two long tests on 17 patients run by hand, see
[docs/release_checks.md](docs/release_checks.md).

## The study

The research behind this tool, with all notebooks and results:
[snn-mapping-study](https://github.com/rishav-singh15/snn-mapping-study), by Rishav Singh and Dr. Sarika Patil.

An older demo replays one EEG recording on a chip:
[SNN Mapping Explorer](https://rishav-singh15.github.io/snn-mapping-explorer/).

## Data

The example networks were trained on the [CHB-MIT Scalp EEG Database](https://doi.org/10.13026/C2K01R) (Open Data Commons
Attribution License v1.0) and on [BNCI 2014-001](https://www.bnci-horizon-2020.eu/database/data-sets) (CC BY-ND 4.0). This
repo holds their connection patterns and firing rates, not their weights. [data/README.md](data/README.md) has the details.
