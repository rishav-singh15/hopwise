# Data in this repo

| Folder | What is in it | Made by |
|---|---|---|
| `examples/` | Six networks for the app, and one EEG window for the Design page | `scripts/build_examples.py` |
| `older_networks/` | The 14 networks of notebooks 05 and 10, converted from `.pkl` to `.npz` | `scripts/convert_pickles.py` |
| `precomputed/` | One mapping per example and input mode, so that the app can show it at once | `scripts/precompute.py` |
| `study/` | The result tables of the study | see [study/README.md](study/README.md) |

The network files hold the connection pattern (1 = connected) and the firing rate of every neuron. They hold no trained
weights, because the mapping does not need them.

## Examples

| File | Network | Why it is there |
|---|---|---|
| `seizure_90` | Patient chb14, seed 44, 90 % pruned | The main case. Its gain is closest to the median of the 17 test patients. |
| `seizure_dense` | The same network, dense | The gain is smaller |
| `seizure_95` | The same network, 95 % pruned | The gain is largest |
| `motor_medium` | Motor imagery, medium, dense | A second task with a small gain |
| `seizure_tiny` | 64-8-1 | With outside input it fits on one core, so there is nothing to map |
| `seizure_change` | Patient chb01, seed 43, 90 % pruned | The only one with input-change data, for "send on change" |

Patient chb01 was used to choose settings, so `seizure_change` is not part of the reported results.

## Credits and licences

**Seizure networks and the EEG window:** [CHB-MIT Scalp EEG Database](https://doi.org/10.13026/C2K01R), version 1.0.0, by
J. Guttag, PhysioNet, 2010. Original publication: A. Shoeb, *Application of Machine Learning to Epileptic Seizure Onset
Detection and Treatment*, PhD thesis, MIT, 2009. Licence: Open Data Commons Attribution License v1.0.
`examples/eeg_window.npz` is one 8-second window of patient chb01 with 4 channels, turned into 16 levels. It is the only
EEG in this repo.

**Motor imagery networks:** [BNCI 2014-001](https://www.bnci-horizon-2020.eu/database/data-sets), also known as data set 2a
of BCI Competition IV, Graz University of Technology. Licence: CC BY-ND 4.0, which does not allow sharing changed versions of
the data. This repo holds no EEG from it, only the connections and average firing rates of networks trained on it.
