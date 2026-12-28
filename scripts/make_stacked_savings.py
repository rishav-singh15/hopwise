"""Recalculate the 73 % saving and the accuracy next to it. Writes data/study/stacked_savings.csv.

    python scripts/make_stacked_savings.py path/to/networks

"Stacked" means two savings on top of each other: first prune the network, then map it well.
The starting point (100 %) is the dense network placed with the simple rule.

    path/to/networks   chb07.npz ... chb24.npz, saved by notebook 14
    mapping code       scripts/notebook15.py, copied from notebook 15 without changes
    input              from outside the chip, one event per channel at every time step
    patients           the 17 that were not used for tuning, 3 training seeds each

One row per network. A patient's value is the mean over the 3 seeds, and the headline is the median
over the patients, exactly as in notebook 15. All energies are modelled, not measured on a chip.

A pruned network also fires less, which saves energy with any mapping. To show how much of the saving
is due to that, every network is mapped a second time with the firing rates of its dense parent
(the two "dense_firing" columns).

Takes about 8 minutes on 2 cores.
"""
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parents[1]
STUDY = ROOT / "data" / "study"
PATIENTS = [f"chb{i:02d}" for i in range(7, 25) if i != 21]
SEEDS = [42, 43, 44]
LEVELS = [0.0, 0.75, 0.9, 0.95]
ENOUGH_SEIZURE_WINDOWS = 5          # same limit as notebook 14: below this, an AUC is mostly noise


def map_network(nb, net, seed):
    """Cost of the simple rule and of the hop-aware loop (best of its three starts), as in notebook 15."""
    starts = []
    for partition in (nb.p_layer, nb.p_greedy, nb.p_khyper):
        part = partition(net, seed)
        starts.append((part, nb.l_anneal(net, part, seed)))
    loops = [nb.score(net, *nb.hop_loop(net, part, pos, seed)) for part, pos in starts]
    return nb.score(net, *starts[0]), min(loops, key=lambda cost: cost[0])


def map_patient(patient):
    import notebook15 as nb

    saved = nb.load(patient)
    meta = json.loads(str(saved["meta"]))
    rows = []
    for seed in SEEDS:
        dense = nb.index(meta, seed, 0.0)
        for level in LEVELS:
            i = nb.index(meta, seed, level)
            simple, loop = map_network(nb, nb.build(saved, i, "step"), seed)

            busy = dict(saved, rates=saved["rates"].copy())
            busy["rates"][i] = saved["rates"][dense]
            simple_busy, loop_busy = map_network(nb, nb.build(busy, i, "step"), seed)

            rows.append(dict(
                patient=patient, seed=seed, sparsity=level,
                energy_simple_rule=simple[0], energy_hop_loop=loop[0],
                energy_simple_rule_dense_firing=simple_busy[0], energy_hop_loop_dense_firing=loop_busy[0],
                messages_simple_rule=simple[3], messages_hop_loop=loop[3],
                hidden_firing_rate=meta[i]["hidden_rate"],
                test_auc=meta[i]["test_auc"], test_seizure_windows=meta[i]["test_pos"],
            ))
    return rows


def summarise(table):
    """The numbers that the app shows. Same steps as notebook 15: ratio, mean over seeds, median over patients."""
    dense = table[table.sparsity == 0].set_index(["patient", "seed"])
    parent = pd.MultiIndex.from_frame(table[["patient", "seed"]])
    start = dense.energy_simple_rule.loc[parent].to_numpy()
    table = table.assign(
        after_pruning=table.energy_simple_rule / start * 100,
        after_both=table.energy_hop_loop / start * 100,
        after_both_dense_firing=table.energy_hop_loop_dense_firing / start * 100,
        firing=table.hidden_firing_rate / dense.hidden_firing_rate.loc[parent].to_numpy() * 100,
    )
    enough = table[table.test_seizure_windows >= ENOUGH_SEIZURE_WINDOWS]
    rows = []
    for level, group in table.groupby("sparsity"):
        by_patient = group.groupby("patient")[
            ["after_pruning", "after_both", "after_both_dense_firing", "firing"]].mean()
        auc = enough[enough.sparsity == level].groupby("patient").test_auc.mean()
        saving = 100 - by_patient.after_both
        rows.append(dict(sparsity=level, left_after_pruning=by_patient.after_pruning.median(),
                         left_after_both=by_patient.after_both.median(), saving=saving.median(),
                         lowest_saving=saving.min(), highest_saving=saving.max(),
                         saving_with_dense_firing=100 - by_patient.after_both_dense_firing.median(),
                         firing_left=by_patient.firing.median(),
                         mean_test_auc=auc.mean(), patients_in_auc=len(auc)))
    return pd.DataFrame(rows)


def compare_with_study(table):
    """The same networks are in the study's own results file. The energies must match."""
    runs = pd.read_csv(STUDY / "benchmark_runs.csv")
    runs = runs[(runs.kind == "mapper") & (runs.input == "step")]
    runs = runs.pivot_table(index=["patient", "seed", "sparsity"], columns="method", values="energy")
    mine = table.set_index(["patient", "seed", "sparsity"])
    for column, method in (("energy_simple_rule", "simple rule"), ("energy_hop_loop", "hop-aware loop")):
        difference = (mine[column] / runs.loc[mine.index, method] - 1).abs().max()
        print(f"largest difference from benchmark_runs.csv, {method}: {difference * 100:.6f} %")


def main(folder):
    os.environ["HOPWISE_NETWORKS"] = str(folder)
    missing = [p for p in PATIENTS if not (Path(folder) / f"{p}.npz").exists()]
    if missing:
        sys.exit(f"Not found in {folder}: {', '.join(missing)}")
    rows = []
    with mp.get_context("spawn").Pool(os.cpu_count()) as pool:
        for done, result in enumerate(pool.imap(map_patient, PATIENTS), 1):
            rows += result
            print(f"[{done}/{len(PATIENTS)}] {result[0]['patient']}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(STUDY / "stacked_savings.csv", index=False, float_format="%.10g")
    print(summarise(table).round(4).T.to_string(header=False))
    compare_with_study(table)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
