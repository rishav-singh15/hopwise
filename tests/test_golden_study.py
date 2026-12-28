"""The two long golden tests, on the 17 test patients of the study.

    HOPWISE_NETWORKS=path/to/networks pytest -m study tests/test_golden_study.py

They need the networks saved by notebook 14 (chb07.npz ... chb24.npz) and take about 15 minutes on
2 cores. Run them by hand before a release. The last run is in docs/release_checks.md.
"""
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hopwise import Chip, Network, partition, solve
from hopwise.cost import Problem, score
from hopwise.place import place

from conftest import ROOT

NETWORKS = Path(os.environ.get("HOPWISE_NETWORKS", "networks"))
PATIENTS = [f"chb{i:02d}" for i in range(7, 25) if i != 21]
LEVELS = [0.0, 0.75, 0.9, 0.95]

pytestmark = [pytest.mark.study,
              pytest.mark.skipif(not (NETWORKS / "chb07.npz").exists(), reason="set HOPWISE_NETWORKS first")]


def best_of_five(net, chip, seed, first):
    """The strongest Mt-KaHyPar baseline of the study: five seeds, lowest energy kept."""
    problem = Problem(net, chip, "step")
    problem.choose_grid(problem.k)
    energies = [first]
    for s in range(seed + 1, seed + 5):
        part = partition.hypergraph(problem, s)
        energies.append(score(problem, part, place(problem, part, s)).energy)
    return min(energies)


def map_patient(patient):
    saved = np.load(NETWORKS / f"{patient}.npz", allow_pickle=False)
    arrays = {key: saved[key] for key in saved.files}
    rows = []
    for i, about in enumerate(json.loads(str(arrays["meta"]))):
        if about["sparsity"] not in LEVELS or about["state"] == "pruned":
            continue
        net = Network.from_matrices([arrays[f"mask{layer}"][i] for layer in range(5)], arrays["rates"][i])
        solution = solve(net, Chip(), "step", seed=about["seed"])
        energy = {method: result.energy for method, result in solution.items()}
        energy["best of 5"] = best_of_five(net, Chip(), about["seed"], energy["Mt-KaHyPar hypergraph"])
        rows.append({"patient": patient, "seed": about["seed"], "sparsity": about["sparsity"], **energy})
    return rows


@pytest.fixture(scope="module")
def energies():
    with mp.get_context("spawn").Pool(os.cpu_count()) as pool:
        rows = sum(pool.map(map_patient, PATIENTS, chunksize=1), [])
    return pd.DataFrame(rows).set_index(["patient", "seed", "sparsity"]).sort_index()


def median_gain(new, reference):
    """Percent less energy: mean over the 3 seeds, then median over the 17 patients, as in notebook 15."""
    by_patient = ((1 - new / reference) * 100).groupby(["sparsity", "patient"]).mean()
    better = (by_patient > 0).groupby("sparsity").sum()
    return by_patient.groupby("sparsity").median().round(1).tolist(), better.tolist()


def test_loop_against_the_simple_rule(energies):
    gain, better = median_gain(energies["hop-aware loop"], energies["simple rule"])
    print("\nless energy than the simple rule:", gain)
    assert gain == [15.8, 22.6, 36.8, 58.9]
    assert better == [17, 17, 17, 17]


def test_loop_against_the_best_of_five_kahypar_runs(energies):
    gain, better = median_gain(energies["hop-aware loop"], energies["best of 5"])
    print("\nless energy than Mt-KaHyPar, best of 5:", gain)
    assert gain == [16.5, 16.5, 13.0, 8.2]
    assert better == [17, 17, 17, 17]


def test_every_single_energy_matches_the_study(energies):
    runs = pd.read_csv(ROOT / "data" / "study" / "benchmark_runs.csv")
    runs = runs[(runs.kind == "mapper") & (runs.input == "step")]
    study = runs.pivot_table(index=["patient", "seed", "sparsity"], columns="method", values="energy")
    names = {"simple rule": "simple rule", "greedy": "greedy", "Mt-KaHyPar hypergraph": "KaHyPar hyper",
             "best of 5": "KaHyPar hyper, best of 5", "hop-aware loop": "hop-aware loop"}
    assert len(energies) == 17 * 3 * 4
    for mine, theirs in names.items():
        difference = (energies[mine] / study.loc[energies.index, theirs] - 1).abs().max()
        print(f"\n{mine}: largest difference {difference:.1e}")
        assert difference < 1e-9, mine
