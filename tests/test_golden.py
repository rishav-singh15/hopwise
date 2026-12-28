"""Golden tests: Hopwise must reproduce the numbers of the study.

These run on every push. The two long ones, on 17 patients, are in test_golden_study.py.
"""
import csv
import json

import pytest

from hopwise import Chip, read_network, solve

from conftest import ROOT

STUDY = ROOT / "data" / "study"
EXAMPLES = json.loads((ROOT / "data" / "examples" / "examples.json").read_text())
STUDY_NAME = {"simple rule": "simple rule", "greedy": "greedy", "Mt-KaHyPar hypergraph": "KaHyPar hyper",
              "hop-aware loop": "hop-aware loop"}


def test_messages_of_chb01():
    """chb01, seed 43, dense, input on the chip, simple rule. The value is from notebook 14."""
    net = read_network(ROOT / "tests" / "data" / "chb01_seed43_dense.npz")
    result = solve(net, Chip(), "chip", seed=42)["simple rule"]
    assert result.messages == pytest.approx(200.6628, abs=5e-5)


def test_energy_of_one_message_over_two_hops():
    assert Chip().message_energy(2) == pytest.approx(12.1)


def saved_energies(example, input_mode):
    """The rows of this network in the study's own results, by method."""
    if example["id"] == "motor_medium":
        rows = csv.DictReader(open(STUDY / "benchmark_14_networks.csv"))
        rows = [r for r in rows if r["network"] == "M_dense_s42" and int(r["seed"]) == example["seed"]]
    elif example["id"] == "seizure_tiny":
        rows = csv.DictReader(open(STUDY / "benchmark_14_networks.csv"))
        rows = [r for r in rows if r["network"] == "S_dense" and int(r["seed"]) == example["seed"]]
    else:
        rows = csv.DictReader(open(STUDY / "benchmark_runs.csv"))
        rows = [r for r in rows if r["kind"] == "mapper" and r["input"] == input_mode
                and r["patient"] == example["patient"] and int(r["seed"]) == example["seed"]
                and float(r["sparsity"]) == example["sparsity"]]
    return {r["method"]: float(r["energy"]) for r in rows}


@pytest.mark.parametrize("example, input_mode", [
    pytest.param(e, mode, id=f"{e['id']}-{mode}") for e in EXAMPLES for mode in e["study_inputs"]])
def test_examples_reproduce_their_rows_in_the_study(example, input_mode):
    net = read_network(ROOT / "data" / "examples" / f"{example['id']}.npz")
    solution = solve(net, Chip(), input_mode, seed=example["seed"])
    saved = saved_energies(example, input_mode)
    for method, result in solution.items():
        assert result.energy == pytest.approx(saved[STUDY_NAME[method]], rel=1e-9), method
