"""Every headline number in app/text.py, recalculated from the tables in data/study.

The steps are written out here on purpose, without using app/study.py, so that a mistake there cannot hide.
"""
import pandas as pd
import pytest

import study
import text

from conftest import ROOT

STUDY = ROOT / "data" / "study"
N = text.NUMBERS
KEY = ["patient", "seed"]
LEVELS = [0.0, 0.75, 0.9, 0.95]


@pytest.fixture(scope="module")
def stacked():
    return pd.read_csv(STUDY / "stacked_savings.csv")


@pytest.fixture(scope="module")
def runs():
    table = pd.read_csv(STUDY / "benchmark_runs.csv")
    return table[table.kind == "mapper"]


@pytest.fixture(scope="module")
def answers():
    table = pd.read_csv(STUDY / "benchmark_answers.csv")
    return table.assign(q=table.comparison.str.split(" ").str[0]).set_index("q")


def energy_left(stacked, column, sparsity=0.9):
    """Percent of the dense network with the simple rule: mean over seeds, one value per patient."""
    dense = stacked[stacked.sparsity == 0].set_index(KEY).energy_simple_rule
    here = stacked[stacked.sparsity == sparsity].set_index(KEY)[column]
    return (here / dense * 100).groupby("patient").mean()


def test_win_1_pruning_and_mapping(stacked, runs):
    left = energy_left(stacked, "energy_hop_loop")
    assert len(left) == N["patients"] == 17
    assert round(100 - left.median()) == N["saving"] == 73
    assert (round(100 - left.max()), round(100 - left.min())) == (N["saving_low"], N["saving_high"]) == (65, 77)
    assert round(left.median()) == N["after_loop"]
    assert round(energy_left(stacked, "energy_simple_rule").median()) == N["after_pruning"]

    # sending on change comes from benchmark_runs.csv
    dense = stacked[stacked.sparsity == 0].set_index(KEY).energy_simple_rule
    change = runs[(runs.input == "change") & (runs.sparsity == 0.9) & (runs.method == "hop-aware loop")]
    left = (change.set_index(KEY).energy / dense * 100).groupby("patient").mean()
    assert round(left.median()) == N["after_change"]


def test_the_part_that_is_only_lower_firing(stacked):
    same_firing = energy_left(stacked, "energy_hop_loop_dense_firing")
    assert round(100 - same_firing.median()) == N["saving_same_firing"]
    rate = stacked.set_index([*KEY, "sparsity"]).hidden_firing_rate.unstack()
    fewer = (1 - rate[0.9] / rate[0.0]) * 100
    assert round(fewer.groupby("patient").mean().median()) == N["less_firing"]
    # "most of the first drop": with dense firing rates, pruning alone would save next to nothing
    first_drop = 100 - energy_left(stacked, "energy_simple_rule").median()
    without_firing = 100 - energy_left(stacked, "energy_simple_rule_dense_firing").median()
    assert without_firing < 0.1 * first_drop


def test_win_2_accuracy(stacked):
    enough = stacked[stacked.test_seizure_windows >= 5]
    auc = enough.groupby(["sparsity", "patient"]).test_auc.mean().groupby("sparsity").agg(["mean", "size"])
    assert f"{auc['mean'][0.9]:.3f}" == f"{N['auc_pruned']:.3f}" == "0.968"
    assert f"{auc['mean'][0.0]:.3f}" == f"{N['auc_dense']:.3f}" == "0.970"
    assert (auc["size"] == N["auc_patients"]).all()
    few = stacked[stacked.test_seizure_windows < 5].groupby("patient").test_seizure_windows.first()
    assert few.to_dict() == {"chb14": 2, "chb16": 2}                    # named on the Design page

    # the same numbers are in the accuracy table of notebook 14
    sweep = pd.read_csv(STUDY / "sweep_accuracy.csv")
    sweep = sweep[sweep.state != "pruned"].set_index([*KEY, "sparsity"]).test_auc
    assert (stacked.set_index([*KEY, "sparsity"]).test_auc - sweep).abs().max() < 1e-4


def test_stacked_savings_agrees_with_the_benchmark(stacked, runs):
    step = runs[runs.input == "step"].pivot_table(index=[*KEY, "sparsity"], columns="method", values="energy")
    mine = stacked.set_index([*KEY, "sparsity"])
    for column, method in (("energy_simple_rule", "simple rule"), ("energy_hop_loop", "hop-aware loop")):
        assert (mine[column] / step.loc[mine.index, method] - 1).abs().max() < 1e-8


def test_win_3_against_kahypar(answers):
    q2 = answers.loc["Q2"]
    assert (round(q2.energy_gain.min()), round(q2.energy_gain.max())) == (N["kahypar_low"], N["kahypar_high"]) == (8, 16)
    assert (q2.patients_better == N["kahypar_better"]).all() and (q2.patients == 17).all() and q2.beats.all()


def test_win_4_against_the_simple_rule(runs):
    step = runs[runs.input == "step"].set_index([*KEY, "sparsity"])
    gain = (1 - step[step.method == "hop-aware loop"].energy / step[step.method == "simple rule"].energy) * 100
    median = gain.groupby(["sparsity", "patient"]).mean().groupby("sparsity").median()
    assert [round(median[level]) for level in LEVELS] == [16, 23, 37, 59]
    assert [N[k] for k in ("simple_dense", "simple_75", "simple_90", "simple_95")] == [16, 23, 37, 59]


def test_win_5_distances_matter(answers):
    gain = answers.loc["Q5"].energy_gain
    assert (round(gain.min()), round(gain.max())) == (N["control_low"], N["control_high"]) == (7, 15)


def test_win_6_send_on_change(answers):
    gain = answers.loc["Q7"].energy_gain
    assert (round(gain.min()), round(gain.max())) == (N["change_low"], N["change_high"]) == (7, 20)


def test_input_messages_of_chb01():
    """16 messages per step in the dense network, about 2.2 when sent on change: 4 channels to 4 cores."""
    share = study.eeg_window()["all_windows"]
    assert N["input_before"] == 4 * 4
    assert round(4 * 4 * share, 1) == N["input_after"]


def test_win_7_older_networks():
    table = pd.read_csv(STUDY / "benchmark_14_networks.csv")
    energy = table.groupby(["task", "network", "seed", "method"]).energy.first().unstack()
    others = energy.drop(columns=["hop-aware loop", "loop without distances"]).min(axis=1)
    loop = energy["hop-aware loop"].groupby(["task", "network"]).mean()
    lower = loop < others.groupby(["task", "network"]).mean() * 0.9999
    assert (len(lower), lower.sum()) == (N["older"], N["older_better"]) == (14, 13)
    assert (~lower).sum() == N["older_tied"]
    assert lower["motor imagery"].all() and len(lower["motor imagery"]) == N["older_motor"]


def test_win_8_speed(runs):
    seconds = runs[(runs.input == "step") & (runs.method == "hop-aware loop")].seconds.median()
    assert round(seconds) == N["seconds"] == 3


def test_what_did_not_work(answers, runs):
    step = runs[runs.input == "step"].set_index([*KEY, "sparsity"])
    simple = step[step.method == "simple rule"].energy

    def gain(method, level):
        g = (1 - step[step.method == method].energy / simple) * 100
        return g.xs(level, level="sparsity").groupby("patient").mean().median()

    for level in (0.9, 0.95):                                           # "about a third"
        assert 0.28 < gain("greedy", level) / gain("KaHyPar hyper", level) < 0.40
    q1 = answers.loc["Q1"].set_index("sparsity")
    assert not q1.beats["dense"] and q1.p_energy["dense"] > 0.5         # "nothing measurable on dense networks"
    layout = runs[runs.method == "KaHyPar layout, best of 5"]
    assert layout.crashes.sum() == 6 and len(layout) * 5 + 6 == 1026    # "6 of about 1,000 calls"


def test_the_table_in_the_readme(answers):
    readme = (ROOT / "README.md").read_text("utf-8")
    rows = {"The simple rule": [N[k] for k in ("simple_dense", "simple_75", "simple_90", "simple_95")],
            "Mt-KaHyPar, best of 5 runs": [round(g) for g in answers.loc["Q2"].energy_gain],
            "The same loop without distances": [round(g) for g in answers.loc["Q5"].energy_gain]}
    for name, gains in rows.items():
        assert f"| {name} | {' | '.join(f'{g} %' for g in gains)} |" in readme, name


def test_steps_on_home():
    assert [round(v) for v in study.steps()] == [100, N["after_pruning"], N["after_loop"], N["after_change"]]


def test_default_example_is_the_median_patient(runs):
    step = runs[(runs.input == "step") & (runs.sparsity == 0.9)].set_index(KEY)
    gain = 1 - step[step.method == "hop-aware loop"].energy / step[step.method == "simple rule"].energy
    by_patient = gain.groupby("patient").mean()
    import engine
    assert (by_patient - by_patient.median()).abs().idxmin() == engine.examples()["seizure_90"].patient


@pytest.mark.parametrize("name", text.SOURCES)
def test_every_source_file_is_there(name):
    assert (STUDY / text.SOURCES[name][2]).exists()
