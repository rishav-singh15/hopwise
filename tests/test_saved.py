"""Saved results load exactly as they were, and a file that was changed is refused."""
import json

import pytest

from hopwise import CheckFailed, Chip, read_network, solve
from hopwise.saved import from_json, to_json

from conftest import ROOT

DATA = ROOT / "data"
EXAMPLES = {e["id"]: e for e in json.loads((DATA / "examples" / "examples.json").read_text())}
FILES = sorted((DATA / "precomputed").glob("*.json"))


def test_round_trip(pruned):
    solution = solve(pruned, seed=3)
    again = from_json(to_json(solution), pruned, Chip(), "step")
    assert again.grid == solution.grid and again.started_from == solution.started_from
    for method, result in solution.items():
        assert again[method].energy == result.energy
        assert [s.energy for s in again[method].steps] == [s.energy for s in result.steps]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_a_live_run_gives_the_saved_result(path):
    name, input_mode = path.stem.rsplit("-", 1)
    net = read_network(DATA / "examples" / f"{name}.npz")
    saved = from_json(path.read_text(), net, Chip(), input_mode)
    live = solve(net, Chip(), input_mode, seed=EXAMPLES[name]["seed"])
    assert list(saved) == list(live)
    for method in live:
        assert saved[method].energy == live[method].energy
        assert (saved[method].core_of == live[method].core_of).all()


def test_every_example_has_a_saved_result_for_every_input():
    expected = {f"{name}-{mode}" for name in EXAMPLES
                for mode in read_network(DATA / "examples" / f"{name}.npz").input_modes()}
    assert {path.stem for path in FILES} == expected


def test_a_changed_file_is_refused(pruned):
    file = json.loads((DATA / "precomputed" / "seizure_90-step.json").read_text())
    file["methods"]["simple rule"]["core_of"][100] = file["methods"]["simple rule"]["core_of"][400]
    with pytest.raises(CheckFailed, match="A core holds"):
        from_json(json.dumps(file), pruned, Chip(), "step")
