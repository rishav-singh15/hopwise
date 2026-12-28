"""Files: good ones are read exactly, bad ones get a clear message."""
import io
import json
import pickle
import zipfile

import numpy as np
import pytest

from hopwise import Chip, HopwiseError, read_network, solve
from hopwise.io import EXPORT_SCRIPT, UnsafeFile, mapping_csv, mapping_json

from conftest import ROOT


def npz(**arrays):
    out = io.BytesIO()
    np.savez_compressed(out, **arrays)
    return out.getvalue()


def as_json(**content):
    return json.dumps(content).encode()


GOOD = dict(W0=np.ones((5, 3)), W1=np.eye(5)[:2], rates=np.arange(10) / 10)
LINKS = [{"source": 0, "targets": [2, 3], "rate": 0.4}, {"source": 2, "targets": [4], "rate": 0.1}]


def test_npz():
    net = read_network(npz(**GOOD), "my net.npz")
    assert net.name == "my net" and net.layers == (3, 5, 2) and net.inputs == 3 and net.rates_given
    assert net.targets[0].tolist() == [3, 4, 5, 6, 7]
    assert [net.targets[i].tolist() for i in range(3, 8)] == [[8], [9], [], [], []]
    assert net.input_modes() == ["step", "chip"]


def test_npz_without_rates_counts_all_neurons_equally():
    net = read_network(npz(W0=np.ones((5, 3))), "a.npz")
    assert not net.rates_given and (net.rates == 1).all()


def test_extra_arrays_are_ignored():
    assert read_network(npz(**GOOD, b0=np.ones(5), note=np.array("hello")), "a.npz").neurons == 10


def test_json():
    net = read_network(as_json(neurons=5, inputs=2, connections=LINKS), "a.json")
    assert net.layers == (2, 3) and net.inputs == 2
    assert net.targets[0].tolist() == [2, 3] and net.rates.tolist() == [0.4, 0, 0.1, 0, 0]


def test_json_without_inputs_sits_on_the_chip():
    net = read_network(as_json(neurons=5, connections=LINKS), "a.json")
    assert net.layers == (5,) and net.input_modes() == ["chip"]
    with pytest.raises(HopwiseError, match="which neurons are inputs"):
        solve(net, Chip(), "step")


def test_json_and_npz_give_the_same_mapping(pruned):
    connections = [{"source": i, "targets": t.tolist(), "rate": float(pruned.rates[i])}
                   for i, t in enumerate(pruned.targets) if len(t)]
    # neurons without targets send nothing, but the greedy method looks at their rate
    connections += [{"source": i, "targets": [], "rate": float(pruned.rates[i])}
                    for i, t in enumerate(pruned.targets) if not len(t)]
    same = read_network(as_json(neurons=pruned.neurons, layers=list(pruned.layers), inputs=64,
                                connections=connections), "a.json")
    assert same.fingerprint() == pruned.fingerprint()
    assert solve(same)["hop-aware loop"].energy == solve(pruned)["hop-aware loop"].energy


def broken(rates):
    return GOOD | {"rates": np.array(rates, float)}


BAD_FILES = [
    # name, bytes, part of the message
    ("a.npz", npz(W0=np.ones((64, 10)), W1=np.ones((5, 128))), "W1 expects 128 inputs, but W0 has 64 outputs."),
    ("a.npz", npz(W0=np.ones((10, 64)), W1=np.ones((64, 5))), "Save W.T instead"),
    ("a.npz", npz(W0=np.ones((5, 3)), W2=np.ones((5, 5))), "W2 is there, but W1 is missing."),
    ("a.npz", npz(weights=np.ones((5, 3))), "needs W0, W1"),
    ("a.npz", npz(W0=np.ones(5)), "shape (outputs, inputs)"),
    ("a.npz", npz(W0=np.ones((0, 3))), "W0 is empty"),
    ("a.npz", npz(W0=np.full((5, 3), np.nan)), "W0 holds NaN or infinity"),
    ("a.npz", npz(W0=np.array([["a", "b"]])), "ordinary numbers"),
    ("a.npz", npz(W0=np.ones((5, 3)) * 1j), "ordinary numbers"),
    ("a.npz", npz(**broken([0.1] * 9)), "rates has 9 values, but the network has 10 neurons"),
    ("a.npz", npz(**broken([0.1] * 4 + [np.nan] + [0.1] * 5)), "Rates must be zero or more. Neuron 4 has NaN."),
    ("a.npz", npz(**broken([0.1] * 9 + [-0.5])), "Neuron 9 has -0.5."),
    ("a.npz", npz(**broken([np.inf] + [0.1] * 9)), "Neuron 0 has infinity."),
    ("a.npz", npz(**broken([0.1] * 9 + [1e12])), "Neuron 9 has 1e+12, which is too many."),
    ("a.npz", npz(W0=np.ones((9000, 200))), "This network has 9,200 neurons. The online limit is 4,000."),
    ("a.npz", npz(**GOOD, change_first=np.ones((1, 3))), "both change_first and change_jumps"),
    ("a.npz", npz(**GOOD, change_first=-np.ones((1, 3)), change_jumps=np.ones((1, 3, 3))), "zero or more"),
    ("a.npz", npz(**GOOD, change_first=np.ones((1, 2)), change_jumps=np.ones((1, 2, 2))), "channels x levels"),
    ("a.npz", b"", "not a valid .npz"),
    ("a.npz", b"hello", "not a valid .npz"),
    ("a.npz", npz(**GOOD)[:-200], "not a valid .npz"),
    ("a.json", b"{", "not valid JSON. The problem is at line 1"),
    ("a.json", b"\xff\xfe", "not valid JSON"),
    ("a.json", b"[" * 200000, "not valid JSON"),
    ("a.json", b"[]", 'needs "neurons"'),
    ("a.json", as_json(neurons=5), '"connections"'),
    ("a.json", as_json(neurons="5", connections=[]), "whole number"),
    ("a.json", as_json(neurons=0, connections=[]), "at least 1 neuron"),
    ("a.json", as_json(neurons=9200, connections=[]), "The online limit is 4,000"),
    ("a.json", as_json(neurons=10 ** 30, connections=[]), "The online limit is 4,000"),
    ("a.json", as_json(neurons=5, inputs=5, connections=[]), '"inputs" must be between 0 and 4'),
    ("a.json", as_json(neurons=5, layers=[2, 2], connections=[]), "add up to 5"),
    ("a.json", as_json(neurons=5, layers=[2, 3], inputs=1, connections=[]), "first layer has 2 neurons"),
    ("a.json", as_json(neurons=5, connections=[{"source": 9, "targets": []}]), "neurons go from 0 to 4"),
    ("a.json", as_json(neurons=5, connections=[{"source": 1, "targets": [7]}]), "uses neuron 7"),
    ("a.json", as_json(neurons=5, connections=[{"source": 1, "targets": ["x"]}]), "whole number"),
    ("a.json", as_json(neurons=5, connections=[{"targets": [1]}]), 'needs "source"'),
    ("a.json", as_json(neurons=5, connections=[LINKS[0], LINKS[0]]), "Neuron 0 is a source twice"),
    ("a.json", as_json(neurons=5, inputs=2, connections=[{"source": 3, "targets": [0]}]), "is an input"),
    ("a.json", as_json(neurons=5, connections=[LINKS[0], {"source": 1, "targets": [2]}]), "Neuron 1 has none"),
    ("a.json", b'{"neurons": 3, "connections": [{"source": 1, "targets": [2], "rate": NaN}]}', "Neuron 1 has NaN."),
    ("a.json", as_json(neurons=3, connections=[{"source": 1, "targets": [2], "rate": "fast"}]), "must be a number"),
    ("a.json", as_json(neurons=3, connections=[{"source": 1, "targets": [2], "rate": 10 ** 400}]), "is damaged"),
    ("a.txt", b"", ".npz and .json files. This one ends in .txt"),
    ("network", b"", "This one ends in nothing"),
]


@pytest.mark.parametrize("name, data, message", BAD_FILES, ids=[m[:40] for _, _, m in BAD_FILES])
def test_bad_files_get_a_clear_message(name, data, message):
    with pytest.raises(HopwiseError) as error:
        read_network(data, name, max_neurons=4000, max_bytes=200_000_000)
    assert message in str(error.value)


class Harmful:
    def __reduce__(self):
        return exec, ("raise SystemExit('this code should never run')",)


@pytest.mark.parametrize("name", ["model.pt", "model.pkl", "MODEL.PTH", "a.ckpt"])
def test_files_that_can_run_code_are_refused(name):
    with pytest.raises(UnsafeFile, match="5-line script"):
        read_network(pickle.dumps(Harmful()), name)


def test_a_renamed_pickle_is_never_opened():
    with pytest.raises(HopwiseError):
        read_network(pickle.dumps(Harmful()), "model.npz")
    out = io.BytesIO()                                          # a .pt file is a zip with a pickle inside
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("model/data.pkl", pickle.dumps(Harmful()))
    with pytest.raises(HopwiseError, match="needs W0"):
        read_network(out.getvalue(), "model.npz")
    objects = np.empty((2, 2), object)
    objects[:] = Harmful()
    with pytest.raises(HopwiseError, match="Python objects"):
        read_network(npz(W0=objects), "model.npz")


def test_a_small_zip_that_expands_to_a_huge_file_is_not_unpacked():
    """100 kB that would unpack to more than 100 MB. Only the headers are read."""
    big = npz(W0=np.zeros((3000, 1000), np.float64), W1=np.zeros((9000, 3000), np.float32))
    assert len(big) < 200_000
    with pytest.raises(HopwiseError, match="unpacks to 132 MB. The online limit is 50 MB"):
        read_network(big, "a.npz", max_bytes=50_000_000)
    with pytest.raises(HopwiseError, match="13,000 neurons"):
        read_network(big, "a.npz", max_neurons=4000)


def test_a_header_that_lies_about_its_size():
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {"descr": "<f8", "fortran_order": False, "shape": (2000, 1000)})
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("W0.npy", header.getvalue() + b"\0" * 80)
    with pytest.raises(HopwiseError, match="damaged"):
        read_network(out.getvalue(), "a.npz")


def test_export_script_is_five_lines_and_valid():
    lines = EXPORT_SCRIPT.strip().splitlines()
    assert len(lines) == 5
    compile(EXPORT_SCRIPT, "export", "exec")
    assert EXPORT_SCRIPT in (ROOT / "docs" / "file_format.md").read_text("utf-8")


def test_mapping_files(pruned):
    solution = solve(pruned, Chip(), "step", seed=44)
    result = solution["hop-aware loop"]

    rows = mapping_csv(pruned, result).splitlines()
    assert rows[0] == "neuron,layer,core,x,y" and len(rows) == 1 + 353      # the 64 inputs stay outside
    neuron, layer, core, x, y = map(int, rows[1].split(","))
    assert neuron == 64 and layer == 1 and core == result.core_of[64]
    assert (x, y) == tuple(result.position[core])

    saved = json.loads(mapping_json(pruned, Chip(), "step", 44, solution, "hop-aware loop"))
    assert "not measured on a chip" in saved["note"]
    assert saved["cost"]["energy_pj_per_step"] == result.energy
    assert sorted(n for c in saved["cores"] for n in c["neurons"]) == list(range(64, 417))
    assert saved["chip"]["grid"] == [4, 4] and saved["seed"] == 44
