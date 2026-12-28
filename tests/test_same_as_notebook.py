"""The engine must give the same mappings as notebook 15, neuron by neuron and core by core.

scripts/notebook15.py is a word-for-word copy of the notebook. Here both run on the same networks.
The large ones take minutes, so they run only with: pytest -m study
"""
import numpy as np
import pytest

import notebook15 as nb
from hopwise import Chip, read_network
from hopwise import partition
from hopwise.cost import Problem, score
from hopwise.loop import hop_loop
from hopwise.place import place

from conftest import ROOT, random_network

OLDER = sorted((ROOT / "data" / "older_networks").glob("*.npz"))


def both(net, input_mode):
    """The same mapping problem, once for the notebook and once for the package."""
    mine = Problem(net, Chip(), input_mode)
    edges = [(-1 if s is None else s - mine.offset, np.asarray(d, np.int64) - mine.offset, w)
             for s, d, w in net.messages(input_mode)]
    theirs = nb.Net(mine.n, edges, mine.sizes, mine.rate)
    mine.choose_grid(mine.k)
    return mine, theirs


def compare(mine, theirs, seed, hypergraph):
    assert mine.grid == (theirs.g, theirs.g) and mine.k == theirs.k
    methods = [(partition.layer_aware, lambda n: nb.p_layer(n, seed)), (partition.greedy, lambda n: nb.p_greedy(n, seed))]
    if hypergraph:
        methods.append((lambda p: partition.hypergraph(p, seed), lambda n: nb.p_khyper(n, seed)))
    for my_method, their_method in methods:
        a, b = my_method(mine), their_method(theirs)
        assert (a == b).all()
        p, q = place(mine, a, seed), nb.l_anneal(theirs, b, seed)
        assert (p == q).all()
        assert score(mine, a, p)[:4] == nb.score(theirs, b, q)
        for use_distances in (True, False):
            a2, p2, _ = hop_loop(mine, a, p, seed, use_distances)
            b2, q2 = nb.hop_loop(theirs, b, q, seed, use_distances)
            assert (a2 == b2).all() and (p2 == q2).all()


def slow(name):
    return [pytest.mark.study] if name.startswith(("motor_L", "motor_M")) or name.endswith("dense") else []


@pytest.mark.parametrize("path", [pytest.param(p, id=p.stem, marks=slow(p.stem)) for p in OLDER])
@pytest.mark.parametrize("input_mode", ["chip", "step"])
def test_older_networks(path, input_mode):
    mine, theirs = both(read_network(path), input_mode)
    compare(mine, theirs, seed=42, hypergraph=mine.k > 1)


@pytest.mark.parametrize("name", [pytest.param(n, marks=slow(n)) for n in
                                  ("seizure_90", "seizure_95", "seizure_change", "seizure_dense")])
def test_examples(name):
    net = read_network(ROOT / "data" / "examples" / f"{name}.npz")
    for input_mode in net.input_modes():
        if input_mode != "change":            # the notebook builds that one in its own way, see the next test
            compare(*both(net, input_mode), seed=43, hypergraph=True)


def test_send_on_change():
    net = read_network(ROOT / "data" / "examples" / "seizure_change.npz")
    mine = Problem(net, Chip(), "change")
    mine.choose_grid(mine.k)
    offsets = np.cumsum([0] + nb.SIZES)
    saved = {"rates": net.rates[None]}
    for layer in range(5):
        mask = np.zeros((1, nb.SIZES[layer + 1], nb.SIZES[layer]), bool)
        for s in range(nb.SIZES[layer]):
            mask[0, net.targets[offsets[layer] + s] - offsets[layer + 1], s] = True
        saved[f"mask{layer}"] = mask
    theirs = nb.build(saved, 0, "change", (net.changes.first, net.changes.jumps))
    compare(mine, theirs, seed=42, hypergraph=True)


def test_random_networks():
    rng = np.random.default_rng(1)
    done = 0
    while done < 15:
        net = random_network(rng, recurrent=done % 2 == 1)
        problem = Problem(net, Chip(), "chip")
        if not problem.edges or partition.layer_aware(problem).max() + 1 != problem.k:
            continue          # the notebook only knows networks that send something and need no extra cores
        compare(*both(net, "chip"), seed=done, hypergraph=False)
        done += 1
