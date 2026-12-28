"""The engine keeps its promises on networks it has never seen."""
from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest

from hopwise import CheckFailed, Chip, HopwiseError, Network, solve
from hopwise import partition, verify
from hopwise.cost import Problem, plain_score, score
from hopwise.kahypar_worker import whole_numbers
from hopwise.loop import hop_loop
from hopwise.place import place, start_positions
from hopwise.solve import GREEDY, HYPERGRAPH, LOOP, METHODS, SIMPLE, STAGES

from conftest import random_network


def dense(*layers):
    return Network.from_matrices([np.ones((b, a)) for a, b in zip(layers, layers[1:])],
                                 np.linspace(0.1, 0.9, sum(layers)))


def test_fast_and_plain_scorer_agree_on_200_random_networks():
    rng = np.random.default_rng(0)
    for i in range(200):
        net = random_network(rng, recurrent=i % 3 == 0)
        width, height = (int(n) for n in rng.integers(1, 7, 2))
        cells = [(x, y) for x in range(width) for y in range(height)]
        chip = Chip(neurons_per_core=int(rng.integers(4, 64)), grid=(width, height),
                    port=(int(rng.integers(width)), int(rng.integers(height))),
                    e_router=rng.random(), e_link=rng.random(), l_router=rng.random(), l_link=rng.random())
        mode = ["step", "chip"][i % 2]
        problem = Problem(net, chip, mode)
        cores = int(rng.integers(1, len(cells) + 1))
        part = rng.integers(0, cores, problem.n)
        part[:1] = cores - 1                                    # the scorer reads the number of cores from the layout
        pos = np.array(cells)[rng.permutation(len(cells))[:cores]]
        core_of = np.concatenate([np.full(problem.offset, -1), part])
        assert np.allclose(score(problem, part, pos), plain_score(net, chip, mode, core_of, pos), rtol=1e-9)


@pytest.mark.parametrize("recurrent", [False, True])
def test_every_mapping_is_valid_and_the_loop_never_makes_it_worse(recurrent):
    rng = np.random.default_rng(2 + recurrent)
    for i in range(25):
        net = random_network(rng, recurrent)
        chip = Chip(neurons_per_core=int(rng.integers(5, 40)), port=(int(rng.integers(2)), int(rng.integers(2))))
        mode = ["step", "chip"][i % 2]
        solution = solve(net, chip, mode, seed=i, hypergraph_up_to=0)
        outside = net.inputs if mode == "step" else 0
        for result in solution.values():
            assert result.verified
            assert len(result.core_of) == net.neurons
            assert (result.core_of[:outside] == -1).all() and (result.core_of[outside:] >= 0).all()
            assert np.bincount(result.core_of[outside:]).max() <= chip.neurons_per_core
            assert len({tuple(p) for p in result.position.tolist()}) == result.cores
        starts = [r.energy for m, r in solution.items() if m != LOOP]
        assert solution[LOOP].energy <= min(starts) + 1e-9
        energies = [step.energy for step in solution[LOOP].steps]
        assert energies == sorted(energies, reverse=True)
        assert energies[-1] == pytest.approx(solution[LOOP].energy)


def test_same_seed_gives_the_same_result(pruned):
    a, b = (solve(pruned, Chip(), "step", seed=5) for _ in range(2))
    assert list(a) == list(b)
    for method in a:
        assert (a[method].core_of == b[method].core_of).all()
        assert (a[method].position == b[method].position).all()
        assert a[method].energy == b[method].energy


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_the_unit_of_the_rates_does_not_matter(pruned, unit):
    """Someone may give spike counts, or spikes per microsecond. No method may look worse because of that.

    Rounding can still change Mt-KaHyPar a little, about as much as another seed.
    """
    a, b = solve(pruned, seed=44), solve(replace(pruned, rates=pruned.rates * unit), seed=44)
    for method in METHODS:
        assert b[method].energy / unit == pytest.approx(a[method].energy, rel=0.05), method


def test_weights_for_kahypar():
    assert whole_numbers([0.5, 0.25, 0.00001], [3, 4, 5], 12) == [5000, 2500, 1]        # as in the study
    assert whole_numbers([4e-6, 2e-6], [3, 4], 12) == [10000, 5000]
    assert whole_numbers([4e8, 2e8], [3, 4], 12) == [10000, 5000]
    many = whole_numbers([1.0] * 4000, [4000] * 4000, 250)
    assert many[0] > 100 and sum(many) * 250 < 2**31


def test_one_core():
    solution = solve(dense(8, 20, 5), Chip(port=(1, 1)), "step")
    assert solution[LOOP].cores == 1
    assert solution[LOOP].position.tolist() == [[1, 1]]         # right at the input port
    assert solution[LOOP].mean_hops == 0
    assert HYPERGRAPH in solution.skipped


def test_silent_network():
    net = Network.from_matrices([np.ones((40, 40)), np.ones((40, 40))], np.zeros(120))
    solution = solve(net, Chip(), "step")
    assert all(r.energy == 0 and r.messages == 0 for r in solution.values())


def test_no_connections():
    net = Network.from_matrices([np.zeros((40, 40)), np.zeros((40, 40))])
    solution = solve(net, Chip(), "chip")
    assert all(r.energy == 0 and r.verified for r in solution.values())


def test_grid_that_is_exactly_full():
    """128 neurons, 4 cores of 32, a 2 x 2 grid: no free seat and no free tile."""
    solution = solve(dense(16, 64, 64), Chip(grid=(2, 2)), "step", seed=1)
    for result in solution.values():
        assert np.bincount(result.core_of[16:]).tolist() == [32] * 4
    assert solution[LOOP].energy <= solution[SIMPLE].energy


def test_wide_grid_and_port_on_the_right():
    solution = solve(dense(16, 90, 60), Chip(grid=(6, 1), port=(5, 0)), "step")
    assert solution.grid == (6, 1)
    assert (solution[LOOP].position[:, 1] == 0).all()


def test_small_grid_uses_neuron_order_instead_of_the_simple_rule():
    """Three layers of 20 need 3 cores with the simple rule, but 2 are enough to hold them."""
    net = dense(4, 20, 20, 20)
    assert solve(net, Chip(), "step")[SIMPLE].cores == 3
    assert solve(net, Chip(grid=(2, 1)), "step")[SIMPLE].cores == 2


def test_clear_messages_for_impossible_settings():
    net = dense(16, 100)
    with pytest.raises(HopwiseError, match="needs at least 4 cores. A 3 x 1 grid has 3"):
        solve(net, Chip(grid=(3, 1)))
    with pytest.raises(HopwiseError, match="outside the 2 x 2 grid"):
        solve(net, Chip(port=(5, 0)))
    with pytest.raises(HopwiseError, match="no input-change data"):
        solve(net, Chip(), "change")
    with pytest.raises(HopwiseError, match="zero or more"):
        Chip(e_link=-1)


def test_start_positions_cover_every_shape():
    net = dense(4, 200)
    for grid in [(1, 9), (3, 3), (5, 2), (4, 4), (8, 8)]:
        problem = Problem(net, Chip(grid=grid), "step")
        cells = start_positions(problem, grid[0] * grid[1])
        assert len({tuple(c) for c in cells.tolist()}) == grid[0] * grid[1]
        assert (cells < grid).all()


def test_the_loop_adds_up_its_changes_correctly():
    """Loops back to the sender and connections in both directions are the hard case."""
    rng = np.random.default_rng(9)
    for i in range(20):
        net = random_network(rng, recurrent=True)
        problem = Problem(net, Chip(neurons_per_core=6), "chip")
        part = partition.layer_aware(problem)
        problem.choose_grid(int(part.max()) + 1)
        pos = place(problem, part, i)
        *end, rounds = hop_loop(problem, part, pos, i)
        assert score(problem, *end).energy <= score(problem, part, pos).energy
        assert rounds[-1][0] == score(problem, *end).energy


def test_progress_names_the_real_stages(pruned):
    seen = []
    solve(pruned, on_progress=lambda stage, fraction: seen.append((stage, fraction)))
    assert list(dict.fromkeys(stage for stage, _ in seen)) == list(STAGES)
    fractions = [fraction for _, fraction in seen]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0


def test_time_limit_returns_the_best_mapping_so_far(pruned):
    solution = solve(pruned, time_limit=0.0, hypergraph_up_to=0)
    assert solution.stopped_early
    assert solution[LOOP].verified


def test_large_networks_skip_the_slow_methods(pruned):
    solution = solve(pruned, greedy_up_to=100, hypergraph_up_to=100)
    assert set(solution) == {SIMPLE, LOOP}
    assert set(solution.skipped) == {GREEDY, HYPERGRAPH}


def test_goes_on_without_kahypar(pruned, monkeypatch, tmp_path):
    crash = tmp_path / "crash.py"
    crash.write_text("import os; os.abort()")
    monkeypatch.setattr(partition, "WORKER", crash)
    solution = solve(pruned)
    assert HYPERGRAPH not in solution and "Not available" in solution.skipped[HYPERGRAPH]
    assert solution[LOOP].verified


def test_a_broken_mapping_is_never_returned(pruned, monkeypatch):
    chip, mode = Chip(), "step"
    result = solve(pruned, chip, mode)[LOOP]
    cost = (result.energy, result.latency, result.elp, result.messages)

    def wrong(core_of=result.core_of, position=result.position, cost=cost):
        return " ".join(verify.problems(pruned, chip, mode, (4, 4), core_of, position, cost))

    assert wrong() == ""
    assert "disagree on the energy" in wrong(cost=(result.energy * 1.001, *cost[1:]))
    crowded = result.core_of.copy()
    crowded[64:100] = 0
    assert "holds" in wrong(core_of=crowded)
    missing = result.core_of.copy()
    missing[70] = -1
    assert "no core" in wrong(core_of=missing)
    twice = result.position.copy()
    twice[0] = twice[1]
    assert "share a position" in wrong(position=twice)
    outside = result.position.copy()
    outside[0] = (9, 9)
    assert "outside the grid" in wrong(position=outside)

    # a bug in the fast scorer must stop everything
    module = import_module("hopwise.solve")
    real = module.score
    monkeypatch.setattr(module, "score", lambda *a: real(*a)._replace(energy=1.0))
    with pytest.raises(CheckFailed):
        module.solve(pruned, chip, mode, hypergraph_up_to=0)
