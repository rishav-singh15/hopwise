"""One entry point: give it a network and a chip, get checked mappings back."""
from __future__ import annotations

import time

import numpy as np

from . import partition
from .cost import Problem, score
from .loop import ROUNDS, hop_loop
from .model import Chip, Network, Result, Solution, Step
from .place import place
from .verify import check

SIMPLE = "simple rule"
GREEDY = "greedy"
HYPERGRAPH = "Mt-KaHyPar hypergraph"
LOOP = "hop-aware loop"
METHODS = (SIMPLE, GREEDY, HYPERGRAPH, LOOP)

# what the progress bar shows
STAGES = ("Simple rule", "Greedy", "Hypergraph", "Improving with distances", "Checking")


def solve(net: Network, chip: Chip = Chip(), input_mode: str = "step", seed: int = 0, on_progress=None,
          time_limit: float = 60.0, greedy_up_to: int = 1100, hypergraph_up_to: int = 600) -> Solution:
    """Map a network with every method. Returns the results by method name.

    on_progress(stage, fraction)    called as the work goes on, stage is one of STAGES
    time_limit                      seconds, after that the best mapping so far is returned
    greedy_up_to, hypergraph_up_to  these two are skipped when more neurons than this need a core

    Every mapping is scored a second time by a plain scorer. If the two disagree, or if a mapping
    breaks a rule of the chip, this raises CheckFailed and returns nothing.
    """
    tell = on_progress or (lambda stage, fraction: None)
    began = time.monotonic()
    deadline = began + time_limit
    problem = Problem(net, chip, input_mode)

    tell(STAGES[0], 0.0)
    simple = partition.layer_aware(problem)
    problem.choose_grid(int(simple.max()) + 1)
    if int(simple.max()) >= problem.grid[0] * problem.grid[1]:
        simple = partition.in_order(problem)
    solution = Solution(grid=problem.grid)
    mappings, seconds = {}, {}

    def add(method, part, started):
        mappings[method] = (part, place(problem, part, seed))
        seconds[method] = time.monotonic() - started

    add(SIMPLE, simple, began)

    tell(STAGES[1], 0.05)
    if problem.n > greedy_up_to:
        solution.skipped[GREEDY] = f"Skipped above {greedy_up_to:,} neurons, because it gets slow."
    else:
        started = time.monotonic()
        add(GREEDY, partition.greedy(problem), started)

    tell(STAGES[2], 0.15)
    if problem.k == 1 or not problem.edges:
        solution.skipped[HYPERGRAPH] = "Not needed, because there is nothing to split."
    elif problem.n > hypergraph_up_to:
        solution.skipped[HYPERGRAPH] = f"Skipped above {hypergraph_up_to:,} neurons, because it gets slow."
    else:
        started = time.monotonic()
        try:
            add(HYPERGRAPH, partition.hypergraph(problem, seed, (deadline - started) / 2), started)
        except partition.MethodFailed as why:
            solution.skipped[HYPERGRAPH] = f"Not available. {why}"

    # the loop starts from every mapping so far and keeps the best end result
    started = time.monotonic()
    best = None
    for number, (method, (part, pos)) in enumerate(list(mappings.items())):
        def on_round(r, number=number):
            tell(STAGES[3], 0.3 + 0.6 * (number + r / ROUNDS) / len(seconds))

        on_round(0)
        *end, rounds = hop_loop(problem, part, pos, seed, deadline=deadline, on_round=on_round)
        solution.stopped_early |= len(rounds) < ROUNDS
        energy = score(problem, *end).energy
        if best is None or energy < best[0]:
            best = (energy, end, rounds, method)
    _, mappings[LOOP], rounds, solution.started_from = best
    seconds[LOOP] = time.monotonic() - started + sum(seconds.values())      # its starting points count too

    tell(STAGES[4], 0.95)
    for method in METHODS:
        if method not in mappings:
            continue
        part, pos = mappings[method]
        cost = score(problem, part, pos)
        steps = []
        if method == LOOP:
            start = mappings[solution.started_from]
            frames = [(f"Start: {solution.started_from}", *start)]
            frames += [(f"Round {i}", p, q) for i, (_, p, q) in enumerate(rounds, 1)]
            for stage, p, q in frames:
                names = _core_names(part if len(q) == len(pos) else p, simple)
                steps.append(Step(stage, *_rename(problem, p, q, names), score(problem, p, q).energy))
        core_of, position = _rename(problem, part, pos, _core_names(part, simple))
        check(net, chip, input_mode, problem.grid, core_of, position, cost[:4], method)
        solution[method] = Result(method, core_of, position, *cost, seconds=seconds[method], steps=steps,
                                  verified=True)
    tell(STAGES[4], 1.0)
    return solution


def _core_names(part, like) -> np.ndarray:
    """New core numbers that match another mapping as well as possible: names[old number] = new number.

    Core 5 of the loop is then roughly core 5 of the simple rule, so the two can be compared by eye.
    Numbers do not change the cost.
    """
    cores, others = int(part.max()) + 1, int(like.max()) + 1
    shared = np.zeros((cores, max(cores, others)), np.int64)
    np.add.at(shared, (part, like), 1)
    names = np.full(cores, -1, np.int64)
    taken = set()
    for flat in np.argsort(-shared, axis=None, kind="stable"):
        core, name = divmod(int(flat), shared.shape[1])
        if names[core] < 0 and name not in taken:
            names[core] = name
            taken.add(name)
    return np.argsort(np.argsort(names))        # close the gaps if there are fewer cores


def _rename(problem, part, pos, names):
    """Apply the core numbers, and go from the numbering of the search to that of the network."""
    position = np.empty_like(pos)
    position[names] = pos
    outside = np.full(problem.offset, -1, np.int64)         # inputs that stay outside the chip
    return np.concatenate([outside, names[part]]), position


def warm_up():
    """Compile the fast functions once, so that the first real run does not have to wait for it."""
    ones = np.ones((40, 8))
    solve(Network.from_matrices([ones, np.ones((40, 40))]), Chip(), hypergraph_up_to=0)


def grid_of(net: Network, chip: Chip, input_mode: str) -> tuple[int, int]:
    """The grid that solve would use. Raises HopwiseError if the settings are impossible."""
    problem = Problem(net, chip, input_mode)
    problem.choose_grid(int(partition.layer_aware(problem).max()) + 1)
    return problem.grid
