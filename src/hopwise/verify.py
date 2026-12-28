"""The checks behind the "Checked" badge."""
from __future__ import annotations

import math

import numpy as np

from .cost import plain_score
from .model import Chip, Network


class CheckFailed(RuntimeError):
    """A mapping did not pass its checks, so it must not be shown."""


def problems(net: Network, chip: Chip, input_mode: str, grid, core_of, position, cost) -> list[str]:
    """Everything that is wrong with a mapping. An empty list means it passed.

    cost is the (energy, latency, elp, messages) reported by the fast scorer.
    """
    core_of, position = np.asarray(core_of), np.asarray(position)
    cores = len(position)
    outside = 0 if input_mode == "chip" else net.inputs
    placed = core_of[outside:]

    found = []
    if len(core_of) != net.neurons:
        return [f"{net.neurons} neurons were expected, but {len(core_of)} were placed."]
    if (core_of[:outside] != -1).any():
        found.append("An input that should stay outside sits on a core.")
    if ((placed < 0) | (placed >= cores)).any():
        return found + ["A neuron has no core."]
    fullest = int(np.bincount(placed, minlength=cores).max())
    if fullest > chip.neurons_per_core:
        found.append(f"A core holds {fullest} neurons, but the limit is {chip.neurons_per_core}.")
    if len({(int(x), int(y)) for x, y in position}) != cores:
        found.append("Two cores share a position.")
    if (position < 0).any() or (position[:, 0] >= grid[0]).any() or (position[:, 1] >= grid[1]).any():
        found.append("A core sits outside the grid.")
    if not found:
        plain = plain_score(net, chip, input_mode, core_of, position)
        names = ("energy", "latency", "ELP", "message count")
        for name, fast_value, plain_value in zip(names, cost, plain):
            if not math.isclose(fast_value, plain_value, rel_tol=1e-9):
                found.append(f"The two scorers disagree on the {name}: {fast_value} and {plain_value}.")
    return found


def check(net: Network, chip: Chip, input_mode: str, grid, core_of, position, cost, method: str = "mapping"):
    """Raise CheckFailed if anything is wrong."""
    found = problems(net, chip, input_mode, grid, core_of, position, cost)
    if found:
        raise CheckFailed(f"{method}: " + " ".join(found))
