"""The cost model. A fast scorer for the search, and a plain one that checks it.

A message that travels d hops costs d * (e_router + e_link) + e_router. Time works the same way.
The energy and latency are modelled, not measured on a chip.

From notebook 15, cell 2. What changed: the input port and the cost constants are arguments,
the grid may have any width and height, and the compiled functions let other threads run (nogil).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from .model import Chip, HopwiseError, Network


def fast(function):
    """Compile with numba, and keep the compiled code on disk if that is possible."""
    try:
        return njit(nogil=True, cache=True)(function)
    except RuntimeError:                   # no folder to write to
        return njit(nogil=True)(function)


class Cost(NamedTuple):
    energy: float       # pJ per time step
    latency: float      # ns, average over all messages
    elp: float
    messages: float     # per time step
    mean_hops: float


class Problem:
    """A network, a chip and an input mode, turned into the flat arrays that the fast code reads.

    This is `Net` in notebook 15. Message e starts at neuron src[e] (-1 = outside the chip), is sent
    w[e] times per step, and goes to the neurons pins[ptr[e]:ptr[e + 1]]. Neurons that stay outside
    are left out, so neuron 0 here is the first one that needs a core.
    """

    def __init__(self, net: Network, chip: Chip, input_mode: str = "step"):
        if input_mode not in net.input_modes():
            raise HopwiseError(
                "This network has no input-change data, so input cannot be sent on change."
                if input_mode == "change" else
                "This network does not say which neurons are inputs, so all of them must sit on the chip.")
        self.net, self.chip, self.input_mode = net, chip, input_mode
        self.offset = 0 if input_mode == "chip" else net.inputs
        self.n = net.neurons - self.offset
        self.cap = chip.neurons_per_core
        self.k = math.ceil(self.n / self.cap)                  # the fewest cores that can hold the network
        self.rate = np.asarray(net.rates[self.offset:], float)
        self.sizes = list(net.layers)
        if self.offset:                                        # drop the input layer
            self.sizes = self.sizes[1:]
        self.edges = self._edges(input_mode)
        # the greedy method always sees the plain input neurons, as in notebook 15
        self.greedy_edges = self._edges("step") if input_mode == "change" else self.edges

        lengths = [len(d) for _, d, _ in self.edges]
        self.src = np.array([s for s, _, _ in self.edges], np.int64)
        self.w = np.array([w for _, _, w in self.edges], float)
        self.ptr = np.cumsum([0] + lengths).astype(np.int64)
        self.pins = np.concatenate([d for _, d, _ in self.edges]) if self.edges else np.empty(0, np.int32)

        # the same list from the other side: which messages reach neuron v
        self.iptr = np.concatenate([[0], np.cumsum(np.bincount(self.pins, minlength=self.n))]).astype(np.int64)
        self.inc = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)[np.argsort(self.pins, kind="stable")]
        self.out = np.full(self.n, -1, np.int64)               # the message that neuron v sends
        for e, s in enumerate(self.src):
            if s >= 0:
                self.out[s] = e
        self.grid = chip.grid
        self.port = chip.port

    def _edges(self, input_mode):
        edges = []
        for sender, receivers, rate in self.net.messages(input_mode):
            if rate > 0 and len(receivers):
                source = -1 if sender is None else sender - self.offset
                edges.append((source, np.asarray(receivers, np.int32) - np.int32(self.offset), rate))
        return edges

    def choose_grid(self, cores: int):
        """Fix the grid. Automatic = the smallest square with a side of 2, 4, 8, ... that holds the cores."""
        if self.chip.grid is None:
            side = 2 ** max(1, math.ceil(math.log2(math.sqrt(max(cores, self.k)))))
            self.grid = (side, side)
        width, height = self.grid
        if width * height < self.k:
            raise HopwiseError(f"This network needs at least {self.k} cores. "
                               f"A {width} x {height} grid has {width * height}.")
        if not (0 <= self.port[0] < width and 0 <= self.port[1] < height):
            raise HopwiseError(f"The input port ({self.port[0]}, {self.port[1]}) is outside "
                               f"the {width} x {height} grid.")


@fast
def _hops_and_messages(part, x, y, px, py, src, w, ptr, pins, k):
    hops = 0.0
    messages = 0.0
    seen = np.full(k, -1, np.int64)
    for e in range(len(w)):
        a = part[src[e]] if src[e] >= 0 else -1
        ax, ay = (x[a], y[a]) if a >= 0 else (px, py)          # outside input enters at the port
        for q in range(ptr[e], ptr[e + 1]):
            c = part[pins[q]]
            if c != a and seen[c] != e:                        # one message per core, not per connection
                seen[c] = e
                messages += w[e]
                hops += w[e] * (abs(ax - x[c]) + abs(ay - y[c]))
    return hops, messages


def score(problem: Problem, part, pos) -> Cost:
    """Cost of a mapping: part[neuron] = core, pos[core] = (x, y)."""
    c = problem.chip
    hops, messages = _hops_and_messages(part, pos[:, 0], pos[:, 1], *problem.port,
                                        problem.src, problem.w, problem.ptr, problem.pins, len(pos))
    energy = hops * (c.e_router + c.e_link) + messages * c.e_router
    latency = (hops * (c.l_router + c.l_link) + messages * c.l_router) / messages if messages else 0.0
    return Cost(energy, latency, energy * latency, messages, hops / messages if messages else 0.0)


@fast
def _traffic(part, src, w, ptr, pins, k):
    S = np.zeros((k + 1, k + 1))                               # row k = the input port
    seen = np.full(k, -1, np.int64)
    for e in range(len(w)):
        a = part[src[e]] if src[e] >= 0 else k
        for q in range(ptr[e], ptr[e + 1]):
            c = part[pins[q]]
            if c != a and seen[c] != e:
                seen[c] = e
                S[a, c] += w[e]
                S[c, a] += w[e]
    return S


def traffic(problem: Problem, part) -> np.ndarray:
    """Messages per step between every two cores, both directions together. The last row is the input port."""
    return _traffic(part, problem.src, problem.w, problem.ptr, problem.pins, int(part.max()) + 1)


@fast
def _sent(part, src, w, ptr, pins, k):
    S = np.zeros((k + 1, k))
    seen = np.full(k, -1, np.int64)
    for e in range(len(w)):
        a = part[src[e]] if src[e] >= 0 else k
        for q in range(ptr[e], ptr[e + 1]):
            c = part[pins[q]]
            if c != a and seen[c] != e:
                seen[c] = e
                S[a, c] += w[e]
    return S


def sent(problem: Problem, core_of) -> np.ndarray:
    """Messages per step from every core (row) to every core (column), for pictures and tables.

    core_of is numbered like the network. The last row is the input port.
    """
    part = np.asarray(core_of)[problem.offset:]
    return _sent(part, problem.src, problem.w, problem.ptr, problem.pins, int(part.max()) + 1)


def plain_score(net: Network, chip: Chip, input_mode: str, core_of, position) -> Cost:
    """The same cost, written the plain way. It shares no code with the fast version."""
    energy = time = messages = total_hops = 0.0
    for sender, receivers, rate in net.messages(input_mode):
        home = None if sender is None else int(core_of[sender])
        x, y = chip.port if sender is None else position[home]
        for core in {int(core_of[r]) for r in receivers} - {home}:
            hops = abs(int(x) - int(position[core][0])) + abs(int(y) - int(position[core][1]))
            energy += rate * chip.message_energy(hops)
            time += rate * chip.message_latency(hops)
            total_hops += rate * hops
            messages += rate
    if not messages:
        return Cost(0.0, 0.0, 0.0, 0.0, 0.0)
    return Cost(energy, time / messages, energy * time / messages, messages, total_hops / messages)
