"""The things Hopwise works with: a network, a chip, and the result of a mapping."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

INPUT_MODES = {
    "step": "from outside, every step",       # one event per channel at every time step
    "change": "from outside, on change",      # an event only when the level of a channel changes
    "chip": "on the chip",                    # input neurons sit on cores like all others
}


class HopwiseError(ValueError):
    """Something the user can fix. The message is written for them, so show it as it is."""


@dataclass(frozen=True, eq=False)
class InputChanges:
    """How the input channels move between levels. Needed only for "send on change".

    first[c, b]    how often channel c starts a recording window at level b, per step
    jumps[c, a, b] how often channel c goes from level a to level b, per step
    """

    first: np.ndarray
    jumps: np.ndarray


@dataclass(frozen=True, eq=False)
class Network:
    """A spiking neural network: who sends spikes to whom, and how often.

    Neurons are numbered layer by layer, inputs first. Weights are not kept, because the
    cost of a mapping depends only on the connections and the firing rates.
    """

    layers: tuple[int, ...]               # neurons per layer, inputs first
    targets: tuple[np.ndarray, ...]       # for every neuron, the neurons it sends to
    rates: np.ndarray                     # spikes per time step, one value per neuron
    inputs: int = 0                       # the first `inputs` neurons are inputs
    name: str = "network"
    changes: InputChanges | None = None
    rates_given: bool = True

    @classmethod
    def from_matrices(cls, matrices, rates=None, **more) -> Network:
        """Build a layered network from one (outputs, inputs) matrix per layer. Zero means no connection."""
        layers = (matrices[0].shape[1], *(m.shape[0] for m in matrices))
        first = np.cumsum((0, *layers))
        targets = [(np.flatnonzero(m[:, i]) + first[layer + 1]).astype(np.int32)
                   for layer, m in enumerate(matrices) for i in range(m.shape[1])]
        targets += [np.empty(0, np.int32)] * layers[-1]
        given = rates is not None
        rates = np.asarray(rates, float) if given else np.ones(sum(layers))
        return cls(layers, tuple(targets), rates, inputs=layers[0], rates_given=given, **more)

    @property
    def neurons(self) -> int:
        return len(self.targets)

    @property
    def connections(self) -> int:
        return sum(len(t) for t in self.targets)

    def layer_of(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.layers)), self.layers)

    def input_modes(self) -> list[str]:
        """The ways of counting input that this network supports."""
        if self.inputs == 0:
            return ["chip"]
        return ["step", "chip"] if self.changes is None else ["step", "change", "chip"]

    def messages(self, input_mode: str):
        """Every kind of message as (sender, receivers, times per step).

        The sender is None when the message comes from outside the chip.
        """
        outside = 0 if input_mode == "chip" else self.inputs
        if input_mode == "change":
            yield from self._messages_on_change()
        else:
            for i in range(outside):
                yield None, self.targets[i], float(self.rates[i])
        for i in range(outside, self.neurons):
            yield i, self.targets[i], float(self.rates[i])

    def _messages_on_change(self):
        first, jumps = self.changes.first, self.changes.jumps
        channels, levels = first.shape
        reach = [set(t.tolist()) for t in self.targets[:self.inputs]]
        for c in range(channels):
            for b in range(levels):
                new = reach[c * levels + b]
                yield None, sorted(new), float(first[c, b])
                for a in range(levels):
                    if a != b:         # cores that hold the old or the new level must be told
                        yield None, sorted(reach[c * levels + a] | new), float(jumps[c, a, b])

    def fingerprint(self) -> str:
        """The same for two networks only if a mapping would treat them the same way."""
        h = hashlib.sha256(repr((self.layers, self.inputs)).encode())
        h.update(np.asarray(self.rates, float).tobytes())
        h.update(np.array([len(t) for t in self.targets], np.int64).tobytes())
        for t in self.targets:
            h.update(np.asarray(t, np.int32).tobytes())
        if self.changes is not None:
            h.update(self.changes.first.tobytes() + self.changes.jumps.tobytes())
        return h.hexdigest()


@dataclass(frozen=True)
class Chip:
    """The chip: small cores on a grid, and what a message costs. The defaults are those of the study."""

    neurons_per_core: int = 32
    grid: tuple[int, int] | None = None   # width and height in cores, None = automatic
    port: tuple[int, int] = (0, 0)        # the core position where outside input enters
    e_router: float = 1.7                 # pJ
    e_link: float = 3.5                   # pJ
    l_router: float = 2.1                 # ns
    l_link: float = 5.3                   # ns

    def __post_init__(self):
        if self.neurons_per_core < 1:
            raise HopwiseError("A core must hold at least 1 neuron.")
        if self.grid is not None and min(self.grid) < 1:
            raise HopwiseError("The grid needs at least 1 core in each direction.")
        for cost in (self.e_router, self.e_link, self.l_router, self.l_link):
            if not (np.isfinite(cost) and cost >= 0):
                raise HopwiseError("Cost constants must be zero or more.")

    def message_energy(self, hops: float) -> float:
        """Energy in pJ of one message that travels this many hops."""
        return hops * (self.e_router + self.e_link) + self.e_router

    def message_latency(self, hops: float) -> float:
        """Time in ns of one message that travels this many hops."""
        return hops * (self.l_router + self.l_link) + self.l_router


@dataclass(frozen=True, eq=False)
class Step:
    """One frame of the replay."""

    stage: str
    core_of: np.ndarray
    position: np.ndarray
    energy: float


@dataclass(frozen=True, eq=False)
class Result:
    """What one method produced."""

    method: str
    core_of: np.ndarray                   # neuron -> core, -1 = input that stays outside the chip
    position: np.ndarray                  # core -> (x, y)
    energy: float                         # pJ per time step
    latency: float                        # ns, average over all messages
    elp: float                            # energy x latency
    messages: float                       # per time step
    mean_hops: float
    seconds: float
    steps: list[Step] = field(default_factory=list)
    verified: bool = False

    @property
    def cores(self) -> int:
        return len(self.position)


class Solution(dict):
    """The results by method name, plus what the user should know about the run."""

    def __init__(self, *args, grid=(0, 0), started_from="", **kwargs):
        super().__init__(*args, **kwargs)
        self.grid = grid                  # width and height that were used
        self.started_from = started_from  # which starting mapping led to the best loop result
        self.skipped: dict[str, str] = {} # method -> why it has no result
        self.stopped_early = False        # the time limit was reached
