from pathlib import Path

import numpy as np
import pytest

from hopwise import Network, read_network

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def pruned():
    """The default example: patient chb14, seed 44, 90 % pruned."""
    return read_network(ROOT / "data" / "examples" / "seizure_90.npz")


def random_network(rng, recurrent=False):
    """A small random network. Some neurons are silent and some have no connections."""
    layers = [int(n) for n in rng.integers(1, 40, rng.integers(2, 5))]
    keep = rng.choice([0.05, 0.3, 1.0])
    matrices = [rng.random((after, before)) < keep for before, after in zip(layers, layers[1:])]
    rates = rng.random(sum(layers)) * (rng.random(sum(layers)) > 0.2)
    net = Network.from_matrices(matrices, rates)
    if not recurrent:
        return net
    n, inputs = net.neurons, net.inputs
    targets = [np.flatnonzero(rng.random(n - inputs) < keep) + inputs for _ in range(n)]   # loops to itself allowed
    return Network(net.layers, tuple(targets), rates, inputs=inputs)
