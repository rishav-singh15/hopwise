"""Hopwise places a spiking neural network on a many-core chip so that its messages travel less.

    from hopwise import Chip, read_network, solve

    net = read_network("network.npz")
    results = solve(net, Chip(neurons_per_core=32))
    print(results["hop-aware loop"].energy)

Energy and latency come from a cost model. They are not measured on a chip.
"""
from .io import read_network
from .model import Chip, HopwiseError, InputChanges, Network, Result, Solution, Step
from .solve import METHODS, solve
from .verify import CheckFailed

__version__ = "1.0.0"
__all__ = ["Chip", "CheckFailed", "HopwiseError", "InputChanges", "METHODS", "Network", "Result",
           "Solution", "Step", "read_network", "solve"]
