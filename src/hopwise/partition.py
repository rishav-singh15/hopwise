"""Partitioning: which neurons share a core.

From notebook 15, cell 3. What changed: the core size is an argument, and Mt-KaHyPar runs in its own
process, with a safe scale for very large and very small rates. Its layout-aware mode is left out,
because it crashed in 6 of about 1,000 calls in the study and is very slow on large grids. Its results
are on the Evidence page.
"""
from __future__ import annotations

import io
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np

from .cost import Problem

WORKER = Path(__file__).with_name("kahypar_worker.py")


def layer_aware(problem: Problem) -> np.ndarray:
    """The simple rule. Each layer fills whole cores by itself. What is left over shares cores, largest first."""
    cap = problem.cap
    full, rest, start = [], [], 0
    for n in problem.sizes:
        ids = list(range(start, start + n))
        start += n
        q = n // cap
        full += [ids[i * cap:(i + 1) * cap] for i in range(q)]
        if ids[q * cap:]:
            rest.append(ids[q * cap:])
    shared = []
    for block in sorted(rest, key=len, reverse=True):
        for core in shared:
            if len(core) + len(block) <= cap:
                core += block
                break
        else:
            shared.append(list(block))
    part = np.zeros(problem.n, np.int64)
    for p, core in enumerate(sorted(full + shared, key=min)):
        part[core] = p
    return part


def in_order(problem: Problem) -> np.ndarray:
    """Fill cores in neuron order. Used only when the chosen grid is too small for the simple rule."""
    return np.arange(problem.n, dtype=np.int64) // problem.cap


def greedy(problem: Problem) -> np.ndarray:
    """Greedy overlap: grow each core with the neuron that shares most senders with it."""
    inbound = {v: set() for v in range(problem.n)}
    for e, (_, receivers, _) in enumerate(problem.greedy_edges):
        for v in receivers:
            inbound[int(v)].add(e)
    left = set(range(problem.n))
    part = np.zeros(problem.n, np.int64)
    p = 0
    while left:
        v = max(left, key=lambda i: problem.rate[i])
        left.remove(v)
        core = [v]
        seen = set(inbound[v])
        while len(core) < problem.cap and left:
            v = max(left, key=lambda i: len(inbound[i] & seen))
            left.remove(v)
            core.append(v)
            seen |= inbound[v]
        part[core] = p
        p += 1
    return part


def renumber(part) -> np.ndarray:
    """Number the cores by their first neuron, so that no method gets a lucky core order."""
    first = {}
    for c in part:
        first.setdefault(int(c), len(first))
    return np.array([first[int(c)] for c in part], np.int64)


class MethodFailed(RuntimeError):
    """An optional method did not finish. Hopwise goes on without it."""


def hypergraph(problem: Problem, seed: int, timeout: float = 60.0) -> np.ndarray:
    """Mt-KaHyPar on the hypergraph: as few messages between cores as possible.

    It runs in a fresh Python process, so a crash in there cannot take Hopwise down. We start that
    process ourselves instead of using multiprocessing "spawn", because spawn would run the
    Streamlit page script a second time inside the new process.
    """
    request = io.BytesIO()
    np.savez(request, n=problem.n, k=problem.k, cap=problem.cap, seed=seed,
             src=problem.src, w=problem.w, ptr=problem.ptr, pins=problem.pins)
    try:
        reply = subprocess.run([sys.executable, "-P", str(WORKER)], input=request.getvalue(),
                               capture_output=True, timeout=max(timeout, 1.0))
    except subprocess.TimeoutExpired:
        raise MethodFailed(f"Mt-KaHyPar did not finish within {timeout:.0f} s.") from None
    if reply.returncode != 0:
        if b"No module named 'mtkahypar'" in reply.stderr:
            raise MethodFailed("Mt-KaHyPar is not installed on this computer.")
        logging.getLogger(__name__).warning("Mt-KaHyPar: %s", reply.stderr.decode(errors="replace")[-2000:])
        raise MethodFailed("Mt-KaHyPar stopped with an error.")
    part = renumber(np.load(io.BytesIO(reply.stdout), allow_pickle=False))
    if len(part) != problem.n or np.bincount(part).max() > problem.cap:
        raise MethodFailed("Mt-KaHyPar put too many neurons on one core.")
    return part
