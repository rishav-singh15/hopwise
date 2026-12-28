"""The hop-aware loop.

    1. Move neurons between cores, using the real distances between the placed cores.
    2. Place the cores again.
    3. Repeat, and keep the best energy.

From notebook 15, cells 2 and 5. What changed: core size, port and cost constants are arguments,
the best mapping after every round is kept for the replay, and the loop can stop at a time limit.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .cost import Problem, fast, score
from .partition import renumber
from .place import anneal, place

STEPS, ROUNDS, HEAT = 200000, 4, 3.0        # chosen on patients chb01 to chb06, as in the study


@fast
def _move_neurons(part, dist, src, w, ptr, pins, iptr, inc, out, k, cap, steps, t0, t1, seed):
    """Move or swap neurons between cores. dist[a, b] = cost of one message from core a to core b, row k = input port."""
    np.random.seed(seed)
    n = len(part)
    part = part.copy()
    size = np.zeros(k, np.int64)
    cnt = np.zeros((len(w), k), np.int32)                      # cnt[e, c] = receivers of message e on core c
    for v in range(n):
        size[part[v]] += 1
    for e in range(len(w)):
        for q in range(ptr[e], ptr[e + 1]):
            cnt[e, part[pins[q]]] += 1

    def move(v, b):
        a = part[v]
        d = 0.0
        for q in range(iptr[v], iptr[v + 1]):                  # messages that v receives
            e = inc[q]
            s = part[src[e]] if src[e] >= 0 else k
            cnt[e, a] -= 1
            cnt[e, b] += 1
            if cnt[e, a] == 0 and a != s:
                d -= w[e] * dist[s, a]
            if cnt[e, b] == 1 and b != s:
                d += w[e] * dist[s, b]
        e = out[v]
        if e >= 0:                                             # the message that v sends
            z = 0.0
            for c in range(k):
                if cnt[e, c] > 0:
                    if c != a:
                        z -= dist[a, c]
                    if c != b:
                        z += dist[b, c]
            d += z * w[e]
        part[v] = b
        return d

    h = 0.0
    best_h = 0.0
    best = part.copy()
    for s in range(steps):
        v = np.random.randint(n)
        a = part[v]
        if np.random.random() < 0.85:                          # usually go where a connected neuron lives
            if out[v] >= 0 and (iptr[v] == iptr[v + 1] or np.random.random() < 0.5):
                e = out[v]
                b = part[pins[np.random.randint(ptr[e], ptr[e + 1])]]
            elif iptr[v] < iptr[v + 1]:
                e = inc[np.random.randint(iptr[v], iptr[v + 1])]
                if src[e] >= 0 and np.random.random() < 0.3:
                    b = part[src[e]]
                else:
                    b = part[pins[np.random.randint(ptr[e], ptr[e + 1])]]
            else:
                b = np.random.randint(k)
        else:
            b = np.random.randint(k)
        if b == a:
            continue
        u = -1
        if size[b] >= cap:                                     # the core is full, so swap with a neuron on it
            while True:
                u = np.random.randint(n)
                if part[u] == b:
                    break
        d = move(v, b)
        if u >= 0:
            d += move(u, a)
        T = t0 * (t1 / t0) ** (s / steps) if t0 > 0 else 0.0
        if d < 0 or (T > 0 and np.random.random() < math.exp(-d / T)):
            h += d
            if u < 0:
                size[a] -= 1
                size[b] += 1
            if h < best_h - 1e-12:
                best_h = h
                best[:] = part
        else:                                                  # undo
            if u >= 0:
                move(u, b)
            move(v, a)
    return best


def message_costs(problem: Problem, pos, use_distances: bool = True) -> np.ndarray:
    """Cost of one message between every two cores. The last row is the input port."""
    points = np.vstack([pos, [problem.port]])
    hops = np.abs(points[:, None] - points[None]).sum(-1).astype(float)
    c = problem.chip
    return hops * (c.e_router + c.e_link) + c.e_router if use_distances else np.ones_like(hops)


def hop_loop(problem: Problem, part, pos, seed: int, use_distances: bool = True, deadline: float | None = None,
             on_round=None):
    """Improve one mapping. Returns the best mapping and the best mapping after every round.

    use_distances=False is the control of the study: the same search, but it only counts messages.
    """
    c = problem.chip
    typical = float(np.mean(problem.w)) * (c.e_router + c.e_link if use_distances else 1.0) if len(problem.w) else 0.0
    best = (score(problem, part, pos).energy, part, pos)
    rounds = []
    last = 0.0
    for r in range(ROUNDS):
        began = time.monotonic()
        if deadline is not None and began + last > deadline:   # the next round would not finish in time
            break
        t = typical * HEAT * (1 - r / ROUNDS)
        costs = message_costs(problem, best[2], use_distances)
        part = _move_neurons(best[1], costs, problem.src, problem.w, problem.ptr, problem.pins, problem.iptr,
                             problem.inc, problem.out, len(costs) - 1, problem.cap, STEPS, t, t * 0.01, seed + r)
        if len(np.unique(part)) != len(best[2]):               # a core became empty
            part = renumber(part)
            pos = place(problem, part, seed + r)
        else:
            again = anneal(problem, part, best[2], seed + r, 0.3)
            better = score(problem, part, again).energy < score(problem, part, best[2]).energy
            pos = again if better else best[2]
        energy = score(problem, part, pos).energy
        if energy < best[0]:
            best = (energy, part, pos)
        rounds.append(best)
        last = time.monotonic() - began
        if on_round is not None:
            on_round(r + 1)
    return best[1], best[2], rounds
