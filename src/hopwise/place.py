"""Placement: which grid position each core gets.

From notebook 15, cells 2 and 4: start along a Hilbert curve, then simulated annealing. What changed:
the grid may have any width and height, and the input port may be anywhere.
"""
from __future__ import annotations

import math

import numpy as np

from .cost import Problem, fast, traffic

BUDGET = 40000      # trial moves per annealing run, as in the study


@fast
def _change(S, pos, k, i, nx, ny, j, px, py):
    """Change in hops when core i moves to (nx, ny) and core j, if there is one, takes its old place."""
    ox, oy = pos[i, 0], pos[i, 1]
    d = S[k, i] * (abs(nx - px) + abs(ny - py) - abs(ox - px) - abs(oy - py))
    for q in range(k):
        if q != i and q != j:
            d += S[i, q] * (abs(nx - pos[q, 0]) + abs(ny - pos[q, 1]) - abs(ox - pos[q, 0]) - abs(oy - pos[q, 1]))
    if j >= 0:
        d += S[k, j] * (abs(ox - px) + abs(oy - py) - abs(nx - px) - abs(ny - py))
        for q in range(k):
            if q != i and q != j:
                d += S[j, q] * (abs(ox - pos[q, 0]) + abs(oy - pos[q, 1]) - abs(nx - pos[q, 0]) - abs(ny - pos[q, 1]))
    return d


@fast
def _anneal(S, start, width, height, px, py, steps, seed, heat):
    """Simulated annealing of core positions. Returns the best layout seen."""
    np.random.seed(seed)
    pos = start.copy()
    k = len(pos)
    at = np.full((width, height), -1, np.int64)
    for i in range(k):
        at[pos[i, 0], pos[i, 1]] = i

    # a few trial moves set the starting temperature
    t0 = 0.0
    worse = 0
    probe = min(100, steps // 10)
    for _ in range(probe):
        i = np.random.randint(k)
        nx = np.random.randint(width)
        ny = np.random.randint(height)
        if nx == pos[i, 0] and ny == pos[i, 1]:
            continue
        d = _change(S, pos, k, i, nx, ny, at[nx, ny], px, py)
        if d > 0:
            t0 += d
            worse += 1
    t0 = heat * (t0 / worse if worse else 1.0)
    steps -= probe

    h = 0.0
    best_h = 0.0
    best = pos.copy()
    for s in range(steps):
        i = np.random.randint(k)
        nx = np.random.randint(width)
        ny = np.random.randint(height)
        ox, oy = pos[i, 0], pos[i, 1]
        if nx == ox and ny == oy:
            continue
        j = at[nx, ny]
        d = _change(S, pos, k, i, nx, ny, j, px, py)
        T = t0 * 0.001 ** (s / steps)
        if d < 0 or (T > 0 and np.random.random() < math.exp(-d / T)):
            pos[i, 0] = nx
            pos[i, 1] = ny
            at[nx, ny] = i
            at[ox, oy] = j
            if j >= 0:
                pos[j, 0] = ox
                pos[j, 1] = oy
            h += d
            if h < best_h - 1e-12:
                best_h = h
                best[:] = pos
    return best


def hilbert(cores: int, side: int) -> list[tuple[int, int]]:
    """The first cells of a Hilbert curve on a square whose side is a power of two."""
    out = []
    for d in range(cores):
        t = d
        x = y = 0
        s = 1
        while s < side:
            rx = 1 & (t // 2)
            ry = 1 & (t ^ rx)
            if ry == 0:
                if rx == 1:
                    x = s - 1 - x
                    y = s - 1 - y
                x, y = y, x
            x += s * rx
            y += s * ry
            t //= 4
            s *= 2
        out.append((x, y))
    return out


def start_positions(problem: Problem, cores: int) -> np.ndarray:
    """Neighbouring cores along a Hilbert curve. On other shapes, cells outside the grid are skipped."""
    width, height = problem.grid
    side = 2 ** math.ceil(math.log2(max(width, height, 2)))
    cells = [c for c in hilbert(side * side, side) if c[0] < width and c[1] < height]
    return np.array(cells[:cores], np.int64)


def anneal(problem: Problem, part, start, seed: int, heat: float) -> np.ndarray:
    return _anneal(traffic(problem, part), start, *problem.grid, *problem.port, BUDGET, seed, heat)


def place(problem: Problem, part, seed: int) -> np.ndarray:
    """Give every core a position, starting from the Hilbert curve."""
    return anneal(problem, part, start_positions(problem, int(part.max()) + 1), seed, 1.0)
