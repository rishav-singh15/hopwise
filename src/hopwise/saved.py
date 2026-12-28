"""Keep a finished run as JSON and load it again.

Only the mappings are trusted from the file. Loading recomputes every cost and repeats the checks,
so a saved file can never show a number that does not belong to its mapping.
"""
from __future__ import annotations

import json

import numpy as np

from .cost import Problem, score
from .model import Chip, Network, Result, Solution, Step
from .verify import check


def to_json(solution: Solution) -> str:
    def mapping(m):
        return {"core_of": m.core_of.tolist(), "position": m.position.tolist()}

    return json.dumps({
        "grid": solution.grid, "started_from": solution.started_from, "skipped": solution.skipped,
        "methods": {name: mapping(r) | {"seconds": round(r.seconds, 3),
                                        "steps": [{"stage": s.stage} | mapping(s) for s in r.steps]}
                    for name, r in solution.items()},
    }, separators=(",", ":")) + "\n"


def from_json(text: str, net: Network, chip: Chip, input_mode: str) -> Solution:
    file = json.loads(text)
    problem = Problem(net, chip, input_mode)
    solution = Solution(grid=tuple(file["grid"]), started_from=file["started_from"])
    solution.skipped = file["skipped"]

    def load(m):
        return np.array(m["core_of"], np.int64), np.array(m["position"], np.int64)

    for name, m in file["methods"].items():
        core_of, position = load(m)
        cost = score(problem, core_of[problem.offset:], position)
        check(net, chip, input_mode, solution.grid, core_of, position, cost[:4], name)
        steps = []
        for s in m["steps"]:
            part, pos = load(s)
            steps.append(Step(s["stage"], part, pos, score(problem, part[problem.offset:], pos).energy))
        solution[name] = Result(name, core_of, position, *cost, seconds=m["seconds"], steps=steps, verified=True)
    return solution
