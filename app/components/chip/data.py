"""What the chip view needs from a result: positions, layer numbers, connections (yes or no) and traffic. No weights."""
from __future__ import annotations

import base64

import numpy as np

import text
import theme
from hopwise.cost import Problem, score, sent
from hopwise.solve import LOOP, SIMPLE

MOST_CONNECTION_BYTES = 1_000_000       # above this, hovering shows no connections


def for_result(net, chip, input_mode, solution, run_id):
    """The simple rule first, then the start of the loop and every round."""
    problem = Problem(net, chip, input_mode)
    simple, loop = solution[SIMPLE], solution[LOOP]
    frames = [_frame(problem, text.CHIP["simple"], simple.core_of, simple.position)]
    for i, step in enumerate(loop.steps):
        if i == 0 and solution.started_from == SIMPLE:
            continue                    # the loop started from the frame that is already there
        label = text.CHIP["start"].format(method=text.START[solution.started_from]) if i == 0 else step.stage
        frames.append(_frame(problem, label, step.core_of, step.position))
    return _network(problem) | {"id": run_id, "grid": solution.grid, "frames": frames}


def for_game(net, chip, input_mode, solution, run_id):
    """The cores of the loop, row by row. The visitor moves them, then sees where the optimiser put them."""
    problem = Problem(net, chip, input_mode)
    loop = solution[LOOP]
    width = solution.grid[0]
    rows = np.array([(c % width, c // width) for c in range(loop.cores)])
    frames = [_frame(problem, "", loop.core_of, rows), _frame(problem, "", loop.core_of, loop.position)]
    return _network(problem) | {"id": run_id, "grid": solution.grid, "frames": frames, "mode": "game"}


def _network(problem):
    net, chip, offset = problem.net, problem.chip, problem.offset
    return {
        "mode": "map",
        "port": None if problem.input_mode == "chip" else chip.port,
        "perCore": chip.neurons_per_core,
        "cost": {"router": chip.e_router, "link": chip.e_link},
        "firstNeuron": offset,
        "layerOf": net.layer_of()[offset:].tolist(),
        "layers": layer_styles(net),
        "rates": [_short(r) for r in problem.rate],
        "connections": _connections(net, offset),
        "colors": {"paper": theme.PAPER, "board": theme.BOARD, "line": theme.LINE, "ink": theme.INK,
                   "muted": theme.MUTED, "blue": theme.BLUE, "load": theme.LOAD},
        "text": text.CHIP,
    }


def layer_styles(net):
    """Name, colour and shape of every layer. Inputs are hollow, the output layer is ink."""
    last = len(net.layers) - 1
    first_hidden = 1 if net.inputs else 0
    styles = []
    for i in range(last + 1):
        if i < first_hidden:
            styles.append({"name": text.layer_name(i, net), "color": theme.INK, "shape": "ring"})
        elif i == last and last > first_hidden:
            styles.append({"name": text.layer_name(i, net), "color": theme.INK, "shape": "circle"})
        else:
            n = i - first_hidden
            styles.append({"name": text.layer_name(i, net), "color": theme.LAYERS[n % len(theme.LAYERS)],
                           "shape": theme.SHAPES[n % len(theme.SHAPES)]})
    return styles


def _short(value):
    """Six digits are more than enough for a drawing, and keep the page light."""
    return float(f"{value:.6g}")


def _frame(problem, label, core_of, position):
    traffic = sent(problem, core_of)
    cores = len(position)
    links = [[-1 if a == cores else int(a), int(b), _short(traffic[a, b])]
             for a, b in zip(*np.nonzero(traffic))]
    links.sort(key=lambda link: -link[2])
    cost = score(problem, core_of[problem.offset:], position)
    return {"label": label, "coreOf": core_of[problem.offset:].tolist(), "position": position.tolist(),
            "links": links, "energy": cost.energy, "messages": cost.messages, "hops": cost.mean_hops}


def _connections(net, offset):
    """Who sends to whom as one bit per pair, layer by layer. None if that would be too much to send."""
    blocks, size, start = [], 0, 0
    for neurons in net.layers:
        senders = range(start, start + neurons)
        start += neurons
        if senders.start < offset:
            continue
        reached = [net.targets[i] for i in senders if len(net.targets[i])]
        low = min((int(t[0]) for t in reached), default=0)
        high = max((int(t[-1]) + 1 for t in reached), default=0)
        size += neurons * ((high - low + 7) // 8)
        if size > MOST_CONNECTION_BYTES:
            return None
        bits = np.zeros((neurons, high - low), bool)
        for row, i in enumerate(senders):
            bits[row, net.targets[i] - low] = True
        packed = base64.b64encode(np.packbits(bits, axis=1).tobytes()).decode()
        blocks.append({"from": senders.start - offset, "count": neurons, "low": low - offset, "width": high - low,
                       "bits": packed})
    return blocks


def for_show(net, chip, input_mode, solution, method, run_id):
    """One mapping without controls. Both mappings are sent, so that two pictures share one scale."""
    problem = Problem(net, chip, input_mode)
    frames = [_frame(problem, "", solution[m].core_of, solution[m].position) for m in (SIMPLE, LOOP)]
    return _network(problem) | {"id": run_id, "grid": solution.grid, "frames": frames, "mode": "show",
                                "first": 0 if method == SIMPLE else 1, "maxHeight": 350}
