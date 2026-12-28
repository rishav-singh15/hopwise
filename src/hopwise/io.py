"""Reading networks and writing mappings.

Only .npz and .json are read. Both hold plain numbers, so opening them cannot run code.
Sizes are checked before anything is unpacked, because a small zip can expand to a huge file.
Nothing is written to disk here. The file format is described in docs/file_format.md.
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np

from .model import Chip, HopwiseError, InputChanges, Network, Result, Solution

CAN_RUN_CODE = (".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".joblib")
MOST_SPIKES = 1e9           # per neuron and time step. Anything above is a mistake in the file

EXPORT_SCRIPT = '''\
import numpy as np, torch
weights = torch.load("model.pt", map_location="cpu", weights_only=True)  # a saved state_dict
layers = [w.numpy() for w in weights.values() if w.ndim == 2]            # one matrix per layer
np.savez_compressed("network.npz", **{f"W{i}": w for i, w in enumerate(layers)})
# better still, add rates=... with the spikes per step of every neuron, inputs first
'''


class UnsafeFile(HopwiseError):
    """The file type can run code when opened. Show EXPORT_SCRIPT next to the message."""


def read_network(source, name: str = "", max_neurons: int | None = None, max_bytes: int | None = None) -> Network:
    """Read a network from a path, or from the bytes of an uploaded file (then give its name too).

    max_neurons and max_bytes (after unpacking) are the limits of the online app. There are none by default.
    """
    if not isinstance(source, (bytes, bytearray)):
        path = Path(source)
        name = name or path.name
    suffix = Path(name).suffix.lower()
    if suffix in CAN_RUN_CODE:
        raise UnsafeFile("These files can run code when opened, so Hopwise does not read them. "
                         "Here is a 5-line script to export a safe .npz.")
    if suffix not in (".npz", ".json"):
        raise HopwiseError(f"Hopwise reads .npz and .json files. This one ends in {suffix or 'nothing'}.")
    if not isinstance(source, (bytes, bytearray)):
        if not path.is_file():
            raise HopwiseError(f"There is no file called {path}.")
        source = path.read_bytes()
    read = _read_npz if suffix == ".npz" else _read_json
    try:
        return read(bytes(source), Path(name).stem, max_neurons, max_bytes)
    except HopwiseError:
        raise
    except Exception as error:                             # a damaged file can fail in many ways
        raise HopwiseError(f"This {suffix} file is damaged and cannot be read.") from error


def _check_size(neurons, max_neurons):
    if max_neurons is not None and neurons > max_neurons:
        raise HopwiseError(f"This network has {neurons:,} neurons. The online limit is {max_neurons:,}. "
                           "Run Hopwise on your computer for larger ones.")


def _check_bytes(size, max_bytes):
    if max_bytes is not None and size > max_bytes:
        raise HopwiseError(f"This file unpacks to {size / 1e6:,.0f} MB. The online limit is {max_bytes / 1e6:,.0f} MB. "
                           "Run Hopwise on your computer for larger ones.")


def _check_rates(rates):
    bad = np.flatnonzero(~((rates >= 0) & (rates <= MOST_SPIKES)))
    if len(bad):
        value = rates[bad[0]]
        if MOST_SPIKES < value < np.inf:
            raise HopwiseError(f"Rates are spikes per time step. Neuron {bad[0]} has {value:g}, which is too many.")
        value = "NaN" if np.isnan(value) else "infinity" if np.isinf(value) else f"{value:g}"
        raise HopwiseError(f"Rates must be zero or more. Neuron {bad[0]} has {value}.")


# ---------------------------------------------------------------- .npz

def _read_npz(data, name, max_neurons, max_bytes):
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise HopwiseError("This is not a valid .npz file. Save it with numpy.savez_compressed.") from None
    with archive:
        wanted = {}
        for item in archive.infolist():
            key = item.filename.removesuffix(".npy")
            if key != item.filename and re.fullmatch(r"W\d+|rates|change_first|change_jumps", key):
                wanted[key] = item                         # everything else in the file is ignored
        _check_bytes(sum(item.file_size for item in wanted.values()), max_bytes)
        shapes = {key: _shape(archive, key, item) for key, item in wanted.items()}
        matrices = _check_layers(shapes)
        neurons = shapes["W0"][1] + sum(shapes[key][0] for key in matrices)
        _check_size(neurons, max_neurons)
        arrays = {key: np.load(io.BytesIO(archive.read(item)), allow_pickle=False) for key, item in wanted.items()}

    for key in matrices:
        if not np.isfinite(arrays[key]).all():
            raise HopwiseError(f"{key} holds NaN or infinity. Weights must be ordinary numbers.")
    rates = arrays.get("rates")
    if rates is not None:
        if rates.shape != (neurons,):
            raise HopwiseError(f"rates has {rates.size:,} values, but the network has {neurons:,} neurons, "
                               "inputs included.")
        rates = rates.astype(float)
        _check_rates(rates)
    changes = _read_changes(arrays, shapes["W0"][1])
    return Network.from_matrices([arrays[key] for key in matrices], rates, name=name, changes=changes)


def _shape(archive, key, item):
    """Read only the header of an array, and check that it matches the size of the file."""
    with archive.open(item) as file:
        version = np.lib.format.read_magic(file)
        read_header = {(1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, _, dtype = read_header(file)
        header = file.tell()
    if dtype.hasobject:
        raise HopwiseError(f"{key} holds Python objects, which can run code when opened. Save plain numbers instead.")
    if dtype.kind not in "buif":
        raise HopwiseError(f"{key} must hold ordinary numbers.")
    if math.prod(shape) * dtype.itemsize != item.file_size - header:
        raise HopwiseError("This .npz file is damaged and cannot be read.")
    return shape


def _check_layers(shapes):
    """The names of the weight matrices in order, after checking that they fit together."""
    numbers = sorted(int(key[1:]) for key in shapes if key[0] == "W")
    if not numbers:
        raise HopwiseError("No weight matrices found. The file needs W0, W1, ... with one matrix per layer.")
    for expected, number in enumerate(numbers):
        if number != expected:
            raise HopwiseError(f"W{number} is there, but W{expected} is missing.")
    matrices = [f"W{i}" for i in numbers]
    for key in matrices:
        if len(shapes[key]) != 2:
            raise HopwiseError(f"{key} must have the shape (outputs, inputs), but it has {len(shapes[key])} dimensions.")
        if 0 in shapes[key]:
            raise HopwiseError(f"{key} is empty.")
    pairs = list(zip(matrices, matrices[1:]))
    turned = pairs and all(shapes[a][1] == shapes[b][0] for a, b in pairs)
    for a, b in pairs:
        if shapes[b][1] != shapes[a][0]:
            hint = " They look like (inputs, outputs). Save W.T instead." if turned else ""
            raise HopwiseError(f"{b} expects {shapes[b][1]:,} inputs, but {a} has {shapes[a][0]:,} outputs.{hint}")
    return matrices


def _read_changes(arrays, inputs):
    first, jumps = arrays.get("change_first"), arrays.get("change_jumps")
    if first is None and jumps is None:
        return None
    if first is None or jumps is None:
        raise HopwiseError("Input-change data needs both change_first and change_jumps.")
    if first.ndim != 2 or first.size != inputs or jumps.shape != (*first.shape, first.shape[1]):
        raise HopwiseError("change_first must have the shape (channels, levels) and change_jumps "
                           "(channels, levels, levels), with channels x levels = number of inputs.")
    first, jumps = first.astype(float), jumps.astype(float)
    if not all(((a >= 0) & (a <= MOST_SPIKES)).all() for a in (first, jumps)):
        raise HopwiseError("Input-change data must be zero or more, and not larger than a billion.")
    return InputChanges(first, jumps)


# ---------------------------------------------------------------- .json

def _whole(value, what):
    if isinstance(value, bool) or not isinstance(value, int):
        raise HopwiseError(f"{what} must be a whole number.")
    return value


def _read_json(data, name, max_neurons, max_bytes):
    _check_bytes(len(data), max_bytes)
    try:
        file = json.loads(data)
    except json.JSONDecodeError as error:
        raise HopwiseError(f"This is not valid JSON. The problem is at line {error.lineno}, "
                           f"column {error.colno}.") from None
    except (ValueError, RecursionError):
        raise HopwiseError("This is not valid JSON.") from None
    if not isinstance(file, dict) or "neurons" not in file or not isinstance(file.get("connections"), list):
        raise HopwiseError('The .json file needs "neurons" (a number) and "connections" (a list).')

    neurons = _whole(file["neurons"], '"neurons"')
    if neurons < 1:
        raise HopwiseError("The network needs at least 1 neuron.")
    _check_size(neurons, max_neurons)
    inputs = _whole(file.get("inputs", 0), '"inputs"')
    if not 0 <= inputs < neurons:
        raise HopwiseError(f'"inputs" must be between 0 and {neurons - 1:,}.')
    layers = file.get("layers", [inputs, neurons - inputs] if inputs else [neurons])
    if (not isinstance(layers, list) or any(_whole(n, "A layer size") < 1 for n in layers) or sum(layers) != neurons):
        raise HopwiseError(f'"layers" must list the size of every layer and add up to {neurons:,}.')
    if inputs and layers[0] != inputs:
        raise HopwiseError(f'The first layer has {layers[0]:,} neurons, but "inputs" says {inputs:,}.')

    targets = [None] * neurons
    rates = np.zeros(neurons)
    without_rate = []
    for number, entry in enumerate(file["connections"], 1):
        if not isinstance(entry, dict) or "source" not in entry or not isinstance(entry.get("targets"), list):
            raise HopwiseError(f'Connection {number} needs "source" and "targets".')
        source = _whole(entry["source"], f"The source of connection {number}")
        ids = {source, *(_whole(t, f"A target of connection {number}") for t in entry["targets"])}
        for i in ids:
            if not 0 <= i < neurons:
                raise HopwiseError(f"Connection {number} uses neuron {i}, but the neurons go from 0 to {neurons - 1:,}.")
        if targets[source] is not None:
            raise HopwiseError(f"Neuron {source} is a source twice. Put all its targets in one entry.")
        targets[source] = np.array(sorted(set(entry["targets"])), np.int32)
        if inputs and len(targets[source]) and targets[source][0] < inputs:
            raise HopwiseError(f"Neuron {targets[source][0]} is an input, so it cannot be a target.")
        if "rate" in entry:
            rate = entry["rate"]
            if isinstance(rate, bool) or not isinstance(rate, (int, float)):
                raise HopwiseError(f"The rate of neuron {source} must be a number.")
            rates[source] = rate
        else:
            without_rate.append(source)
    if without_rate and len(without_rate) < len(file["connections"]):
        raise HopwiseError(f"Give a rate for every source or for none. Neuron {without_rate[0]} has none.")
    _check_rates(rates)
    given = not without_rate
    empty = np.empty(0, np.int32)
    return Network(tuple(layers), tuple(empty if t is None else t for t in targets),
                   rates if given else np.ones(neurons), inputs=inputs, name=name, rates_given=given)


# ---------------------------------------------------------------- writing

def mapping_json(net: Network, chip: Chip, input_mode: str, seed: int, solution: Solution, method: str) -> str:
    """The mapping with everything that is needed to repeat it."""
    from . import __version__

    def cost(result):
        return {"energy_pj_per_step": result.energy, "latency_ns": result.latency, "elp": result.elp,
                "messages_per_step": result.messages, "mean_hops": result.mean_hops}

    result = solution[method]
    return json.dumps({
        "made_with": f"Hopwise {__version__}",
        "note": "Energy and latency are simulated with a cost model. They are not measured on a chip.",
        "network": {"name": net.name, "layers": list(net.layers), "rates_given": net.rates_given},
        "chip": {"neurons_per_core": chip.neurons_per_core, "grid": list(solution.grid), "input_port": list(chip.port),
                 "e_router_pj": chip.e_router, "e_link_pj": chip.e_link,
                 "l_router_ns": chip.l_router, "l_link_ns": chip.l_link},
        "input": input_mode,
        "seed": seed,
        "method": method,
        "cost": cost(result),
        "cost_by_method": {name: cost(r) for name, r in solution.items()},
        "cores": [{"core": c, "x": int(x), "y": int(y), "neurons": np.flatnonzero(result.core_of == c).tolist()}
                  for c, (x, y) in enumerate(result.position)],
    }, indent=1)


def mapping_csv(net: Network, result: Result) -> str:
    """One row per neuron that sits on a core. Inputs that stay outside the chip are left out."""
    layer_of = net.layer_of()
    out = io.StringIO()
    rows = csv.writer(out, lineterminator="\n")
    rows.writerow(["neuron", "layer", "core", "x", "y"])
    for neuron, core in enumerate(result.core_of):
        if core >= 0:
            x, y = result.position[core]
            rows.writerow([neuron, int(layer_of[neuron]), int(core), int(x), int(y)])
    return out.getvalue()
