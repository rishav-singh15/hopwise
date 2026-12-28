"""What the pages need from the engine: examples, saved results, and live runs with a queue and a cache."""
from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from hopwise import Chip, Network, Solution, read_network, solve
from hopwise.saved import from_json
from hopwise.solve import warm_up

DATA = Path(__file__).parents[1] / "data"
MOST_NEURONS = 4000             # online limit
MOST_BYTES = 200_000_000        # after unpacking
TIME_LIMIT = 60.0               # seconds for one run
SLOTS = 2                       # runs at the same time
KEPT_RUNS = 60                  # live results that stay in memory


@dataclass(frozen=True)
class Example:
    id: str
    patient: str | None
    seed: int
    sparsity: float
    input: str                  # the input mode it opens with
    study_inputs: tuple         # the input modes in which this network is part of the study's results
    data: str


@dataclass(frozen=True)
class Run:
    solution: Solution
    live: bool
    seconds: float = 0.0


@st.cache_resource
def examples() -> dict[str, Example]:
    entries = json.loads((DATA / "examples" / "examples.json").read_text("utf-8"))
    return {e["id"]: Example(**e | {"study_inputs": tuple(e["study_inputs"])}) for e in entries}


@st.cache_resource
def example_network(name: str) -> Network:
    return read_network(DATA / "examples" / f"{name}.npz")


@st.cache_resource
def saved_run(name: str, input_mode: str) -> Run:
    """A result from disk. Its costs are recomputed and checked here, see hopwise.saved."""
    file = DATA / "precomputed" / f"{name}-{input_mode}.json"
    return Run(from_json(file.read_text("utf-8"), example_network(name), Chip(), input_mode), live=False)


def read_upload(data: bytes, name: str) -> Network:
    return read_network(data, name, max_neurons=MOST_NEURONS, max_bytes=MOST_BYTES)


@st.cache_resource
def _shared():
    """One queue and one cache for all visitors."""
    return threading.BoundedSemaphore(SLOTS), OrderedDict(), threading.Lock()


def run_id(net: Network, chip: Chip, input_mode: str, seed: int) -> str:
    return f"{net.fingerprint()}|{chip}|{input_mode}|{seed}"


def known_run(net, chip, input_mode, seed, example: Example | None) -> Run | None:
    """A result for exactly these settings, if there is one: a live run from before, or a saved one."""
    _, runs, lock = _shared()
    with lock:
        found = runs.get(run_id(net, chip, input_mode, seed))
    if found:
        return found
    if example and chip == Chip() and seed == example.seed:
        return saved_run(example.id, input_mode)
    return None


def live_run(net, chip, input_mode, seed, on_progress, on_wait) -> Run:
    """Map the network now. Waits for a free slot if two other runs are going on."""
    slots, runs, lock = _shared()
    if not slots.acquire(blocking=False):
        on_wait()
        slots.acquire()
    try:
        began = time.monotonic()
        solution = solve(net, chip, input_mode, seed, on_progress, TIME_LIMIT)
        run = Run(solution, live=True, seconds=time.monotonic() - began)
    finally:
        slots.release()
    with lock:
        runs[run_id(net, chip, input_mode, seed)] = run
        while len(runs) > KEPT_RUNS:
            runs.popitem(last=False)
    return run


@st.cache_resource
def start_compiling():
    """Compile the fast functions in the background, so that the first visitor does not wait for it."""
    thread = threading.Thread(target=warm_up, daemon=True)
    thread.start()
    return thread
