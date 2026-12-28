"""The chip view: the browser computes the same costs as the engine, and receives no weights."""
import base64
import json
import shutil
import subprocess

import numpy as np
import pytest

import engine
import text
from components.chip import data as chip_data
from hopwise import Chip, solve
from hopwise.report import number
from hopwise.solve import LOOP, SIMPLE

from conftest import ROOT, random_network

SCRIPT = ROOT / "app" / "components" / "chip" / "chip.js"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")


def in_node(tmp_path, payload, code):
    """Run a few lines of JavaScript with the functions of chip.js and the data of the page."""
    (tmp_path / "chip.mjs").write_text(SCRIPT.read_text("utf-8"), "utf-8")
    (tmp_path / "data.json").write_text(json.dumps(payload), "utf-8")
    (tmp_path / "run.mjs").write_text(
        'import * as chip from "./chip.mjs"; import { readFileSync } from "node:fs";\n'
        f'const data = JSON.parse(readFileSync(new URL("./data.json", import.meta.url)));\n{code}', "utf-8")
    done = subprocess.run(["node", str(tmp_path / "run.mjs")], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture(scope="module")
def example():
    net = engine.example_network("seizure_90")
    return net, engine.saved_run("seizure_90", "step").solution


@needs_node
def test_browser_and_engine_agree_on_the_energy(example, tmp_path):
    net, solution = example
    payload = chip_data.for_result(net, Chip(), "step", solution, "a")
    energies = in_node(tmp_path, payload, """
        console.log(JSON.stringify(data.frames.map((f) => chip.energyOf(f.links, f.position, data.port, data.cost))));""")
    expected = [solution[SIMPLE].energy] + [step.energy for step in solution[LOOP].steps]
    assert energies == pytest.approx(expected, rel=1e-4)


@needs_node
def test_browser_and_engine_agree_with_other_settings(tmp_path):
    rng = np.random.default_rng(4)
    net = random_network(rng, recurrent=True)
    chip = Chip(neurons_per_core=9, port=(1, 0), e_router=0.4, e_link=2.2)
    solution = solve(net, chip, "step", hypergraph_up_to=0)
    payload = chip_data.for_game(net, chip, "step", solution, "a")
    energies = in_node(tmp_path, payload, """
        console.log(JSON.stringify(data.frames.map((f) => chip.energyOf(f.links, f.position, data.port, data.cost))));""")
    assert energies[1] == pytest.approx(solution[LOOP].energy, rel=1e-4)
    assert energies[0] >= energies[1] * 0.999                       # row by row is no better than the optimiser


@needs_node
def test_line_thickness_adds_up_to_messages_times_hops(example, tmp_path):
    net, solution = example
    payload = chip_data.for_result(net, Chip(), "step", solution, "a")
    totals = in_node(tmp_path, payload, """
        const total = (f) => chip.crossings(f.links, f.position, data.port).reduce((sum, s) => sum + s[3], 0);
        console.log(JSON.stringify(data.frames.map(total)));""")
    for total, frame in zip(totals, payload["frames"]):
        assert total == pytest.approx(frame["messages"] * frame["hops"], rel=1e-4)


@needs_node
def test_lanes_do_not_overlap(example, tmp_path):
    net, solution = example
    payload = chip_data.for_result(net, Chip(), "step", solution, "a")
    overlaps = in_node(tmp_path, payload, """
        const f = data.frames[0];
        const routes = f.links.map(([from, to, messages]) => ({ from, to, messages, a: from < 0 ? data.port : f.position[from], b: f.position[to] }));
        chip.layLanes(routes, 1, 0.5);
        let overlaps = 0;
        const width = (r) => Math.max(r.messages, 0.8);
        for (const p of routes) for (const q of routes) {
          if (p === q || p.a[1] !== q.a[1]) continue;
          const shared = Math.min(Math.max(p.a[0], p.b[0]), Math.max(q.a[0], q.b[0])) - Math.max(Math.min(p.a[0], p.b[0]), Math.min(q.a[0], q.b[0]));
          if (shared > 0 && Math.abs(p.row - q.row) < (width(p) + width(q)) / 2 + 0.49) overlaps++;
        }
        console.log(JSON.stringify(overlaps));""")
    assert overlaps == 0


@needs_node
def test_browser_and_engine_write_numbers_the_same_way(tmp_path):
    values = [0, 1e-20, 0.0058, 0.24, 0.996, 1, 4.23, 9.97, 67, 913.3, 12599.4]
    written = in_node(tmp_path, values, "console.log(JSON.stringify(data.map(chip.amount)));")
    assert written == [number(value) for value in values]


@needs_node
def test_a_full_core_has_full_rows(tmp_path):
    sizes = in_node(tmp_path, {}, "console.log(JSON.stringify([16, 32, 64, 128].map((n) => chip.seats(n, 80, 60).slice(0, 2))));")
    assert [columns * rows for columns, rows in sizes] == [16, 32, 64, 128]


def test_the_page_receives_no_weights(example):
    net, solution = example
    payload = chip_data.for_result(net, Chip(), "step", solution, "a")
    json.dumps(payload)                                             # plain numbers and text only
    assert set(payload) == {"mode", "id", "grid", "port", "perCore", "cost", "firstNeuron", "layerOf", "layers", "rates",
                            "connections", "colors", "text", "frames"}
    # the connections are one bit per pair, and they are the right ones
    for block in payload["connections"]:
        stride = (block["width"] + 7) // 8
        bits = np.frombuffer(base64.b64decode(block["bits"]), np.uint8).reshape(block["count"], stride) if stride else None
        for i in range(block["count"]):
            neuron = block["from"] + i + payload["firstNeuron"]
            sent = np.flatnonzero(np.unpackbits(bits[i])) + block["low"] + payload["firstNeuron"] if stride else []
            assert list(sent) == net.targets[neuron].tolist()


def test_all_words_of_the_view_exist():
    """Every t.something in chip.js has a text in text.py."""
    import re
    used = set(re.findall(r"\bt\.(\w+)", SCRIPT.read_text("utf-8")))
    assert used <= set(text.CHIP), used - set(text.CHIP)
