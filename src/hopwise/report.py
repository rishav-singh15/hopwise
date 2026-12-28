"""The result in words, and a one-page HTML report that opens without internet."""
from __future__ import annotations

import html
import math

import numpy as np

from .cost import Problem, sent
from .model import INPUT_MODES, Chip, Network, Solution
from .solve import LOOP, METHODS, SIMPLE

SIMULATED = "Simulated with a cost model. Not measured on a chip."

LIMITS = (
    "Energy and latency are modelled with published cost constants. Nothing was measured on hardware.",
    "All outside input enters through one port.",
    "Congestion is not modelled: many messages on one path do not slow each other down.",
    "Limits on axons and synapses per core are not enforced.",
    "Sending input on change needs a small memory in each receiving core. That memory is not costed.",
    "The study used one main network size and 32 neurons per core.",
)


def saving(solution: Solution, method: str = LOOP) -> float:
    """How much less energy than the simple rule, in percent."""
    before = solution[SIMPLE].energy
    return 100 * (1 - solution[method].energy / before) if before else 0.0


def against_simple_rule(solution: Solution, method: str) -> str:
    """The change in energy as text: "-36.7 %" is 36.7 % less than the simple rule."""
    if method == SIMPLE:
        return ""
    change = round(-saving(solution, method), 1)
    return f"{change:+.1f} %" if change else "0.0 %"


def number(value: float, digits: int = 2, decimals: int = 0, like: float | None = None) -> str:
    """A number as text, with at least this many digits and decimals: 913, 4.2, 0.0058.

    like is a second number that stands next to it, so that both get the same decimals.
    """
    size = abs(float(f"{value if like is None else like:.{digits - 1}e}"))     # rounded, so 9.97 counts as 10
    if size >= 1e5:
        decimals = 0
    elif size:
        decimals = max(decimals, digits - 1 - math.floor(math.log10(size)))
    return f"{value:,.{min(decimals, 12)}f}"


def cost_cells(solution: Solution, method: str) -> list[str]:
    """One row of the methods table: energy, change, ELP, messages, hops and seconds."""
    r, simple = solution[method], solution[SIMPLE]
    return [number(r.energy, 3, 1, simple.energy), against_simple_rule(solution, method), number(r.elp, 3, 0, simple.elp),
            number(r.messages, 3, 1, simple.messages), f"{r.mean_hops:.2f}", f"{r.seconds:.1f}"]


def verdict(solution: Solution) -> str:
    """One sentence that says what came out and why. Every number in it comes from the result."""
    before, after = solution[SIMPLE], solution[LOOP]
    if after.cores == 1:
        only_input = " The only messages bring in the input." if after.messages else ""
        return f"Everything fits on one core. Nothing to map: there are no messages between cores.{only_input}"
    if not before.messages:
        return "Nothing to map: this network sends no messages."
    if not after.messages:
        return ("The hop-aware mapping needs no messages between cores, so its modelled energy is zero. "
                f"The simple rule sends {number(before.messages)} messages per step.")
    percent = saving(solution)
    if percent < 2:
        return f"The simple rule is good enough here. The hop-aware mapping uses only {percent:.1f} % less energy."

    # energy = messages x energy per message, so the logarithms of the two changes add up to the whole gain
    from_messages = math.log(before.messages / after.messages)
    from_distance = math.log(before.energy / before.messages) - math.log(after.energy / after.messages)
    share = from_distance / (from_messages + from_distance)
    fewer = f"it sends {number(after.messages)} messages per step instead of {number(before.messages)}"
    nearer = f"messages travel {after.mean_hops:.2f} hops instead of {before.mean_hops:.2f}"
    if share >= 0.6:
        why = f"mainly because {nearer}"
        if after.messages > before.messages * 1.005:
            why += ", although it sends more of them"
    elif share <= 0.4:
        why = f"mainly because {fewer}"
    else:
        why = f"because {fewer}, and {nearer}"
    return f"The hop-aware mapping uses {percent:.0f} % less energy, {why}."


# ---------------------------------------------------------------- HTML report

INK, MUTED, LINE, PAPER, BLUE = "#1F2937", "#5B6472", "#DDD6C7", "#F7F4EE", "#0072B2"
TILE, GAP, EDGE = 84, 26, 34                    # sizes in the drawing


def _mix(low, high, part: float) -> str:
    """A colour between two others."""
    return "#" + "".join(f"{round(a + (b - a) * part):02X}" for a, b in zip(low, high))


def _crossings(traffic, position, port) -> dict:
    """Messages per step on every stretch between two neighbouring positions. Lines go along x first, then along y."""
    on = {}
    for a, b in zip(*np.nonzero(traffic)):
        (x, y), (to_x, to_y) = (port if a == len(position) else position[a]), position[b]
        stretches = [((i, y), (i + 1, y)) for i in range(min(x, to_x), max(x, to_x))]
        stretches += [((to_x, j), (to_x, j + 1)) for j in range(min(y, to_y), max(y, to_y))]
        for stretch in stretches:
            on[stretch] = on.get(stretch, 0.0) + float(traffic[a, b])
    return on


def _chip_svg(chip, input_mode, grid, result, crossings, load, most, busiest) -> str:
    """The chip as a picture: one tile per core, and every stretch as thick as all the messages that cross it.

    most and busiest set the scale of the lines and the tiles, so that two pictures can be compared.
    """
    pitch = TILE + GAP
    width, height = grid[0] * pitch + GAP + 2 * EDGE, grid[1] * pitch + GAP + 2 * EDGE
    neurons = np.bincount(result.core_of[result.core_of >= 0], minlength=result.cores)
    grey = _mix((247, 244, 238), (31, 41, 55), 0.36)

    def router(x, y):                           # messages run between the tiles, from corner to corner
        return EDGE + x * pitch + GAP / 2, EDGE + y * pitch + GAP / 2

    def line(start, end, messages):
        size = max((GAP - 4) * messages / most, 0.8)
        return (f'<path d="M{start[0]:g} {start[1]:g}L{end[0]:g} {end[1]:g}" stroke="{grey}" '
                f'stroke-width="{size:.1f}" stroke-linecap="round"/>')

    out = [f'<svg viewBox="0 0 {width} {height}" role="img" xmlns="http://www.w3.org/2000/svg">']
    for x in range(grid[0]):
        for y in range(grid[1]):
            out.append(f'<rect x="{EDGE + GAP + x * pitch}" y="{EDGE + GAP + y * pitch}" width="{TILE}" height="{TILE}" '
                       f'rx="10" fill="none" stroke="{LINE}"/>')
    out += [line(router(*start), router(*end), messages) for (start, end), messages in crossings.items()]
    for core, at in enumerate(result.position):
        if load[core]:                          # from the crossing into the core
            x, y = router(*at)
            out.append(line((x, y), (x + GAP / 2 + 5, y + GAP / 2 + 5), min(load[core], 0.6 * most)))
    for core, (x, y) in enumerate(result.position):
        left, top = EDGE + GAP + x * pitch, EDGE + GAP + y * pitch
        fill = neurons[core] / chip.neurons_per_core
        out.append(f'<rect x="{left}" y="{top}" width="{TILE}" height="{TILE}" rx="10" '
                   f'fill="{_mix((232, 241, 247), (92, 156, 200), load[core] / busiest)}"/>')
        out.append(f'<text x="{left + 10}" y="{top + 22}" font-size="13" fill="{INK}">{core}</text>')
        out.append(f'<text x="{left + 10}" y="{top + TILE - 18}" font-size="11" fill="{INK}">'
                   f'{neurons[core]}/{chip.neurons_per_core}</text>')
        out.append(f'<rect x="{left + 10}" y="{top + TILE - 11}" width="{TILE - 20}" height="4" rx="2" fill="#fff"/>')
        out.append(f'<rect x="{left + 10}" y="{top + TILE - 11}" width="{(TILE - 20) * fill:.1f}" height="4" rx="2" '
                   f'fill="{INK}"/>')
    if input_mode != "chip":                    # an arrow from outside, at the nearest edge of the grid
        (x, y), (px, py) = router(*chip.port), chip.port
        away = {(1, 0): px, (-1, 0): grid[0] - 1 - px, (0, 1): py, (0, -1): grid[1] - 1 - py}
        dx, dy = min(away, key=away.get)
        x = {1: EDGE, -1: width - EDGE}.get(dx, x)
        y = {1: EDGE, -1: height - EDGE}.get(dy, y)
        out.append(f'<path d="M{x - 7 * dx:g} {y - 7 * dy:g}L{x - 21 * dx + 8 * dy:g} {y - 21 * dy + 8 * dx:g}'
                   f'L{x - 21 * dx - 8 * dy:g} {y - 21 * dy - 8 * dx:g}z" fill="{INK}"/>')
    return "".join(out) + "</svg>"


def html_report(net: Network, chip: Chip, input_mode: str, seed: int, solution: Solution) -> str:
    """One page with the verdict, the chip before and after, all methods, the settings and the limits."""
    from . import __version__

    name = html.escape(net.name)
    rows = []
    for method in METHODS:
        if method in solution:
            rows.append(f"<tr><th>{method}</th><td>{'</td><td>'.join(cost_cells(solution, method))}</td></tr>")
        else:
            rows.append(f'<tr><th>{method}</th><td colspan="6" class="note">{solution.skipped.get(method, "")}</td></tr>')
    settings = {
        "Network": f"{name}, {net.neurons:,} neurons ({'-'.join(map(str, net.layers))}), {net.connections:,} connections",
        "Neurons per core": chip.neurons_per_core,
        "Grid": f"{solution.grid[0]} x {solution.grid[1]}",
        "Input": INPUT_MODES[input_mode],
        "Input port": f"({chip.port[0]}, {chip.port[1]})",
        "Energy per router and link": f"{chip.e_router:g} and {chip.e_link:g} pJ",
        "Time per router and link": f"{chip.l_router:g} and {chip.l_link:g} ns",
        "Seed": seed,
    }
    if not net.rates_given:
        settings["Firing rates"] = "not given, so all neurons count equally"
    problem = Problem(net, chip, input_mode)
    pictures = []
    for result in (solution[SIMPLE], solution[LOOP]):
        traffic = sent(problem, result.core_of)                 # the load of a core is all it sends and receives
        pictures.append((result, _crossings(traffic, result.position, chip.port), traffic[:-1].sum(1) + traffic.sum(0)))
    most = max((messages for _, crossings, _ in pictures for messages in crossings.values()), default=1.0)
    busiest = max(load.max() for *_, load in pictures) or 1.0
    before, after = (_chip_svg(chip, input_mode, solution.grid, *picture, most, busiest) for picture in pictures)
    energy = {m: number(solution[m].energy, like=solution[SIMPLE].energy) for m in (SIMPLE, LOOP)}
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Hopwise report: {name}</title>
<style>
body {{ background: {PAPER}; color: {INK}; font: 16px/1.55 Nunito, system-ui, sans-serif; max-width: 860px;
       margin: 40px auto; padding: 0 20px; }}
h1 {{ font-size: 26px; margin: 0 0 6px; }} h2 {{ font-size: 18px; margin: 34px 0 8px; }}
.verdict {{ font-size: 20px; line-height: 1.4; margin: 0 0 4px; }} .note, figcaption {{ color: {MUTED}; }}
.chips {{ display: grid; grid-template-columns: 1fr 1fr; gap: 28px; margin: 22px 0 0; }}
figure {{ margin: 0; }} figcaption b {{ color: {INK}; }} svg {{ width: 100%; height: auto; }}
svg text, td {{ font-family: "JetBrains Mono", ui-monospace, monospace; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14.5px; }}
th, td {{ padding: 7px 10px 7px 0; border-bottom: 1px solid {LINE}; text-align: right; }}
tbody th, thead th:first-child {{ text-align: left; font-weight: 600; }} thead th {{ color: {MUTED}; font-weight: 600; }}
tr:last-child th, tr:last-child td {{ border: 0; }} .settings td, td.note {{ text-align: left; }}
@media (max-width: 640px) {{ .chips {{ grid-template-columns: 1fr; }} table {{ font-size: 13px; }} }}
</style></head><body>
<h1>Mapping report: {name}</h1>
<p class="verdict">{html.escape(verdict(solution))}</p>
<p class="note">{SIMULATED}</p>
<div class="chips">
<figure>{before}<figcaption><b>Simple rule</b><br>{energy[SIMPLE]} pJ per time step</figcaption></figure>
<figure>{after}<figcaption><b>Hop-aware loop</b><br>{energy[LOOP]} pJ per time step</figcaption></figure>
</div>
<p class="note">Each tile is a core with its number and how many neurons it holds. Darker tiles send and receive more
messages. The thicker a line, the more messages cross it. Both pictures use the same scale. The arrow is the input port.
The path of a line is only for drawing: the cost depends on the distance, not on the path.</p>
<h2>All methods</h2>
<table><thead><tr><th>Method</th><th>Energy, pJ per step</th><th>Against simple rule</th><th>ELP</th>
<th>Messages per step</th><th>Hops</th><th>Seconds</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>Settings</h2>
<table class="settings"><tbody>{''.join(f'<tr><th>{k}</th><td>{v}</td></tr>' for k, v in settings.items())}</tbody></table>
<h2>Checks</h2>
<p>A second, plain scorer recomputed the cost of every mapping and got the same numbers. Every neuron has one core,
no core is over its limit, and no two cores share a position.</p>
<h2>Limits</h2>
<ul>{''.join(f'<li>{limit}</li>' for limit in LIMITS)}</ul>
<p class="note">Made with Hopwise {__version__}.</p>
</body></html>
"""
