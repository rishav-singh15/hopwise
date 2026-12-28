"""The verdict sentence and the report say what the numbers say."""
import re

import numpy as np
import pytest

from hopwise import Chip, Network, Result, Solution, solve
from hopwise.cost import Problem, sent
from hopwise.report import LIMITS, SIMULATED, _crossings, html_report, number, saving, verdict
from hopwise.solve import LOOP, SIMPLE


def solution(before, after, cores=12):
    """A made-up result from (messages, hops) before and after."""
    chip = Chip()
    out = Solution(grid=(4, 4))
    for name, (messages, hops) in ((SIMPLE, before), (LOOP, after)):
        out[name] = Result(name, np.zeros(1, int), np.zeros((cores, 2), int), messages * chip.message_energy(hops),
                           1.0, 1.0, messages, hops, 0.0)
    return out


@pytest.mark.parametrize("before, after, expected", [
    ((154, 3.1), (141, 2.2), "The hop-aware mapping uses 32 % less energy, "
                             "mainly because messages travel 2.20 hops instead of 3.10."),
    ((92, 1.58), (67, 1.58), "mainly because it sends 67 messages per step instead of 92."),
    ((92, 1.8), (75, 1.4), "because it sends 75 messages per step instead of 92, and messages travel 1.40 hops "
                           "instead of 1.80."),
    ((100, 2.0), (110, 1.2), "travel 1.20 hops instead of 2.00, although it sends more of them."),
    ((4.0, 1.0), (0.24, 1.0), "sends 0.24 messages per step instead of 4.0."),
    ((100, 2.0), (99, 2.0), "The simple rule is good enough here. The hop-aware mapping uses only 1.0 % less energy."),
    ((100, 2.0), (100, 2.0), "The simple rule is good enough here."),
    ((0, 0), (0, 0), "Nothing to map: this network sends no messages."),
    ((32, 1.0), (0, 0), "needs no messages between cores, so its modelled energy is zero. "
                        "The simple rule sends 32 messages per step."),
])
def test_verdict(before, after, expected):
    assert expected in verdict(solution(before, after))


@pytest.mark.parametrize("value, more, expected", [
    (913.3, {}, "913"), (12599.4, {}, "12,599"), (4.23, {}, "4.2"), (9.97, {}, "10"), (0.0058, {}, "0.0058"), (0, {}, "0"),
    (578.02, {"digits": 3, "decimals": 1}, "578.0"), (27627975.4, {"decimals": 1}, "27,627,975"),
    (3.9, {"like": 0.0412}, "3.900"), (0.0, {"like": 207}, "0"),
])
def test_numbers_are_never_rounded_to_nothing(value, more, expected):
    assert number(value, **more) == expected


def test_one_core_means_nothing_to_map():
    nothing = "Everything fits on one core. Nothing to map: there are no messages between cores."
    assert verdict(solution((0, 0), (0, 0), cores=1)) == nothing
    assert verdict(solution((4, 0), (4, 0), cores=1)) == nothing + " The only messages bring in the input."


def test_html_report(pruned):
    result = solve(pruned, seed=44)
    page = html_report(pruned, Chip(), "step", 44, result)
    assert verdict(result) in page and SIMULATED in page
    assert all(limit in page for limit in LIMITS)
    assert f"{result[LOOP].energy:,.1f}" in page and f"-{saving(result):.1f} %" in page
    assert not re.search(r'(src|href)="?https?:', page)           # nothing is loaded from the internet


def test_the_lines_of_the_report_add_up_to_messages_times_hops(pruned):
    chip = Chip(port=(3, 2))
    for result in solve(pruned, chip, seed=44, hypergraph_up_to=0).values():
        lines = _crossings(sent(Problem(pruned, chip, "step"), result.core_of), result.position, chip.port)
        assert sum(lines.values()) == pytest.approx(result.messages * result.mean_hops)


def test_a_network_name_cannot_add_code_to_the_report():
    net = Network.from_matrices([np.ones((40, 4))], name="<script>alert(1)</script>")
    page = html_report(net, Chip(), "step", 0, solve(net))
    assert "<script>" not in page
