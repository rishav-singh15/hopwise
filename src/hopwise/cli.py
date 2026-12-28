"""The command line:  hopwise map network.npz --per-core 32"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .io import EXPORT_SCRIPT, UnsafeFile, mapping_csv, mapping_json, read_network
from .model import INPUT_MODES, Chip, HopwiseError
from .report import SIMULATED, cost_cells, html_report, verdict
from .solve import LOOP, METHODS, solve
from .verify import CheckFailed


def _pair(text):
    try:
        a, b = text.lower().replace("x", ",").split(",")
        return int(a), int(b)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} should look like 4x4 or 0,0") from None


def _parser():
    parser = argparse.ArgumentParser(
        prog="hopwise",
        description="Place a spiking neural network on a many-core chip so that its messages travel less.",
        epilog=SIMULATED)
    commands = parser.add_subparsers(dest="command", required=True)
    m = commands.add_parser("map", help="map a network", epilog=SIMULATED)
    m.add_argument("network", help="a .npz or .json file")
    m.add_argument("--per-core", "--cores", type=int, default=32, metavar="N", dest="per_core",
                   help="neurons per core (default 32)")
    m.add_argument("--grid", type=_pair, metavar="WxH", help="grid of cores, such as 4x4 (default: automatic)")
    m.add_argument("--port", type=_pair, default=(0, 0), metavar="X,Y", help="where outside input enters (default 0,0)")
    m.add_argument("--input", choices=list(INPUT_MODES),
                   help="step = outside input at every step, change = only when it changes, chip = inputs sit on cores")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--save", type=Path, metavar="FOLDER", help="write mapping.json, mapping.csv and report.html")
    m.add_argument("--time-limit", type=float, default=600, metavar="S", help="seconds (default 600)")
    m.add_argument("--all-methods", action="store_true", help="run the slow methods on large networks too")
    return parser


def _progress(stage, fraction):
    if sys.stderr.isatty():
        print(f"\r{stage:<26}{fraction:4.0%}", end="", file=sys.stderr, flush=True)


def _map(args):
    net = read_network(args.network)
    chip = Chip(args.per_core, args.grid, args.port)
    mode = args.input or net.input_modes()[0]
    slow = {"greedy_up_to": 10**9, "hypergraph_up_to": 10**9} if args.all_methods else {}
    solution = solve(net, chip, mode, args.seed, _progress, args.time_limit, **slow)
    if sys.stderr.isatty():
        print("\r" + " " * 32 + "\r", end="", file=sys.stderr)

    print(f"{net.name}: {net.neurons:,} neurons ({'-'.join(map(str, net.layers))}), {net.connections:,} connections")
    cores = solution[LOOP].cores
    print(f"Input {INPUT_MODES[mode]}. {cores} {'core' if cores == 1 else 'cores'} on a {solution.grid[0]} x "
          f"{solution.grid[1]} grid, up to {chip.neurons_per_core} neurons each.")
    if not net.rates_given:
        print("No firing rates given, so all neurons count equally.")
    print(f"\n{'':24}{'energy':>10}{'against':>13}{'ELP':>12}{'messages':>11}{'distance':>10}{'time':>7}")
    print(f"{'':24}{'pJ':>10}{'simple rule':>13}{'':>12}{'per step':>11}{'hops':>10}{'s':>7}")
    for method in METHODS:
        if method not in solution:
            print(f"{method:24}  {solution.skipped[method]}")
            continue
        energy, change, elp, messages, hops, seconds = cost_cells(solution, method)
        print(f"{method:24}{energy:>10}{change:>13}{elp:>12}{messages:>11}{hops:>10}{seconds:>7}")
    print(f"\n{verdict(solution)}")
    if solution.stopped_early:
        print("The time limit was reached. This is the best mapping so far.")
    print("Checked: a second scorer got the same cost, and every mapping keeps the rules of the chip.")
    print(SIMULATED)

    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        (args.save / "mapping.json").write_text(mapping_json(net, chip, mode, args.seed, solution, LOOP), "utf-8")
        (args.save / "mapping.csv").write_text(mapping_csv(net, solution[LOOP]), "utf-8")
        (args.save / "report.html").write_text(html_report(net, chip, mode, args.seed, solution), "utf-8")
        print(f"\nSaved mapping.json, mapping.csv and report.html in {args.save}")


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        _map(args)
    except UnsafeFile as error:
        sys.exit(f"{error}\n\n{EXPORT_SCRIPT}")
    except HopwiseError as error:
        sys.exit(str(error))
    except CheckFailed as error:
        sys.exit(f"The check failed, so no result is shown. {error}")


if __name__ == "__main__":
    main()
