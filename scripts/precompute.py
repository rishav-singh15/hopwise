"""Map every example once and save the result, so that the app can show it at once.

    python scripts/precompute.py

Writes data/precomputed/<example>-<input>.json. The app recomputes and checks the costs when it loads them.
"""
import json
from pathlib import Path

from hopwise import Chip, read_network, solve
from hopwise.report import verdict
from hopwise.saved import to_json
from hopwise.solve import warm_up

DATA = Path(__file__).parents[1] / "data"


def main():
    warm_up()
    out = DATA / "precomputed"
    out.mkdir(exist_ok=True)
    for example in json.loads((DATA / "examples" / "examples.json").read_text()):
        net = read_network(DATA / "examples" / f"{example['id']}.npz")
        for input_mode in net.input_modes():
            solution = solve(net, Chip(), input_mode, seed=example["seed"])
            (out / f"{example['id']}-{input_mode}.json").write_text(to_json(solution))
            print(f"{example['id']}, {input_mode}: {verdict(solution)}")


if __name__ == "__main__":
    main()
