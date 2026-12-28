"""Turn the two .pkl files of notebooks 05 and 10 into safe .npz files. Needed once.

    python scripts/convert_pickles.py seizure.pkl motor.pkl

The app never opens .pkl files, because a pickle can run code when it is opened. This script opens
them with a reader that allows numpy arrays and nothing else, and stops at anything it does not know.

Each .npz holds W0, W1, ... (1 = connected, 0 = not) and the firing rate of every neuron.
Trained weights are not in the .pkl files, and the mapping does not need them.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).parents[1] / "data" / "older_networks"
SEIZURE_LAYERS = {"S": [64, 8, 1], "M": [64, 64, 16, 1], "L": [64, 128, 128, 64, 32, 1]}


class NumbersOnly(pickle.Unpickler):
    ALLOWED = {
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refused: the file asks for {module}.{name}")
        return super().find_class(module, name)


def to_matrices(layers, targets):
    """One 0/1 matrix (outputs, inputs) for each pair of neighbouring layers."""
    first = np.cumsum([0] + layers)
    matrices = [np.zeros((after, before), np.uint8) for before, after in zip(layers, layers[1:])]
    layer_of = np.repeat(np.arange(len(layers)), layers)
    for sender, receivers in targets.items():
        layer = layer_of[sender]
        for receiver in receivers:
            assert layer_of[receiver] == layer + 1, "a connection skips a layer"
            matrices[layer][receiver - first[layer + 1], sender - first[layer]] = 1
    return matrices


def main(paths):
    OUT.mkdir(parents=True, exist_ok=True)
    for path in paths:
        with open(path, "rb") as file:
            data = NumbersOnly(file).load()
        motor = "node_maps" in data
        for key, (neurons, targets, rates) in data["hypergraphs"].items():
            if motor:
                layers = [int(size) for _, size in sorted(data["node_maps"][key].values())]
            else:
                layers = SEIZURE_LAYERS[key[0]]
            assert len(neurons) == sum(layers)
            matrices = to_matrices(layers, targets)
            assert sum(int(m.sum()) for m in matrices) == sum(map(len, targets.values()))

            name = f"{'motor' if motor else 'seizure'}_{key}"
            np.savez_compressed(
                OUT / f"{name}.npz",
                rates=np.array([rates.get(i, 0.0) for i in neurons], float),
                **{f"W{i}": m for i, m in enumerate(matrices)},
            )
            print(f"{name}.npz  {'-'.join(map(str, layers))}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
