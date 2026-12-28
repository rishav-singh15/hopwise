"""Build the example networks of the app. Writes data/examples/*.npz and examples.json.

Also saves one EEG window as spike levels for the Design page, and the network of the first golden test.

    python scripts/build_examples.py path/to/networks path/to/windows_val.npy

    path/to/networks    chb01.npz ... chb24.npz, saved by notebook 14
    windows_val.npy     the validation windows of patient chb01, saved by notebook 07

The files hold the connection pattern (1 = connected) and the firing rates. They hold no trained
weights, because the mapping does not need them.

The seizure patient is the one whose energy gain at 90 % sparsity is closest to the median of the
17 test patients, and the training seed is the one closest to that median too. Never the best one.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
OUT = ROOT / "data" / "examples"
LAYERS = [64, 128, 128, 64, 32, 1]


def typical_patient():
    """The patient and the seed closest to the median gain of the hop-aware loop over the simple rule."""
    runs = pd.read_csv(ROOT / "data" / "study" / "benchmark_runs.csv")
    runs = runs[(runs.kind == "mapper") & (runs.input == "step") & (runs.sparsity == 0.9)]
    energy = runs.pivot_table(index=["patient", "seed"], columns="method", values="energy")
    gain = (1 - energy["hop-aware loop"] / energy["simple rule"]) * 100
    by_patient = gain.groupby("patient").mean()
    median = by_patient.median()
    patient = (by_patient - median).abs().idxmin()
    seed = (gain[patient] - median).abs().idxmin()
    print(f"median gain {median:.2f} %, closest patient {patient} ({by_patient[patient]:.2f} %), "
          f"closest seed {seed} ({gain[patient, seed]:.2f} %)")
    return patient, int(seed)


def seizure_network(folder, patient, seed, sparsity):
    saved = np.load(Path(folder) / f"{patient}.npz", allow_pickle=False)
    state = "dense" if sparsity == 0 else "fine-tuned"
    i = next(i for i, m in enumerate(json.loads(str(saved["meta"])))
             if (m["seed"], m["sparsity"], m["state"]) == (seed, sparsity, state))
    arrays = {f"W{layer}": saved[f"mask{layer}"][i].astype(np.uint8) for layer in range(len(LAYERS) - 1)}
    return arrays | {"rates": saved["rates"][i]}


def input_changes(windows):
    """How often each channel starts at a level and jumps between levels, per step. From notebook 15, cell 6."""
    windows = windows.astype(int)
    count, channels, steps = windows.shape
    first, jumps = np.zeros((channels, 16)), np.zeros((channels, 16, 16))
    for c in range(channels):
        np.add.at(first[c], windows[:, c, 0], 1)
        np.add.at(jumps[c], (windows[:, c, :-1].ravel(), windows[:, c, 1:].ravel()), 1)
        np.fill_diagonal(jumps[c], 0)
    return {"change_first": first / (count * steps), "change_jumps": jumps / (count * steps)}


def typical_window(windows):
    """The window whose share of level changes is closest to the mean of this patient, for the Design page."""
    changes = (windows[:, :, 1:] != windows[:, :, :-1]).mean(axis=(1, 2))
    chosen = int(np.abs(changes - changes.mean()).argmin())
    print(f"EEG window {chosen}: the level changes at {changes[chosen] * 100:.1f} % of steps, mean {changes.mean() * 100:.1f} %")
    return {"levels": windows[chosen].astype(np.int8), "rate": 256, "all_windows": changes.mean()}


def main(networks, windows_file):
    OUT.mkdir(parents=True, exist_ok=True)
    patient, seed = typical_patient()
    windows = np.load(windows_file, allow_pickle=False)
    files = {
        "seizure_90": seizure_network(networks, patient, seed, 0.9),
        "seizure_dense": seizure_network(networks, patient, seed, 0.0),
        "seizure_95": seizure_network(networks, patient, seed, 0.95),
        "motor_medium": dict(np.load(ROOT / "data" / "older_networks" / "motor_M_dense_s42.npz")),
        "seizure_tiny": dict(np.load(ROOT / "data" / "older_networks" / "seizure_S_dense.npz")),
        "seizure_change": seizure_network(networks, "chb01", 43, 0.9) | input_changes(windows),
    }
    for name, arrays in files.items():
        np.savez_compressed(OUT / f"{name}.npz", **arrays)

    np.savez_compressed(OUT / "eeg_window.npz", **typical_window(windows))

    # study_inputs: the input modes in which this very network is part of the saved results
    seizure = "CHB-MIT Scalp EEG Database, Open Data Commons Attribution License v1.0"
    about = [
        dict(id="seizure_90", patient=patient, seed=seed, sparsity=0.9, input="step", study_inputs=["step", "chip"],
             data=seizure),
        dict(id="seizure_dense", patient=patient, seed=seed, sparsity=0.0, input="step",
             study_inputs=["step", "chip"], data=seizure),
        dict(id="seizure_95", patient=patient, seed=seed, sparsity=0.95, input="step", study_inputs=["step", "chip"],
             data=seizure),
        dict(id="motor_medium", patient=None, seed=42, sparsity=0.0, input="chip", study_inputs=["chip"],
             data="BNCI 2014-001 (BCI Competition IV, data set 2a), CC BY-ND 4.0"),
        dict(id="seizure_tiny", patient="chb01", seed=42, sparsity=0.0, input="step", study_inputs=["chip"],
             data=seizure),
        dict(id="seizure_change", patient="chb01", seed=43, sparsity=0.9, input="change", study_inputs=[],
             data=seizure),
    ]
    (OUT / "examples.json").write_text(json.dumps(about, indent=1) + "\n")

    # the golden test on every push: chb01, seed 43, dense
    golden = seizure_network(networks, "chb01", 43, 0.0)
    np.savez_compressed(ROOT / "tests" / "data" / "chb01_seed43_dense.npz", **golden)

    for path in sorted(OUT.glob("*.npz")):
        print(f"{path.name:22s} {path.stat().st_size / 1000:6.1f} kB")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
