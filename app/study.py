"""The saved results of the study, in the form the pages need. Everything here comes from data/study."""
import numpy as np
import pandas as pd
import streamlit as st

from engine import DATA

LOOP, SIMPLE, BEST_OTHER = "hop-aware loop", "simple rule", "automatic pick of the others"
CONTROL = "loop without distances"
ENOUGH_SEIZURE_WINDOWS = 5
KEY = ["patient", "seed", "sparsity"]
LEVEL_NAMES = {0.0: "dense", 0.75: "75 %", 0.9: "90 %", 0.95: "95 %"}


@st.cache_data
def runs() -> pd.DataFrame:
    """Every mapping of the 17 test patients, plus the best of all other methods, picked per network."""
    table = pd.read_csv(DATA / "study" / "benchmark_runs.csv")
    table = table[table.kind == "mapper"].drop_duplicates(["input", "method", *KEY])
    others = table[(table.input == "step") & ~table.method.isin([LOOP, CONTROL])]
    best = others.sort_values("energy").groupby(KEY).head(1).assign(method=BEST_OTHER)
    return pd.concat([table, best], ignore_index=True)


@st.cache_data
def gains(input_mode: str, sparsity: float, measure: str) -> pd.DataFrame:
    """Percent saved against the simple rule: one row per method and patient, mean over the 3 seeds."""
    table = runs()
    table = table[(table.input == input_mode) & (table.sparsity == sparsity)]
    wide = table.pivot(index=["patient", "seed"], columns="method", values=measure)
    saved = (1 - wide.div(wide[SIMPLE], axis=0)) * 100
    saved = saved.drop(columns=SIMPLE).groupby("patient").mean()
    return saved.reset_index().melt("patient", var_name="method", value_name="gain")


@st.cache_data
def questions(sparsity: float) -> pd.DataFrame:
    table = pd.read_csv(DATA / "study" / "benchmark_answers.csv")
    table = table[table.sparsity == LEVEL_NAMES[sparsity]]
    return table.assign(question=table.comparison.str.split(" ").str[0])


@st.cache_data
def older_networks() -> pd.DataFrame:
    """The 14 older networks: percent saved by the loop and by the best other method, mean over 3 seeds."""
    table = pd.read_csv(DATA / "study" / "benchmark_14_networks.csv")
    others = table[~table.method.isin([LOOP, CONTROL])]
    best = others.sort_values("energy").groupby(["task", "network", "seed"]).head(1).assign(method=BEST_OTHER)
    energy = pd.concat([table, best]).groupby(["task", "network", "method"]).energy.mean().unstack()
    out = pd.DataFrame({
        "loop": (1 - energy[LOOP] / energy[SIMPLE]) * 100,
        "other": (1 - energy[BEST_OTHER] / energy[SIMPLE]) * 100,
        "gap": (1 - energy[LOOP] / energy[BEST_OTHER]) * 100,
        "lower": energy[LOOP] < energy[BEST_OTHER] * 0.9999,       # same rule as notebook 15
    })
    return out.reset_index()


@st.cache_data
def levels() -> pd.DataFrame:
    """One row per patient and sparsity level, mean over the 3 seeds. The dense network with the simple rule is 100."""
    stacked = pd.read_csv(DATA / "study" / "stacked_savings.csv").set_index(KEY).sort_index()
    change = runs()
    change = change[(change.input == "change") & (change.method == LOOP)].set_index(KEY).energy
    dense = stacked.xs(0.0, level="sparsity")
    start = pd.MultiIndex.from_arrays([stacked.index.get_level_values(k) for k in ("patient", "seed")])
    base = dense.energy_simple_rule.loc[start].to_numpy()
    firing = dense.hidden_firing_rate.loc[start].to_numpy()
    out = pd.DataFrame({
        "pruned": stacked.energy_simple_rule / base * 100,
        "step": stacked.energy_hop_loop / base * 100,
        "change": change.loc[stacked.index].to_numpy() / base * 100,
        "firing": stacked.hidden_firing_rate / firing * 100,
        "auc": stacked.test_auc,
        "windows": stacked.test_seizure_windows,
    })
    out = out.groupby(["patient", "sparsity"]).mean().reset_index()
    out["counts"] = out.windows >= ENOUGH_SEIZURE_WINDOWS
    return out


@st.cache_data
def steps() -> list[float]:
    """What is left at each step on the way to 73 %: dense, pruned, hop-aware loop, send on change."""
    table = levels()
    at_90 = table[table.sparsity == 0.9]
    return [100.0, *(float(at_90[column].median()) for column in ("pruned", "step", "change"))]


@st.cache_data
def eeg_window() -> dict:
    """One 8-second window of patient chb01 as spike levels. See scripts/build_examples.py."""
    file = np.load(DATA / "examples" / "eeg_window.npz", allow_pickle=False)
    return {"levels": file["levels"], "rate": int(file["rate"]), "all_windows": float(file["all_windows"])}
