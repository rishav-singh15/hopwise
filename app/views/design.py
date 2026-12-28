"""Design: how far to prune. Energy against accuracy, for the four levels that were tested."""
import numpy as np
import streamlit as st

import charts
import study
import text

T = text.DESIGN


def show():
    st.title(T["title"], anchor=False)
    st.html(f'<p class="lead">{T["lead"]}</p>')
    st.html(f'<p class="simulated">{text.SIMULATED}</p>')
    table = study.levels()
    controls, picture = st.columns([1, 2], gap="large")
    with controls:
        level = st.select_slider(T["sparsity"], list(text.LEVELS), value=0.9, format_func=text.LEVELS.get)
        limit = st.number_input(T["limit"], 0.8, 1.0, 0.96, 0.005, format="%.3f")
        column = "change" if st.toggle(T["change"]) else "step"
        show_level(table, level, column)
    with picture:
        st.html(f'<p class="verdict">{advice(table, limit)}</p>')
        st.altair_chart(charts.design(table, level, column, limit), theme=None, width="stretch",
                        alt=T["chart_alt"])
        st.html(f'<p class="quiet">{T["dot"].format(level=text.LEVELS[level].lower())}</p>')

    show_eeg()
    st.header(T["notes_title"], anchor=False)
    st.markdown("\n".join(f"- {note}" for note in T["notes"]))


def advice(table, limit):
    """The level with the least energy whose mean AUC meets the limit. Energy falls with every level."""
    auc = table[table.counts].groupby("sparsity").auc.mean()
    good = [level for level in text.LEVELS if round(auc[level], 3) >= round(limit, 3)]
    if not good:
        best = auc.idxmax()
        return T["advice_none"].format(limit=limit, best=auc[best], level=T["level_name"][best])
    if good == [0.0]:
        return T["advice_dense"].format(limit=limit)
    return T["advice"].format(level=text.LEVELS[max(good)], limit=limit)


def show_level(table, level, column):
    here = table[table.sparsity == level]
    numbers = (
        (T["energy_left"], f"{here[column].median():.0f} %", T["energy_left_unit"]),
        (T["auc"], f"{here[here.counts].auc.mean():.3f}", T["auc_unit"]),
        (T["firing"], f"{here.firing.median():.0f} %", T["firing_unit"]),
    )
    rows = "".join(f'<div><h4>{name}</h4><div class="change">{value}</div><div class="unit">{unit}</div></div>'
                   for name, value, unit in numbers)
    st.html(f'<div class="numbers">{rows}<div class="unit">{T["firing_note"]}</div></div>')


def show_eeg():
    st.header(T["eeg_title"], anchor=False)
    window = study.eeg_window()
    levels = window["levels"]
    changes = (levels[:, 1:] != levels[:, :-1]).mean(axis=1)
    channel = int(np.abs(changes - window["all_windows"]).argmin())         # the most typical channel of this window
    words, picture = st.columns([1, 2], gap="large")
    with words:
        st.write(T["eeg_lead"])
        st.write(T["change_gain"])
    with picture:
        top, bottom = charts.eeg(levels[channel], window["rate"])
        with st.container(gap=None):
            st.altair_chart(top, theme=None, width="stretch", alt=T["eeg_alt"])
            st.altair_chart(bottom, theme=None, width="stretch", alt=T["eeg_alt"])
        st.html(f'<p class="quiet">{T["eeg_window"].format(channel=channel + 1, percent=changes[channel] * 100, mean=window["all_windows"] * 100)}</p>')
