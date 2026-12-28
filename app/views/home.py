"""Home: what Hopwise does and the main result, in 20 seconds."""
import streamlit as st

import charts
import engine
import study
import text
from components.chip import chip_view
from components.chip import data as chip_data
from hopwise import Chip
from hopwise.solve import LOOP, SIMPLE

EXAMPLE = "seizure_90"


def show():
    t = text.HOME
    pages = st.session_state.pages
    st.title(t["title"], anchor=False)
    st.html(f'<p class="lead">{t["lead"]}</p>')
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        if st.button(t["button"], type="primary"):
            st.switch_page(pages["map"])
        st.page_link(pages["evidence"], label=t["evidence"])

    example = engine.examples()[EXAMPLE]
    solution = engine.saved_run(EXAMPLE, "step").solution
    left, right, words = st.columns([1.06, 1.06, 0.9], gap="medium", vertical_alignment="center")
    for column, method, name in ((left, SIMPLE, t["simple"]), (right, LOOP, t["hopwise"])):
        with column:
            energy = t["chip_energy"].format(energy=solution[method].energy)
            st.html(f'<div class="chip-title">{name}<span>{energy}</span></div>')
            chip_view(chip_data.for_show(engine.example_network(EXAMPLE), Chip(), "step", solution, method,
                                         f"home-{method}"), key=f"home-{method}")
    with words:
        for sentence in t["about_chips"]:
            st.write(sentence.format(patient=example.patient))

    st.header(t["result"], anchor=False)
    for column, name in zip(st.columns(3, gap="large"), ("saving", "auc", "better")):
        with column:
            st.html(f'<div class="finding"><b>{t[name]}</b><p>{t[name + "_text"]}</p></div>')
            st.page_link(pages["evidence"], label=t["source"], query_params={"source": name})
    st.html(f'<p class="simulated">{text.SIMULATED}</p>')

    st.header(t["steps"], anchor=False)
    st.write(t["steps_lead"])
    st.html(charts.steps(t["step_names"], study.steps()))
    st.write(t["firing"])
    st.page_link(pages["evidence"], label=t["source"], query_params={"source": "firing"})
