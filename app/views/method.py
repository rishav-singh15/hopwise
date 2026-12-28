"""Method: how it works, what a message costs, the limits, and the credits."""
import streamlit as st

import text
from components.one_message import one_message

T = text.METHOD_PAGE


def show():
    st.title(T["title"], anchor=False)
    st.html(f'<p class="simulated">{text.SIMULATED}</p>')
    st.header(T["one_message"], anchor=False)
    st.write(T["one_message_text"])
    picture, _ = st.columns([2, 1])
    with picture:
        one_message()

    st.header(T["loop"], anchor=False)
    st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(T["loop_steps"], 1)))
    st.write(T["loop_text"])

    st.header(T["cost"], anchor=False)
    st.write(T["cost_text"])
    st.html(f'<p class="formula">{T["cost_formula"]}</p>')
    st.write(T["cost_constants"])
    st.write(T["cost_example"])
    st.write(T["cost_total"])

    st.header(T["limits"], anchor=False)
    st.write(T["limits_lead"])
    st.markdown("\n".join(f"- {limit}" for limit in text.LIMITS))

    st.header(T["links"], anchor=False)
    st.markdown("\n".join(f"- [{name}]({url})" for name, url in T["link_list"]))
    st.header(T["references"], anchor=False)
    st.markdown("\n".join(f"- {item}" for item in T["reference_list"]))
    st.header(T["data"], anchor=False)
    st.markdown("\n".join(f"- {item}" for item in T["data_list"]))
    st.header(T["authors"], anchor=False)
    st.write(T["authors_text"])
