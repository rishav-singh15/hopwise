"""Evidence: the benchmark on 17 test patients, the second task, and what did not work."""
import streamlit as st

import charts
import study
import text

T = text.EVIDENCE


def show():
    clicked = st.query_params.get("source")
    if clicked in text.SOURCES:
        number, meaning, file, how = text.SOURCES[clicked]
        with st.container(border=True):
            st.html(f'<p class="label">{T["source_of"]}</p><p class="verdict">{number}. {meaning}.</p>'
                    f'<p class="quiet"><span class="mono">data/study/{file}</span><br>{how}</p>')

    st.title(T["title"], anchor=False)
    st.html(f'<p class="lead">{T["lead"]}</p>')
    st.html(f'<p class="simulated">{text.SIMULATED}</p>')

    with st.container(horizontal=True, gap="medium"):
        level = st.segmented_control(T["sparsity"], list(text.LEVELS), default=0.9, format_func=text.LEVELS.get,
                                     required=True)
        measure = st.segmented_control(T["measure"], list(T["measures"]), default="energy", format_func=T["measures"].get,
                                       required=True)
        input_mode = st.selectbox(T["input"], list(text.INPUTS), format_func=text.INPUTS.get, width=250)
    st.subheader(T["chart"].format(measure=T["measures"][measure]), anchor=False)
    st.altair_chart(charts.evidence(study.gains(input_mode, level, measure), measure), theme=None, width="stretch",
                    alt=T["chart_alt"])
    note = T["chart_note"] + ("" if input_mode == "step" else " " + T["few_methods"])
    st.html(f'<p class="quiet">{note}</p>')

    show_questions(level)
    show_second_task()
    st.header(T["failed"], anchor=False)
    st.markdown("\n".join(f"- {item}" for item in T["failed_items"]))
    show_sources(clicked)


def p_value(p):
    return "< 0.001" if p < 0.001 else f"{p:.2f}"


def show_questions(level):
    st.header(T["questions"], anchor=False)
    st.write(T["questions_lead"].format(level=T["level_name"][level]))
    rows = [[T["question"][q.question], f"{q.energy_gain:.1f} %", f"{q.elp_gain:.1f} %",
             f"{q.patients_better} of {q.patients}", p_value(q.p_energy), p_value(q.p_elp),
             T["pass"] if q.beats else T["fail"]]
            for q in study.questions(level).itertuples()]
    c = T["columns"]
    st.html(charts.table([c[k] for k in ("question", "energy", "elp", "better", "p", "p_elp", "result")], rows,
                         numbers=range(1, 6)))
    st.html(f'<p class="quiet">{T["p_note"]}</p>')


def show_second_task():
    st.header(T["second"], anchor=False)
    st.write(T["second_lead"])
    rows = [[f"{n.task[0].upper()}{n.task[1:]}, {text.network_name(n.network)}", f"{n.loop:.1f} %", f"{n.other:.1f} %",
             f"{abs(n.gap):.1f} %", T["second_result"][bool(n.lower)]] for n in study.older_networks().itertuples()]
    c = T["second_columns"]
    st.html(charts.table([c[k] for k in ("network", "loop", "other", "gap", "result")], rows, numbers=(1, 2, 3)))


def show_sources(clicked):
    st.header(T["sources"], anchor=False)
    st.write(T["sources_lead"])
    names = list(text.SOURCES)
    st.html(charts.table(T["source_columns"], text.SOURCES.values(),
                         highlight=names.index(clicked) if clicked in names else None))
    st.markdown(f'[{T["notebook"]}]({text.NOTEBOOK_15})  |  [{T["data"]}]({text.STUDY_TABLES})')
