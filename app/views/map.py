"""Map: choose a network and a chip, run, watch, compare and export."""
import logging
from html import escape
from types import SimpleNamespace

import numpy as np
import streamlit as st

import charts
import engine
import text
from components.chip import chip_view
from components.chip import data as chip_data
from components.port import port_picker
from hopwise import CheckFailed, Chip, HopwiseError
from hopwise.cost import Problem, sent
from hopwise.io import EXPORT_SCRIPT, UnsafeFile, mapping_csv, mapping_json
from hopwise.report import cost_cells, html_report, number, saving, verdict
from hopwise.solve import HYPERGRAPH, LOOP, METHODS, SIMPLE, STAGES, grid_of

T = text.MAP


def show():
    settings, results = st.columns([1, 3], gap="large")
    with settings, st.container(gap="xsmall"):
        st.title(T["title"], anchor=False)
        choice = choose_network()
        run, clicked = None, False
        if choice.net:
            choose_chip(choice)
        if choice.ready:
            run = engine.known_run(choice.net, choice.chip, choice.input, choice.seed, choice.example)
            clicked = choice.button.button(T["run_again"] if run else T["run"], type="primary", width="stretch")
            if note := not_from_the_study(choice):
                choice.note.html(f'<p class="quiet">{note}</p>')
    with results:
        if choice.net is None:
            explain_files(choice.problem)
        elif clicked:
            run = run_now(choice)
        elif run is None and choice.ready:
            invite(choice)
        if run:
            show_result(choice, run)


# ---------------------------------------------------------------- settings

def choose_network():
    choice = SimpleNamespace(net=None, problem=None, chip=None, input=None, seed=0, example=None, ready=False,
                             button=None, note=None)
    source = st.segmented_control(T["network"], [T["example"], T["upload"]], default=T["example"], required=True,
                                  label_visibility="collapsed")
    if source == T["example"]:
        examples = engine.examples()
        name = st.selectbox(T["example"], list(examples), format_func=lambda i: text.EXAMPLES[i][0],
                            label_visibility="collapsed")
        choice.example = examples[name]
        choice.net = engine.example_network(name)
        st.html(f'<p class="quiet">{text.EXAMPLES[name][1].format(patient=choice.example.patient)}</p>')
        return choice

    file = st.file_uploader(T["upload_label"], help=T["upload_help"], key="upload")
    if file is None:
        return choice
    # read each upload once per visitor, and keep it only for this visit
    if st.session_state.get("upload_id") != file.file_id:
        st.session_state.upload_id = file.file_id
        try:
            st.session_state.upload_net = engine.read_upload(file.getvalue(), file.name)
        except HopwiseError as error:
            st.session_state.upload_net = error
    if isinstance(st.session_state.upload_net, HopwiseError):
        choice.problem = st.session_state.upload_net
        return choice
    choice.net = st.session_state.upload_net
    size = T["size"].format(neurons=choice.net.neurons, layers="-".join(map(str, choice.net.layers)),
                            connections=choice.net.connections)
    st.html(f'<p class="quiet">{size}</p>')
    if not choice.net.rates_given:
        st.warning(T["no_rates"])
    return choice


def explain_files(problem):
    """Shown next to the upload: what is wrong with the file, or how a file should look."""
    if problem:
        st.error(str(problem))
    if isinstance(problem, UnsafeFile):
        st.code(EXPORT_SCRIPT, language="python")
    else:
        st.subheader(T["format"], anchor=False)
        st.markdown(T["format_text"])


def choose_chip(choice):
    net, example = choice.net, choice.example
    per_core = st.segmented_control(T["per_core"], [16, 32, 64, 128], default=32, required=True)
    own = st.segmented_control(T["grid"], [T["grid_auto"], T["grid_own"]], default=T["grid_auto"], required=True)
    grid = None
    if own == T["grid_own"]:
        a, b = st.columns(2)
        grid = (int(a.number_input(T["width"], 1, 32, 4)), int(b.number_input(T["height"], 1, 32, 4)))

    modes = net.input_modes()
    first = example.input if example else modes[0]
    why = T["only_chip"] if modes == ["chip"] else None if "change" in modes else T["no_changes"]
    choice.input = st.selectbox(T["input"], modes, index=modes.index(first), format_func=text.INPUTS.get, help=why,
                                key=f"input {example.id if example else st.session_state.get('upload_id')}")

    try:
        shape = grid_of(net, Chip(per_core, grid), choice.input)
    except HopwiseError as error:
        st.error(str(error))
        return
    port = (0, 0)
    if choice.input != "chip":
        large = shape[0] > 7                                    # a wide grid gets the whole column
        label, picker = (st.container(), st.container()) if large else st.columns(2, vertical_alignment="center")
        label.html(f'<p class="label">{T["port"]}</p><p class="quiet">{T["port_help"]}</p>')
        with picker:
            port = port_picker(shape, room=262 if large else 124)
    choice.button, choice.note = st.empty(), st.empty()

    with st.expander(T["advanced"]):
        study = Chip()
        costs = [st.number_input(T[name], 0.0, 1000.0, getattr(study, name), 0.1, format="%.1f")
                 for name in ("e_router", "e_link", "l_router", "l_link")]
        choice.seed = int(st.number_input(T["seed"], 0, 10**6, example.seed if example else 0,
                                          key=f"seed {example.id if example else 'upload'}"))
    choice.chip = Chip(per_core, grid, port, *costs)
    choice.ready = True


def not_from_the_study(choice):
    if choice.example is None:
        return T["not_study_network"]
    example, study_chip = choice.example, choice.chip == Chip()
    if example.id == "seizure_change" and study_chip:       # its own text already says that it was not
        return ""
    same = study_chip and choice.input in example.study_inputs and choice.seed == example.seed
    return "" if same else T["not_study_settings"]


# ---------------------------------------------------------------- running

def run_now(choice):
    bar = st.progress(0.0, text=stages(STAGES[0]))
    try:
        return engine.live_run(
            choice.net, choice.chip, choice.input, choice.seed,
            on_progress=lambda stage, fraction: bar.progress(min(fraction, 1.0), text=stages(stage)),
            on_wait=lambda: bar.progress(0.0, text=T["waiting"]))
    except CheckFailed as error:
        st.error(f"{T['check_failed']} {T['check_failed_help']}")
        st.code(str(error), language=None)
    except HopwiseError as error:
        st.error(str(error))
    except Exception:                       # never show a stack trace, but keep it in the log of the server
        logging.getLogger(__name__).exception("mapping failed")
        st.error(T["went_wrong"])
    finally:
        bar.empty()
    return None


def stages(current):
    """All stages in a row, with the current one in bold."""
    return "  →  ".join(f"**{s}**" if s == current else s for s in STAGES)


def invite(choice):
    problem = Problem(choice.net, choice.chip, choice.input)
    with st.container(border=True, height=320, vertical_alignment="center", horizontal_alignment="center"):
        st.html(f'<div class="invite"><p class="lead">{T["ready"]}</p>'
                f'<p class="quiet">{T["ready_size"].format(neurons=problem.n, cores=problem.k)}</p></div>')


# ---------------------------------------------------------------- results

def show_result(choice, run):
    net, chip, solution = choice.net, choice.chip, run.solution
    run_key = engine.run_id(net, chip, choice.input, choice.seed) + f"|{run.live}|{run.seconds}"
    st.html(f'<p class="verdict">{escape(verdict(solution))}</p>')
    picture, numbers = st.columns([2.55, 1], gap="medium")
    with picture:
        chip_view(chip_data.for_result(net, chip, choice.input, solution, run_key), key="chip")
    with numbers:
        show_numbers(solution, run)

    methods, cores, game, download = st.tabs(list(T["tabs"]))
    with methods:
        show_methods(solution)
    with cores:
        show_cores(choice, solution)
    with game:
        if solution[LOOP].cores == 1:
            st.write(T["game_one_core"])
        elif not solution[LOOP].messages:
            st.write(T["game_no_messages"])
        else:
            st.write(T["game_lead"])
            left, _ = st.columns([2, 1])
            with left:
                chip_view(chip_data.for_game(net, chip, choice.input, solution, run_key + "|game"), key="game")
    with download:
        show_downloads(choice, solution)


def show_numbers(solution, run):
    before, after = solution[SIMPLE], solution[LOOP]
    percent = saving(solution)
    less = T["less"].format(percent=f"{percent:.{0 if percent >= 2 else 1}f}") if percent >= 0.05 else T["same_energy"]

    def change(a, b, digits=2, decimals=0):
        values = [number(value, digits, decimals, like=a) for value in (a, b)]
        long = " long" if len("".join(values)) > 12 else ""
        return f'<div class="change{long}">{values[0]}<i>→</i><wbr>{values[1]}</div>'

    energy, elp = change(before.energy, after.energy), change(before.elp, after.elp)
    distance = f'<div class="change">{before.mean_hops:.2f}<i>→</i>{after.mean_hops:.2f}</div>'
    messages = change(before.messages, after.messages, 3, 1)
    st.html(f"""<div class="numbers">
<div class="main"><h4>{T["energy"]}</h4>{energy}<div class="unit">{T["energy_unit"]}</div><div class="less">{less}</div></div>
<div><h4>{T["distance"]}</h4>{distance}<div class="unit">{T["distance_unit"]}</div></div>
<div><h4>{T["messages"]}</h4>{messages}<div class="unit">{T["messages_unit"]}</div></div>
<div class="small"><h4>{T["elp"]}</h4>{elp}<div class="unit">{T["elp_unit"]}</div></div>
<div class="checked"><b>{T["checked"]}</b><div class="unit">{T["checked_text"]}</div></div>
<div class="unit">{text.SIMULATED}</div>
<div class="unit">{T["live"].format(seconds=run.seconds) if run.live else T["saved"]}</div>
</div>""")
    if solution.stopped_early:
        st.warning(T["stopped_early"].format(limit=engine.TIME_LIMIT))


def show_methods(solution):
    c = T["table"]
    rows = []
    for method in METHODS:
        if method in solution:
            rows.append([text.METHOD[method], *cost_cells(solution, method)])
        else:
            rows.append([text.METHOD[method], solution.skipped[method]])
    st.html(charts.table([c[k] for k in ("method", "energy", "change", "elp", "messages", "hops", "seconds")], rows,
                         numbers=range(1, 7), highlight=len(rows) - 1))
    starts, method = len(solution) - 1, text.START[solution.started_from]
    notes = [T["started_from"].format(count=starts, method=method) if starts > 1 else
             T["started_from_one"].format(method=method), T["table_note"]]
    if HYPERGRAPH in solution:
        notes.append(T["table_note_runs"])
    st.html(f'<p class="quiet">{" ".join(notes)}</p>')


def show_cores(choice, solution):
    net, result = choice.net, solution[LOOP]
    traffic = sent(Problem(net, choice.chip, choice.input), result.core_of)
    cores, layer_of = result.cores, net.layer_of()
    between = traffic[:cores] + traffic[:cores].T
    rows = []
    for core, (x, y) in enumerate(result.position):
        members = np.flatnonzero(result.core_of == core)
        layers = [text.CHIP["fromLayer"].format(n=int((layer_of[members] == i).sum()), layer=text.layer_name(i, net))
                  for i in np.unique(layer_of[members])]
        partner = int(between[core].argmax())
        talks = text.CHIP["partner"].format(other=partner, messages=number(between[core, partner])) \
            if between[core].any() else ""
        rows.append([core, f"({x}, {y})", f"{len(members)} / {choice.chip.neurons_per_core}", ", ".join(layers),
                     number(traffic[core].sum()), number(traffic[:, core].sum()), talks])
    c = T["cores"]
    st.write(T["cores_lead"])
    st.html(charts.table([c[k] for k in ("core", "place", "neurons", "layers", "sends", "receives", "partner")], rows,
                         numbers=(4, 5)))


def show_downloads(choice, solution):
    net, chip = choice.net, choice.chip
    files = (
        ("download_json", "application/json", lambda: mapping_json(net, chip, choice.input, choice.seed, solution, LOOP)),
        ("download_csv", "text/csv", lambda: mapping_csv(net, solution[LOOP])),
        ("download_report", "text/html", lambda: html_report(net, chip, choice.input, choice.seed, solution)),
    )
    st.write(T["download_lead"])
    for column, (name, kind, make) in zip(st.columns(3), files):
        with column:
            st.download_button(T[name], make, file_name=T[name], mime=kind, on_click="ignore", width="stretch")
            st.html(f'<p class="quiet">{T[name + "_help"]}</p>')
