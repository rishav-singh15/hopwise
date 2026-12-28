"""Every page opens, and nothing a visitor does ends in a stack trace."""
import io
import json

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import engine
import text
from hopwise import CheckFailed

from conftest import ROOT

MAIN = str(ROOT / "app" / "main.py")


def page(name):
    """Run one page on its own. AppTest cannot follow st.navigation to pages that are functions."""
    script = f"""
import sys
sys.path[:0] = [{str(ROOT / 'src')!r}, {str(ROOT / 'app')!r}]
import streamlit as st
import text
from views import {name}
here = st.Page(lambda: None, title="x", url_path="x")
st.session_state.pages = dict.fromkeys(text.PAGES, here)
{name}.show()
"""
    return AppTest.from_string(script, default_timeout=120).run()


def words(app):
    """All text on the page, whatever element it sits in."""
    found = []

    def walk(block):
        for child in block.children.values() if hasattr(block, "children") else ():
            proto = getattr(child, "proto", None)
            for field in ("body", "value", "label", "text"):
                value = getattr(proto, field, None) or getattr(child, field, None)
                if isinstance(value, str):
                    found.append(value)
            walk(child)

    walk(app._tree)
    return " ".join(found)


def test_the_app_starts():
    app = AppTest.from_file(MAIN, default_timeout=120).run()
    assert not app.exception
    assert app.title[0].value == text.HOME["title"]


@pytest.mark.parametrize("name", text.PAGES)
def test_every_page_opens(name):
    app = page(name)
    assert not app.exception and not app.error
    assert "Not measured on a chip" in words(app)


@pytest.mark.parametrize("example", text.EXAMPLES)
def test_every_example_shows_its_result_at_once(example):
    app = page("map")
    app.selectbox[0].select(example).run()
    assert not app.exception and not app.error
    assert "Checked" in words(app)


def test_run_live_gives_the_saved_result():
    app = page("map")
    before = words(app)
    app.button[0].click().run()
    assert not app.exception and not app.error
    after = words(app)
    assert "Saved result" in before and "Live run" in after
    for number in ("913", "578", "66.6"):
        assert number in before and number in after


def test_other_settings_ask_to_run_first():
    app = page("map")
    app.segmented_control[1].set_value(64).run()
    assert text.MAP["ready"] in words(app) and text.MAP["not_study_settings"] in words(app)
    app.button[0].click().run()
    assert not app.exception and "Checked" in words(app)


def test_a_grid_that_is_too_small_gets_a_message():
    app = page("map")
    app.segmented_control[2].set_value(text.MAP["grid_own"]).run()
    app.number_input[0].set_value(2).run()
    assert "needs at least 12 cores" in app.error[0].value
    assert not app.exception


def upload(data, name):
    app = page("map")
    app.segmented_control[0].set_value(text.MAP["upload"]).run()
    app.file_uploader[0].set_value((name, data, "application/octet-stream")).run()
    return app


def npz(**arrays):
    out = io.BytesIO()
    np.savez_compressed(out, **arrays)
    return out.getvalue()


def test_upload_and_run():
    app = upload(npz(W0=np.ones((40, 8)), W1=np.ones((30, 40))), "mine.npz")
    assert not app.exception and not app.error
    assert app.warning[0].value == text.MAP["no_rates"]
    app.button[0].click().run()
    assert not app.exception and "Checked" in words(app) and text.MAP["not_study_network"] in words(app)


def links(neurons, targets, **more):
    connections = [{"source": i, "targets": targets(i), "rate": 0.5} for i in range(neurons)]
    return json.dumps({"neurons": neurons, "connections": connections} | more).encode()


@pytest.mark.parametrize("data, name, says", [
    # two groups that never talk to each other, numbered in turns: the best mapping needs no messages at all
    (links(64, lambda i: [(i + step) % 64 for step in (2, 6, 14, 30)]), "groups.json", "needs no messages between cores"),
    (links(100, lambda i: []), "no_connections.json", "this network sends no messages"),
    (links(1, lambda i: [0]), "one_neuron.json", "Everything fits on one core"),
    (npz(W0=np.ones((40, 40)), W1=np.ones((40, 40)), rates=np.zeros(120)), "silent.npz", "this network sends no messages"),
    (npz(W0=np.ones((200, 1))), "one_input.npz", "The simple rule is good enough here"),
], ids=lambda value: value if isinstance(value, str) and "." in value else "")
def test_odd_networks(data, name, says):
    app = upload(data, name)
    assert not app.exception and not app.error
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert says in words(app) and "Checked" in words(app)


@pytest.mark.parametrize("data, name, message", [
    (npz(W0=np.ones((64, 10)), W1=np.ones((5, 128))), "a.npz", "W1 expects 128 inputs, but W0 has 64 outputs."),
    (b"not a zip", "a.npz", "not a valid .npz"),
    (npz(W0=np.ones((9000, 200))), "a.npz", "The online limit is 4,000."),
    (json.dumps({"neurons": 5}).encode(), "a.json", "connections"),
    (b"\x80\x04.", "model.pkl", "5-line script"),
    (b"hello", "notes.txt", ".npz and .json"),
])
def test_bad_uploads_show_a_message_and_no_stack_trace(data, name, message):
    app = upload(data, name)
    assert not app.exception
    assert message in app.error[0].value
    if name.endswith(".pkl"):
        assert "np.savez_compressed" in app.code[0].value


def test_a_failed_check_shows_no_result(monkeypatch):
    def broken(*args, **kwargs):
        raise CheckFailed("hop-aware loop: The two scorers disagree on the energy.")

    monkeypatch.setattr(engine, "solve", broken)
    app = page("map")
    app.segmented_control[1].set_value(16).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.error[0].value.startswith(text.MAP["check_failed"])
    assert "Checked" not in words(app)


def test_a_surprise_shows_a_message_and_no_stack_trace(monkeypatch):
    def surprise(*args, **kwargs):
        raise ZeroDivisionError("something nobody thought of")

    monkeypatch.setattr(engine, "solve", surprise)
    app = page("map")
    app.button[0].click().run()
    assert not app.exception
    assert app.error[0].value == text.MAP["went_wrong"]


def test_the_engine_does_not_need_streamlit():
    for path in (ROOT / "src").rglob("*.py"):
        assert "import streamlit" not in path.read_text("utf-8"), path


def test_nothing_in_the_app_opens_a_pickle():
    for folder in ("src", "app"):
        for path in (ROOT / folder).rglob("*.py"):
            code = path.read_text("utf-8")
            assert "import pickle" not in code and "allow_pickle=True" not in code, path
