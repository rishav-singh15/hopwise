"""Hopwise, the app.  Start it with:  streamlit run app/main.py"""
import sys
from pathlib import Path

import streamlit as st

# Use the engine of this repo, also when it is not installed (as on Streamlit Community Cloud).
SOURCE = str(Path(__file__).parents[1] / "src")
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

import engine  # noqa: E402
import text  # noqa: E402
from views import design, evidence, home, map, method  # noqa: E402

HERE = Path(__file__).parent
st.set_page_config(page_title="Hopwise", page_icon=str(HERE / "static" / "icon.svg"), layout="wide")
st.logo(str(HERE / "static" / "logo.svg"), size="large")
st.html(HERE / "style.css")
engine.start_compiling()

pages = {
    "home": st.Page(home.show, title=text.PAGES["home"], url_path="home", default=True),
    "map": st.Page(map.show, title=text.PAGES["map"], url_path="map"),
    "design": st.Page(design.show, title=text.PAGES["design"], url_path="design"),
    "evidence": st.Page(evidence.show, title=text.PAGES["evidence"], url_path="evidence"),
    "method": st.Page(method.show, title=text.PAGES["method"], url_path="method"),
}
st.session_state.pages = pages
st.navigation(list(pages.values()), position="top").run()
