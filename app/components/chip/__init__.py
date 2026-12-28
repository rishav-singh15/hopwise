"""The chip view as a Streamlit component. The drawing is in chip.js, the data for it in data.py."""
from pathlib import Path

import streamlit as st

_HERE = Path(__file__).parent
_component = st.components.v2.component(
    "hopwise_chip", css=(_HERE / "chip.css").read_text("utf-8"), js=(_HERE / "chip.js").read_text("utf-8"))


def chip_view(data: dict, key: str):
    _component(data=data, key=key)
