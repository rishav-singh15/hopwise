"""A small picture of the grid. Click an edge position to choose where outside input enters."""
import streamlit as st

import text

CSS = """
.grid { display: grid; gap: var(--gap); width: max-content; }
.cell { width: var(--side); height: var(--side); border-radius: 22%; background: #e9e3d6; border: 0; padding: 0; }
button.cell { background: #d3e3ee; cursor: pointer; }
button.cell:hover { background: #a9cbe1; }
button.cell[aria-checked="true"] { background: #1f2937; }
button.cell:focus-visible { outline: 2px solid var(--st-primary-color); outline-offset: 1px; }
"""

JS = """
export default function ({ data, parentElement, setStateValue }) {
  const [width, height] = data.grid;
  parentElement.querySelector(".grid")?.remove();
  const grid = document.createElement("div");
  grid.className = "grid";
  grid.setAttribute("role", "radiogroup");
  grid.setAttribute("aria-label", data.label);
  grid.style.gridTemplateColumns = `repeat(${width}, auto)`;
  const pitch = Math.min(20, data.room / width);
  grid.style.setProperty("--side", `${pitch * 0.85}px`);
  grid.style.setProperty("--gap", `${pitch * 0.15}px`);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const edge = x === 0 || y === 0 || x === width - 1 || y === height - 1;
      const cell = document.createElement(edge && !data.off ? "button" : "span");
      cell.className = "cell";
      if (edge && !data.off) {
        cell.type = "button";
        cell.title = `(${x}, ${y})`;
        cell.setAttribute("role", "radio");
        cell.setAttribute("aria-label", cell.title);
        cell.setAttribute("aria-checked", x === data.port[0] && y === data.port[1]);
        cell.onclick = () => setStateValue("port", [x, y]);
      }
      grid.append(cell);
    }
  }
  parentElement.append(grid);
}
"""

_component = st.components.v2.component("hopwise_port", css=CSS, js=JS)


def port_picker(grid: tuple[int, int], room: int, key: str = "port") -> tuple[int, int]:
    """The chosen position. Falls back to the corner when the grid no longer has the chosen one.

    room is the width in pixels that the picture may take.
    """
    chosen = tuple(int(v) for v in st.session_state.get(f"{key}_chosen", (0, 0)))
    width, height = grid
    x, y = chosen
    if not (x < width and y < height and (x in (0, width - 1) or y in (0, height - 1))):
        chosen = (0, 0)

    def keep():
        st.session_state[f"{key}_chosen"] = tuple(st.session_state[key].port)

    _component(data={"grid": list(grid), "port": list(chosen), "room": room, "label": text.MAP["port"]}, key=key,
               on_port_change=keep)
    return chosen
