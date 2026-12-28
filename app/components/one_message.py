"""A small animation: one spike to five targets, counted per connection and per core."""
import streamlit as st

import text
import theme

CSS = """
.box { display: grid; grid-template-columns: 1fr 1fr; gap: 28px; font-family: var(--st-font); color: var(--st-text-color); }
figure { margin: 0; } figcaption { display: flex; justify-content: space-between; font-weight: 700; margin-bottom: 4px; }
figcaption span { font: 600 15px var(--st-code-font); }
svg { width: 100%; height: auto; display: block; overflow: visible; }
button { grid-column: 1 / -1; justify-self: start; font: 600 15px var(--st-font); color: inherit; border: 1px solid #ddd6c7;
         background: #fffdf9; border-radius: 8px; padding: 7px 14px; cursor: pointer; }
button:hover { border-color: #5b6472; } button:focus-visible { outline: 2px solid var(--st-primary-color); }
@media (max-width: 560px) { .box { grid-template-columns: 1fr; } }
"""

JS = """
const SENDER = [52, 95];
const CORES = [{ at: [236, 14], targets: [[262, 40], [262, 76], [292, 58]] }, { at: [236, 104], targets: [[262, 148], [292, 130]] }];

export default function ({ data, parentElement }) {
  if (parentElement.querySelector(".box")) return;
  const t = data.text, c = data.colors;
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const svg = (tag, attributes) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
  };
  const box = document.createElement("div");
  box.className = "box";
  const players = [t.per_connection, t.per_core].map((title, perCore) => {
    const targets = CORES.flatMap((core) => core.targets);
    const ends = perCore ? CORES.map((core) => [core.at[0], core.at[1] + 36]) : targets;
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    const count = document.createElement("span");
    count.textContent = t.messages.replace("{n}", ends.length);
    caption.append(title, count);
    const chart = svg("svg", { viewBox: "0 0 330 190", role: "img", "aria-label": `${title}: ${count.textContent}` });
    const tile = (x, y, w, h) => svg("rect", { x, y, width: w, height: h, rx: 9, fill: c.tile });
    chart.append(tile(16, 59, 72, 72), ...CORES.map((core) => tile(...core.at, 84, 72)));
    for (const [x, y] of ends) chart.append(svg("line", { x1: SENDER[0], y1: SENDER[1], x2: x, y2: y, stroke: c.line, "stroke-width": 2 }));
    const dots = targets.map(([cx, cy]) => svg("circle", { cx, cy, r: 8, fill: c.target }));
    chart.append(...dots, svg("circle", { cx: SENDER[0], cy: SENDER[1], r: 10, fill: c.sender }));
    const messages = ends.map(([x, y]) => {
      const dot = svg("circle", { r: 6, fill: c.sender, opacity: still ? 1 : 0, transform: `translate(${(SENDER[0] + x) / 2} ${(SENDER[1] + y) / 2})` });
      chart.append(dot);
      return [dot, x, y];
    });
    figure.append(caption, chart);
    box.append(figure);
    return () => {
      for (const [dot, x, y] of messages) {
        dot.animate([{ transform: `translate(${SENDER[0]}px, ${SENDER[1]}px)`, opacity: 1 }, { transform: `translate(${x}px, ${y}px)`, opacity: 1 }],
          { duration: 1100, easing: "ease-in-out" });
      }
      for (const dot of dots) dot.animate([{ fill: c.target }, { fill: c.sender }, { fill: c.target }], { delay: 1050, duration: 900 });
    };
  });
  const play = () => still || players.forEach((p) => p());
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = t.again;
  button.onclick = play;
  if (!still) box.append(button);
  parentElement.append(box);
  setTimeout(play, 700);
}
"""

_component = st.components.v2.component("hopwise_one_message", css=CSS, js=JS)


def one_message(key: str = "one_message"):
    words = {name: text.METHOD_PAGE[name] for name in ("per_connection", "per_core", "messages", "again")}
    _component(key=key, data={"text": words, "colors": {"tile": "#CFE2EE", "line": "#A9A494", "sender": theme.BLUE,
                                                        "target": theme.LAYERS[1]}})
