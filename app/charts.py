"""The charts. Each takes a table from study.py and returns an Altair chart or a piece of HTML."""
from html import escape

import altair as alt
import pandas as pd

import text
import theme

FONT, MONO = "Nunito", "JetBrains Mono"


def _style(chart, **padding):
    return (chart.properties(padding={"left": 4, "top": 6, "right": 6, "bottom": 4} | padding)
            .configure(font=FONT, background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=theme.INK, titleColor=theme.MUTED, labelFontSize=13, titleFontSize=13,
                            titleFontWeight="normal", gridColor="#E7E0D2", domainColor=theme.LINE, tickColor=theme.LINE,
                            titlePadding=10))


def steps(names, values) -> str:
    """Where the saving comes from: four bars from 100 down. The mapping by the loop is blue."""
    colors = [theme.METHOD["simple rule"]] * 2 + [theme.BLUE] * 2
    rows = "".join(
        f'<div class="name">{escape(name)}</div>'
        f'<div class="track"><span class="bar" style="width:{value * 0.92:.1f}%;background:{color}"></span>'
        f'<b>{value:.0f}</b></div>'
        for name, value, color in zip(names, values, colors))
    return f'<div class="steps">{rows}</div>'


def evidence(gains: pd.DataFrame, measure: str) -> alt.Chart:
    """One row per method, one dot per patient, the median as a bar and a number."""
    table = gains.assign(name=gains.method.map(text.STUDY_METHOD))
    order = [m for m in text.STUDY_METHOD if m in set(gains.method)]
    middle = table.groupby(["method", "name"], as_index=False).gain.median()
    middle["label"] = middle.gain.map(lambda g: f"{g:.1f} %")
    colors = alt.Scale(domain=order, range=[theme.METHOD.get(m, theme.OTHER_METHOD) for m in order])
    names = [text.STUDY_METHOD[m] for m in order]
    unit = text.EVIDENCE["measures"][measure]
    low, high = min(-5, table.gain.min()), max(5, table.gain.max())
    x = alt.X("gain:Q", title=text.EVIDENCE["chart_x"].format(measure=unit if measure == "elp" else unit.lower()),
              scale=alt.Scale(domain=[low - (high - low) * 0.02, high + (high - low) * 0.02], nice=False),
              axis=alt.Axis(tickCount=7, format=".0f"))
    y = alt.Y("name:N", sort=names, title=None, axis=None)
    below = alt.value(30)           # the dots sit below the name of the method, inside the same row

    base = alt.Chart(table)
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=theme.MUTED, strokeWidth=1.5).encode(x="x:Q")
    dots = base.mark_circle(size=62, opacity=0.5, stroke=theme.PAPER, strokeWidth=1).encode(
        x=x, y=y, yOffset=below, color=alt.Color("method:N", scale=colors, legend=None),
        tooltip=[alt.Tooltip("name:N", title="Method"), alt.Tooltip("patient:N", title="Patient"),
                 alt.Tooltip("gain:Q", title=f"{unit} saved, %", format=".1f")])
    medians = alt.Chart(middle)
    bars = medians.mark_tick(thickness=3, size=20, color=theme.INK).encode(
        x="gain:Q", y=y, yOffset=below, tooltip=[alt.Tooltip("name:N", title="Method"), alt.Tooltip("label:N", title="Median")])
    labels = medians.mark_text(align="right", font=MONO, fontSize=13, fontWeight=600, color=theme.INK, dx=70).encode(
        x=alt.value("width"), y=y, yOffset=below, text="label:N")
    name = dict(align="left", font=FONT, fontSize=14, dy=-10, dx=2)
    halo = medians.mark_text(stroke=theme.PAPER, strokeWidth=5, **name).encode(x=alt.value(0), y=y, text="name:N")
    words = medians.mark_text(color=theme.INK, **name).encode(x=alt.value(0), y=y, text="name:N")
    return _style((zero + dots + bars + labels + halo + words).properties(height=44 * len(order) + 50), right=76)


def design(levels: pd.DataFrame, chosen: float, column: str, limit: float) -> alt.Chart:
    """Energy against accuracy for the four tested levels. The chosen level is in blue."""
    shown = levels[levels.counts].assign(energy=lambda t: t[column], chosen=lambda t: t.sparsity == chosen)
    marks = shown.groupby("sparsity").agg(energy=("energy", "median"), auc=("auc", "mean")).reset_index()
    # the energy is the median over all 17 patients, as everywhere else
    marks["energy"] = marks.sparsity.map(levels.groupby("sparsity")[column].median())
    marks["name"] = marks.sparsity.map(text.LEVELS)
    marks["chosen"] = marks.sparsity == chosen
    shown["name"] = shown.sparsity.map(text.LEVELS)
    x = alt.X("auc:Q", title=text.DESIGN["chart_x"], scale=alt.Scale(domain=[0.76, 1.004], nice=False),
              axis=alt.Axis(format=".2f", tickCount=6))
    y = alt.Y("energy:Q", title=text.DESIGN["chart_y"], scale=alt.Scale(domain=[0, 104], nice=False),
              axis=alt.Axis(tickCount=5))
    color = alt.condition("datum.chosen", alt.value(theme.BLUE), alt.value("#A9A494"))
    dots = alt.Chart(shown).mark_circle(size=64, stroke=theme.PAPER, strokeWidth=1).encode(
        x=x, y=y, color=color, opacity=alt.condition("datum.chosen", alt.value(0.6), alt.value(0.4)),
        tooltip=[alt.Tooltip("patient:N", title="Patient"), alt.Tooltip("name:N", title="Removed"),
                 alt.Tooltip("auc:Q", title="Test AUC", format=".3f"),
                 alt.Tooltip("energy:Q", title="Energy left", format=".1f")])
    big = alt.Chart(marks).mark_point(shape="diamond", size=330, filled=True, stroke=theme.PAPER, strokeWidth=2).encode(
        x=x, y=y, color=color, opacity=alt.value(1),
        tooltip=[alt.Tooltip("name:N", title="Removed"), alt.Tooltip("auc:Q", title="Mean test AUC", format=".3f"),
                 alt.Tooltip("energy:Q", title="Median energy left", format=".1f")])
    names = alt.Chart(marks).mark_text(dy=-19, font=FONT, fontSize=14, fontWeight=700, color=theme.INK).encode(
        x=x, y=y, text="name:N")
    line = pd.DataFrame({"auc": [limit], "label": [text.DESIGN["chart_limit"].format(limit=limit)]})
    rule = alt.Chart(line).mark_rule(color=theme.MUTED, strokeWidth=1.5, strokeDash=[6, 4]).encode(x=x)
    rule_name = alt.Chart(line).mark_text(align="right", dx=-8, dy=4, baseline="top", font=FONT, fontSize=13,
                                          color=theme.MUTED).encode(x=x, y=alt.value(0), text="label:N")
    return _style((rule + rule_name + dots + big + names).properties(height=390))


def eeg(levels, rate: int) -> tuple[alt.Chart, alt.Chart]:
    """The level of one EEG channel over 8 seconds, and below it the moments when it changes."""
    seconds = [i / rate for i in range(len(levels))]
    signal = pd.DataFrame({"t": seconds, "level": [int(v) for v in levels]})
    changed = signal[(signal.level != signal.level.shift()) | (signal.index == 0)]
    x = alt.X("t:Q", title=None, scale=alt.Scale(domain=[0, len(levels) / rate], nice=False),
              axis=alt.Axis(labels=False, ticks=False, grid=False))
    top = alt.Chart(signal).mark_line(interpolate="step-after", strokeWidth=1.3, color=theme.INK).encode(
        x=x, y=alt.Y("level:Q", title=text.DESIGN["eeg_level"], scale=alt.Scale(domain=[0, 15], nice=False),
                     axis=alt.Axis(values=[0, 5, 10, 15], minExtent=34, maxExtent=34)))
    bottom = alt.Chart(changed.assign(row=text.DESIGN["eeg_events"])).mark_tick(
        orient="vertical", thickness=1, size=34, color=theme.BLUE, opacity=0.8).encode(
        x=alt.X("t:Q", title=text.DESIGN["eeg_time"], scale=alt.Scale(domain=[0, len(levels) / rate], nice=False),
                axis=alt.Axis(grid=False, tickCount=8, format="d")),
        y=alt.Y("row:N", title=text.DESIGN["eeg_events"],
                axis=alt.Axis(labels=False, ticks=False, domain=False, minExtent=34, maxExtent=34)))
    return _style(top.properties(height=190), bottom=0), _style(bottom.properties(height=92), top=0)


def table(columns, rows, numbers=(), highlight=None) -> str:
    """A plain HTML table. numbers: which columns hold numbers. All values are escaped.

    A row with fewer cells than columns ends with a note that fills the rest of the row.
    """
    rows = [[str(v) for v in row] for row in rows]
    # number columns are right-aligned, and columns with sentences get enough room on a phone
    full = [row for row in rows if len(row) == len(columns)]
    kind = ["number" if i in numbers else "words" if any(len(row[i]) > 24 for row in full) else ""
            for i in range(len(columns))]
    head = "".join(f'<th class="{k}">{escape(str(c))}</th>' for k, c in zip(kind, columns))
    body = ""
    for r, row in enumerate(rows):
        missing = len(columns) - len(row)
        cells = "".join(f'<td class="{k}">{escape(v)}</td>' for k, v in zip(kind, row[:-1] if missing else row))
        if missing:
            cells += f'<td class="note" colspan="{missing + 1}">{escape(row[-1])}</td>'
        name = ' class="mark"' if r == highlight else ""
        body += f"<tr{name}>{cells}</tr>"
    return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
