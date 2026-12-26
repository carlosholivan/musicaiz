"""Draws the figures of this folder from results.json: `pip install matplotlib`, and `python docs/benchmarks/draw.py`.

A solid bar was measured by us, and a hatched one is a number that others published.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

FOLDER = Path(__file__).parent
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"musicaiz": "#257de0", "inside": "#257de0", "research": "#f47230", "commercial": "#00b894"}
ROLES = {
    "musicaiz": "musicaiz", "inside": "Model that musicaiz can use", "research": "Research and open source",
    "commercial": "Commercial",
}
WIDTH = 10  # inches
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "hatch.linewidth": 1.2, "axes.edgecolor": AXIS,
})


def fill(role: str, cited: bool) -> dict:
    if not cited:
        return {"facecolor": COLORS[role]}
    light = tuple(1 - 0.35 * (1 - c) for c in to_rgb(COLORS[role]))
    return {"facecolor": light, "edgecolor": COLORS[role], "hatch": "////", "linewidth": 0}


def heading(figure, title: str, subtitle: str, handles=()):
    height = figure.get_figheight()
    figure.text(0.02, 1 - 0.18 / height, title, fontsize=15, fontweight="bold", va="top")
    figure.text(0.02, 1 - 0.52 / height, subtitle, fontsize=10, color=MUTED, va="top", linespacing=1.45)
    if handles:
        figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.012, 0.05 / height), ncols=len(handles),
                      frameon=False, fontsize=9.5, handlelength=1.5, columnspacing=1.8)


def key(bars) -> list:
    roles = [r for r in ROLES if any(b["role"] == r for b in bars)]
    handles = [Patch(facecolor=COLORS[r], label=ROLES[r]) for r in roles]
    kinds = {bool(b.get("cited")) for b in bars}
    for cited, label in ((False, "Solid: measured by us"), (True, "Hatched: published by others")):
        if cited in kinds:
            style = {"facecolor": "#8c8c8c"} if not cited else {
                "facecolor": "#dcdcdc", "edgecolor": "#8c8c8c", "hatch": "////", "linewidth": 0}
            handles.append(Patch(label=label, **style))
    return handles


def rows(panel: dict) -> float:
    """Height of a panel, in bars."""
    return sum(len(g["bars"]) + (0.95 if g["name"] else 0) for g in panel["groups"])


def draw_panel(axes, panel: dict, limit=None):
    y, ticks, names = 0.0, [], []
    bars = [b for g in panel["groups"] for b in g["bars"]]
    limit = limit or max(b["value"] for b in bars)
    for group in panel["groups"]:
        if group["name"]:
            axes.text(0, y + 0.1, group["name"], fontsize=9.5, color=MUTED, va="center")
            y += 0.95
        for bar in group["bars"]:
            axes.barh(y, bar["value"], height=0.62, zorder=2, **fill(bar["role"], bar.get("cited", False)))
            axes.text(bar["value"] + limit * 0.015, y, str(bar["value"]), va="center", fontsize=9.5, zorder=3)
            ticks.append(y)
            names.append(bar["name"])
            y += 1
    axes.set_yticks(ticks, names, fontsize=9.5)
    for label, bar in zip(axes.get_yticklabels(), bars):
        label.set_fontweight("bold" if bar["role"] == "musicaiz" else "normal")
    axes.set_ylim(y - 0.4, -0.6)
    axes.set_xlim(0, limit * 1.1)
    axes.tick_params(length=0)
    axes.set_xticks([])
    for side in ("top", "right", "bottom"):
        axes.spines[side].set_visible(False)
    axes.annotate(panel["title"], (0, 1), (0, 21), xycoords="axes fraction", textcoords="offset points",
                  fontsize=11.5, fontweight="bold")
    axes.annotate(panel["note"], (0, 1), (0, 7), xycoords="axes fraction", textcoords="offset points",
                  fontsize=9, color=MUTED)


def bars_figure(name: str, title: str, subtitle: str, columns: list, limit=None, left=0.19, gap=0.25):
    """``columns`` has the panels of each column, from top to bottom."""
    unit, between, top, bottom = 0.27, 0.68, 0.62 + 0.21 * (subtitle.count("\n") + 1) + 0.5, 0.5
    height = max(sum(rows(p) * unit for p in c) + between * (len(c) - 1) for c in columns) + top + bottom
    figure = plt.figure(figsize=(WIDTH, height))
    width = (0.98 - left - gap * (len(columns) - 1)) / len(columns)
    for i, column in enumerate(columns):
        y = height - top
        for panel in column:
            size = rows(panel) * unit
            axes = figure.add_axes((left + i * (width + gap), (y - size) / height, width, size / height))
            draw_panel(axes, panel, limit)
            y -= size + between
    heading(figure, title, subtitle, key([b for c in columns for p in c for g in p["groups"] for b in g["bars"]]))
    save(figure, name)


def save(figure, name: str):
    figure.savefig(FOLDER / f"{name}.png", dpi=160, facecolor="white")
    plt.close(figure)


def radar(axes, labels: list, series: list, ticks: list, top: float):
    """``series`` has (values, color, style, label)."""
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    axes.set_theta_offset(np.pi / 2)
    axes.set_theta_direction(-1)
    axes.set_ylim(0, top)
    axes.set_xticks(angles, [""] * len(labels))
    axes.set_yticks(ticks, [str(t) for t in ticks], fontsize=8, color=MUTED)
    axes.set_rlabel_position(180 / len(labels))
    axes.yaxis.grid(False)
    axes.xaxis.grid(True, color=GRID, linewidth=1)
    axes.spines["polar"].set_visible(False)
    closed = [*angles, angles[0]]
    for tick in [*ticks, top]:
        axes.plot(closed, [tick] * len(closed), color=GRID, linewidth=1, zorder=0)
    for values, color, style, label in series:
        axes.plot(closed, [*values, values[0]], color=color, linewidth=2, linestyle=style, label=label, zorder=3)
        axes.plot(angles, values, "o", color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.5, zorder=4)
        if style == "-":
            axes.fill(closed, [*values, values[0]], color=color, alpha=0.08, zorder=1)
    for angle, label in zip(angles, labels):
        side = np.sin(angle)
        axes.text(angle, top * 1.06, label, ha="center" if abs(side) < 0.1 else "left" if side > 0 else "right",
                  va="bottom" if np.cos(angle) > 0.9 else "top" if np.cos(angle) < -0.9 else "center",
                  fontsize=10, linespacing=1.4)


def draw_overview(tasks: list):
    figure = plt.figure(figsize=(WIDTH, 8.4))
    axes = figure.add_axes((0.24, 0.135, 0.52, 0.52 * WIDTH / 8.4), projection="polar")
    labels = [
        f"{t['axis']}\n{t['musicaiz']} / {t['best']}{'*' if t['cited'] else ''}\n{t['who']}" for t in tasks]
    radar(axes, labels, [
        ([t["best"] for t in tasks], COLORS["research"], "-", "The other system named in each corner"),
        ([t["musicaiz"] for t in tasks], COLORS["musicaiz"], "-", "musicaiz"),
    ], [25, 50, 75], 100)
    heading(figure, "musicaiz and the best research system that we could compare in each task",
            "Accuracy or F1, from 0 to 100. In each corner: musicaiz / the other one. * Published in a paper, not measured by us.\n"
            "Each corner has its own data and measure, so compare the two lines in a corner, and not one corner with another.")
    handles, names = axes.get_legend_handles_labels()
    figure.legend(handles[::-1], names[::-1], loc="lower left", bbox_to_anchor=(0.012, 0.005), ncols=2, frameon=False)
    save(figure, "overview")


def draw_harmony(harmony: dict):
    figure = plt.figure(figsize=(WIDTH, 7.4))
    axes = figure.add_axes((0.275, 0.145, 0.45, 0.45 * WIDTH / 7.4), projection="polar")
    values = zip(*(s["values"] for s in harmony["systems"]))
    radar(axes, [f"{axis}\n{' / '.join(map(str, v))}" for axis, v in zip(harmony["axes"], values)], [
        (s["values"], COLORS[s["role"]], (0, (4, 2)) if s.get("variant") else "-", s["name"]) for s in harmony["systems"]
    ], [25, 50, 75], 100)
    heading(figure, "Harmony: musicaiz and AnalysisGNN in the same 245 movements",
            "Percentage of the time with the right answer, from Corelli to Bartók. Everything here was measured by us.\n"
            "The numbers of each corner are in the order of the legend.")
    handles, names = axes.get_legend_handles_labels()
    figure.legend(handles, names, loc="lower left", bbox_to_anchor=(0.012, 0.01), ncols=3, frameon=False)
    save(figure, "harmony")


def main():
    results = json.loads((FOLDER / "results.json").read_text())
    draw_overview(results["overview"])
    draw_harmony(results["harmony"])
    panels = results["analysis"]
    bars_figure("analysis", "Analysis of scores and MIDI files: musicaiz and research systems",
                "From 0 to 100, and higher is better. Each block has its own data and measure.",
                [panels[:4], panels[4:]], limit=100, left=0.25, gap=0.19)
    bars_figure("transcription", "Notes of a recording: the models of musicaiz, MT3 and Melodyne",
                "F1 of the notes, with 50 ms of tolerance. The networks of musicaiz are of other authors.\n"
                "The hatched bars are of the paper of MT3 (2022): the same collections, but not the same excerpts.",
                [[results["transcription"][0], results["transcription"][2]], [results["transcription"][1]]],
                limit=100, left=0.235, gap=0.25)
    bars_figure("commercial", "Commercial transcription, in the tests of two of the companies",
                "We measured none of these numbers. Each company designed its own test, and each one wins its own.\n"
                "Blue is a model that musicaiz can use, run by the company and not with musicaiz.",
                [[results["commercial"][0]], [results["commercial"][1]]], limit=100, left=0.19, gap=0.25)
    bars_figure("speed", "Time: musicaiz and other open source software", "Shorter is better. Each block has its own scale.",
                [results["speed"][:2], results["speed"][2:]], left=0.13, gap=0.16)


if __name__ == "__main__":
    main()
