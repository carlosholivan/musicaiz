from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np

# Our modules
from musicaiz.pitch_names import note_number_to_name
from musicaiz.rhythm import Subdivision
from musicaiz.structure import Note
from musicaiz.loaders import Musa
from musicaiz._optional import LazyModule

plt = LazyModule("matplotlib.pyplot", "plots")
go = LazyModule("plotly.graph_objects", "plots")

# with more instruments than colors, the first colors are used again
COLOR_EDGES = [
    '#C232FF',
    '#89FFAE',
    '#FFFF8B',
    '#A9E3FF',
    '#FF9797',
    '#A5FFE8',
    '#FDB0F8',
    '#FFDC9C',
    '#F3A3C4',
    '#E7E7E7',
    "#AA7DBB",
    "#7DBB90",
    "#83C0B9",
    "#83AFC0",
    "#8AA7C3",
    "#8A94C3",
    "#C793CB",
    "#CB93B9",
    "#CA97A0",
    "#CAB697",
]

COLOR = [
    '#D676FF',
    '#0AFE57',
    '#FEFF00',
    '#56C8FF',
    '#FF4C4C',
    '#4CFFD1',
    '#FF4CF4',
    '#FFB225',
    '#C25581',
    '#737D73',
    "#E3A4FB",
    "#A7F6BF",
    "#A7F6ED",
    "#ADE4F9",
    "#ADD4F9",
    "#B5C1F9",
    "#F5B5F9",
    "#FEBDE9",
    "#FEBDC9",
    "#F3DFC0",
]


MAX_LABELS = 25  # labels that fit in each axis


def _time(obj, unit: str, end: bool = False) -> Union[int, float]:
    """Start or end of a note, a bar... in ``ticks`` or ``secs``."""
    return getattr(obj, f"{'end' if end else 'start'}_{'sec' if unit == 'secs' else 'ticks'}")


def _check_unit(unit: str):
    if unit not in ("ticks", "secs"):
        raise ValueError(f"Unit {unit} is not valid. Use ticks or secs.")


def _grid_lines(subdivisions: List[Subdivision], unit: str) -> Dict[str, List[float]]:
    """Where the bars, the beats and the subdivisions start. The lines that would be
    too close to each other are left out: first the subdivisions, and then the beats."""
    lines = {"bar": [], "beat": [], "subdivision": []}
    prev_bar, prev_beat = None, None
    for s in subdivisions:
        level = "bar" if s.bar_idx != prev_bar else "beat" if s.beat_idx != prev_beat else "subdivision"
        lines[level].append(_time(s, unit))
        prev_bar, prev_beat = s.bar_idx, s.beat_idx
    if len(subdivisions) > 200:
        lines["subdivision"] = []
    if len(lines["bar"]) + len(lines["beat"]) > 200:
        lines["beat"] = []
    return lines


def _bar_labels(subdivisions: List[Subdivision], unit: str) -> Tuple[List[float], List[str]]:
    """Position and number of the bars that are labelled, at most ``MAX_LABELS``."""
    bars = {}
    for s in subdivisions:
        bars.setdefault(s.bar_idx, _time(s, unit))
    step = next(n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, len(bars)) if len(bars) <= n * MAX_LABELS)
    labelled = [(time, str(bar)) for bar, time in bars.items() if bar % step == 0]
    return [time for time, _ in labelled], [bar for _, bar in labelled]


def _pitch_labels(pitches: List[int]) -> Tuple[List[float], List[str]]:
    """Position and name of the pitches that are labelled. The labels are in the middle of
    the notes, which take from their pitch to the next one. If there are too many pitches,
    only the C, E and G of each octave, or only the C, are labelled."""
    low, high = min(pitches), max(pitches)
    for classes in (range(12), (0, 4, 7), (0,)):
        labelled = [p for p in range(low, high + 1) if p % 12 in classes]
        if len(labelled) <= MAX_LABELS:
            break
    return [p + 0.5 for p in labelled], [f"{note_number_to_name(p)} ({p})" for p in labelled]


def _notes_by_program(musa: Musa, program: Union[int, List[int]], bar_start: int, bar_end: int) -> List[List[Note]]:
    """The notes of each program between two bars."""
    programs = program if isinstance(program, list) else [program]
    return [musa.get_notes_in_bars(bar_start, bar_end, p) or [] for p in programs]


class Pianoroll:

    """
    Pianoroll of matplotlib.

    Parameters
    ----------

    musa: Optional[Musa]
        The piece.

    dark: bool
        If we want the plot with a dark background.

    unit: str
        The time axis, in ``ticks`` or in ``secs``. The labels are always the number of the bars,
        but in seconds the bars are longer if the tempo is slower.

    Examples
    --------

    >>> import musicaiz
    >>> musa_obj = musicaiz.load("tests/fixtures/tokenizers/mmm_tokens.mid")
    >>> plot = musicaiz.plotters.Pianoroll(musa_obj)
    >>> plot.plot_instruments(program=30, bar_start=0, bar_end=2, show=True)
    """

    def __init__(
        self,
        musa: Optional[Musa] = None,
        dark: bool = False,
        unit: str = "ticks",
    ):
        _check_unit(unit)
        self.unit = unit
        self.fig, self.ax = plt.subplots(figsize=(20, 5), dpi=300)
        self.ax.set_facecolor("#282828" if dark else "#EEEEEE")
        self.ax.set_xlabel("Time (bar)")
        self.ax.set_ylabel("Pitch")
        self.musa = musa

    def plot_grid(self, subdivisions):
        """Draws a line for each bar, beat and subdivision, unless they are too many."""
        widths = {"bar": 0.6, "beat": 0.2, "subdivision": 0.1}
        for level, times in _grid_lines(subdivisions, self.unit).items():
            for time in times:
                self.ax.axvline(x=time, linestyle="-", linewidth=widths[level], color="grey", zorder=0)

    def _notes_loop(self, notes: List[Note], idx: int):
        for note in notes:
            start, end = _time(note, self.unit), _time(note, self.unit, end=True)
            self.ax.add_patch(
                plt.Rectangle((start, note.pitch),
                              width=end - start,
                              height=1,
                              alpha=note.velocity / 127,
                              edgecolor=COLOR_EDGES[idx % len(COLOR_EDGES)],
                              facecolor=COLOR[idx % len(COLOR)]))

    def plot_instruments(
        self,
        program: Union[int, List[int]],
        bar_start: int,
        bar_end: int,
        print_measure_data: bool = True,
        show_bar_labels: bool = True,
        show_grid: bool = True,
        show: bool = False,
        save: bool = False,
        save_path: Optional[Union[Path, str]] = None,
    ):

        if print_measure_data:
            time_sig = self.musa.time_signature_changes[0]["time_sig"].time_sig
            for x, y, text in (
                (0, 1.3, f"Measure: {time_sig}"),
                (0, 1.2, f"Displayed bars: {bar_end - bar_start}"),
                (0, 1.1, f"Quantized: {self.musa.is_quantized}"),
                (1, 1.3, f"Tempo: {round(self.musa.tempo_changes[0]['tempo'])}bpm"),
                (1, 1.2, f"Subdivision: {self.musa.subdivision_note}"),
            ):
                self.ax.text(
                    x=x, y=y, s=text, transform=self.ax.transAxes,
                    horizontalalignment="right" if x else "left", verticalalignment="top", fontsize=12
                )

        subdivisions = self.musa.get_subbeats_in_bars(bar_start, bar_end)
        if show_grid:
            self.plot_grid(subdivisions)
        tracks = _notes_by_program(self.musa, program, bar_start, bar_end)
        for i, notes in enumerate(tracks):
            self._notes_loop(notes, i)

        self.ax.set_xlim(_time(subdivisions[0], self.unit), _time(subdivisions[-1], self.unit, end=True))
        self.ax.set_xticks(*_bar_labels(subdivisions, self.unit))
        pitches = [note.pitch for notes in tracks for note in notes]
        if pitches:
            self.ax.set_ylim(min(pitches) - 1, max(pitches) + 2)
            self.ax.set_yticks(*_pitch_labels(pitches))

        if not show_bar_labels:
            self.ax.get_yaxis().set_visible(False)
            self.ax.get_xaxis().set_visible(False)
        if show:
            plt.show()
        if save:
            self.fig.savefig(f"{save_path}.png", dpi=300, bbox_inches="tight")


class PianorollHTML:
    """
    Interactive pianoroll of plotly.

    Click on a name of the legend to hide its notes, and double-click to see only them.

    Parameters
    ----------

    musa: Optional[Musa]
        The piece.

    unit: str
        The time axis, in ``ticks`` or in ``secs``.

    legend: str
        What the legend has: ``instrument`` or ``pitch``.
    """

    def __init__(
        self,
        musa: Optional[Musa] = None,
        unit: str = "ticks",
        legend: str = "instrument",
    ):
        _check_unit(unit)
        if legend not in ("instrument", "pitch"):
            raise ValueError(f"Legend {legend} is not valid. Use instrument or pitch.")
        self.musa = musa
        self.unit = unit
        self.legend = legend
        self.fig = go.Figure(
            layout=go.Layout(xaxis={"title": "Time (bar)", "showgrid": False}, yaxis={"title": "Pitch"})
        )

    def _notes_loop(self, notes: List[Note], idx: int, name: str = ""):
        """Adds the notes of an instrument, with one trace per pitch."""
        by_pitch = {}
        for note in notes:
            by_pitch.setdefault(note.pitch, []).append(note)
        shown = {trace.legendgroup for trace in self.fig.data}
        for pitch, group in sorted(by_pitch.items(), reverse=True):
            x, y, texts = [], [], []
            for note in group:
                start, end = _time(note, self.unit), _time(note, self.unit, end=True)
                # the rectangle of the note, and a gap until the next one
                x += [start, start, end, end, start, None]
                y += [pitch, pitch + 1, pitch + 1, pitch, pitch, None]
                text = (
                    f"{name}<br>pitch={pitch} ({note.note_name}{note.octave})<br>velocity={note.velocity}<br>"
                    f"start_ticks={note.start_ticks}<br>end_ticks={note.end_ticks}<br>"
                    f"start_sec={note.start_sec:.3f}<br>end_sec={note.end_sec:.3f}"
                )
                texts += [text] * 6
            if self.legend == "pitch":
                legend_group, legend_name = str(pitch), f"{note_number_to_name(pitch)} ({pitch})"
            else:
                legend_group, legend_name = f"{idx} {name}", name
            self.fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    fill="toself",
                    mode="lines",
                    line=dict(color=COLOR_EDGES[idx % len(COLOR_EDGES)], width=2),
                    fillcolor=COLOR[idx % len(COLOR)],
                    text=texts,
                    hoverinfo="text",
                    name=legend_name,
                    legendgroup=legend_group,
                    legendrank=1000 - pitch if self.legend == "pitch" else 1000 + idx,
                    showlegend=legend_group not in shown,
                )
            )
            shown.add(legend_group)

    def plot_grid(self, subdivisions):
        """Draws a line for each bar, beat and subdivision, unless they are too many."""
        widths = {"bar": 1, "beat": 0.4, "subdivision": 0.15}
        shapes = [
            dict(
                type="line", x0=time, x1=time, y0=0, y1=1, yref="paper", layer="below",
                line=dict(color="grey", width=widths[level])
            )
            for level, times in _grid_lines(subdivisions, self.unit).items() for time in times
        ]
        self.fig.update_layout(shapes=shapes)

    def plot_instruments(
        self,
        program: Union[int, List[int]],
        bar_start: int,
        bar_end: int,
        path: Union[Path, str] = Path("."),
        filename: str = "title",
        save_plot: bool = True,
        show_grid: bool = True,
        show: bool = True
    ):

        subdivisions = self.musa.get_subbeats_in_bars(bar_start, bar_end)
        if show_grid:
            self.plot_grid(subdivisions)
        tracks = _notes_by_program(self.musa, program, bar_start, bar_end)
        names = {i.program: i.name or f"Program {i.program}" for i in self.musa.instruments}
        for i, notes in enumerate(tracks):
            if notes:
                self._notes_loop(notes, i, names[notes[0].instrument_prog])

        times, bars = _bar_labels(subdivisions, self.unit)
        self.fig.update_xaxes(
            tickmode="array", tickvals=times, ticktext=bars, tickfont=dict(size=10),
            range=[_time(subdivisions[0], self.unit), _time(subdivisions[-1], self.unit, end=True)],
        )
        pitches = [note.pitch for notes in tracks for note in notes]
        if pitches:
            values, labels = _pitch_labels(pitches)
            self.fig.update_yaxes(
                tickmode="array", tickvals=values, ticktext=labels, tickfont=dict(size=12), showgrid=False,
                range=[min(pitches) - 1, max(pitches) + 2],
            )

        if save_plot:
            self.fig.write_html(Path(path, filename + ".html"))

        if show:
            self.fig.show()


def plot_one_hot(one_hot: np.ndarray):
    """
    Plots a pianoroll given as an array.

    Parameters
    ----------

    one_hot: np.ndarray [shape=(n_pitches, n_steps)]
        The output of ``OneHot.one_hot``.
    """
    _, ax = plt.subplots(figsize=(20, 5))
    ax.imshow(one_hot, origin="lower", aspect="auto", interpolation="nearest")
    ax.set_xlabel("Time")
    ax.set_ylabel("Pitch")
