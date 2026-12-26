"""Images of the pianoroll (PNG, SVG, PDF) or the score (PNG, SVG) with the segments and the harmony of a piece."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

from musicaiz.plotters.html import MAX_COLORS, _title, key_prefix, score_svg

if TYPE_CHECKING:
    from musicaiz.features import Fugue, Motif, Occurrence, Segmentation
    from musicaiz.harmony.analysis import ChordLabel
    from musicaiz.loaders import Musa

IMAGE_EXTENSIONS = (".png", ".svg", ".pdf")

_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_FREE = "#c9c9c9"  # notes that are not of a theme
_OTHER, _INK, _MUTED = "#8a8a8a", "#191919", "#666666"
_BAR, _BLACK_KEYS = "#d9d9d9", "#f4f4f4"
_LANE_SHADES = {
    "section": ("#b9cde6", "#d5e1f1"), "phrase": ("#c9c9c9", "#e2e2e2"), "motif": ("#dedede", "#f1f1f1"),
}
# SMuFL notes of the metronome marks, and their Unicode versions
_TEXT_NOTES = {"\uECA5": "\u2669", "\uECA7": "\u266A", "\uECB7": "."}
_LANE_IN, _PITCH_IN, _GAP_IN = 0.19, 0.03, 0.42  # inches
_LEFT_IN, _RIGHT_IN, _TOP_IN = 0.75, 0.15, 0.75


def pianoroll_image(
    musa: Musa,
    filename: Union[str, Path],
    segments: Optional[Segmentation] = None,
    harmony: Optional[List[ChordLabel]] = None,
    title: Optional[str] = None,
    bars: Optional[Tuple[int, int]] = None,
    bars_per_row: int = 24,
    width: float = 16,
    dpi: int = 150,
    themes: Optional[Union[Fugue, List[Motif]]] = None,
) -> Path:
    """
    Writes an image of the pianoroll, in as many rows as the piece needs.

    Parameters
    ----------

    musa: Musa
        The piece.

    filename: Union[str, Path]
        Its extension (.png, .svg or .pdf) is the format of the image.

    segments: Optional[Segmentation]
        Sections (S), phrases (P) and motifs (m) to show over the notes.

    harmony: Optional[List[ChordLabel]]
        Chords to show under the notes. The name of a key is written where it changes.

    title: Optional[str]
        By default, the name of the file.

    bars: Optional[Tuple[int, int]]
        First and last bar to draw, counting from 1. By default, all of them.

    bars_per_row: int

    width: float
        In inches.

    dpi: int
        Pixels per inch of PNG images.

    themes: Optional[Union[Fugue, List[Motif]]]
        The themes of a fugue or the first 8 motifs have a color, instead of the tracks.
    """
    # pyplot is not used, since it needs a display in some systems
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.collections import PatchCollection
        from matplotlib.figure import Figure
        from matplotlib.patches import Patch, Rectangle
    except ImportError as error:
        raise ImportError("Images need matplotlib: pip install musicaiz[plots]") from error

    if not musa.bars:
        raise ValueError("There is nothing to draw: the piece has no bars.")
    if bars_per_row < 1:
        raise ValueError("bars_per_row must be 1 or more.")
    first, last = bars or (1, len(musa.bars))
    if not 1 <= first <= last:
        raise ValueError(f"The bars {first} to {last} are not valid.")
    shown = musa.bars[first - 1:last]
    if not shown:
        raise ValueError(f"The piece has {len(musa.bars)} bars.")
    rows = [shown[i:i + bars_per_row] for i in range(0, len(shown), bars_per_row)]
    start, end = shown[0].start_ticks, shown[-1].end_ticks

    notes = [n for n in musa.notes if n.start_ticks < end and n.end_ticks > start]
    pitches = [n.pitch for n in notes] or [60, 72]
    low, high = min(pitches) - 2, max(pitches) + 3
    # every row has the same scale, also the last one
    span = max(row[-1].end_ticks - row[0].start_ticks for row in rows)
    roll_width = width - _LEFT_IN - _RIGHT_IN

    levels = segments.levels() if segments is not None else {}
    over = _LANE_IN * (len(levels) + 1)
    under = 2 * _LANE_IN if harmony else 0
    roll = max(1.2, (high - low) * _PITCH_IN)
    row_height = over + roll + under + _GAP_IN
    height = _TOP_IN + row_height * len(rows)
    figure = Figure(figsize=(width, height), facecolor="white")
    FigureCanvasAgg(figure)
    figure.text(_LEFT_IN / width, 1 - 0.3 / height, title or _title(musa), size=14, weight="bold", color=_INK,
                va="center", parse_math=False)
    tracks = sorted({n.instrument_idx or 0 for n in notes})
    colored_themes = _themes(themes) if themes else []
    if colored_themes:
        handles = [Patch(color=color, label=name) for name, color, _ in colored_themes]
        handles.append(Patch(color=_FREE, label="Other notes"))
        figure.legend(handles=handles, loc="upper right", ncols=len(handles), fontsize=8, frameon=False)
    elif len(tracks) > 1:
        names = [musa.instruments[t].name or f"Track {t + 1}" for t in tracks]
        # a name that starts with "_" would be left out of the legend
        handles = [Patch(color=_color(t), label=name.lstrip("_")) for t, name in zip(tracks, names)]
        figure.legend(handles=handles[:12], loc="upper right", ncols=6, fontsize=8, frameon=False)

    def fits(text, ticks, size=8):
        return len(text) * size * 0.62 / 72 < ticks / span * roll_width - 0.04

    previous_key = None
    for r, row in enumerate(rows):
        row_start, row_end = row[0].start_ticks, row[-1].end_ticks
        top = height - _TOP_IN - r * row_height
        bottom = top - over - roll
        ax = figure.add_axes((
            _LEFT_IN / width, (bottom - under) / height,
            roll_width * (row_end - row_start) / span / width, (over + roll + under) / height,
        ))
        # vertical units are inches from the bottom of the roll
        ax.set(xlim=(row_start, row_end), ylim=(-under, roll + over))
        ax.axis("off")

        def y(pitch):
            return (pitch - low) / (high - low) * roll

        def label(text, position, size=8.0, **kwargs):
            ax.text(-0.06 / roll_width * span + row_start, position, text, ha="right", va="center",
                    size=size, color=_MUTED, **kwargs)

        step = roll / (high - low)
        for pitch in range(low, high):
            if pitch % 12 in (1, 3, 6, 8, 10):
                ax.axhspan(y(pitch), y(pitch) + step, color=_BLACK_KEYS, lw=0)
            if pitch % 12 == 0:
                label(f"C{pitch // 12 - 1}", y(pitch) + step / 2, 7)
        numbers = roll + over - _LANE_IN / 2
        label("Bar", numbers)
        for i, bar in enumerate(row):
            ax.plot([bar.start_ticks] * 2, [0, roll], color=_BAR, lw=0.7, zorder=1)
            number = musa.bars.index(bar) + 1 if i == 0 else number + 1
            if fits("000", bar.end_ticks - bar.start_ticks) or number % 4 == 1:
                ax.text(bar.start_ticks, numbers, f" {number}", size=7, color=_MUTED, va="center")

        for lane, (level, items) in enumerate(levels.items()):
            lane_top = roll + over - (lane + 1) * _LANE_IN
            label(f"{level.capitalize()}s", lane_top - _LANE_IN / 2)
            for s in items:
                a, b = max(s.start_tick, row_start), min(s.end_tick, row_end)
                if a >= b:
                    continue
                ax.add_patch(Rectangle(
                    (a, lane_top - _LANE_IN + 0.015), b - a, _LANE_IN - 0.03,
                    facecolor=_LANE_SHADES[level][s.index % 2], edgecolor="white", lw=0.8,
                ))
                text = f"{level[0].upper() if level != 'motif' else 'm'}{s.index + 1}"
                if fits(text, b - a, 7.5):
                    ax.text((a + b) / 2, lane_top - _LANE_IN / 2, text, ha="center", va="center", size=7.5,
                            color=_INK, weight="bold" if level == "section" else None)
                if level != "motif" and row_start <= s.start_tick < row_end and s.index:
                    section = level == "section"
                    ax.plot([s.start_tick] * 2, [0, lane_top], color=_INK if section else _MUTED,
                            lw=1.6 if section else 0.9, ls="-" if section else (0, (3, 2)), zorder=4)

        in_row = [n for n in notes if n.start_ticks < row_end and n.end_ticks > row_start]
        if colored_themes:
            colored = {id(n): color for _, color, found in reversed(colored_themes) for o in found for n in o.notes}
            groups = {color: [] for color in [_FREE, *colored.values()]}
            for n in in_row:
                groups[colored.get(id(n), _FREE)].append(n)
            for _, _, found in colored_themes:
                for o in found:
                    if row_start <= o.notes[0].start_ticks < row_end:
                        ax.text(o.notes[0].start_ticks, y(o.notes[0].pitch) + step * 1.3, _theme_label(o), size=7,
                                weight="bold", color=_INK, zorder=5)
        else:
            groups = {_color(t): [n for n in in_row if _color(n.instrument_idx or 0) == _color(t)] for t in tracks}
        for color, group in groups.items():
            patches = [
                Rectangle(
                    (max(n.start_ticks, row_start), y(n.pitch) + step * 0.08),
                    max(min(n.end_ticks, row_end) - max(n.start_ticks, row_start), span / 2000), step * 0.84,
                ) for n in group
            ]
            # the thin white edge separates repeated notes
            ax.add_collection(PatchCollection(
                patches, facecolor=color, edgecolor="white", linewidth=0.3, zorder=3,
            ))

        if harmony:
            label("Key", -_LANE_IN / 2)
            label("Chord", -_LANE_IN * 1.5)
            free = row_start
            for i, chord in enumerate(harmony):
                if chord.end_tick <= row_start or chord.start_tick >= row_end:
                    continue
                a = max(chord.start_tick, row_start)
                if chord.key != previous_key or i == 0 or a == row_start:
                    previous_key = chord.key
                    if a >= free:
                        ax.text(a, -_LANE_IN / 2, f"{key_prefix(chord.key)}:", size=8, color=_INK, va="center",
                                weight="bold")
                        free = a + 0.35 / roll_width * span
                if fits(chord.numeral, min(chord.end_tick, row_end) - a, 7):
                    ax.text(a, -_LANE_IN * 1.5, chord.numeral, size=7, color=_INK, va="center")
                ax.plot([a, a], [-_LANE_IN * 1.95, -_LANE_IN * 1.75], color=_MUTED, lw=0.5)

    path = Path(filename)
    figure.savefig(path, dpi=dpi)
    return path


def _themes(found: Union[Fugue, List[Motif]]) -> list:
    """Name, color and occurrences of each theme."""
    if isinstance(found, list):
        return [
            (f"Motif {motif.name}", color, motif.occurrences + motif.inverted) for motif, color in zip(found, _COLORS)
        ]
    fugue = found
    themes = [("Subject", _COLORS[0], fugue.entries), ("Changed subject", _COLORS[6], fugue.transformed)]
    for i, found in enumerate(fugue.countersubjects):
        themes.append((f"Countersubject {i + 1}", _COLORS[1:6][i % 5], found))
    return [theme for theme in themes if theme[2]]


def _theme_label(occurrence: Occurrence) -> str:
    if not occurrence.theme.startswith(("subject", "countersubject")):
        return occurrence.theme + (" inverted" if occurrence.form == "inverted" else "")
    if occurrence.form == "countersubject":
        return "CS" + occurrence.theme.split()[-1]
    return {"subject": "S", "answer": "A"}.get(occurrence.form, f"S {occurrence.form}")


def _color(track: int) -> str:
    return _COLORS[track] if track < MAX_COLORS else _OTHER


def score_image(
    musa: Musa,
    filename: Union[str, Path],
    segments: Optional[Segmentation] = None,
    harmony: Optional[List[ChordLabel]] = None,
    title: Optional[str] = None,
    bars: Optional[Tuple[int, int]] = None,
    zoom: float = 2,
) -> Path:
    """
    Writes an image of the engraved score. Needs ``pip install musicaiz[score]``.

    Parameters
    ----------

    musa: Musa
        The piece.

    filename: Union[str, Path]
        With extension .png or .svg. If the piece does not fit in one image, the
        next ones are written as ``name-2.png``, ``name-3.png``...

    segments: Optional[Segmentation]
        Sections (S), phrases (P) and motifs (m) to write over the score. The
        bars of every other phrase are shaded.

    harmony: Optional[List[ChordLabel]]
        Chords to write under the score.

    title: Optional[str]
        Kept for the metadata of the score. It is not drawn.

    bars: Optional[Tuple[int, int]]
        First and last bar to draw, counting from 1. By default, all of them.

    zoom: float
        Size of PNG images: 1 is 960 pixels wide.
    """
    path = Path(filename)
    pages = score_svg(musa, segments, harmony, title, bars)
    for i, svg in enumerate(pages):
        target = path if i == 0 else path.with_name(f"{path.stem}-{i + 1}{path.suffix}")
        if path.suffix.lower() == ".svg":
            target.write_text(svg, encoding="utf-8")
        else:
            target.write_bytes(_rasterize(svg, zoom))
    return path


def _rasterize(svg: str, zoom: float) -> bytes:
    try:
        import resvg_py
    except ImportError as error:
        raise ImportError("PNG scores need resvg-py: pip install musicaiz[score]") from error
    # The renderer does not know the usual replacements of Times
    svg = svg.replace("Times,serif", "Times New Roman,Liberation Serif,STIXGeneral,DejaVu Serif,serif")
    # nor the embedded music font, which is only used in texts such as the tempo
    svg = re.sub(
        r'<tspan font-family="(?:Leipzig|Bravura)"([^>]*)>([^<]*)</tspan>',
        lambda m: f'<tspan font-family="DejaVu Sans"{m[1]}>{"".join(_TEXT_NOTES.get(c, "") for c in m[2])}</tspan>',
        svg,
    )
    folders = []
    try:
        # its fonts are used where the system has none of them
        from matplotlib import get_data_path

        folders.append(str(Path(get_data_path()) / "fonts" / "ttf"))
    except ImportError:
        pass
    return bytes(resvg_py.svg_to_bytes(svg_string=svg, background="#ffffff", zoom=zoom, font_dirs=folders))
