"""Structure analysis with a trained model, or with graphs and changepoint detection (G-PELT).

Hernandez-Olivan, C., & Beltran, J. R. (2026). Symbolic Music Structure Analysis
with Graph Representations and Changepoint Detection Methods. Neurocomputing, 666,
132208. https://doi.org/10.1016/j.neucom.2025.132208
Preprint: https://arxiv.org/abs/2303.13881
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Union

from musicaiz._deprecation import warn_deprecated
from musicaiz._results import AsDict

from .boundaries import beat_limits, learned_boundaries
from .changepoints import graph_novelty, pelt_rbf

if TYPE_CHECKING:
    from musicaiz.loaders import Musa


LEVELS = ["high", "mid", "low"]
DATASETS = ["BPS", "SWD"]


@dataclass
class PeltArgs:
    penalty: float
    alpha: float
    betha: float
    level: str

class LevelsBPS(Enum):

    HIGH = PeltArgs(
        penalty = 4,
        alpha = 2.3,
        betha = 1.5,
        level = "high"
    )

    MID = PeltArgs(
        penalty = 0.5,
        alpha = 1,
        betha = 0.01,
        level = "mid"
    )

    LOW = PeltArgs(
        penalty = 0.1,
        alpha = 0.1,
        betha = 0.15,
        level = "low"
    )

class LevelsSWD(Enum):

    MID = PeltArgs(
        penalty = 0.7,
        alpha = 0.6,
        betha = 0.15,
        level = "mid"
    )


# Levels of the paper: "high" are the sections (exposition...), "mid" the
# themes or phrases and "low" the motifs.
SEGMENT_LEVELS = {
    "section": LevelsBPS.HIGH.value,
    "phrase": LevelsBPS.MID.value,
    "motif": LevelsBPS.LOW.value,
}


@dataclass
class Segment(AsDict):
    """A part of a piece. ``end`` is where the next segment starts."""
    level: str
    index: int
    start_tick: int
    end_tick: int
    start_sec: float
    end_sec: float
    start_bar: int
    end_bar: int  # bar where the segment ends, included
    first_note: int
    last_note: int  # included

    _properties = ("label",)

    @property
    def label(self) -> str:
        return f"{self.level.capitalize()} {self.index + 1}"


@dataclass
class Segmentation(AsDict):
    """Segments of a piece at three levels, from the longest to the shortest."""
    sections: List[Segment] = field(default_factory=list)
    phrases: List[Segment] = field(default_factory=list)
    motifs: List[Segment] = field(default_factory=list)

    def levels(self) -> Dict[str, List[Segment]]:
        return {"section": self.sections, "phrase": self.phrases, "motif": self.motifs}

    def __repr__(self) -> str:
        return (
            f"Segmentation(sections={len(self.sections)}, "
            f"phrases={len(self.phrases)}, motifs={len(self.motifs)})"
        )


def detect_boundaries(musa: Musa, args: PeltArgs, novelty=None) -> List[int]:
    """Indexes of the notes where the segments end, with the G-PELT method."""
    n = len(musa.notes)
    if novelty is None:
        novelty = _novelty(musa)
    min_size = args.alpha * n / 15
    return pelt_rbf(novelty, args.penalty, min_size, int(round(args.betha * min_size)))


def _novelty(musa: Musa):
    return graph_novelty([n.start_ticks for n in musa.notes], [n.end_ticks for n in musa.notes])


def _gpelt_starts(musa: Musa) -> Dict[str, List[int]]:
    """First note of each segment, except the first segment, with G-PELT."""
    novelty = _novelty(musa)
    # the last boundary is the end of the piece
    return {level: detect_boundaries(musa, args, novelty)[:-1] for level, args in SEGMENT_LEVELS.items()}


def _learned_starts(musa: Musa, regular: bool = True) -> Dict[str, List[int]]:
    """First note of each segment, except the first segment, with the trained model."""
    ticks = [n.start_ticks for n in musa.notes]
    beat_ticks = beat_limits(musa)[0]
    return {
        level: [bisect_left(ticks, beat_ticks[beat]) for beat in beats]
        for level, beats in learned_boundaries(musa, regular=regular).items()
    }


SEGMENT_METHODS = {"learned": _learned_starts, "gpelt": _gpelt_starts}


def segment_mz1(musa: Musa) -> Segmentation:
    """The segments of version 0.8, for the protocol ``mz-1`` of :func:`musicaiz.evaluate`."""
    return _segmentation(musa, _learned_starts(musa, regular=False)) if len(musa.notes) > 1 else Segmentation()


def segment(musa: Musa, method: str = "learned") -> Segmentation:
    """
    Divides a piece in sections, phrases and motifs.

    Parameters
    ----------

    method: str
        - ``learned``: a model trained with sonatas, chorales and songs, see
          :mod:`musicaiz.features.boundaries`. A section always starts with a
          phrase, and a phrase with a motif. It uses the bars and beats of the
          file, so it needs a MIDI file aligned with them.
        - ``gpelt``: the method of the paper, with its parameters. It only uses the
          timing of the notes. Each level is detected on its own, so a
          phrase may cross the limit of a section.

    Examples
    --------

    >>> score = musicaiz.load("sonata.mid")
    >>> for phrase in score.segment().phrases:
    >>>     print(phrase.label, phrase.start_bar, phrase.start_sec)
    """
    if method not in SEGMENT_METHODS:
        raise ValueError(f"Method {method} not supported. Use one of {list(SEGMENT_METHODS)}.")
    if len(musa.notes) < 2:
        return Segmentation()
    return _segmentation(musa, SEGMENT_METHODS[method](musa))


def _segmentation(musa: Musa, starts_of_levels: Dict[str, List[int]]) -> Segmentation:
    found = {}
    end_tick = max(n.end_ticks for n in musa.notes)
    end_sec = max(n.end_sec for n in musa.notes)
    bar_starts = [b.start_ticks for b in musa.bars]
    for level, boundaries in starts_of_levels.items():
        starts = [0]
        for i in boundaries:
            # notes of the same chord cannot belong to different segments
            while 0 < i < len(musa.notes) and musa.notes[i].start_ticks == musa.notes[i - 1].start_ticks:
                i -= 1
            if i > starts[-1]:
                starts.append(i)
        segments = []
        for k, first in enumerate(starts):
            following = starts[k + 1] if k + 1 < len(starts) else None
            note = musa.notes[first]
            stop = musa.notes[following] if following is not None else None
            stop_tick = stop.start_ticks if stop else end_tick
            segments.append(Segment(
                level=level,
                index=k,
                start_tick=note.start_ticks,
                end_tick=stop_tick,
                start_sec=note.start_sec,
                end_sec=stop.start_sec if stop else end_sec,
                start_bar=note.bar_idx or 0,
                end_bar=max(bisect_right(bar_starts, stop_tick - 1) - 1, 0),
                first_note=first,
                last_note=(following or len(musa.notes)) - 1,
            ))
        found[level] = segments
    return Segmentation(found["section"], found["phrase"], found["motif"])


class StructurePrediction:
    """Boundaries of one level as note, beat, bar or time values.

    Deprecated. ``score.segment("gpelt")`` gives every level at once, with the bars, the seconds and the notes.
    """

    def __init__(
        self,
        file: Optional[Union[str, Path, Musa]] = None,
    ):
        from musicaiz.loaders import Musa

        warn_deprecated("StructurePrediction", 'score.segment("gpelt")')
        self.midi_object = file if isinstance(file, Musa) else Musa(file=file)

    def notes(self, level: str, dataset: str) -> List[int]:
        return self._get_structure_boundaries(level, dataset)

    def beats(self, level: str, dataset: str) -> List[int]:
        result = self._get_structure_boundaries(level, dataset)
        return [self.midi_object.notes[n].beat_idx for n in result]

    def bars(self, level: str, dataset: str) -> List[int]:
        result = self._get_structure_boundaries(level, dataset)
        return [self.midi_object.notes[n].bar_idx for n in result]

    def ms(self, level: str, dataset: str) -> List[float]:
        result = self._get_structure_boundaries(level, dataset)
        return [self.midi_object.notes[n].start_sec * 1000 for n in result]

    def _get_structure_boundaries(
        self,
        level: str,
        dataset: str
    ):
        """
        Get the note indexes where a section ends.
        """
        if level not in LEVELS:
            raise ValueError(f"Level {level} not supported.")
        if dataset not in DATASETS:
            raise ValueError(f"Dataset {dataset} not supported.")
        if level == "high" and dataset == "BPS":
            pelt_args = LevelsBPS.HIGH.value
        elif level == "mid" and dataset == "BPS":
            pelt_args = LevelsBPS.MID.value
        elif level == "low" and dataset == "BPS":
            pelt_args = LevelsBPS.LOW.value
        elif level == "mid" and dataset == "SWD":
            pelt_args = LevelsSWD.MID.value
        else:
            raise ValueError(f"Level {level} is not available for the dataset {dataset}.")

        if len(self.midi_object.notes) < 2:
            return []
        # the last changepoint is the end of the piece
        last = len(self.midi_object.notes) - 1
        return [min(i, last) for i in detect_boundaries(self.midi_object, pelt_args)]
