"""Cadences: the chords that close the phrases of a piece."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, List, Optional, Tuple

from musicaiz._results import AsDict
from musicaiz.harmony.analysis import tonality_name

if TYPE_CHECKING:
    from musicaiz.features.structure import Segmentation
    from musicaiz.harmony.analysis import ChordLabel
    from musicaiz.loaders import Musa


class CadenceType(Enum):
    """
    ``PERFECT``: V-I with both roots in the bass and the tonic in the highest note.
    ``IMPERFECT``: any other V-I or vii-I.
    ``HALF``: the phrase ends in V.
    ``DECEPTIVE``: V-vi.
    ``PLAGAL``: IV-I.
    """
    PERFECT = "PAC"
    IMPERFECT = "IAC"
    HALF = "HC"
    DECEPTIVE = "DC"
    PLAGAL = "PC"


@dataclass
class Cadence(AsDict):
    """A cadence. Its time is the one of its last chord."""
    type: CadenceType
    tick: int
    sec: float
    bar: int
    key: str
    numerals: Tuple[str, ...]  # of its chords, for example ("V7", "I")

    @property
    def tonality(self) -> str:
        """The key with the name that ``score.key()`` and ``Tonality`` use, such as ``F_SHARP_MINOR``."""
        return tonality_name(self.key)


_DOMINANTS = ("V", "V7", "viio", "viio7", "viiø7")


def _cadence_type(first: ChordLabel, last: ChordLabel, highest: Optional[int]) -> Optional[CadenceType]:
    """The cadence of two chords in a row, without the half cadences."""
    if first.key != last.key:
        return None
    if first.degree in _DOMINANTS and last.degree in ("I", "i"):
        perfect = first.root != (last.root - 1) % 12 and first.inversion == last.inversion == 0
        if perfect and highest is not None and highest % 12 == last.root:
            return CadenceType.PERFECT
        return CadenceType.IMPERFECT
    if first.degree in ("V", "V7") and last.degree in ("vi", "VI"):
        return CadenceType.DECEPTIVE
    if first.degree in ("IV", "iv") and last.degree in ("I", "i") and first.inversion == last.inversion == 0:
        return CadenceType.PLAGAL
    return None


def find_cadences(
    musa: Musa,
    harmony: Optional[List[ChordLabel]] = None,
    segments: Optional[Segmentation] = None,
) -> List[Cadence]:
    """
    Finds the cadence that closes each phrase.

    The progression V-I is also common inside the phrases, where it is not a cadence, so only
    the last two bars of each phrase are searched. The result depends on the predicted
    harmony and phrases, so a phrase without a clear cadence does not have any.

    Parameters
    ----------

    musa: Musa
        The piece.

    harmony: Optional[List[ChordLabel]]
        Its chords. By default, the ones of ``musa.harmony()``.

    segments: Optional[Segmentation]
        Its segments. By default, the ones of ``musa.segment()``.

    Returns
    -------

    cadences: List[Cadence]
        At most one per phrase, in order.
    """
    chords = musa.harmony() if harmony is None else harmony
    if not chords:
        return []
    phrases = (musa.segment() if segments is None else segments).phrases
    chord_starts = [c.start_tick for c in chords]
    notes = [n for n in musa.notes if not n.is_drum]

    cadences = []
    for phrase in phrases:
        window = musa.bars[max(phrase.end_bar - 1, phrase.start_bar)].start_ticks
        last = bisect_right(chord_starts, phrase.end_tick - 1) - 1
        end = chords[last]
        ends_in_dominant = end.degree in ("V", "V7") and end.inversion == 0
        found = None
        for i in range(last, 0, -1):
            if chords[i].start_tick < window or ends_in_dominant:
                break
            sounding = [n.pitch for n in notes if n.start_ticks <= chords[i].start_tick < n.end_ticks]
            kind = _cadence_type(chords[i - 1], chords[i], max(sounding, default=None))
            if kind is not None:
                found = kind, chords[i], (chords[i - 1].numeral, chords[i].numeral)
                break
        if ends_in_dominant:
            before = (chords[last - 1].numeral,) if last and chords[last - 1].key == end.key else ()
            found = CadenceType.HALF, end, (*before, end.numeral)
        if found is not None:
            kind, chord, numerals = found
            cadences.append(Cadence(kind, chord.start_tick, chord.start_sec, chord.bar, chord.key, numerals))
    return cadences
