"""ABC notation reader. Needs the optional ``symusic`` package."""

from __future__ import annotations

from pathlib import Path
from typing import Union

from .score_data import NoteEvent, ScoreData, TrackData


def read_abc(file: Union[str, Path]) -> ScoreData:
    try:
        import symusic
    except ImportError as error:
        raise ImportError("Reading ABC files needs symusic: pip install musicaiz[abc]") from error
    source = symusic.Score(str(file), fmt="abc")
    grid = source.tpq // 48 or 1

    def snap(tick: int) -> int:
        # abc2midi shortens every note a little and delays its start by a tick
        return round(tick / grid) * grid

    score = ScoreData(resolution=source.tpq)
    score.tempos = [(t.time, t.qpm) for t in source.tempos]
    score.time_signatures = [(t.time, t.numerator, t.denominator) for t in source.time_signatures]
    score.key_signatures = [
        (k.time, k.key, "minor" if k.tonality else "major") for k in source.key_signatures
    ]
    for t in source.tracks:
        notes = [
            NoteEvent(snap(n.time), max(snap(n.time + n.duration), snap(n.time) + 1), n.pitch, n.velocity)
            for n in t.notes
        ]
        score.tracks.append(TrackData(t.name, t.program, t.is_drum, sorted(notes, key=lambda n: n.start)))
    return score
