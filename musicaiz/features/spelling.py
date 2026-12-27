"""The names of the notes of a file that does not have them, such as a MIDI file.

This is ps13s1: Meredith, D. (2006). The ps13 pitch spelling algorithm. Journal of New Music Research, 35(2), 121-159.
The names of the whole piece are then moved to the ones with fewer sharps and flats, since the original depends on the
first note.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Sequence, Tuple

import numpy as np

from musicaiz.io.score_data import STEPS

if TYPE_CHECKING:
    from musicaiz.loaders import Musa

BEFORE, AFTER = 10, 40  # notes of the context
# of the steps, from A to G
_NATURAL = np.array([0, 2, 3, 5, 7, 8, 10])  # semitones from A
_LINE = np.array([3, 5, 0, 2, 4, -1, 1])  # place in the line of fifths
_DEGREE = np.array([0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6])  # step of each semitone over the tonic
_FIRST = np.array([0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 6])


def estimate_spelling(pitches: Sequence[int]) -> List[Tuple[str, int, int]]:
    """
    Chooses the names of some notes.

    Parameters
    ----------

    pitches: Sequence[int]
        The MIDI numbers, sorted by time and, in each chord, from low to high.

    Returns
    -------

    names: List[Tuple[str, int, int]]
        The letter, the sharps (positive) or flats (negative) and the octave of each note.

    Examples
    --------

    >>> estimate_spelling([65, 68, 72, 65, 70, 73])
    [('F', 0, 4), ('A', -1, 4), ('C', 0, 5), ('F', 0, 4), ('B', -1, 4), ('D', -1, 5)]
    """
    pitches = np.asarray(pitches, dtype=int)
    if not len(pitches):
        return []
    chroma = (pitches - 21) % 12
    # how many times each pitch class is around each note
    counts = np.vstack([np.zeros((1, 12), dtype=int), np.cumsum(np.eye(12, dtype=int)[chroma], axis=0)])
    here = np.arange(len(pitches))
    around = counts[np.minimum(here + AFTER, len(pitches))] - counts[np.maximum(here - BEFORE, 0)]
    # each pitch class is a tonic that votes for the step that the note would have in its key
    tonics = np.arange(12)
    steps = (_FIRST[chroma[0]] - _DEGREE[(chroma[0] - tonics) % 12]) % 7
    votes = (_DEGREE[(chroma[:, None] - tonics) % 12] + steps) % 7
    strength = np.zeros((len(pitches), 7), dtype=int)
    np.add.at(strength, (here[:, None], votes), around)
    step = strength.argmax(1)
    alter = (chroma - _NATURAL[step] + 6) % 12 - 6

    # position in the line of fifths, with C = 0. Twelve more or less is the same key on the piano
    fifths = _LINE[step] + 7 * alter
    fifths += 12 * min((0, -1, 1), key=lambda k: np.abs(fifths + 12 * k - 2).sum())
    names = []
    for pitch, position in zip(pitches.tolist(), fifths.tolist()):
        letter, sharps = "FCGDAEB"[(position + 1) % 7], (position + 1) // 7
        names.append((letter, sharps, (pitch - sharps - STEPS[letter]) // 12 - 1))
    return names


def spell(musa: Musa) -> Musa:
    """
    A copy of the piece where the names of the notes, such as F# or Gb, come from the notes around them.

    Use it with MIDI files and transcriptions, whose names come from the key signature or, without it, are always
    sharps. The names are the ones of ``note.pitch_name``, and the ones that a score, a MEI file or a chord shows.

    Parameters
    ----------

    musa: Musa

    Returns
    -------

    spelled: Musa
    """
    from dataclasses import replace

    from musicaiz.loaders import Musa

    score = musa.to_score()
    places = sorted(
        (n.start, n.pitch, t, i) for t, track in enumerate(score.tracks) if not track.is_drum for i, n in enumerate(track.notes))
    for (_, _, t, i), name in zip(places, estimate_spelling([p[1] for p in places])):
        notes = score.tracks[t].notes
        notes[i] = replace(notes[i], spelling=name)
    return Musa.from_score(score, **{name: getattr(musa, name) for name in (
        "tonality", "absolute_timing", "general_midi", "subdivision_note", "quantizer_args")})
