from typing import Tuple


from musicaiz._deprecation import warn_deprecated
from musicaiz.structure import NoteClassBase


def prettymidi_note_to_musicaiz(note: str) -> Tuple[str, int]:
    octave = int("".join(filter(str.isdigit, note)))
    # Get the note name without the octave
    note_name = note.replace(str(octave), "")
    musa_note_name = NoteClassBase.get_note_with_name(note_name)
    return musa_note_name.name, octave


def musicaiz_note_to_prettymidi(
    note: str,
    octave: int
) -> str:
    """
    >>> note = "F_SHARP"
    >>> octave = 3
    >>> pm_note = musicaiz_note_to_prettymidi(note, octave)
    >>> "F#3"
    """
    note_name = note.replace("SHARP", "#")
    note_name = note_name.replace("FLAT", "b")
    note_name = note_name.replace("_", "")
    pm_note = note_name + str(octave)
    return pm_note


def musa_to_prettymidi(musa_obj):
    """
    Deprecated. Use ``to_pretty_midi``, which is the same.

    Returns
    -------

    midi: PrettyMIDI
        The pretty_midi object.
    """
    from musicaiz.converters.libraries import to_pretty_midi

    warn_deprecated("musa_to_prettymidi()", "score.to_pretty_midi()")
    return to_pretty_midi(musa_obj)
