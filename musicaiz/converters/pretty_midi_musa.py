import io
from typing import Tuple


from musicaiz.io import dump_midi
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
    Converts a Musa object into a PrettMIDI object.

    Returns
    -------

    midi: PrettyMIDI
        The pretty_midi object.
    """
    try:
        import pretty_midi as pm
    except ImportError as error:
        raise ImportError("This converter needs pretty_midi: pip install pretty_midi") from error

    # pretty_midi keeps tick scales private, so the file format is the safe bridge
    return pm.PrettyMIDI(io.BytesIO(dump_midi(musa_obj.to_score())))
