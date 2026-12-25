from typing import List, Set, Tuple, Dict, Union, Optional
import warnings
import itertools


from musicaiz.harmony import (
    AllChords,
    Interval,
    IntervalSemitones,
    ChordType,
    Tonality,
    DegreesRoman,
    ModeConstructors,
)
from musicaiz.structure.bars import get_harmonic_density  # noqa: F401
from musicaiz.structure import (
    Note,
    NoteClassBase,
    NoteValue,
)


def _extract_note_positions(note_seq: List[Note]) -> List[int]:
    """
    Extracts the note positions in the chromatic scale of the notes in a notes sequence.

    Parameters
    ----------

    notes: List[Note]
        A list of `musicaiz` :func:`~musicaiz.structure.Note` objects.

    Returns
    -------

    notes_position: List[int]
        A list of the position in the chromatic scale of each note in the input notes list.
    """
    notes_position = []
    for note in note_seq:
        note_obj = NoteClassBase.get_note_with_name(note.note_name)
        position = note_obj.chromatic_scale_index
        notes_position.append(position)
    return notes_position


def _order_note_seq_by_chromatic_idx(note_seq: List[Note]) -> List[int]:
    """
    Sorts a note seq (list of note objects) by the index of the notes
    in the chromatic scale.

    Parameters
    ----------

    notes: List[Note]
        A list of `musicaiz` :func:`~musicaiz.structure.Note` objects.

    Returns
    -------

    sorted_note_seq: List[int]
        Sorts the positions of the notes in the chromatic scale.

    """
    # Extract the notes indexes in the natural scale
    positions = _extract_note_positions(note_seq)
    # Sorts the list of indexes
    sorted_positions = sorted(positions)
    # Sorts the note seq list
    sorted_note_seq = [None] * len(note_seq)
    for idx, item in enumerate(sorted_positions):
        note_seq_pos = positions.index(item)
        sorted_note_seq[idx] = note_seq[note_seq_pos]
    return sorted_note_seq


def get_chord_type_from_note_seq(note_seq: List[Note]) -> str:
    """
    Gets the chord type :func:`~musicaiz.harmony.ChordType` of a list of
    `musicaiz` :func:`~musicaiz.structure.Note` objects.

    The chord type is equal to the number of note names or different notes positions
    in the chromatic scale that are different in the note seq.
    This functions return the minimum chord type of a note seq.
    3 different note names are a triad, 4 notes a 7th or 9th (7th the minimum),
    5 notes a 9th with the 7th and so on.

    Parameters
    ----------
    
    notes: List[Note]
        A list of `musicaiz` :func:`~musicaiz.structure.Note` objects.

    Returns
    -------

    chord_type: str
        The type of the chord :func:`~musicaiz.harmony.ChordType`.
    """
    notes_positions = _extract_note_positions(note_seq)
    # count the number of different elements in the notes_positions list
    min_type = len(set(notes_positions))
    chord_type = ChordType.get_type_from_value(min_type)
    return chord_type


def get_intervals_note_seq(note_seq: List[Note]) -> List[List[IntervalSemitones]]:
    """
    Get the intervals between pairs of notes (1st note and the rest of
    the notes in the note seq) of a sorted note seq.
    This computes all the intervals between 2 notes, taking into account the
    notes enharmonics.

    Parameters
    ----------

    notes: List[Note]
        A list of `musicaiz` :func:`~musicaiz.structure.Note` objects.

    """
    intervals = []
    for i in range(1, len(note_seq)):
        interval = Interval.get_possible_intervals(note_seq[0], note_seq[i])
        intervals.append(interval)
    return intervals


def predict_chords(
    note_seq: List[Note],
    extended: bool = False,
    allow_missing_fifth: bool = False,
    return_inversion: bool = False,
) -> List[Tuple[NoteClassBase, AllChords]]:
    """Predicts a chord in a note sequence with only note values,
    so no note durations atr taken into account.

    Any note can be the root of a chord, and the notes that are not in the chord are
    considered passing notes. For each root, only the chords with most notes are returned.

    Parameters
    ----------

    notes: List[Note]
        A list of `musicaiz` :func:`~musicaiz.structure.Note` objects.

    extended: bool
        By default the chords are triads and sevenths. If ``True``, also the suspended chords,
        the ninths, the elevenths and the thirteenths.

    allow_missing_fifth: bool
        If ``True``, a chord with a perfect fifth is also found when its fifth is not played.

    return_inversion: bool
        If ``True``, a third element with the inversion is added to each chord: 0 if the lowest
        note is the root, 1 if it is the third... and ``None`` if it is not a note of the chord.

    Returns
    -------

    chords: List[Tuple[NoteClassBase, AllChords]]
        The root note and the chord of each prediction. The chords whose root has an enharmonic
        note are given twice, because C major is the same as B# major if we look at the pitches.
    """
    # Check note seq length
    if len(note_seq) <= 1:
        return []
    bass = min(note_seq, key=lambda note: note.pitch)
    # Remove duplicated notes in the note seq (12 and 24 are C, we delete 24)
    note_seq = _delete_repeated_note_names(note_seq)
    chords = []
    for i, root in enumerate(note_seq):
        intervals = _intervals_from_root([root] + note_seq[:i] + note_seq[i + 1:])
        matches = _match_chords(intervals, extended, allow_missing_fifth)
        chords.extend((NoteClassBase.get_note_with_name(root.note_name), chord) for chord in matches)
    chords = list(dict.fromkeys(chords))
    if len(chords) == 0:
        warnings.warn("No chord has been matched.")
    chords = _add_enharmonic_chords(chords)
    if return_inversion:
        return [(root, chord, get_chord_inversion(bass, root, chord)) for root, chord in chords]
    return chords


def _intervals_from_root(note_seq: List[Note]) -> Set[IntervalSemitones]:
    """The intervals from the first note to the other ones, with all their possible names
    (C - Eb is not equal to C - D#), because the names of the notes might not be known."""
    return {interval for options in get_intervals_note_seq(note_seq) for _, interval in options}


def _match_chords(
    intervals: Set[IntervalSemitones],
    extended: bool = False,
    allow_missing_fifth: bool = False,
) -> List[AllChords]:
    """The chords whose notes are all in the intervals from the root. A triad is part of its
    sevenths, which are part of its ninths, so only the chords with most notes are kept."""
    matches = []
    for chord in AllChords if extended else AllChords.basic():
        needed = {interval.simple for interval in chord.intervals}
        if allow_missing_fifth:
            needed.discard(IntervalSemitones.FIFTH_PERFECT)
        if needed <= intervals:
            matches.append(chord)
    most_notes = max((len(chord.intervals) for chord in matches), default=0)
    return [chord for chord in matches if len(chord.intervals) == most_notes]


def _add_enharmonic_chords(
    chords: List[Tuple[NoteClassBase, AllChords]]
) -> List[Tuple[NoteClassBase, AllChords]]:
    """Adds the same chords with the enharmonic note of their root, if it has one."""
    enharmonics = []
    for root, chord in chords:
        enharmonic = NoteValue(root.value[0].contracted + "1").enharmonic
        # Some notes (D...) have no enharmonics (only considering notes with 1 accidental)
        if enharmonic != root:
            enharmonics.append((enharmonic, chord))
    return chords + enharmonics


def get_chord_inversion(bass: Note, root: NoteClassBase, chord: AllChords) -> Optional[int]:
    """
    The inversion of a chord given its lowest note.

    Parameters
    ----------

    bass: Note
        The lowest note that is played.

    root: NoteClassBase
        The root note of the chord.

    chord: AllChords
        The chord.

    Returns
    -------

    inversion: Optional[int]
        0 if the lowest note is the root, 1 if it is the third, 2 if it is the fifth...
        and ``None`` if it is not a note of the chord.
    """
    distance = (bass.pitch - root.chromatic_scale_index) % 12
    notes = [0] + [interval.semitones % 12 for interval in chord.intervals]
    return notes.index(distance) if distance in notes else None


def predict_scales_degrees(
    note_seq: List[Note]
) -> List[List[Tuple[DegreesRoman, Tonality, ModeConstructors]]]:
    """This method is similar to `Scales.get_scales_degrees_from_chord`
    method but in this case applied to an input note_seq, not to a chord.
    So what we do here is applying chord detection to the note_Seq and then
    the sacle and degrees mapping for every detected chord in the note_seq."""
    possible_chords = predict_chords(note_seq)
    all_scales_degrees = []
    for chord in possible_chords:
        scales_degrees = Tonality.get_scales_degrees_from_chord(chord)
        all_scales_degrees.extend(scales_degrees)
    return all_scales_degrees


def predict_possible_progressions(
    possible_chords: List[List[Tuple[NoteClassBase, AllChords, ModeConstructors]]],
    scale: Optional[Union[str, Tonality]] = None,
) -> Dict[str, List[DegreesRoman]]:
    """
    Get all possible scales and degrees from a chords list (chord progression)
    We retrieve a list of degrees which items correspond to one time step each.

    Parameters
    ----------

    possible_chords: list
        the possible chords in each time step. This argument is a list, in which
        each element is a time step with is another list of the possible degrees that
        can belong to the same time step. The chords are represented by a tuple of
        (`degree`, `tonality` and `mode`).

    scale: str or Tonality object.
        if we do know the scale, for example ``"C_MAJOR"``, the funcion will return only the dict with the key of
        the input scale and the degrees that belong to that scale. Otherwise we'll predict
        all the possible scales and map each chord to its possible scales.

    Returns
    -------

    scales: Dict[str, List[DegreesRoman]]
        The degree in each time step for every scale, or ``None`` in the time steps
        whose chords do not belong to it.
    """
    # Go through all the chords in each time step or subdivision
    # Create dict with keys equal to all existing scales in the preogression
    scales = {}
    for chords_step in possible_chords:
        if len(chords_step) != 0:
            for chords in chords_step:
                scale_name = chords[1].name
                if scale_name not in scales.keys():
                    new_scale = {scale_name: []}
                    scales = {**scales, **new_scale}

    # Fill the degrees list for every scales with the degree value in each time step
    for chords_step in possible_chords:
        if len(chords_step) != 0:
            scales_time_step = []
            for chords in chords_step:
                degree_name = chords[0]
                scale_name = chords[1].name
                # Each scale has one degree per time step, the first one,
                # so that the items of all the scales are the same time steps
                if scale_name not in scales_time_step:
                    scales[scale_name].append(degree_name)
                scales_time_step.append(scale_name)
            scales_not_in_step = set(scales.keys()) - set(scales_time_step)
            for sc in scales_not_in_step:
                scales[sc].append(None)
        else:
            for scale_name in scales.keys():
                scales[scale_name].append(None)
    if scale is not None:
        name = scale if isinstance(scale, str) else scale.name
        return {name: scales.get(name, [None] * len(possible_chords))}
    return scales


def predict_progression(
    scales: Dict[str, List[DegreesRoman]],
    scale: Optional[Union[str, Tonality]] = None,
) -> Tuple[str, List[DegreesRoman]]:
    """Uses `predict_possible_progressions` to predict all the scales and progressions
    that belong to a note_seq but this method only returns one of them.
    If the scale is  known, it returns the progression of that scale, otherwise
    this method will return the scale that has more known degrees in the progression.
    Ex.: If a scale has only one known degree in all the time steps, it is probable that
    the scale is not the correct one (although it is a secundary dominant. If the scale
    has a predicted degree more time steps the probability of that scale being the
    correct one increases."""
    if scale is None:
        if not scales:
            raise ValueError("There are no scales to choose from.")
        scale = min(scales, key=lambda name: sum(degree is None for degree in scales[name]))
    elif not isinstance(scale, str):
        scale = scale.name
    return scale, scales[scale]


def _all_note_seq_permutations(note_seq: List[Note]) -> List[List[Note]]:
    """Returns a list of lists of all possible orders for a note seq."""
    return [list(p) for p in itertools.permutations(note_seq)]


def _delete_repeated_note_names(note_seq: List[Note]) -> List[Note]:
    """Removes a repeated note in a note_seq.
    A repeated note is a note which name (`C`) not pitch is equal to other note name."""
    note_names = []
    new_note_seq = []
    for note in note_seq:
        if note.note_name not in note_names:
            new_note_seq.append(note)
        note_names.append(note.note_name)
    return new_note_seq
