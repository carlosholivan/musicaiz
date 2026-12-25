import pytest


# Our modules
from musicaiz.harmony import (
    AllChords,
    Chord,
)
from musicaiz.structure import NoteClassBase


# ===============AllChords class Tests=================
# =====================================================
def test_Chord_split_chord_name_a():
    # Test case: Valid chord
    chord_name = "C#mb5"
    expected_note = "C#"
    expected_quality = "mb5"
    got_note, got_quality = Chord.split_chord_name(chord_name)
    assert expected_note == got_note
    assert expected_quality == got_quality


def test_Chord_split_chord_name_b():
    # Test case: Valid chord, note with double sharps (not valid)
    chord_name = "C##mb5"
    with pytest.raises(ValueError):
        Chord.split_chord_name(chord_name)


def test_Chords_split_chord_name_c():
    # Test case: Bad character
    chord_name = "---"
    with pytest.raises(ValueError):
        Chord.split_chord_name(chord_name)


def test_Chords_split_chord_name_d():
    # Test case: Invalid chord quality (valid note)
    chord_name = "Cmb55"
    with pytest.raises(ValueError):
        Chord.split_chord_name(chord_name)


def test_Chord_get_chord_from_name_a():
    # Test case: Invalid chord quality (valid note)
    chord_name = "Cmb5"
    expected = AllChords.DIMINISHED_TRIAD
    got = AllChords.get_chord_from_name(chord_name)
    assert expected == got


def test_AllChords_a():
    # Test case: Initialize with valid chord
    chord_name = "Cm7b5"
    got = Chord(chord_name)
    assert got.chord == AllChords.HALF_DIMINISHED_SEVENTH
    assert got.quality == "m7b5"
    assert got.root_note == "C"


def test_AllChords_b():
    # Test case: Initialize with no input chord
    got = Chord()
    assert got.chord is None
    assert got.quality is None
    assert got.root_note is None


def test_AllChords_get_notes_a():
    # Test case: Initialize with valid chord
    chord_name = "Gm7b5"
    expected = ["G", "Bb", "Db", "F"]
    chord = Chord(chord_name)
    got = chord.get_notes()
    assert expected == got


def test_AllChords_get_notes_b():
    # Test case: Initialize with valid chord
    chord_name = "G#M7"
    expected = ["G#", "B#", "D#", "F##"]
    chord = Chord(chord_name)
    got = chord.get_notes()
    assert expected == got


def test_AllChords_get_notes_c():
    # Test case: Add inversion diverse than 0
    chord_name = "G#M7"
    inversion = 2
    expected = ["D#", "F##", "G#", "B#"]
    chord = Chord(chord_name)
    got = chord.get_notes(inversion)
    assert expected == got


def test_AllChords_get_notes_d():
    # Test case: Add invalid inversion
    chord_name = "G#M7"
    inversion = 8
    chord = Chord(chord_name)
    with pytest.raises(ValueError):
        chord.get_notes(inversion)


@pytest.mark.parametrize("chord_name, expected", [
    ("C", ["C", "E", "G"]),
    ("Bb", ["Bb", "D", "F"]),
    ("F#", ["F#", "A#", "C#"]),
])
def test_Chord_without_quality_is_major(chord_name, expected):
    chord = Chord(chord_name)
    assert chord.chord == AllChords.MAJOR_TRIAD
    assert chord.get_notes() == expected == Chord(chord_name + "M").get_notes()


@pytest.mark.parametrize("chord_name, expected", [
    ("Cm", ["C", "Eb", "G"]),
    ("Am7", ["A", "C", "E", "G"]),
    ("Gdim7", ["G", "Bb", "Db", "Fb"]),
])
def test_Chord_get_notes_are_named_after_the_interval(chord_name, expected):
    assert Chord(chord_name).get_notes() == expected


@pytest.mark.parametrize("chord_name", ["", "H", "C##"])
def test_Chord_invalid_name(chord_name):
    with pytest.raises(ValueError):
        Chord(chord_name)


@pytest.mark.parametrize("chord_name, expected", [
    ("Csus2", ["C", "D", "G"]),
    ("F#sus4", ["F#", "B", "C#"]),
    ("G7sus4", ["G", "C", "D", "F"]),
    ("Cadd9", ["C", "E", "G", "D"]),
    ("A9", ["A", "C#", "E", "G", "B"]),
    ("Em11", ["E", "G", "B", "D", "F#", "A"]),
    ("BbM13", ["Bb", "D", "F", "A", "C", "Eb", "G"]),
    ("CA", ["C", "E", "G#"]),
    ("Cdim", ["C", "Eb", "Gb"]),
    ("C°", ["C", "Eb", "Gb"]),
    ("C°7", ["C", "Eb", "Gb", "Bbb"]),
])
def test_Chord_get_notes(chord_name, expected):
    assert Chord(chord_name).get_notes() == expected


def test_chord_qualities_are_not_ambiguous():
    names = [name for chord in AllChords for name in set(chord.value[0].value)]
    assert len(names) == len(set(names))


def test_AllChords_properties():
    assert AllChords.MAJOR_TRIAD.inversions == [[4, 7], [3, 8], [5, 9]]
    assert len(AllChords.DOMINANT_THIRTEENTH.inversions) == 7
    assert AllChords.MAJOR_NINTH.has_seventh and not AllChords.MAJOR_ADDED_NINTH.has_seventh


def test_Chord_inversions_of_added_ninths():
    assert Chord("Cadd9").get_notes(3) == ["D", "C", "E", "G"]
    with pytest.raises(ValueError):
        Chord("Cadd9").get_notes(4)


def test_chord_vocabulary():
    assert len(Chord.chords_to_onehot()) == 12 * 15
    extended = Chord.chords_to_onehot(extended=True)
    assert len(extended) == 12 * len(AllChords)
    assert extended["A_SHARP-MAJOR_TRIAD"] == [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0]


def test_Chord_get_notes_from_chord():
    notes = Chord.get_notes_from_chord(NoteClassBase.C, AllChords.MINOR_SEVENTH)
    assert notes == [NoteClassBase.C, NoteClassBase.E_FLAT, NoteClassBase.G, NoteClassBase.B_FLAT]
    assert Chord.get_pitches_from_chord(NoteClassBase.C, AllChords.MINOR_TRIAD, 4) == [60, 63, 67]
