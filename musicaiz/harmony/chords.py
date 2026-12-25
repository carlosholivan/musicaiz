from __future__ import annotations
from enum import Enum
from typing import List, Optional, Union, Tuple, Dict
import re
import numpy as np
from pathlib import Path


# Our modules
from .intervals import IntervalClass, IntervalSemitones, Interval
from musicaiz.structure import (
    Note,
    NoteClassNames,
    NoteClassBase
)


class ChordComplexity(Enum):
    SIMPLE = 0
    COMPOUND = 1


class ChordInversion(Enum):
    FUNDAMENTAL = 0
    FIRST = 1
    SECOND = 2
    THIRD = 3
    FORTH = 4


class ChordQualities(Enum):
    """
    This Enum contains different nomenclatures for chord qualities.
    """
    # triads
    MINOR = ["m", "minor", "min", "-"]
    MAJOR = ["M", "major", "maj"]
    AUGMENTED = ["A", "augmented", "aug", "+"]
    DIMINISHED = ["dim", "diminished", "°", "mb5", "-b5", "dis"]
    # 7ths
    MAJOR_SEVENTH = ["M7", "major seventh", "maj7", "Δ7", "Δ"]
    MINOR_SEVENTH = ["m7", "minor seventh", "-7"]
    DOMINANT_SEVENTH = ["7", "dominant seventh"]
    DIMINISHED_SEVENTH = ["dim7", "diminished seventh", "°7"]
    HALF_DIMINISHED_SEVENTH = ["m7b5", "half-diminished seventh", "-7b5", "ø"]
    MINOR_MAJOR_SEVENTH = ["mM7", "minor major seventh", "m maj7", "mΔ7", "-Δ7"]
    AUGMENTED_MAJOR_SEVENTH = ["maj7#5", "augmented major seventh", "+M7", "+Δ7"]
    AUGMENTED_SEVENTH = ["aug7", "augmented seventh", "+7"]
    DIMINISHED_MAJOR_SEVENTH = ["mM7b5", "diminished major seventh", "−Δ7b5", "-Δ7b5"]
    DOMINANT_SEVENTH_FLAT_FIVE = ["7b5", "dominant seventh flat five"]
    MAJOR_SEVENTH_FLAT_FIVE = ["M7b5", "major seventh flat five"]
    # suspended
    SUSPENDED_SECOND = ["sus2", "suspended second"]
    SUSPENDED_FOURTH = ["sus4", "suspended fourth", "sus"]
    DOMINANT_SEVENTH_SUSPENDED_FOURTH = ["7sus4", "dominant seventh suspended fourth", "7sus"]
    # 9ths, without and with the 7th
    MAJOR_ADDED_NINTH = ["add9", "major added ninth"]
    MINOR_ADDED_NINTH = ["madd9", "minor added ninth", "-add9"]
    MAJOR_NINTH = ["M9", "major ninth", "maj9", "Δ9"]
    MINOR_NINTH = ["m9", "minor ninth", "-9"]
    DOMINANT_NINTH = ["9", "dominant ninth"]
    DOMINANT_MINOR_NINTH = ["7b9", "dominant minor ninth"]
    # 11ths and 13ths
    MAJOR_ELEVENTH = ["M11", "major eleventh", "maj11", "Δ11"]
    MINOR_ELEVENTH = ["m11", "minor eleventh", "-11"]
    DOMINANT_ELEVENTH = ["11", "dominant eleventh"]
    MAJOR_THIRTEENTH = ["M13", "major thirteenth", "maj13", "Δ13"]
    MINOR_THIRTEENTH = ["m13", "minor thirteenth", "-13"]
    DOMINANT_THIRTEENTH = ["13", "dominant thirteenth"]

    @classmethod
    def all_chord_qualities(cls) -> List[str]:
        chord_qualities = []
        for interval in cls.__members__.values():
            for name in interval.value:
                chord_qualities.append(name)
        return chord_qualities

    @classmethod
    def check_quality_exists(cls, name: str) -> bool:
        all_qualities = cls.all_chord_qualities()
        return name in all_qualities


class ChordType(Enum):
    """
    Number of notes (without duplicates) per chord type which also
    corresponds to the maximum number of inversions plus the
    root position of a chord.
    Ex.: a triad has 2 inversion plus the root position.
    The added ninth chords are ninths without the seventh, so they have one note less.
    """
    TRIAD = 3
    SEVENTH = 4
    NINTH = 5
    ELEVENTH = 6
    THIRTEENTH = 7

    @classmethod
    def get_type_from_value(cls, type_index: int) -> ChordType:
        """Retrieves the ChordType object given its type"""
        chord_obj = None
        for chord in cls.__members__.values():
            if chord.value == type_index:
                chord_obj = chord
        if chord_obj is None:
            raise ValueError(f"There is no chord type with {type_index} notes.")
        return chord_obj


class AllChords(Enum):
    """From root.
    Value 0: Nomenclature (quality).
    Value 1: List of intervals from root note.
    Value 2: Chord type (triad...)."""
    MAJOR_TRIAD = (
        ChordQualities.MAJOR,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_PERFECT,
        ],
        ChordType.TRIAD,
    )
    MINOR_TRIAD = (
        ChordQualities.MINOR,
        [
            IntervalSemitones.THIRD_MINOR,
            IntervalSemitones.FIFTH_PERFECT,
        ],
        ChordType.TRIAD,
    )
    AUGMENTED_TRIAD = (
        ChordQualities.AUGMENTED,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_AUGMENTED,
        ],
        ChordType.TRIAD,
    )
    DIMINISHED_TRIAD = (
        ChordQualities.DIMINISHED,
        [
            IntervalSemitones.THIRD_MINOR,
            IntervalSemitones.FIFTH_DIMINISHED,
        ],
        ChordType.TRIAD,
    )
    MAJOR_SEVENTH = (
        ChordQualities.MAJOR_SEVENTH,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MAJOR
        ],
        ChordType.SEVENTH,
    )
    MINOR_SEVENTH = (
        ChordQualities.MINOR_SEVENTH,
        [
            IntervalSemitones.THIRD_MINOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MINOR
        ],
        ChordType.SEVENTH,
    )
    DOMINANT_SEVENTH = (
        ChordQualities.DOMINANT_SEVENTH,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MINOR
        ],
        ChordType.SEVENTH,
    )
    DIMINISHED_SEVENTH = (
        ChordQualities.DIMINISHED_SEVENTH,
        [
            IntervalSemitones.THIRD_MINOR,
            IntervalSemitones.FIFTH_DIMINISHED,
            IntervalSemitones.SEVENTH_DIMINISHED
        ],
        ChordType.SEVENTH,
    )
    HALF_DIMINISHED_SEVENTH = (
        ChordQualities.HALF_DIMINISHED_SEVENTH,
        [
            IntervalSemitones.THIRD_MINOR,
            IntervalSemitones.FIFTH_DIMINISHED,
            IntervalSemitones.SEVENTH_MINOR
        ],
        ChordType.SEVENTH,
    )
    MINOR_MAJOR_SEVENTH = (
        ChordQualities.MINOR_MAJOR_SEVENTH,
        [
            IntervalSemitones.THIRD_MINOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MAJOR
        ],
        ChordType.SEVENTH,
    )
    AUGMENTED_MAJOR_SEVENTH = (
        ChordQualities.AUGMENTED_MAJOR_SEVENTH,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_AUGMENTED,
            IntervalSemitones.SEVENTH_MAJOR
        ],
        ChordType.SEVENTH,
    )
    AUGMENTED_SEVENTH = (
        ChordQualities.AUGMENTED_SEVENTH,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_AUGMENTED,
            IntervalSemitones.SEVENTH_MINOR
        ],
        ChordType.SEVENTH,
    )
    DIMINISHED_MAJOR_SEVENTH = (
        ChordQualities.DIMINISHED_MAJOR_SEVENTH,
        [
            IntervalSemitones.THIRD_MINOR,
            IntervalSemitones.FIFTH_DIMINISHED,
            IntervalSemitones.SEVENTH_MAJOR
        ],
        ChordType.SEVENTH,
    )
    DOMINANT_SEVENTH_FLAT_FIVE = (
        ChordQualities.DOMINANT_SEVENTH_FLAT_FIVE,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_DIMINISHED,
            IntervalSemitones.SEVENTH_MINOR
        ],
        ChordType.SEVENTH,
    )
    MAJOR_SEVENTH_FLAT_FIVE = (
        ChordQualities.MAJOR_SEVENTH_FLAT_FIVE,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_DIMINISHED,
            IntervalSemitones.SEVENTH_MAJOR
        ],
        ChordType.SEVENTH,
    )
    # suspended chords, the second or the fourth replaces the third
    SUSPENDED_SECOND = (
        ChordQualities.SUSPENDED_SECOND,
        [
            IntervalSemitones.SECOND_MAJOR,
            IntervalSemitones.FIFTH_PERFECT,
        ],
        ChordType.TRIAD,
    )
    SUSPENDED_FOURTH = (
        ChordQualities.SUSPENDED_FOURTH,
        [
            IntervalSemitones.FOURTH_PERFECT,
            IntervalSemitones.FIFTH_PERFECT,
        ],
        ChordType.TRIAD,
    )
    DOMINANT_SEVENTH_SUSPENDED_FOURTH = (
        ChordQualities.DOMINANT_SEVENTH_SUSPENDED_FOURTH,
        [
            IntervalSemitones.FOURTH_PERFECT,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MINOR,
        ],
        ChordType.SEVENTH,
    )
    # 9ths, 11ths and 13ths
    MAJOR_ADDED_NINTH = (
        ChordQualities.MAJOR_ADDED_NINTH,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.NINTH_MAJOR,
        ],
        ChordType.NINTH,
    )
    MINOR_ADDED_NINTH = (
        ChordQualities.MINOR_ADDED_NINTH,
        [
            IntervalSemitones.THIRD_MINOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.NINTH_MAJOR,
        ],
        ChordType.NINTH,
    )
    MAJOR_NINTH = (
        ChordQualities.MAJOR_NINTH,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MAJOR,
            IntervalSemitones.NINTH_MAJOR,
        ],
        ChordType.NINTH,
    )
    MINOR_NINTH = (
        ChordQualities.MINOR_NINTH,
        [
            IntervalSemitones.THIRD_MINOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MINOR,
            IntervalSemitones.NINTH_MAJOR,
        ],
        ChordType.NINTH,
    )
    DOMINANT_NINTH = (
        ChordQualities.DOMINANT_NINTH,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MINOR,
            IntervalSemitones.NINTH_MAJOR,
        ],
        ChordType.NINTH,
    )
    DOMINANT_MINOR_NINTH = (
        ChordQualities.DOMINANT_MINOR_NINTH,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MINOR,
            IntervalSemitones.NINTH_MINOR,
        ],
        ChordType.NINTH,
    )
    MAJOR_ELEVENTH = (
        ChordQualities.MAJOR_ELEVENTH,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MAJOR,
            IntervalSemitones.NINTH_MAJOR,
            IntervalSemitones.ELEVENTH_PERFECT,
        ],
        ChordType.ELEVENTH,
    )
    MINOR_ELEVENTH = (
        ChordQualities.MINOR_ELEVENTH,
        [
            IntervalSemitones.THIRD_MINOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MINOR,
            IntervalSemitones.NINTH_MAJOR,
            IntervalSemitones.ELEVENTH_PERFECT,
        ],
        ChordType.ELEVENTH,
    )
    DOMINANT_ELEVENTH = (
        ChordQualities.DOMINANT_ELEVENTH,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MINOR,
            IntervalSemitones.NINTH_MAJOR,
            IntervalSemitones.ELEVENTH_PERFECT,
        ],
        ChordType.ELEVENTH,
    )
    MAJOR_THIRTEENTH = (
        ChordQualities.MAJOR_THIRTEENTH,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MAJOR,
            IntervalSemitones.NINTH_MAJOR,
            IntervalSemitones.ELEVENTH_PERFECT,
            IntervalSemitones.THIRTEENTH_MAJOR,
        ],
        ChordType.THIRTEENTH,
    )
    MINOR_THIRTEENTH = (
        ChordQualities.MINOR_THIRTEENTH,
        [
            IntervalSemitones.THIRD_MINOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MINOR,
            IntervalSemitones.NINTH_MAJOR,
            IntervalSemitones.ELEVENTH_PERFECT,
            IntervalSemitones.THIRTEENTH_MAJOR,
        ],
        ChordType.THIRTEENTH,
    )
    DOMINANT_THIRTEENTH = (
        ChordQualities.DOMINANT_THIRTEENTH,
        [
            IntervalSemitones.THIRD_MAJOR,
            IntervalSemitones.FIFTH_PERFECT,
            IntervalSemitones.SEVENTH_MINOR,
            IntervalSemitones.NINTH_MAJOR,
            IntervalSemitones.ELEVENTH_PERFECT,
            IntervalSemitones.THIRTEENTH_MAJOR,
        ],
        ChordType.THIRTEENTH,
    )

    def __repr__(self):
        return "<%s.%s>" % (self.__class__.__name__, self.name)

    @property
    def chord_type(self):
        return self.value[2]

    @property
    def intervals(self):
        return self.value[1]

    @property
    def has_seventh(self) -> bool:
        """If the chord has a seventh. The added ninths do not have it."""
        return any(interval.value[0] == IntervalClass.SEVENTH for interval in self.intervals)

    @property
    def is_suspended(self) -> bool:
        return "SUSPENDED" in self.name

    @property
    def inversions(self) -> List[List[int]]:
        """The semitones from the lowest note to the other ones in the root position and
        in each inversion. They are sorted, and in the ninths, elevenths and thirteenths
        all the notes are moved to the same octave.

        Examples
        --------
        >>> AllChords.MAJOR_TRIAD.inversions
        [[4, 7], [3, 8], [5, 9]]
        """
        notes = [0] + [interval.semitones for interval in self.intervals]
        return [sorted((note - bass) % 12 for note in notes if note != bass) for bass in notes]

    @classmethod
    def basic(cls) -> List[AllChords]:
        """The triads and the sevenths, without the suspended chords. These are the chords
        that the chord predictions use by default."""
        return [
            chord for chord in cls
            if chord.chord_type in (ChordType.TRIAD, ChordType.SEVENTH) and not chord.is_suspended
        ]

    @classmethod
    def get_all_qualities(cls) -> List[str]:
        all_notes = []
        for note in cls.__members__.values():
            for n in note.value:
                all_notes.append(n)
        return all_notes

    @classmethod
    def get_chord_from_name(cls, chord_name: str) -> AllChords:
        """Retrieves the Chord object given its name, for example ``Cm7``.
        A quality never names two chords."""
        _, quality = Chord.split_chord_name(chord_name)
        for chord in cls.__members__.values():
            if quality in chord.value[0].value:
                return chord
        raise ValueError(f"Chord {chord_name} does not exist.")


class Chord:

    def __init__(self, chord: Optional[str] = None):
        """
        The Chord object can be initialized with a valid chord name
        or not. The logic behind this is having methods for generating and analyzing data.

        Initialization:
            - By initializing this class with a chord name, the use of this class' methods
                will be to generate data with the chord information.
            - By initializing this class with no input arguments, the use of this class' methods
                is more related to analize data (predict chords...).

        Raises
        ------
        ValueError
            if input chord name is invalid.

        Examples
        --------
        >>> Chord("Cm7").get_notes()
        ['C', 'Eb', 'G', 'Bb']
        >>> Chord("F#sus4").get_notes()
        ['F#', 'B', 'C#']
        >>> Chord("D13").get_notes()
        ['D', 'F#', 'A', 'C', 'E', 'G', 'B']
        """

        self.chord_name = None
        self.root_note = None
        self.quality = None
        self.chord = None
        self.type = None
        if chord is not None:
            self.root_note, self.quality = self.split_chord_name(chord)
            self.chord = AllChords.get_chord_from_name(chord)
            self.quality_name = self.chord.value[0].value[1]
            self.type = self.chord.value[2]

    def get_notes(self, inversion: int = 0) -> List[str]:
        """Given the chord name and the root note, return all the notes in the chord.
        Each note is named after its interval from the root, so the third of Cm
        is Eb and not D#.

        Arguments
        ---------
        inversion: int
            The chord inversion that will determined the notes order in the output list.
        """
        self._check_inversion_with_quality(inversion)
        letters = "CDEFGAB"
        natural_pitches = [0, 2, 4, 5, 7, 9, 11]
        root_step = letters.index(self.root_note[0])
        root_pitch = natural_pitches[root_step] + self.root_note.count("#") - self.root_note.count("b")
        notes = [self.root_note]
        for interval in self.chord.intervals:
            step = (root_step + int(interval.value[0].value) - 1) % 7
            # accidentals between the natural note and the note of the chord, from -6 to 5
            alteration = (root_pitch + interval.semitones - natural_pitches[step] + 6) % 12 - 6
            notes.append(letters[step] + ("#" * alteration if alteration > 0 else "b" * -alteration))
        return notes[inversion:] + notes[:inversion]

    def _check_inversion_with_quality(self, inversion: int):
        """Checks if the chord quality can be inverted to the input inversion.
        A chord has as many inversions as notes above the root: 2 the triads, 3 the
        sevenths, 4 the ninths..."""
        if not 0 <= inversion <= len(self.chord.intervals):
            raise ValueError(f"Chord quality {self.quality_name} does not have a {inversion} inversion.")

    @classmethod
    def get_all_chords(cls, extended: bool = False) -> Dict[str, Tuple[NoteClassBase, AllChords]]:
        """
        Constructs a dictionaray with the chord name (key) and its constructor
        (value). The constructor is a tuple with the chord's tonic and the quality.

        Output Ex.:
            {
                'C-MAJOR_TRIAD': (<NoteClassBase.C>, <AllChords.MAJOR_TRIAD>),
                ...
            }

        Parameters
        ----------

        extended: bool
            By default the chords are the triads and the sevenths. If ``True``, also the
            suspended chords, the ninths, the elevenths and the thirteenths.

        Returns
        -------

        Dict[str, Tuple[NoteClassBase, AllChords]]
        """
        notes = NoteClassBase.get_notes_chromatic_scale(alteration = "SHARP")
        all_chords = {}
        for note in notes:
            tonic = note  # to avoid enharmonic chors such as C maj with Bb maj
            for chord in AllChords if extended else AllChords.basic():
                all_chords[tonic.name + "-" + chord.name] = (tonic, chord)
        return all_chords

    @classmethod
    def get_notes_from_chord(
        cls,
        tonic: NoteClassBase,
        quality: AllChords,
    ) -> List[NoteClassBase]:
        """
        Generates the list of note objects that correspond to a chord.

        Parameters
        ----------

        tonic: NoteClassBase

        quality: AllChords


        Returns
        -------

        List[NoteClassBase]
        """
        return [tonic] + [Interval(interval).get_note_class(tonic) for interval in quality.intervals]

    @classmethod
    def get_pitches_from_chord(
        cls,
        tonic: NoteClassBase,
        quality: AllChords,
        octave: int,
    ) -> List[int]:
        """
        Generates the list of pitches that correspond to a chord and an octave.
        The octaves go from -1 (pitch = 0) to 11 (pitch = 127)

        Parameters
        ----------

        tonic: NoteClassBase

        quality: AllChords

        octave: int

        Returns
        -------

        List[int]
        """
        notes = cls.get_notes_from_chord(tonic, quality)
        return [note.chromatic_scale_index + 12 * (octave + 1) for note in notes]

    @classmethod
    def chords_to_onehot(cls, extended: bool = False) -> Dict[str, List[int]]:
        """
        Converts the chords to a one hot representation.

        Parameters
        ----------

        extended: bool
            See :func:`~musicaiz.harmony.Chord.get_all_chords`.

        Returns
        -------

        chord_pitches_dict: Dict[str, List[int]]
        """
        start_octave = -1
        all_chords = cls.get_all_chords(extended)
        chord_pitches_dict = {}
        for chord in all_chords.keys():
            chord_pitches = cls.get_pitches_from_chord(all_chords[chord][0], all_chords[chord][1], start_octave)
            chord_freqs = [1 if i in chord_pitches else 0 for i in range(0, 12)]
            chord_pitches_dict.update({chord: chord_freqs})
        return chord_pitches_dict

    @staticmethod
    def split_chord_name(chord_name: str) -> Tuple[str, str]:
        """Splits a chord name to its root note and the chord quality.
        A root note without quality is a major chord."""
        match = re.fullmatch(r"([A-G][#b]?)(.*)", chord_name)
        if match is None:
            raise ValueError(f"Invalid chord {chord_name}.")
        root_note, quality = match.group(1), match.group(2).strip() or "M"
        if not NoteClassNames.check_note_name_exists(root_note):
            raise ValueError(f"Root note {root_note} does not exist.")
        if not ChordQualities.check_quality_exists(quality):
            raise ValueError(f"Chord quality {quality} does not exist.")
        return root_note, quality

    def __repr__(self):
        return "Chord(root_note={}, quality='{}', type={}, name='{}')".format(
            self.root_note,
            self.quality,
            self.type.name.lower(),
            self.quality_name,
        )
