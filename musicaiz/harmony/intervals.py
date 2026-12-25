from __future__ import annotations
import re
from typing import Union, Optional, Tuple, List
from enum import Enum


# Our modules
from musicaiz.structure import (
    NoteClassBase,
    NoteValue,
    NoteTiming,
    Note,
)


class IntervalComplexity(Enum):
    SIMPLE = 0  # the interval is not larger than an octave
    COMPOUND = 1  # the interval is larger than an octave


class IntervalClass(Enum):
    UNISON = "1"
    SECOND = "2"
    THIRD = "3"
    FOURTH = "4"
    FIFTH = "5"
    SIXTH = "6"
    SEVENTH = "7"
    OCTAVE = "8"
    NINTH = "9"
    TENTH = "10"
    ELEVENTH = "11"
    TWELFTH = "12"
    THIRTEENTH = "13"
    FOURTEENTH = "14"
    FIFTEENTH = "15"

    @property
    def quality(self):
        return self.value

    @property
    def complexity(self) -> IntervalComplexity:
        return IntervalComplexity.COMPOUND if int(self.value) > 8 else IntervalComplexity.SIMPLE

    @property
    def simple(self) -> IntervalClass:
        """The class without the octaves: a tenth is a third, and a fifteenth an octave."""
        number = int(self.value)
        return self if number <= 8 else IntervalClass(str((number - 2) % 7 + 2))

    @staticmethod
    def get_all_interval_classes(compound: bool = False) -> List[str]:
        """The simple interval classes, and also the compound ones if ``compound``."""
        return [
            interval.value for interval in IntervalClass
            if compound or interval.complexity == IntervalComplexity.SIMPLE
        ]


class IntervalQuality(Enum):
    MINOR = ["m", "minor", "min", "-"]
    MAJOR = ["M", "major", "maj", "Δ"]
    AUGMENTED = ["A", "augmented", "aug", "+"]
    DIMINISHED = ["dim", "diminished", "dim", "°"]
    PERFECT = ["P", "perfect", "", ""]
    DOUBLY_AUGMENTED = ["AA", "doubly augmented", "doubly aug", "++"]
    DOUBLY_DIMINISHED = ["ddim", "doubly diminished", "doubly dim", "°°"]

    @property
    def large(self) -> str:
        return self.value[1]

    @property
    def medium(self) -> str:
        return self.value[2]

    @property
    def contracted(self) -> str:
        return self.value[0]

    @property
    def symbol(self) -> str:
        return self.value[3]

    @staticmethod
    def get_all_interval_qualities() -> List[str]:
        qualities = []
        for quality in IntervalQuality:
            for q in quality.value:
                if q not in qualities:
                    qualities.append(q)
        return qualities


class IntervalSemitones(Enum):
    UNISON_PERFECT = (IntervalClass.UNISON, IntervalQuality.PERFECT, 0)
    UNISON_AUGMENTED = (IntervalClass.UNISON, IntervalQuality.AUGMENTED, 1)
    UNISON_DOUBLY_AUGMENTED = (IntervalClass.UNISON, IntervalQuality.DOUBLY_AUGMENTED, 2)
    SECOND_DIMINISHED = (IntervalClass.SECOND, IntervalQuality.DIMINISHED, 0)
    SECOND_MINOR = (IntervalClass.SECOND, IntervalQuality.MINOR, 1)
    SECOND_MAJOR = (IntervalClass.SECOND, IntervalQuality.MAJOR, 2)
    SECOND_AUGMENTED = (IntervalClass.SECOND, IntervalQuality.AUGMENTED, 3)
    SECOND_DOUBLY_AUGMENTED = (IntervalClass.SECOND, IntervalQuality.DOUBLY_AUGMENTED, 4)
    THIRD_DOUBLY_DIMINISHED = (IntervalClass.THIRD, IntervalQuality.DOUBLY_DIMINISHED, 1)
    THIRD_DIMINISHED = (IntervalClass.THIRD, IntervalQuality.DIMINISHED, 2)
    THIRD_MINOR = (IntervalClass.THIRD, IntervalQuality.MINOR, 3)
    THIRD_MAJOR = (IntervalClass.THIRD, IntervalQuality.MAJOR, 4)
    THIRD_AUGMENTED = (IntervalClass.THIRD, IntervalQuality.AUGMENTED, 5)
    THIRD_DOUBLY_AUGMENTED = (IntervalClass.THIRD, IntervalQuality.DOUBLY_AUGMENTED, 6)
    FOURTH_DOUBLY_DIMINISHED = (IntervalClass.FOURTH, IntervalQuality.DOUBLY_DIMINISHED, 3)
    FOURTH_DIMINISHED = (IntervalClass.FOURTH, IntervalQuality.DIMINISHED, 4)
    FOURTH_PERFECT = (IntervalClass.FOURTH, IntervalQuality.PERFECT, 5)
    FOURTH_AUGMENTED = (IntervalClass.FOURTH, IntervalQuality.AUGMENTED, 6)
    FOURTH_DOUBLY_AUGMENTED = (IntervalClass.FOURTH, IntervalQuality.DOUBLY_AUGMENTED, 7)
    FIFTH_DOUBLY_DIMINISHED = (IntervalClass.FIFTH, IntervalQuality.DOUBLY_DIMINISHED, 5)
    FIFTH_DIMINISHED = (IntervalClass.FIFTH, IntervalQuality.DIMINISHED, 6)
    FIFTH_PERFECT = (IntervalClass.FIFTH, IntervalQuality.PERFECT, 7)
    FIFTH_AUGMENTED = (IntervalClass.FIFTH, IntervalQuality.AUGMENTED, 8)
    FIFTH_DOUBLY_AUGMENTED = (IntervalClass.FIFTH, IntervalQuality.DOUBLY_AUGMENTED, 9)
    SIXTH_DOUBLY_DIMINISHED = (IntervalClass.SIXTH, IntervalQuality.DOUBLY_DIMINISHED, 6)
    SIXTH_DIMINISHED = (IntervalClass.SIXTH, IntervalQuality.DIMINISHED, 7)
    SIXTH_MINOR = (IntervalClass.SIXTH, IntervalQuality.MINOR, 8)
    SIXTH_MAJOR = (IntervalClass.SIXTH, IntervalQuality.MAJOR, 9)
    SIXTH_AUGMENTED = (IntervalClass.SIXTH, IntervalQuality.AUGMENTED, 10)
    SIXTH_DOUBLY_AUGMENTED = (IntervalClass.SIXTH, IntervalQuality.DOUBLY_AUGMENTED, 11)
    SEVENTH_DOUBLY_DIMINISHED = (IntervalClass.SEVENTH, IntervalQuality.DOUBLY_DIMINISHED, 8)
    SEVENTH_DIMINISHED = (IntervalClass.SEVENTH, IntervalQuality.DIMINISHED, 9)
    SEVENTH_MINOR = (IntervalClass.SEVENTH, IntervalQuality.MINOR, 10)
    SEVENTH_MAJOR = (IntervalClass.SEVENTH, IntervalQuality.MAJOR, 11)
    SEVENTH_AUGMENTED = (IntervalClass.SEVENTH, IntervalQuality.AUGMENTED, 12)
    SEVENTH_DOUBLY_AUGMENTED = (IntervalClass.SEVENTH, IntervalQuality.DOUBLY_AUGMENTED, 13)
    OCTAVE_DOUBLY_DIMINISHED = (IntervalClass.OCTAVE, IntervalQuality.DOUBLY_DIMINISHED, 10)
    OCTAVE_DIMINISHED = (IntervalClass.OCTAVE, IntervalQuality.DIMINISHED, 11)
    OCTAVE_PERFECT = (IntervalClass.OCTAVE, IntervalQuality.PERFECT, 12)
    OCTAVE_AUGMENTED = (IntervalClass.OCTAVE, IntervalQuality.AUGMENTED, 13)
    OCTAVE_DOUBLY_AUGMENTED = (IntervalClass.OCTAVE, IntervalQuality.DOUBLY_AUGMENTED, 14)
    # compound intervals
    NINTH_DOUBLY_DIMINISHED = (IntervalClass.NINTH, IntervalQuality.DOUBLY_DIMINISHED, 11)
    NINTH_DIMINISHED = (IntervalClass.NINTH, IntervalQuality.DIMINISHED, 12)
    NINTH_MINOR = (IntervalClass.NINTH, IntervalQuality.MINOR, 13)
    NINTH_MAJOR = (IntervalClass.NINTH, IntervalQuality.MAJOR, 14)
    NINTH_AUGMENTED = (IntervalClass.NINTH, IntervalQuality.AUGMENTED, 15)
    NINTH_DOUBLY_AUGMENTED = (IntervalClass.NINTH, IntervalQuality.DOUBLY_AUGMENTED, 16)
    TENTH_DOUBLY_DIMINISHED = (IntervalClass.TENTH, IntervalQuality.DOUBLY_DIMINISHED, 13)
    TENTH_DIMINISHED = (IntervalClass.TENTH, IntervalQuality.DIMINISHED, 14)
    TENTH_MINOR = (IntervalClass.TENTH, IntervalQuality.MINOR, 15)
    TENTH_MAJOR = (IntervalClass.TENTH, IntervalQuality.MAJOR, 16)
    TENTH_AUGMENTED = (IntervalClass.TENTH, IntervalQuality.AUGMENTED, 17)
    TENTH_DOUBLY_AUGMENTED = (IntervalClass.TENTH, IntervalQuality.DOUBLY_AUGMENTED, 18)
    ELEVENTH_DOUBLY_DIMINISHED = (IntervalClass.ELEVENTH, IntervalQuality.DOUBLY_DIMINISHED, 15)
    ELEVENTH_DIMINISHED = (IntervalClass.ELEVENTH, IntervalQuality.DIMINISHED, 16)
    ELEVENTH_PERFECT = (IntervalClass.ELEVENTH, IntervalQuality.PERFECT, 17)
    ELEVENTH_AUGMENTED = (IntervalClass.ELEVENTH, IntervalQuality.AUGMENTED, 18)
    ELEVENTH_DOUBLY_AUGMENTED = (IntervalClass.ELEVENTH, IntervalQuality.DOUBLY_AUGMENTED, 19)
    TWELFTH_DOUBLY_DIMINISHED = (IntervalClass.TWELFTH, IntervalQuality.DOUBLY_DIMINISHED, 17)
    TWELFTH_DIMINISHED = (IntervalClass.TWELFTH, IntervalQuality.DIMINISHED, 18)
    TWELFTH_PERFECT = (IntervalClass.TWELFTH, IntervalQuality.PERFECT, 19)
    TWELFTH_AUGMENTED = (IntervalClass.TWELFTH, IntervalQuality.AUGMENTED, 20)
    TWELFTH_DOUBLY_AUGMENTED = (IntervalClass.TWELFTH, IntervalQuality.DOUBLY_AUGMENTED, 21)
    THIRTEENTH_DOUBLY_DIMINISHED = (IntervalClass.THIRTEENTH, IntervalQuality.DOUBLY_DIMINISHED, 18)
    THIRTEENTH_DIMINISHED = (IntervalClass.THIRTEENTH, IntervalQuality.DIMINISHED, 19)
    THIRTEENTH_MINOR = (IntervalClass.THIRTEENTH, IntervalQuality.MINOR, 20)
    THIRTEENTH_MAJOR = (IntervalClass.THIRTEENTH, IntervalQuality.MAJOR, 21)
    THIRTEENTH_AUGMENTED = (IntervalClass.THIRTEENTH, IntervalQuality.AUGMENTED, 22)
    THIRTEENTH_DOUBLY_AUGMENTED = (IntervalClass.THIRTEENTH, IntervalQuality.DOUBLY_AUGMENTED, 23)
    FOURTEENTH_DOUBLY_DIMINISHED = (IntervalClass.FOURTEENTH, IntervalQuality.DOUBLY_DIMINISHED, 20)
    FOURTEENTH_DIMINISHED = (IntervalClass.FOURTEENTH, IntervalQuality.DIMINISHED, 21)
    FOURTEENTH_MINOR = (IntervalClass.FOURTEENTH, IntervalQuality.MINOR, 22)
    FOURTEENTH_MAJOR = (IntervalClass.FOURTEENTH, IntervalQuality.MAJOR, 23)
    FOURTEENTH_AUGMENTED = (IntervalClass.FOURTEENTH, IntervalQuality.AUGMENTED, 24)
    FOURTEENTH_DOUBLY_AUGMENTED = (IntervalClass.FOURTEENTH, IntervalQuality.DOUBLY_AUGMENTED, 25)
    FIFTEENTH_DOUBLY_DIMINISHED = (IntervalClass.FIFTEENTH, IntervalQuality.DOUBLY_DIMINISHED, 22)
    FIFTEENTH_DIMINISHED = (IntervalClass.FIFTEENTH, IntervalQuality.DIMINISHED, 23)
    FIFTEENTH_PERFECT = (IntervalClass.FIFTEENTH, IntervalQuality.PERFECT, 24)
    FIFTEENTH_AUGMENTED = (IntervalClass.FIFTEENTH, IntervalQuality.AUGMENTED, 25)
    FIFTEENTH_DOUBLY_AUGMENTED = (IntervalClass.FIFTEENTH, IntervalQuality.DOUBLY_AUGMENTED, 26)

    def __repr__(self):
        return "<%s.%s>" % (self.__class__.__name__, self.name)

    @property
    def semitones(self) -> int:
        return self.value[2]

    @property
    def simple(self) -> IntervalSemitones:
        """The interval without the octaves: a major tenth is a major third."""
        interval_class, quality, _ = self.value
        for interval in IntervalSemitones:
            if interval.value[:2] == (interval_class.simple, quality):
                return interval

    @property
    def names(self) -> List[str]:
        return [self.value[0].quality + i for i in self.value[1].value]

    @property
    def large(self) -> str:
        return self.value[0].quality + self.value[1].large

    @property
    def medium(self) -> str:
        return self.value[0].quality + self.value[1].medium

    @property
    def contracted(self) -> str:
        return self.value[0].quality + self.value[1].contracted

    @property
    def symbol(self) -> str:
        return self.value[0].quality + self.value[1].symbol

    @classmethod
    def all_interval_names(cls) -> List[str]:
        interval_names = []
        for interval in cls.__members__.values():
            interval_names.append(interval.large)
            interval_names.append(interval.medium)
            interval_names.append(interval.contracted)
            interval_names.append(interval.symbol)
        return interval_names

    @classmethod
    def check_interval_exists(cls, name: str) -> bool:
        interval_names = cls.all_interval_names()
        return name in interval_names

    @classmethod
    def get_interval_from_semitones(cls, semitones: int) -> List[IntervalSemitones]:
        possible_intervals = []
        for interval in cls.__members__.values():
            if semitones == interval.value[2]:
                possible_intervals.append(interval)
        if len(possible_intervals) == 0:
            raise ValueError("Not interval found for the input semitones.")
        return possible_intervals

    @classmethod
    def get_qualities_from_semitones(cls, semitones: int) -> IntervalQuality:
        """Returns a list of all possible interval qualities for the
        input semitones."""
        return cls._get_qualities_classes_from_semitones(semitones)[0]

    @classmethod
    def get_classes_from_semitones(cls, semitones: int) -> IntervalQuality:
        """Returns a list of all possible interval classes for the
        input semitones."""
        return cls._get_qualities_classes_from_semitones(semitones)[1]

    @classmethod
    def get_class_from_quality_semitones(cls, quality: str, semitones: int) -> IntervalQuality:
        """Returns the only interval class that blongs to the input quality and semitones.
        Raises
        ------
            ValueError
                if the combination of semitones and quality does not match any interval"""
        intervals = cls.get_interval_from_semitones(semitones)
        interval_class = None
        for interval in intervals:
            if quality in interval.value[1].value and semitones == interval.value[2]:
                interval_class = interval.value[0]
        if interval_class is None:
            raise ValueError("Interval class not fuond for the input quality and semitones.")
        return interval_class

    @classmethod
    def get_quality_from_class_semitones(cls, interval_class: str, semitones: int) -> IntervalQuality:
        """Returns the only interval class that blongs to the input quality and semitones.
        Raises
        ------
            ValueError
                if the combination of semitones and quality does not match any interval"""
        intervals = cls.get_interval_from_semitones(semitones)
        quality = None
        for interval in intervals:
            if interval_class == interval.value[0].value and semitones == interval.value[2]:
                quality = interval.value[1]
        if quality is None:
            raise ValueError("Interval class not found for the input quality and semitones.")
        return quality

    @classmethod
    def get_interval_from_name(cls, interval: str) -> IntervalSemitones:
        """Retrieves the interval given its name: ``5P``, ``2minor``, ``9M``..."""
        interval_class, quality = re.fullmatch(r"(\d*)(.*)", interval).groups()
        for interval_obj in cls.__members__.values():
            if interval_class == interval_obj.value[0].value and quality in interval_obj.value[1].value:
                return interval_obj
        raise ValueError(f"Interval {interval} does not exist.")

    @classmethod
    def _get_qualities_classes_from_semitones(cls, semitones: int) -> IntervalQuality:
        """Returns a list of all possible interval classes and qualities for the
        input semitones.
        Raises
        ------
            ValueError
                if semitones cannot be found in the intervals."""
        possible_intervals = cls.get_interval_from_semitones(semitones)
        classes = []
        qualities = []
        for interval in possible_intervals:
            classes.append(interval.value[0])
            qualities.append(interval.value[1])
        if len(classes) == 0 or len(qualities) == 0:
            raise ValueError("Not valid semitones value.")
        return qualities, classes


class Interval:

    __slots__ = [
        "interval",
        "interval_class",
        "quality",
        "semitones",
        "form"
    ]

    def __init__(self, interval: Optional[Union[IntervalSemitones, str]] = None):

        """
        The Interval object can be initialized with a valid interval name
        or not. The logic behind this is having methods for generating and analyzing data.

        Initialization:
            - By initializing this class with an interval name, the use of this class' methods
                will be to generate data with the interval information.
            - By initializing this class with no input arguments, the use of this class' methods
                is more related to analize data.

        Raises
        ------
        ValueError
            if input interval name is invalid.

        Examples
        --------
        - Get interval between 2 notes

        >>> Interval.get_interval("C0", "G0")
        <IntervalSemitones.FIFTH_PERFECT>
        """

        self.interval = None
        self.interval_class = None
        self.quality = None
        self.semitones = None
        self.form = None

        if interval is not None:
            all_intervals = IntervalSemitones.all_interval_names()
            if isinstance(interval, str):
                if interval not in all_intervals:
                    raise ValueError(f"Input interval {interval} is not a valid interval.")
                interval_obj = IntervalSemitones.get_interval_from_name(interval)
            else:
                if interval not in IntervalSemitones.__members__.values():
                    raise ValueError(f"Input interval {interval} is not a valid interval.")
                interval_obj = interval

            self.interval = interval_obj
            self.interval_class = interval_obj.value[0]
            self.quality = interval_obj.value[1]
            self.semitones = interval_obj.value[2]
            self.form = self.interval_class.complexity.name.lower()

    @property
    def simple(self) -> Interval:
        """The same interval without the octaves."""
        return Interval(self.interval.simple)

    def transpose_note(
        self,
        note: Union[str, int, Note, NoteValue, NoteTiming],
    ) -> Union[Note, NoteValue, NoteTiming]:
        """Transposes the input note a given interval."""
        note = self._initialize_note(note)
        new_pitch = note.pitch + self.semitones
        return NoteValue(new_pitch)

    def get_note_class(self, root: NoteClassBase) -> NoteClassBase:
        """The note that is at this interval above another one, with the name that the
        interval gives it: a minor third above C is Eb and not D#. The notes with
        double accidentals do not exist in ``NoteClassBase``, so they are given with the
        name of the enharmonic note."""
        natural_notes = NoteClassBase.get_natural_scale_notes()
        letter = NoteClassBase.get_natural_note(root).natural_scale_index
        natural = natural_notes[(letter + int(self.interval_class.value) - 1) % 7]
        notes = NoteClassBase._get_note_from_chromatic_idx(root.chromatic_scale_index + self.semitones)
        for note in notes:
            if NoteClassBase.get_natural_note(note) == natural:
                return note
        return notes[0]

    @staticmethod
    def _initialize_note(
        note: Union[str, int, Note, NoteValue, NoteTiming]
    ) -> Union[Note, NoteValue, NoteTiming]:
        if isinstance(note, (int, str)):
            return NoteValue(note)
        else:
            return note

    @classmethod
    def get_interval(
        cls,
        note1: Union[str, int, Note],
        note2: Union[str, int, Note],
        compound: bool = False,
    ) -> IntervalSemitones:
        """
        Gets the interval between two notes whose names are known. The names decide the
        interval: C-D# is an augmented second and C-Eb a minor third. If only the pitches
        are known, see ``get_possible_intervals``.

        The interval goes up from the first note to the second. If the second note is
        lower, it is moved up the octaves that it needs.

        Parameters
        ----------
        note1: Union[str, int, Note]
            The first note, for example ``"C4"``.

        note2: Union[str, int, Note]
            The second note.

        compound: bool
            Keep the intervals up to two octaves as they are, for example a tenth.
            By default they are reduced to an octave or less.

        Raises
        ------
        ValueError
            If the interval has no name, because it is altered more than twice.

        Examples
        --------
        >>> Interval.get_interval("C4", "D#4")
        <IntervalSemitones.SECOND_AUGMENTED>
        >>> Interval.get_interval("C4", "E5", compound=True)
        <IntervalSemitones.TENTH_MAJOR>
        """
        note1, note2 = cls._initialize_note(note1), cls._initialize_note(note2)
        octaves = (note2.pitch - note1.pitch) // 12 if compound else 0
        interval = cls._interval_from_names(note1.note, note2.note, note1.pitch == note2.pitch)
        if interval is not None and compound and octaves > 0:
            number = int(interval.value[0].value) + 7 * (octaves - (interval.semitones >= 12))
            interval = next(
                (i for i in IntervalSemitones if i.value[:2] == (IntervalClass(str(number)), interval.value[1])),
                None
            ) if number <= 15 else interval
        if interval is None:
            raise ValueError(f"The interval between {note1.note_name} and {note2.note_name} has no name.")
        return interval

    @staticmethod
    def _interval_from_names(
        note1: NoteClassBase, note2: NoteClassBase, same_pitch: bool = False
    ) -> Optional[IntervalSemitones]:
        """The simple interval from a note name up to another one, or ``None`` if it is
        altered more than twice. The same note is an octave, or a unison if ``same_pitch``."""
        natural1, natural2 = NoteClassBase.get_natural_note(note1), NoteClassBase.get_natural_note(note2)
        steps = (natural2.natural_scale_index - natural1.natural_scale_index) % 7

        def alteration(note, natural):
            # -1 in the flat notes, 0 in the natural ones and 1 in the sharp ones
            return (note.chromatic_scale_index - natural.chromatic_scale_index + 6) % 12 - 6

        semitones = (natural2.chromatic_scale_index - natural1.chromatic_scale_index) % 12
        semitones += alteration(note2, natural2) - alteration(note1, natural1)
        if steps == 0 and (semitones < 0 or (semitones == 0 and not same_pitch)):
            steps, semitones = 7, semitones + 12
        interval_class = IntervalClass(str(steps + 1))
        for interval in IntervalSemitones:
            if interval.value[0] == interval_class and interval.semitones == semitones:
                return interval
        return None

    @staticmethod
    def _possible_names(note: NoteValue) -> List[NoteClassBase]:
        """The name of a note and the one of its enharmonic note, if it has one.
        Ex.: D has no enharmonics if we only consider one accidental."""
        return [note.note] if note.enharmonic == note.note else [note.note, note.enharmonic]

    @classmethod
    def get_possible_intervals(
        cls,
        note1: Union[str, int, Note],
        note2: Union[str, int, Note]
    ) -> List[Tuple[str, IntervalSemitones]]:
        """
        Calculates the possible intervals between two notes whose names are not known.
        This takes into account also the enharmonic notes because if we try to predict
        intervals from MIDIs, we do know the pitch of the notes but not the note names.
        Ex.: 24 is C but also B#. Depending on the scale which we don't know in MIDI files,
        the pitch will  correspond to C or B#. If the names are known, use ``get_interval``.
        The interval will be calculated in its simplest form. That means that if the notes
        form a compound interval (distances higher than an 8ve), the notes
        will be by rooted to the same octave.
        Important: We measure the intervals in ascendent order.

        Returns
        -------

        intervals: List[Tuple[str, IntervalSemitones]]
            The names of the two notes and their interval, for each combination of names.
            The combinations whose interval has no name are left out.
        """
        note1, note2 = cls._initialize_note(note1), cls._initialize_note(note2)
        intervals = []
        for name2 in cls._possible_names(note2):
            for name1 in cls._possible_names(note1):
                interval = cls._interval_from_names(name1, name2, note1.pitch == note2.pitch)
                if interval is not None:
                    intervals.append((f"{name1.value[0].contracted}-{name2.value[0].contracted}", interval))
        return intervals

    def __repr__(self):
        return "Interval(interval={}, interval_class={}, quality='{}', semitones={}, form={})".format(
            self.interval,
            self.interval_class,
            self.quality,
            self.semitones,
            self.form,
        )
