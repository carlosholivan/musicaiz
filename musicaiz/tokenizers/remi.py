
from typing import Optional, List, Dict, Union, TextIO
from functools import lru_cache
from pathlib import Path
import logging
from dataclasses import dataclass


from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.loaders import Musa
from musicaiz.rhythm.timing import TimeSignature
from musicaiz.tokenizers import EncodeBase, TokenizerArguments
from musicaiz.rhythm import (
    TimingConsts,
    NoteLengths,
)

try:
    from musicaiz import _fast
except ImportError:  # it was installed without a C compiler
    _fast = None


# time units available to tokenize
VALID_TIME_UNITS = ["SIXTEENTH", "THIRTY_SECOND", "SIXTY_FOUR", "HUNDRED_TWENTY_EIGHT"]


logger = logging.getLogger("remi-tokenizer")
logging.basicConfig(level=logging.INFO)


@lru_cache(maxsize=256)
def _duration_tokens(resolution: int, sub_beat: str) -> List[tuple]:
    """The ticks of each note length and the value of its DUR token."""
    lengths = NoteLengths.get_note_ticks_mapping(True, resolution)
    unit = NoteLengths[sub_beat].value
    return [(ticks, int(NoteLengths[name].value / unit), 0) for name, ticks in lengths.items()]


@dataclass
class REMITokenizerArguments(TokenizerArguments):
    """
    This is the REMI arguments class.
    The default parameters are selected by following the original REMI representation.

    prev_tokens: str
        if we want to add tokens after the `PIECE_START` token and before
        the 1st TRACK_START token (for conditioning...).

    sub_beat: str
        the note length in `VALID_TIME_UNITS` that one bar is divided in. Note that
        this refers to the subdivisions of a 4/4 bar, so if we have different time
        signatures, the ratio of `sub_beat / bar.denominator` will be maintained
        to prevent wrong subdivisions when using bars with different denominators.

    velocity: bool
        if we want to add the velocity token. Velocities ranges between 1 and 128 (ints).

    quantize: bool
        if we want to quantize the symbolic music data for tokenizing.
    """

    prev_tokens: str = ""
    sub_beat: str = "SIXTEENTH"  # 16 in a 4/4 bar
    num_programs: Optional[List[int]] = None
    velocity: bool = False
    quantize: bool = True


class REMITokenizer(EncodeBase):
    """
    This class presents methods to compute the REMI Encoding.
    The REMI encoding for piano pieces (mono-track) was introduced in:
    *Huang, Y. S., & Yang, Y. H. (2020, October).
    Pop music transformer: Beat-based modeling and generation of expressive pop piano compositions.
    In Proceedings of the 28th ACM International Conference on Multimedia (pp. 1180-1188).*

    For multi-track pieces, the REMI encoding was adapted by:
    *Zeng, M., Tan, X., Wang, R., Ju, Z., Qin, T., & Liu, T. Y. (2021).
    Musicbert: Symbolic music understanding with large-scale pre-training.
    arXiv preprint arXiv:2106.05630.*

    In this implementation, both mono-track and multi-track are handled.

    This encoding works divides a X/4 bar in 16 sub-beats which means that
    each quarter or crotchet is divided in 4 sub-beats (16th notes). In spite
    of that and for allowing developers having more control over the beats
    division, we can change that value to other divisions as a function of the
    selected note length.
    The music is quantized but, as happens with the sub-beats tokens, we can
    specify if we want to quantize or not with the `quantize` argument.
    The note's duration are ex`ressed in its symbolic length, e.g., a duration
    equal to 1 is a whole note and a duration of 16 is a 16th note.

    This hiherarchical tokenization is organized as follows:
        - Bar -> [BAR] Position from 1/16 to 16/16
        - Position -> [POS=1/16] [TEMPO=X] [INST=X] [PITCH=X] [DUR=1] [VEL=X] ...

    Note that if a position or sub-beat does not contain notes, it'll not be present
    in the tokenization. This allows preventing having usueful  or "empty" tokens.

    Attributes
    ----------
    file: Optional[Union[str, TextIO, Path]] = None
    """

    def __init__(
        self,
        file: Union[str, TextIO, Path],
        args: REMITokenizerArguments = None
    ):

        if args is None:
            raise ValueError("No `REMITokenizerArguments` passed.")
        self.args = args

        # Convert file into a Musa object to be processed
        self.midi_object = Musa._from_input(
            file, quantize=self.args.quantize, absolute_timing=False
        )

    def tokenize_file(
        self,
    ) -> str:
        """
        This method tokenizes a Musa (MIDI) object.

        Returns
        -------

        all_tokens: List[str]
            the list of tokens corresponding to all the windows.
        """
        tokens = self.tokenize_bars(
            tokens=self.args.prev_tokens and self.args.prev_tokens.strip() + " ",
        )
        tokens += "\n"
        return tokens

    def tokenize_bars(
        self,
        tokens: Optional[str] = None,
    ) -> str:
        """
        This method tokenizes a given list of musicaiz bar objects.

        Parameters
        ----------

        bars: List[Bar]

        tokens: str
            the number of bars per track to tokenize.

        Returns
        -------

        tokens: str
            the tokens corresponding to the bars.
        """
        if tokens is None:
            tokens = ""

        # check valid time unit
        if self.args.sub_beat not in VALID_TIME_UNITS:
            raise ValueError(f"Invalid time unit: {self.args.sub_beat}")

        ticks_sub_beat = NoteLengths[self.args.sub_beat].ticks(self.midi_object.resolution)
        if ticks_sub_beat == 0:
            raise ValueError(
                f"The file has {self.midi_object.resolution} ticks per quarter, too few for {self.args.sub_beat}."
            )
        fast = self._tokenize_file_notes(ticks_sub_beat)
        if fast is not None:
            return (tokens + fast).rstrip()

        prev_bpm, prev_prog = None, None
        notes_by_bar = self.midi_object._group_by_bar(self.midi_object.notes)
        for b_idx, (bar, bar_notes) in enumerate(zip(self.midi_object.bars, notes_by_bar)):
            # the notes of each position of the bar, which are in order
            positions = {}
            for note in bar_notes:
                # if num_programs is None then all the instruments are tokenized
                if self.args.num_programs is None or note.instrument_prog in self.args.num_programs:
                    sub = int((note.start_ticks - bar.start_ticks) / ticks_sub_beat)
                    positions.setdefault(sub, []).append(note)
            if len(positions) == 0:
                continue
            tokens += f"BAR={b_idx} "
            tokens += f"TIME_SIG={bar.time_sig.time_sig} "
            for sub, notes in positions.items():
                bpm = notes[0].bpm
                tokens += f"SUB_BEAT={sub} "
                if bpm != prev_bpm:
                    tokens += f"TEMPO={int(bpm)} "
                prev_bpm = bpm
                for note in notes:
                    # the instrument is only written when it changes
                    if note.instrument_prog != prev_prog:
                        tokens += f"INST={note.instrument_prog} "
                    prev_prog = note.instrument_prog
                    tokens += f"PITCH={note.pitch} "
                    note_dur = int(
                        NoteLengths[note.symbolic].value / NoteLengths[self.args.sub_beat].value
                    )
                    tokens += f"DUR={note_dur} "
                    if self.args.velocity:
                        tokens += f"VELOCITY={note.velocity} "
        return tokens.rstrip()

    def _tokenize_file_notes(self, ticks_sub_beat: int) -> Optional[str]:
        """
        The tokens written in C from the notes of a MIDI file, without making the notes and bars of the
        Musa object. They are the same ones. It returns None if that is not possible: without the
        extension, when the Musa object has been used or does not come from a MIDI file, or with other quantizers.
        """
        musa = self.midi_object
        rows = getattr(musa._score, "_rows", None) if musa._untouched else None
        if _fast is None or rows is None:
            return None
        options, score = musa._pending, musa._score
        quantizer = options["quantizer_args"]
        if quantizer.strength != 1 or quantizer.type_q is not None:
            return None
        per_whole = musa._SUBDIVISIONS_PER_WHOLE[options["subdivision_note"]] if options["quantize"] else 0
        programs = self.args.num_programs
        if programs is not None:
            programs = bytes(program in programs for program in range(128))
        return _fast.remi(
            rows, score.resolution, score.tempos, score.meters(),
            _duration_tokens(score.resolution, self.args.sub_beat), per_whole, ticks_sub_beat, programs,
            bool(self.args.velocity),
        )

    @staticmethod
    def _split_tokens(
        piece_tokens: List[str],
        token: str,
    ) -> List[List[str]]:
        """Split tokens list by token"""
        indices = [i for i, x in enumerate(piece_tokens) if x.split("=")[0] == token]
        lst = [piece_tokens[start:end] for start, end in zip([0, *indices], [*indices, len(piece_tokens)])]
        return [el for el in lst if el != []]

    @classmethod
    def split_tokens_by_bar(
        cls,
        piece_tokens: List[str],
    ) -> List[List[str]]:
        """Split tokens list by bar"""
        return cls._split_tokens(piece_tokens, "BAR")

    @classmethod
    def split_tokens_by_subbeat(
        cls,
        piece_tokens: List[str],
    ) -> List[List[str]]:
        """Split tokens list by subbeat"""
        bars = cls.split_tokens_by_bar(piece_tokens)
        subbeats = []
        for bar in bars:
            subbeats.extend(cls._split_tokens(bar, "SUB_BEAT"))
        return subbeats

    @classmethod
    def tokens_to_musa(
        cls,
        tokens: Union[str, List[str]],
        sub_beat: str = "SIXTEENTH",
        resolution: int = TimingConsts.RESOLUTION.value,
    ) -> Musa:
        """Converts a valid tokens sequence in a Musa object.

        Parameters
        ----------

        tokens: Union[str, List[str]]

        sub_beat: str
            The one that the tokens were made with.

        resolution: int
            Ticks per quarter note of the Musa object.

        Returns
        -------

        Musa
            Notes without velocity token have velocity 127. Empty bars, which are
            not in the tokens, have the time signature of the previous bar.
        """
        if isinstance(tokens, str):
            tokens = tokens.split()

        ticks_sub_beat = NoteLengths[sub_beat].ticks(resolution)
        score = ScoreData(resolution=resolution)
        tracks = {}  # one per program
        bar_idx, bar_start, bar_ticks, position = 0, 0, 4 * resolution, 0
        program, note = 0, None
        for token in tokens:
            key, _, value = token.partition("=")
            if key == "BAR":
                # the bars between this one and the previous one are empty
                bar_start += (int(value) - bar_idx) * bar_ticks
                bar_idx, position = int(value), bar_start
            elif key == "TIME_SIG":
                time_sig = TimeSignature(value)
                bar_ticks = round(4 * resolution * time_sig.num / time_sig.denom)
                score.time_signatures.append((bar_start, time_sig.num, time_sig.denom))
            elif key == "SUB_BEAT":
                position = bar_start + int(value) * ticks_sub_beat
            elif key == "TEMPO":
                # the first tempo is also the one of the silence before it
                score.tempos.append((position if score.tempos else 0, float(value)))
            elif key == "INST":
                program = int(value)
            elif key == "PITCH":
                note = NoteEvent(position, position + ticks_sub_beat, int(value), velocity=127)
                tracks.setdefault(program, TrackData(program=program)).notes.append(note)
            elif key == "DUR" and note is not None:
                # notes shorter than a subbeat have a duration of 0
                note.end = note.start + max(int(value), 1) * ticks_sub_beat
            elif key == "VELOCITY" and note is not None:
                note.velocity = int(value)
        score.tracks = list(tracks.values())
        return Musa.from_score(score)

    @classmethod
    def get_tokens_analytics(cls, tokens: str) -> Dict[str, int]:
        return cls._get_tokens_analytics(tokens, "PITCH", "BAR=0")
