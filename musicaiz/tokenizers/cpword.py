from functools import cached_property
from typing import Optional, Union, TextIO, List
from pathlib import Path
from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.rhythm import NoteLengths, TimingConsts, TimeSignature
from dataclasses import dataclass
from musicaiz.tokenizers import TokenizerArguments, EncodeBase
from musicaiz.loaders import Musa
from musicaiz.structure import Note


VALID_TIME_UNITS = ["SIXTEENTH", "THIRTY_SECOND", "SIXTY_FOUR", "HUNDRED_TWENTY_EIGHT"]

@dataclass
class CPWordTokenizerArguments(TokenizerArguments):

    prev_tokens: str = ""
    sub_beat: str = "SIXTEENTH"  # 16 in a 4/4 bar
    num_programs: Optional[List[int]] = None
    velocity: bool = False
    quantize: bool = True
    rest: bool = False
    chord: bool = False


class CPWordTokenizer(EncodeBase):

    def __init__(
        self,
        file: Union[str, TextIO, Path],
        args: CPWordTokenizerArguments = None
    ):

        if args is None:
            raise ValueError("No `CPWordTokenizerArguments` passed.")
        # check valid time unit
        if args.sub_beat not in VALID_TIME_UNITS:
            raise ValueError(f"Invalid time unit: {args.sub_beat}")
        self.args = args

        # Convert file into a Musa object to be processed
        self.midi_object = Musa._from_input(
            file, quantize=self.args.quantize, absolute_timing=False
        )
        self._ticks_sub_beat = self._ticks(self.args.sub_beat)

    @cached_property
    def _bar_positions(self) -> List[int]:
        """The position in the piece where each bar starts."""
        positions = [0]
        for bar in self.midi_object.bars:
            length = round((bar.end_ticks - bar.start_ticks) / self._ticks_sub_beat)
            positions.append(positions[-1] + length)
        return positions

    def tokenize_file(
        self,
        tokens: str = "",
    ) -> str:
        """
        This method tokenizes one instrument from a Musa (MIDI) object.
        Parameters
        ----------
        inst_prog: int
            the number of the instrument program
        tokens: str
            the number of bars per track to tokenize.
        Returns
        -------
        tokens: str
            the tokens corresponding to the instrument.
        """

        if self.args.prev_tokens:
            tokens += self.args.prev_tokens.strip() + " "
        written = self._in_c("cpword", self.args.sub_beat, [self.args.velocity, self.args.chord, self.args.rest])
        if written is not None:
            return (tokens + written)[:-1]
        notes_by_bar = self.midi_object._group_by_bar(self.midi_object.notes)
        for b_idx, notes in enumerate(notes_by_bar):
            tokens += self.tokenize_bar(b_idx=b_idx, notes=notes)

        tokens = tokens[:-1]
        #tokens += "\n"

        return tokens

    def tokenize_bar(
        self,
        b_idx: int,
        tokens: str = "",
        notes: Optional[List[Note]] = None,
    ) -> str:
        """
        This method tokenizes a given list of musicaiz bar objects.
        Parameters
        ----------
        bars: List[Bar]
        tokens: str
            the number of bars per track to tokenize.
        notes: Optional[List[Note]]
            the notes of the bar, if they are already known.
        Returns
        -------
        tokens: str
            the tokens corresponding to the bars.
        """
        bar = self.midi_object.bars[b_idx]
        # if num_programs is None then all the instruments are tokenized
        notes = [
            note for note in (self.midi_object.get_notes_in_bar(b_idx) if notes is None else notes)
            if self.args.num_programs is None or note.instrument_prog in self.args.num_programs
        ]

        if len(notes) != 0:
            family = "METRIC"
            tokens += f"FAMILY={family} "
            tokens += f"BAR={b_idx} "
            tokens += "PITCH=NONE "
            tokens += "VELOCITY=NONE "
            tokens += "DURATION=NONE "
            tokens += "PROGRAM=NONE "
            tokens += "TEMPO=NONE "
            tokens += f"TIME_SIG={bar.time_sig.time_sig} "
            if self.args.chord is True:
                tokens += "CHORD=NONE "
            if self.args.rest is True:
                tokens += "REST=NONE "
        else:
            return ""

        # the notes of each position of the bar, which are in order
        positions = {}
        for note in notes:
            sub = int((note.start_ticks - bar.start_ticks) / self._ticks_sub_beat)
            positions.setdefault(sub, []).append(note)
        for sub, position_notes in positions.items():
            tokens += self.tokenize_position(self._bar_positions[b_idx] + sub, position_notes)

        return tokens

    def tokenize_position(
        self,
        position: int,
        notes: List[Note],
    ) -> str:
        """
        This method tokenizes the notes that start in the same position.

        Parameters
        ----------
        position: int
            the index of the position in the piece, in `sub_beat` units.
        notes: List[Note]

        Returns
        -------
        tokens: str
            the tokens corresponding to the position.
        """
        tokens = "FAMILY=METRIC "
        tokens += f"POSITION={position} "
        tokens += "PITCH=NONE "
        tokens += "VELOCITY=NONE "
        tokens += "DURATION=NONE "
        tokens += "PROGRAM=NONE "
        tokens += f"TEMPO={int(notes[0].bpm)} "
        tokens += "TIME_SIG=NONE "
        if self.args.chord is True:
            tokens += "CHORD=NONE "
        if self.args.rest is True:
            tokens += "REST=NONE "

        for note in notes:
            tokens += "FAMILY=NOTE "
            tokens += "POSITION=NONE "
            tokens += f"PITCH={note.pitch} "
            # the groups of tokens always have the same size
            tokens += f"VELOCITY={note.velocity if self.args.velocity else 'NONE'} "
            note_dur = int(NoteLengths[note.symbolic].value / NoteLengths[self.args.sub_beat].value)
            tokens += f"DURATION={note_dur} "
            tokens += f"PROGRAM={int(note.instrument_prog)} "
            tokens += "TEMPO=NONE "
            tokens += "TIME_SIG=NONE "
            if self.args.chord is True:
                tokens += "CHORD=NONE "
            if self.args.rest is True:
                tokens += "REST=NONE "

        return tokens

    @staticmethod
    def _split_tokens(
        piece_tokens: List[str],
        token: str,
    ) -> List[List[str]]:
        """Split tokens list by token"""
        indices = [(i - 1) for i, x in enumerate(piece_tokens) if x.split("=")[0] == token]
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
            subbeats.extend(cls._split_tokens(bar, "POSITION"))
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
            Notes without velocity have velocity 127. Empty bars, which are not
            in the tokens, have the time signature of the previous bar.
        """
        if isinstance(tokens, str):
            tokens = tokens.split()

        ticks_sub_beat = NoteLengths[sub_beat].ticks(resolution)
        score = ScoreData(resolution=resolution)
        tracks = {}  # one per program
        bar_idx, bar_start, bar_ticks, position = 0, 0, 4 * resolution, 0
        # each group of tokens starts with its family
        starts = [i for i, token in enumerate(tokens) if token.startswith("FAMILY=")]
        for start, end in zip(starts, [*starts[1:], len(tokens)]):
            group = dict(token.split("=", 1) for token in tokens[start:end])
            if group["FAMILY"] == "NOTE":
                program = int(group["PROGRAM"])
                velocity = group.get("VELOCITY", "NONE")
                # notes shorter than a subbeat have a duration of 0
                duration = max(int(group["DURATION"]), 1) * ticks_sub_beat
                tracks.setdefault(program, TrackData(program=program)).notes.append(
                    NoteEvent(
                        position,
                        position + duration,
                        int(group["PITCH"]),
                        velocity=127 if velocity == "NONE" else int(velocity),
                    )
                )
            elif "BAR" in group:
                # the bars between this one and the previous one are empty
                bar_start += (int(group["BAR"]) - bar_idx) * bar_ticks
                bar_idx = int(group["BAR"])
                time_sig = TimeSignature(group["TIME_SIG"])
                bar_ticks = round(4 * resolution * time_sig.num / time_sig.denom)
                score.time_signatures.append((bar_start, time_sig.num, time_sig.denom))
            else:
                position = int(group["POSITION"]) * ticks_sub_beat
                # the first tempo is also the one of the silence before it
                score.tempos.append((position if score.tempos else 0, float(group["TEMPO"])))
        score.tracks = list(tracks.values())
        return Musa.from_score(score)
