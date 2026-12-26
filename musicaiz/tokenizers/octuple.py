from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, TextIO, Union

from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.loaders import Musa
from musicaiz.rhythm import NoteLengths, TimeSignature, TimingConsts
from musicaiz.tokenizers import EncodeBase, TokenizerArguments


# time units available to tokenize
VALID_TIME_UNITS = ["SIXTEENTH", "THIRTY_SECOND", "SIXTY_FOUR", "HUNDRED_TWENTY_EIGHT"]

# the instrument of the notes of the drums, after the 128 programs
DRUMS = 128


@dataclass
class OctupleTokenizerArguments(TokenizerArguments):
    """
    prev_tokens: str
        tokens to add at the start of the piece (for conditioning...).

    sub_beat: str
        the note length in `VALID_TIME_UNITS` of the positions and the durations.

    num_programs: Optional[List[int]]
        the programs to tokenize. If None, all of them.

    quantize: bool
        if we want to quantize the symbolic music data for tokenizing.
    """

    prev_tokens: str = ""
    sub_beat: str = "SIXTY_FOUR"
    num_programs: Optional[List[int]] = None
    quantize: bool = False


class OctupleTokenizer(EncodeBase):
    """
    This class presents methods to compute the OctupleMIDI Encoding:

    *Zeng, M., Tan, X., Wang, R., Ju, Z., Qin, T., & Liu, T. Y. (2021).
    MusicBERT: Symbolic Music Understanding with Large-Scale Pre-Training.
    Findings of ACL-IJCNLP 2021. arXiv preprint arXiv:2106.05630.*

    Each note is a group of 8 tokens, always in the same order:

        BAR POSITION INST PITCH DURATION VELOCITY TIME_SIG TEMPO

    The values are the ones of the music. The original encoding also groups the
    durations, the velocities and the tempos in a few values.

    Attributes
    ----------
    file: Union[str, TextIO, Path, Musa]
    """

    def __init__(
        self,
        file: Union[str, TextIO, Path],
        args: OctupleTokenizerArguments = None
    ):
        if args is None:
            raise ValueError("No `OctupleTokenizerArguments` passed.")
        if args.sub_beat not in VALID_TIME_UNITS:
            raise ValueError(f"Invalid time unit: {args.sub_beat}")
        self.args = args
        self.midi_object = Musa._from_input(file, quantize=args.quantize, absolute_timing=False)

    def tokenize_file(self) -> str:
        """Tokenizes the piece. The groups of 8 tokens are in order of time."""
        midi = self.midi_object
        written = self._in_c("octuple", self.args.sub_beat)
        if written is not None:
            return " ".join(self.args.prev_tokens.split() + ([written[:-1]] if written else []))
        unit = self._ticks(self.args.sub_beat)
        tokens = self.args.prev_tokens.split()
        for note in midi.notes:
            if self.args.num_programs is not None and note.instrument_prog not in self.args.num_programs:
                continue
            bar = midi.bars[note.bar_idx]
            tokens += [
                f"BAR={note.bar_idx}",
                f"POSITION={round((note.start_ticks - bar.start_ticks) / unit)}",
                f"INST={DRUMS if note.is_drum else note.instrument_prog}",
                f"PITCH={note.pitch}",
                f"DURATION={max(round((note.end_ticks - note.start_ticks) / unit), 1)}",
                f"VELOCITY={note.velocity}",
                f"TIME_SIG={bar.time_sig.time_sig}",
                f"TEMPO={round(note.bpm)}",
            ]
        return " ".join(tokens)

    @classmethod
    def split_tokens_by_note(cls, tokens: Union[str, List[str]]) -> List[Dict[str, str]]:
        """The 8 values of each note. The last one is ignored if it is not complete."""
        if isinstance(tokens, str):
            tokens = tokens.split()
        starts = [i for i, token in enumerate(tokens) if token.startswith("BAR=")]
        groups = [dict(token.split("=", 1) for token in tokens[i:i + 8]) for i in starts]
        return [group for group in groups if len(group) == 8]

    @classmethod
    def tokens_to_musa(
        cls,
        tokens: Union[str, List[str]],
        sub_beat: str = "SIXTY_FOUR",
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
            Empty bars, which are not in the tokens, have the time signature of
            the previous bar.
        """
        unit = NoteLengths[sub_beat].ticks(resolution)
        score = ScoreData(resolution=resolution)
        tracks = {}  # one per instrument
        bar_idx, bar_start, bar_ticks = 0, 0, 4 * resolution
        for note in cls.split_tokens_by_note(tokens):
            if int(note["BAR"]) != bar_idx or not score.time_signatures:
                bar_start += (int(note["BAR"]) - bar_idx) * bar_ticks
                bar_idx = int(note["BAR"])
                sig = TimeSignature(note["TIME_SIG"])
                bar_ticks = round(4 * resolution * sig.num / sig.denom)
                score.time_signatures.append((bar_start, sig.num, sig.denom))
            start = bar_start + int(note["POSITION"]) * unit
            if not score.tempos or score.tempos[-1][1] != float(note["TEMPO"]):
                # the first tempo is also the one of the silence before it
                score.tempos.append((start if score.tempos else 0, float(note["TEMPO"])))
            inst = int(note["INST"])
            track = tracks.setdefault(
                inst, TrackData(program=0 if inst == DRUMS else inst, is_drum=inst == DRUMS)
            )
            end = start + int(note["DURATION"]) * unit
            track.notes.append(NoteEvent(start, end, int(note["PITCH"]), int(note["VELOCITY"])))
        score.tracks = list(tracks.values())
        return Musa.from_score(score)

    @classmethod
    def get_tokens_analytics(cls, tokens: str) -> Dict[str, int]:
        """The same analytics as the other tokenizers, for one piece."""
        notes = cls.split_tokens_by_note(tokens)
        return {
            "total_pieces": 1,
            "total_tokens": len(tokens.split()),
            "unique_tokens": len(set(tokens.split())),
            "total_notes": len(notes),
            "unique_notes": len({n["PITCH"] for n in notes}),
            "total_bars": len({n["BAR"] for n in notes}),
            "total_instruments": len({n["INST"] for n in notes}),
        }
