from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, TextIO, Union

from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.loaders import Musa
from musicaiz.tokenizers import EncodeBase, TokenizerArguments


# the steps of the time and of the velocity of the paper
STEPS_PER_SECOND = 100
MAX_SHIFT = 100
MAX_DURATION = 200
VELOCITY_BINS = 32
DRUMS = 128


@dataclass
class AgogicTokenizerArguments(TokenizerArguments):
    """
    prev_tokens: str
        tokens to add at the start of the piece (for conditioning...).

    num_programs: Optional[List[int]]
        the programs to tokenize. If None, all of them.

    quantize: bool
        if we want to quantize the symbolic music data for tokenizing.
    """

    prev_tokens: str = ""
    num_programs: Optional[List[int]] = None
    quantize: bool = False


class AgogicTokenizer(EncodeBase):
    """
    This class presents methods to compute the Performance-timed Music Tokens (PMT) of Agogic:

    *Chen, J., et al. (2026). Agogic: Performance-Timed Music Tokens for LLM-Native
    Text-to-Symbolic-Music Generation. arXiv preprint arXiv:2608.03999.*

    The notes are in order of time, and the tokens of each one are:

        - TSHIFT, the time since the previous note, if they do not start together. TSHIFT=0 are
          10 ms and TSHIFT=99 is 1 second. Longer times have several ones.
        - TRACK and PROG, only when the instrument changes. The program of the drums is 128.
        - PITCH.
        - DUR, from 0 (10 ms) to 199 (2 seconds). Longer notes are cut.
        - VEL, from 0 to 31.

    The time is rounded from the start of the piece, so the errors do not add up. It does not
    have bars, tempo nor time signatures.

    Attributes
    ----------
    file: Union[str, TextIO, Path, Musa]
    """

    def __init__(
        self,
        file: Union[str, TextIO, Path],
        args: AgogicTokenizerArguments = None
    ):
        if args is None:
            raise ValueError("No `AgogicTokenizerArguments` passed.")
        self.args = args
        self.midi_object = Musa._from_input(file, quantize=args.quantize)

    def tokenize_file(self) -> str:
        """Tokenizes the piece."""
        tokens = self.args.prev_tokens.split()
        written = self._in_c("agogic")
        if written is not None:
            return " ".join(tokens + ([written[:-1]] if written else []))
        programs = self.args.num_programs
        notes = [n for n in self.midi_object.notes if programs is None or n.instrument_prog in programs]
        steps = [round(n.start_sec * STEPS_PER_SECOND) for n in notes]
        now, track = 0, None
        for i in sorted(range(len(notes)), key=lambda i: (steps[i], notes[i].instrument_idx or 0, notes[i].pitch)):
            note = notes[i]
            while now < steps[i]:
                shift = min(steps[i] - now, MAX_SHIFT)
                tokens.append(f"TSHIFT={shift - 1}")
                now += shift
            if (note.instrument_idx or 0) != track:
                track = note.instrument_idx or 0
                tokens += [f"TRACK={track}", f"PROG={DRUMS if note.is_drum else note.instrument_prog}"]
            duration = round((note.end_sec - note.start_sec) * STEPS_PER_SECOND)
            tokens += [
                f"PITCH={note.pitch}",
                f"DUR={min(max(duration, 1), MAX_DURATION) - 1}",
                f"VEL={note.velocity * VELOCITY_BINS // 128}",
            ]
        return " ".join(tokens)

    @classmethod
    def tokens_to_musa(
        cls,
        tokens: Union[str, List[str]],
        resolution: int = 500,
    ) -> Musa:
        """Converts a valid tokens sequence in a Musa object.

        Parameters
        ----------

        tokens: Union[str, List[str]]

        resolution: int
            Ticks per quarter note. The default one keeps the times without rounding them.

        Returns
        -------

        Musa
            In 4/4 and at 120 bpm, since the tokens have times and not beats.
        """
        if isinstance(tokens, str):
            tokens = tokens.split()
        ticks_step = 2 * resolution / STEPS_PER_SECOND
        tracks, index, program, step, note = {}, 0, 0, 0, None
        for token in tokens:
            key, _, value = token.partition("=")
            if key == "TSHIFT":
                step += int(value) + 1
            elif key == "TRACK":
                index = int(value)
            elif key == "PROG":
                program = int(value)
            elif key == "PITCH":
                track = tracks.setdefault(
                    (index, program), TrackData(program=program % DRUMS, is_drum=program == DRUMS)
                )
                start = round(step * ticks_step)
                note = NoteEvent(start, start + max(round(ticks_step), 1), int(value), 64)
                track.notes.append(note)
            elif key == "DUR" and note is not None:
                note.end = max(round((step + int(value) + 1) * ticks_step), note.start + 1)
            elif key == "VEL" and note is not None:
                # the center of the group
                note.velocity = int(value) * 128 // VELOCITY_BINS + 64 // VELOCITY_BINS
        return Musa.from_score(ScoreData(resolution=resolution, tracks=list(tracks.values()), tempos=[(0, 120.0)]))

    @classmethod
    def get_tokens_analytics(cls, tokens: str) -> Dict[str, int]:
        """The analytics of one piece. There are no bars."""
        tokens = tokens.split()
        notes = [t for t in tokens if t.startswith("PITCH=")]
        return {
            "total_pieces": 1,
            "total_tokens": len(tokens),
            "unique_tokens": len(set(tokens)),
            "total_notes": len(notes),
            "unique_notes": len(set(notes)),
            "total_instruments": len({t for t in tokens if t.startswith("TRACK=")}),
        }
