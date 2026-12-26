from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, TextIO, Union

from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.loaders import Musa
from musicaiz.tokenizers import EncodeBase, TokenizerArguments


# the steps of the time and of the velocity of the paper
STEPS_PER_SECOND = 100
MAX_TIME_SHIFT = 100
VELOCITY_BINS = 32


@dataclass
class MusicTransformerTokenizerArguments(TokenizerArguments):
    """
    prev_tokens: str
        tokens to add at the start of the piece (for conditioning...).

    num_programs: Optional[List[int]]
        the programs to tokenize. If None, all of them but the drums.

    velocity: bool
        if we want to add the velocity tokens. The velocities are grouped in 32 values.

    quantize: bool
        if we want to quantize the symbolic music data for tokenizing.
    """

    prev_tokens: str = ""
    num_programs: Optional[List[int]] = None
    velocity: bool = True
    quantize: bool = False


class MusicTransformerTokenizer(EncodeBase):
    """
    This class presents methods to compute the encoding of Music Transformer for
    piano performances, which is the one of Oore et al.:

    *Huang, C. Z. A., Vaswani, A., Uszkoreit, J., Shazeer, N., Simon, I., Hawthorne, C.,
    Dai, A. M., Hoffman, M. D., Dinculescu, M., & Eck, D. (2019).
    Music Transformer: Generating Music with Long-Term Structure. ICLR 2019.*

    *Oore, S., Simon, I., Dieleman, S., Eck, D., & Simonyan, K. (2020).
    This time with feeling: learning expressive musical performance.
    Neural Computing and Applications, 32(4), 955-967.*

    The tokens are the events of a performance, in seconds and not in bars:

        - NOTE_ON and NOTE_OFF, with the pitch.
        - TIME_SHIFT, from 1 to 100 steps of 10 ms. Longer times have several ones.
        - VELOCITY, from 0 to 31, before the notes that change it.

    It does not have instruments, tempo nor time signatures: all the tracks are
    written as a single one. The pedal is not taken into account.

    Attributes
    ----------
    file: Union[str, TextIO, Path, Musa]
    """

    def __init__(
        self,
        file: Union[str, TextIO, Path],
        args: MusicTransformerTokenizerArguments = None
    ):
        if args is None:
            raise ValueError("No `MusicTransformerTokenizerArguments` passed.")
        self.args = args
        self.midi_object = Musa._from_input(file, quantize=args.quantize)

    def tokenize_file(self) -> str:
        """Tokenizes the piece."""
        written = self._in_c("music_transformer", options=[self.args.velocity])
        if written is not None:
            return " ".join(self.args.prev_tokens.split() + ([written[:-1]] if written else []))
        events = []
        for note in self.midi_object.notes:
            programs = self.args.num_programs
            if note.is_drum or (programs is not None and note.instrument_prog not in programs):
                continue
            start = round(note.start_sec * STEPS_PER_SECOND)
            end = max(round(note.end_sec * STEPS_PER_SECOND), start + 1)
            events.append((start, 1, note.pitch, note.velocity * VELOCITY_BINS // 128))
            events.append((end, 0, note.pitch, 0))

        tokens = self.args.prev_tokens.split()
        now, velocity = 0, None
        # in each step, the notes that end go before the ones that start
        for step, is_on, pitch, note_velocity in sorted(events):
            while now < step:
                shift = min(step - now, MAX_TIME_SHIFT)
                tokens.append(f"TIME_SHIFT={shift}")
                now += shift
            if is_on and self.args.velocity and note_velocity != velocity:
                velocity = note_velocity
                tokens.append(f"VELOCITY={velocity}")
            tokens.append(f"NOTE_{'ON' if is_on else 'OFF'}={pitch}")
        return " ".join(tokens)

    @classmethod
    def tokens_to_musa(
        cls,
        tokens: Union[str, List[str]],
        program: int = 0,
        resolution: int = 500,
    ) -> Musa:
        """Converts a valid tokens sequence in a Musa object.

        Parameters
        ----------

        tokens: Union[str, List[str]]

        program: int
            The instrument of the notes. By default, a piano.

        resolution: int
            Ticks per quarter note. The default one keeps the times without rounding them.

        Returns
        -------

        Musa
            In 4/4 and at 120 bpm, since the tokens have times and not beats. The notes
            that do not end last until the end of the piece.
        """
        if isinstance(tokens, str):
            tokens = tokens.split()
        # at 120 bpm there are 2 quarters per second
        ticks_step = 2 * resolution / STEPS_PER_SECOND
        track, sounding = TrackData(program=program), {}
        step, velocity = 0, 127
        for token in tokens:
            key, _, value = token.partition("=")
            if key == "TIME_SHIFT":
                step += int(value)
            elif key == "VELOCITY":
                # the center of the group
                velocity = int(value) * 128 // VELOCITY_BINS + 64 // VELOCITY_BINS
            elif key == "NOTE_ON":
                note = NoteEvent(round(step * ticks_step), 0, int(value), velocity)
                sounding.setdefault(note.pitch, []).append(note)
                track.notes.append(note)
            elif key == "NOTE_OFF" and sounding.get(int(value)):
                sounding[int(value)].pop(0).end = round(step * ticks_step)
        for note in track.notes:
            note.end = max(note.end or round(step * ticks_step), note.start + 1)
        return Musa.from_score(ScoreData(resolution=resolution, tracks=[track], tempos=[(0, 120.0)]))

    @classmethod
    def get_tokens_analytics(cls, tokens: str) -> Dict[str, int]:
        """The analytics of one piece. There are no bars nor instruments."""
        notes = [t for t in tokens.split() if t.startswith("NOTE_ON=")]
        return {
            "total_pieces": 1,
            "total_tokens": len(tokens.split()),
            "unique_tokens": len(set(tokens.split())),
            "total_notes": len(notes),
            "unique_notes": len(set(notes)),
        }
