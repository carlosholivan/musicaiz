from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, TextIO, Tuple, Union

from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.loaders import Musa
from musicaiz.tokenizers import EncodeBase, TokenizerArguments


# the limits and the numbers of the tokens of the paper (Definition C.1)
STEPS_PER_SECOND = 100
MAX_TIME = 10_000
MAX_DURATION = 1_000
DRUMS = 128
DURATION_ID = MAX_TIME
NOTE_ID = DURATION_ID + MAX_DURATION
REST_ID = NOTE_ID + 129 * 128
ANTICIPATED_ID = REST_ID + 1
SEPARATOR_ID = 55_025
AUTOREGRESSIVE_ID = 55_026


@dataclass
class AnticipationTokenizerArguments(TokenizerArguments):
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


class AnticipationTokenizer(EncodeBase):
    """
    This class presents methods to compute the arrival-time encoding of the
    Anticipatory Music Transformer:

    *Thickstun, J., Hall, D., Donahue, C., & Liang, P. (2024). Anticipatory Music Transformer.
    Transactions on Machine Learning Research. arXiv preprint arXiv:2306.08620.*

    Each note is a group of 3 tokens, in steps of 10 ms:

        - TIME, when it starts.
        - DUR, at most 10 seconds.
        - NOTE, with the instrument and the pitch: NOTE=0-60 is the C4 of a piano. The drums are 128.

    It does not have velocities, tempo nor time signatures. :meth:`to_ids` gives the numbers of the models
    that its authors published, such as ``stanford-crfm/music-medium-800k`` in Hugging Face.

    Attributes
    ----------
    file: Union[str, TextIO, Path, Musa]
    """

    def __init__(
        self,
        file: Union[str, TextIO, Path],
        args: AnticipationTokenizerArguments = None
    ):
        if args is None:
            raise ValueError("No `AnticipationTokenizerArguments` passed.")
        self.args = args
        self.midi_object = Musa._from_input(file, quantize=args.quantize)

    def tokenize_file(self) -> str:
        """Tokenizes the piece. The times are the ones of the whole piece."""
        tokens = self.args.prev_tokens.split()
        written = self._in_c("anticipation")
        if written is not None:
            return " ".join(tokens + ([written[:-1]] if written else []))
        programs = self.args.num_programs
        for note in self.midi_object.notes:
            if programs is not None and note.instrument_prog not in programs:
                continue
            duration = round((note.end_sec - note.start_sec) * STEPS_PER_SECOND)
            tokens += [
                f"TIME={round(note.start_sec * STEPS_PER_SECOND)}",
                f"DUR={min(duration, MAX_DURATION - 1)}",
                f"NOTE={DRUMS if note.is_drum else note.instrument_prog}-{note.pitch}",
            ]
        return " ".join(tokens)

    @staticmethod
    def _events(tokens: Union[str, List[str]]) -> List[Tuple[int, int, int, int]]:
        """The time, duration, instrument and pitch of each note. What is not complete is ignored."""
        if isinstance(tokens, str):
            tokens = tokens.split()
        events, time, duration = [], None, None
        for token in tokens:
            key, _, value = token.partition("=")
            if key == "TIME":
                time, duration = int(value), None
            elif key == "DUR":
                duration = int(value)
            elif key == "NOTE" and time is not None and duration is not None:
                events.append((time, duration, *map(int, value.split("-"))))
                time = None
        return events

    @classmethod
    def to_ids(cls, tokens: Union[str, List[str]], length: int = 1024) -> List[List[int]]:
        """
        The numbers that the published models read, in sequences of at most ``length``.

        Each one starts with the token of a generation without controls, and its times start at 0. The first
        one also has the event that separates two pieces. A new one starts after 100 seconds.
        """
        sequences, start = [], 0
        for time, duration, instrument, pitch in cls._events(tokens):
            if not sequences:
                sequences.append([AUTOREGRESSIVE_ID] + 3 * [SEPARATOR_ID])
                start = time
            elif len(sequences[-1]) + 3 > length or time - start >= MAX_TIME:
                sequences.append([AUTOREGRESSIVE_ID])
                start = time
            sequences[-1] += [time - start, DURATION_ID + duration, NOTE_ID + 128 * instrument + pitch]
        return sequences

    @classmethod
    def from_ids(cls, ids: Iterable[int], start: int = 0) -> str:
        """
        The tokens of one sequence of numbers, such as what a published model generates.

        ``start`` is the time of the start of the sequence, in steps of 10 ms. The control tokens, the
        rests and the groups that are not valid are ignored, and the anticipated notes go to their place.
        """
        ids = [i for i in ids if i <= SEPARATOR_ID]
        events = []
        for group in zip(ids[::3], ids[1::3], ids[2::3]):
            time, duration, note = (i - ANTICIPATED_ID if group[0] >= ANTICIPATED_ID else i for i in group)
            if 0 <= time < MAX_TIME and DURATION_ID <= duration < NOTE_ID <= note < REST_ID:
                events.append((time + start, duration - DURATION_ID, *divmod(note - NOTE_ID, 128)))
        events.sort(key=lambda e: e[0])
        return " ".join(f"TIME={t} DUR={d} NOTE={i}-{p}" for t, d, i, p in events)

    @classmethod
    def tokens_to_musa(
        cls,
        tokens: Union[str, List[str]],
        velocity: int = 80,
        resolution: int = 500,
    ) -> Musa:
        """Converts a valid tokens sequence in a Musa object.

        Parameters
        ----------

        tokens: Union[str, List[str]]

        velocity: int
            The one of every note, since the tokens do not have it.

        resolution: int
            Ticks per quarter note. The default one keeps the times without rounding them.

        Returns
        -------

        Musa
            In 4/4 and at 120 bpm, since the tokens have times and not beats.
        """
        ticks_step = 2 * resolution / STEPS_PER_SECOND
        tracks = {}
        for time, duration, instrument, pitch in cls._events(tokens):
            track = tracks.setdefault(instrument, TrackData(program=instrument % DRUMS, is_drum=instrument == DRUMS))
            start = round(time * ticks_step)
            end = max(round((time + duration) * ticks_step), start + 1)
            track.notes.append(NoteEvent(start, end, pitch, velocity))
        return Musa.from_score(ScoreData(resolution=resolution, tracks=list(tracks.values()), tempos=[(0, 120.0)]))

    @classmethod
    def get_tokens_analytics(cls, tokens: str) -> Dict[str, int]:
        """The analytics of one piece. There are no bars."""
        events = cls._events(tokens)
        return {
            "total_pieces": 1,
            "total_tokens": len(tokens.split()),
            "unique_tokens": len(set(tokens.split())),
            "total_notes": len(events),
            "unique_notes": len({pitch for *_, pitch in events}),
            "total_instruments": len({instrument for _, _, instrument, _ in events}),
        }
