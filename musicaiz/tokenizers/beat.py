from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, TextIO, Tuple, Union

from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.loaders import Musa
from musicaiz.rhythm import TimeSignature, TimingConsts
from musicaiz.tokenizers import EncodeBase, TokenizerArguments


# the steps of each beat, which is a quarter note
STEPS = 4
ONSET, SUSTAIN = 1, 2
DRUMS = 128


@dataclass
class BeatTokenizerArguments(TokenizerArguments):
    """
    prev_tokens: str
        tokens to add at the start of the piece (for conditioning...).

    num_programs: Optional[List[int]]
        the programs to tokenize. If None, all of them.

    quantize: bool
        if we want to quantize the symbolic music data before tokenizing. The tokens are always in a grid of 16th notes.
    """

    prev_tokens: str = ""
    num_programs: Optional[List[int]] = None
    quantize: bool = False


class BeatTokenizer(EncodeBase):
    """
    This class presents methods to compute the BEAT encoding, which writes a piano roll beat by beat:

    *Qian, L., et al. (2026). BEAT: Tokenizing and Generating Symbolic Music by Uniform Temporal Steps.
    ICML 2026. arXiv preprint arXiv:2604.19532.*

    Each bar has, for each instrument, all its beats:

        BAR [TIME_SIG] [TEMPO] INS BEAT (PIT PAT VEL) (PIT PAT VEL) BEAT REST ... INS BEAT ...

        - BEAT is a quarter note, with 4 steps. REST if nothing sounds in it.
        - PIT, the highest pitch, and then how many semitones lower the next one is.
        - PAT, from 1 to 80, what the pitch does in the 4 steps, as a number in base 3: 0 is
          silence, 1 is the start of a note and 2 a note that goes on.
        - VEL, the mean velocity of the pitch in the beat.
        - TIME_SIG and TEMPO, only in the first bar and in the ones where they change.

    The instruments are in order of program, and the drums, which are INS=128, are the last ones. This is the
    encoding for several instruments of the paper (Algorithm 2), without grouping the programs in
    families. If a bar does not have a whole number of quarters, its last beat is shorter. The tracks
    with the same program are written as only one.

    Attributes
    ----------
    file: Union[str, TextIO, Path, Musa]
    """

    def __init__(
        self,
        file: Union[str, TextIO, Path],
        args: BeatTokenizerArguments = None
    ):
        if args is None:
            raise ValueError("No `BeatTokenizerArguments` passed.")
        self.args = args
        self.midi_object = Musa._from_input(file, quantize=args.quantize, absolute_timing=False)

    def tokenize_file(self) -> str:
        """Tokenizes the piece."""
        tokens = self.args.prev_tokens.split()
        written = self._in_c("beat")
        if written is not None:
            return " ".join(tokens + ([written[:-1]] if written else []))

        bars = self.midi_object.bars
        unit = (self.midi_object.resolution or TimingConsts.RESOLUTION.value) / STEPS
        firsts = [0]  # the first step of each bar
        for bar in bars:
            firsts.append(firsts[-1] + max(round((bar.end_ticks - bar.start_ticks) / unit), 1))
        bar_starts = [bar.start_ticks for bar in bars]

        def step(tick: int, bar: int) -> int:
            return firsts[bar] + round((tick - bar_starts[bar]) / unit)

        instruments: Dict[int, List[Tuple[int, int, int, int]]] = {}
        for note in self.midi_object.notes:
            if self.args.num_programs is not None and note.instrument_prog not in self.args.num_programs:
                continue
            start = min(step(note.start_ticks, note.bar_idx), firsts[-1] - 1)
            end = step(note.end_ticks, max(bisect_right(bar_starts, note.end_ticks) - 1, note.bar_idx))
            end = min(max(end, start + 1), firsts[-1])
            program = DRUMS if note.is_drum else note.instrument_prog
            instruments.setdefault(program, []).append((start, end, note.pitch, note.velocity))
        if not instruments:
            return " ".join(tokens)

        parts = [self._tokenize_part(p, instruments[p], firsts) for p in sorted(instruments)]
        time_sig = bpm = None
        for i, bar in enumerate(bars):
            tokens.append("BAR")
            if bar.time_sig.time_sig != time_sig:
                time_sig = bar.time_sig.time_sig
                tokens.append(f"TIME_SIG={time_sig}")
            if bar.bpm != bpm:
                bpm = bar.bpm
                tokens.append(f"TEMPO={round(bpm)}")
            for part in parts:
                tokens += part[i]
        return " ".join(tokens)

    @staticmethod
    def _tokenize_part(program: int, notes: List[Tuple[int, int, int, int]], firsts: List[int]) -> List[List[str]]:
        """The tokens of an instrument in each bar."""
        part, active, i = [], [], 0
        for first, end in zip(firsts, firsts[1:]):
            tokens = [f"INS={program}"]
            for beat in range(first, end, STEPS):
                stop = min(beat + STEPS, end)
                while i < len(notes) and notes[i][0] < stop:
                    active.append(notes[i])
                    i += 1
                tokens.append("BEAT")
                if not active:
                    tokens.append("REST")
                    continue
                states: Dict[int, list] = {}  # for each pitch, the state and the velocity of the steps
                for start, note_end, pitch, velocity in active:
                    cells = states.setdefault(pitch, [(0, 0)] * STEPS)
                    for t in range(max(start, beat), min(note_end, stop)):
                        if t == start:
                            cells[t - beat] = (ONSET, velocity)
                        elif cells[t - beat][0] != ONSET:
                            cells[t - beat] = (SUSTAIN, velocity)
                active = [note for note in active if note[1] > stop]
                previous = None
                for pitch in sorted(states, reverse=True):
                    pattern = 0
                    for state, _ in states[pitch]:
                        pattern = 3 * pattern + state
                    velocities = [velocity for state, velocity in states[pitch] if state]
                    tokens += [
                        f"PIT={pitch if previous is None else previous - pitch}",
                        f"PAT={pattern}",
                        f"VEL={round(sum(velocities) / len(velocities))}",
                    ]
                    previous = pitch
            part.append(tokens)
        return part

    @classmethod
    def tokens_to_musa(
        cls,
        tokens: Union[str, List[str]],
        resolution: int = TimingConsts.RESOLUTION.value,
    ) -> Musa:
        """Converts a valid tokens sequence in a Musa object.

        Parameters
        ----------

        tokens: Union[str, List[str]]

        resolution: int
            Ticks per quarter note of the Musa object.

        Returns
        -------

        Musa
            The pitches and the patterns that are not valid are ignored, as in the paper.
        """
        if isinstance(tokens, str):
            tokens = tokens.split()
        unit = resolution / STEPS
        score = ScoreData(resolution=resolution)
        tracks: Dict[int, TrackData] = {}
        sounding: Dict[Tuple[int, int], Tuple[NoteEvent, int]] = {}  # the last note of a pitch, and its last step
        bar_ticks, bar_steps = 4 * resolution, 4 * STEPS
        bar_start = bar_first = None
        program = pitch = pattern = 0
        beat = -1
        for token in tokens:
            key, _, value = token.partition("=")
            if key == "BAR":
                if bar_start is None:
                    bar_start = bar_first = 0
                else:
                    bar_start, bar_first = bar_start + bar_ticks, bar_first + bar_steps
                beat = -1
            elif bar_start is None:
                continue  # conditioning tokens
            elif key == "TIME_SIG":
                sig = TimeSignature(value)
                bar_ticks = round(4 * resolution * sig.num / sig.denom)
                bar_steps = max(round(bar_ticks / unit), 1)
                score.time_signatures.append((bar_start, sig.num, sig.denom))
            elif key == "TEMPO":
                score.tempos.append((bar_start, float(value)))
            elif key == "INS":
                program, beat = int(value), -1
            elif key == "BEAT":
                beat, pitch = beat + 1, None
            elif key == "PIT":
                pitch = int(value) if pitch is None else pitch - int(value)
            elif key == "PAT":
                pattern = int(value)
            elif key == "VEL" and pitch is not None and beat >= 0 and 0 <= pitch < 128 and 0 < pattern < 3 ** STEPS:
                for i in range(STEPS):
                    state = pattern // 3 ** (STEPS - 1 - i) % 3
                    step = beat * STEPS + i
                    if not state or step >= bar_steps:
                        continue
                    note, last = sounding.get((program, pitch), (None, None))
                    if state == ONSET or note is None or last != bar_first + step - 1:
                        note = NoteEvent(bar_start + round(step * unit), 0, pitch, int(value))
                        track = tracks.setdefault(program, TrackData(program=program % DRUMS, is_drum=program == DRUMS))
                        track.notes.append(note)
                    note.end = max(bar_start + round((step + 1) * unit), note.start + 1)
                    sounding[program, pitch] = note, bar_first + step
        score.tracks = list(tracks.values())
        return Musa.from_score(score)

    @classmethod
    def get_tokens_analytics(cls, tokens: str) -> Dict[str, int]:
        """The analytics of one piece."""
        notes = cls.tokens_to_musa(tokens).notes
        tokens = tokens.split()
        return {
            "total_pieces": 1,
            "total_tokens": len(tokens),
            "unique_tokens": len(set(tokens)),
            "total_notes": len(notes),
            "unique_notes": len({n.pitch for n in notes}),
            "total_bars": tokens.count("BAR"),
            "total_instruments": len({t for t in tokens if t.startswith("INS=")}),
        }
