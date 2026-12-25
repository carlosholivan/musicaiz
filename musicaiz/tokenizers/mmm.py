
from typing import Optional, List, Dict, Union, TextIO
from pathlib import Path
import logging
import random
from dataclasses import dataclass

from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.loaders import Musa
from musicaiz.structure import Instrument, Bar
from musicaiz.tokenizers import EncodeBase, TokenizerArguments
from musicaiz.rhythm import (
    TimingConsts,
    NoteLengths,
    TimeSignature,
)


# time units available to tokenize
VALID_TIME_UNITS = ["SIXTEENTH", "THIRTY_SECOND", "SIXTY_FOUR", "HUNDRED_TWENTY_EIGHT"]


logger = logging.getLogger("mmm-tokenizer")
logging.basicConfig(level=logging.INFO)


@dataclass
class MMMTokenizerArguments(TokenizerArguments):
    """
    prev_tokens: str
        if we want to add tokens after the `PIECE_START` token and before
        the 1st TRACK_START token (for conditioning...).

    windowing: bool
        if True, the method tokenizes each file by applying bars windowing.

    time_unit: str
        the note length in `VALID_TIME_UNITS` that one `TIME_DELTA` unit will be equal to.
        This allows to tokenize in a wide variety of note lengths for diverse purposes.
        Be careful when choosing this value because if there are notes which duration is
        lower than the chosen time_unit value, they won't be tokenized.

    num_programs: List[int]
        the number of programs to tokenize. If None, the method tokenizes all the tracks.

    shuffle_tracks: bool
        shuffles the order of tracks in each window (PIECE), with the `random` module.

    track_density: bool
        if True a token DENSITY is added at the beggining of each track.

    window_size: int
        the number of bars per track to tokenize.

    hop_length: int
        the number of bars to slice when tokenizing.
        If a MIDI file contains 5 bars and the window size is 4 and the hop length is 1,
        it'll be splitted in 2 PIECE tokens, one from bar 1 to 4 and the other on from
        bar 2 to 5 (somehow like audio FFT).

    time_sig: bool
        if we want to include the time signature. The one of the first bar is added to the
        piece-level, that is, before the first track starts. When it changes, the new one is
        added to every track after the `BAR_START` token.

    velocity: bool
        if we want to add the velocity token. Velocities ranges between 1 and 128 (ints).

    quantize: bool
        if we want to quantize the symbolic music data for tokenizing.

    tempo: bool
        if we want to include the tempo of the first bar at the piece-level.
    """

    prev_tokens: str = ""
    windowing: bool = True
    time_unit: str = "THIRTY_SECOND"
    num_programs: Optional[List[int]] = None
    shuffle_tracks: bool = False
    track_density: bool = False
    window_size: int = 4
    hop_length: int = 1
    time_sig: bool = True
    velocity: bool = False
    quantize: bool = False
    tempo: bool = True


class MMMTokenizer(EncodeBase):
    """
    This class presents methods to compute the Multi-Track Music Machine Encoding.

    Attributes
    ----------
    file: Optional[Union[str, TextIO, Path]] = None
    """

    def __init__(
        self,
        file: Optional[Union[str, TextIO, Path]] = None,
        args: MMMTokenizerArguments = None
    ):

        if args is None:
            raise ValueError("No `MMMTokenizerArguments` passed.")
        self.args = args

        # Convert file into a Musa object to be processed
        if file is not None:
            self.midi_object = Musa._from_input(
                file, quantize=self.args.quantize, absolute_timing=False
            )
        else:
            self.midi_object = Musa(file=None)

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
        # Do not tokenize the tracks that are not in num_programs
        # but if num_programs is None then tokenize all instruments
        instruments = [
            inst for inst in self.midi_object.instruments
            if self.args.num_programs is None or inst.program in self.args.num_programs
        ]
        total_bars = len(self.midi_object.bars)
        if not self.args.windowing:
            windows = [(0, total_bars)]
        else:
            # a PIECE for each window of bars. Pieces shorter than a window have one
            size = self.args.window_size
            windows = [
                (i, min(i + size, total_bars))
                for i in range(0, max(total_bars - size, 0) + 1, self.args.hop_length)
            ]

        all_tokens = ""
        for bar_start, bar_end in windows:
            tokens = "PIECE_START "
            if self.args.prev_tokens:
                tokens += self.args.prev_tokens.strip() + " "
            if bar_start < total_bars:
                bar = self.midi_object.bars[bar_start]
                if self.args.time_sig:
                    tokens += f"TIME_SIG={bar.time_sig.time_sig} "
                if self.args.tempo:
                    tokens += f"TEMPO={bar.bpm} "
            if self.args.shuffle_tracks:
                instruments = random.sample(instruments, len(instruments))
            all_tokens += self.tokenize_tracks(instruments, bar_start, bar_end, tokens) + "\n"
        return all_tokens

    def tokenize_tracks(
        self,
        instruments: List[Instrument],
        bar_start: int,
        bar_end: Optional[int] = None,
        tokens: Optional[str] = None,
    ) -> str:
        """
        This method tokenizes a Musa (MIDI) object.

        Parameters
        ----------

        instruments: List[Instrument]
            the list of instruments to tokenize.

        Returns
        -------

        tokens: str
            the list of tokens corresponding to all the windows.
        """
        if tokens is None:
            tokens = ""

        # loop in instruments
        for inst_idx, inst in enumerate(instruments):
            tokens += "TRACK_START "
            tokens += f"INST={inst.program} "
            if self.args.track_density:
                tokens += f"DENSITY={len(inst.notes)} "
            # loop in bars
            if bar_end is None:
                bar_end = len(self.midi_object.bars)
            bars = self.midi_object.bars[bar_start:bar_end]
            tokens = self.tokenize_track_bars(
                bar_start, bars, int(inst.program), tokens, self._instrument_idx(inst)
            )
            if inst_idx + 1 == len(instruments):
                tokens += "TRACK_END"
            else:
                tokens += "TRACK_END "
        return tokens

    def _instrument_idx(self, instrument: Instrument) -> Optional[int]:
        for i, inst in enumerate(self.midi_object.instruments):
            if inst is instrument:
                return i
        return None

    def tokenize_track_bars(
        self,
        bar_start_idx: int,
        bars: List[Bar],
        program: int,
        tokens: Optional[str] = None,
        instrument_idx: Optional[int] = None,
    ) -> str:
        """
        This method tokenizes a given list of musicaiz bar objects.

        Parameters
        ----------

        bars: List[Bar]

        tokens: str
            the number of bars per track to tokenize.

        instrument_idx: Optional[int]
            the index of the instrument, since several ones can have the same program.
            By default, the notes of every instrument with that program are tokenized.

        Returns
        -------

        tokens: str
            the tokens corresponding to the bars.
        """
        if tokens is None:
            tokens = ""

        # check valid time unit
        if self.args.time_unit not in VALID_TIME_UNITS:
            raise ValueError(f"Invalid time unit: {self.args.time_unit}")

        # objects built by hand may not have resolution
        resolution = self.midi_object.resolution or TimingConsts.RESOLUTION.value
        ticks_unit = NoteLengths[self.args.time_unit].ticks(resolution)

        def time_delta_token(start: int, end: int) -> str:
            # both ends are rounded, and not their distance, so the errors do not add up
            delta = round((end - bar_start) / ticks_unit) - round((start - bar_start) / ticks_unit)
            return f"TIME_DELTA={delta} " if delta != 0 else ""

        for b, bar in enumerate(bars, bar_start_idx):
            bar_start = bar.start_ticks
            bar_end = bar.end_ticks
            # sort notes by start_ticks
            notes = self.midi_object.get_notes_in_bars(b, b+1, int(program))
            if instrument_idx is not None:
                # objects built by hand may not have the index in their notes
                notes = [n for n in notes if n.instrument_idx in (None, instrument_idx)]

            tokens += "BAR_START "
            # the time signature of the first bar is written at the start of the piece
            if self.args.time_sig and b > bar_start_idx:
                previous = bars[b - bar_start_idx - 1]
                if str(bar.time_sig) != str(previous.time_sig):
                    tokens += f"TIME_SIG={bar.time_sig.time_sig} "
            if len(notes) == 0:
                tokens += time_delta_token(bar_start, bar_end)
                tokens += "BAR_END "
                continue
            else:
                all_note_starts = [note.start_ticks for note in notes]
                all_note_ends = [note.end_ticks for note in notes]
                tokens += time_delta_token(bar_start, notes[0].start_ticks)

            all_time_events = all_note_starts + all_note_ends
            num_notes = len(all_note_starts)
            i = 0
            event_idx, note_idx = 0, 0
            event_idxs, diffs = [0], []
            while True:
                # The 1st note event will always be the 1st note on
                note_idx = event_idx % num_notes
                if event_idx < num_notes:
                    tokens += f"NOTE_ON={notes[note_idx].pitch} "
                    if self.args.velocity:
                        tokens += f"VELOCITY={notes[note_idx].velocity} "
                else:
                    tokens += f"NOTE_OFF={notes[note_idx].pitch} "

                if len(event_idxs) == len(all_time_events):
                    break

                diffs = [event - all_time_events[event_idx] for event in all_time_events]
                try:
                    time_delta = min(diff for i, diff in enumerate(diffs) if diff >= 0 and i not in event_idxs)
                except:
                    break
                now = all_time_events[event_idx]
                tokens += time_delta_token(now, now + time_delta)

                list_indexes = [i for i, diff in enumerate(diffs) if diff == time_delta and i not in event_idxs]

                els_on = [el for el in list_indexes if el < num_notes]
                els_off = [el for el in list_indexes if el >= num_notes]
                if len(els_on) != 0 and len(els_off) != 0:
                    event_idx = min(els_off)
                elif len(els_on) == 0 and len(els_off) != 0:
                    event_idx = min(els_off)
                elif len(els_on) != 0 and len(els_off) == 0:
                    event_idx = min(els_on)
                i += 1
                event_idxs.append(event_idx)
            if max(all_note_ends) < bar_end:
                tokens += time_delta_token(max(all_note_ends), bar_end)
            tokens += "BAR_END "
        return tokens

    @staticmethod
    def _split_tokens(
        piece_tokens: List[str],
        token_start: str,
        token_end: str
    ) -> List[List[str]]:
        instr_tokens = []
        for idx, token in enumerate(piece_tokens):
            key = token.split("=")[0]
            if key == token_start:
                new_instr = []
                for tok in piece_tokens[idx:]:
                    if tok != token_end:
                        new_instr.append(tok)
                    else:
                        new_instr.append(tok)
                        break
                instr_tokens.append(new_instr)
        return instr_tokens

    @classmethod
    def split_tokens_by_track(cls, piece_tokens: List[str]) -> List[List[str]]:
        """Split tokens list by instrument"""
        instr_tokens = cls._split_tokens(piece_tokens, "TRACK_START", "TRACK_END")
        return instr_tokens

    @classmethod
    def split_tokens_by_bar(cls, instr_tokens: List[str]) -> List[List[str]]:
        """Split tokens list by bars"""
        bar_tokens = cls._split_tokens(instr_tokens, "BAR_START", "BAR_END")
        return bar_tokens

    @classmethod
    def tokens_to_musa(
        cls,
        tokens: Union[str, List[str]],
        absolute_timing: bool = True,
        time_unit: str = "THIRTY_SECOND",
        time_sig: str = TimingConsts.DEFAULT_TIME_SIGNATURE.value,
        resolution: int = TimingConsts.RESOLUTION.value,
    ) -> Musa:
        """Converts the tokens of a piece in a Musa object.

        Parameters
        ----------

        tokens: Union[str, List[str]]

        absolute_timing: bool
            If False, the ticks and seconds of the notes start at 0 in each bar.

        time_unit: str
            The one that the tokens were made with, since they do not state it. The
            default is the one of `MMMTokenizerArguments`.

        time_sig: str
            The time signature of the bars before the first `TIME_SIG` token.

        resolution: int
            Ticks per quarter note of the Musa object.
        """
        if isinstance(tokens, str):
            tokens = tokens.split()
        ticks_unit = NoteLengths[time_unit].ticks(resolution)

        score = ScoreData(resolution=resolution)
        piece_sig, sigs = time_sig, {}  # the time signature changes of the bars
        n_bars = 0
        tracks = []  # for each one, the notes of each bar
        for token in tokens:
            key, _, value = token.partition("=")
            if key == "TRACK_START":
                score.tracks.append(TrackData())
                tracks.append([])
            elif key == "INST":
                score.tracks[-1].program = int(value)
            elif key == "TEMPO" and not tracks:
                score.tempos = [(0, float(value))]
            elif key == "TIME_SIG":
                if not tracks:
                    piece_sig = value
                else:
                    sigs[max(len(tracks[-1]) - 1, 0)] = value
            elif key == "BAR_START":
                tracks[-1].append([])
                n_bars = max(n_bars, len(tracks[-1]))
                time, sounding, note = 0, {}, None
            elif not tracks or not tracks[-1]:
                continue  # conditioning tokens
            elif key == "TIME_DELTA":
                time += int(value)
            elif key == "NOTE_ON":
                note = NoteEvent(time, time, int(value), velocity=127)
                sounding.setdefault(note.pitch, []).append(note)
            elif key == "VELOCITY" and note is not None:
                note.velocity = int(value)
            elif key == "NOTE_OFF" and sounding.get(int(value)):
                ended = sounding[int(value)].pop(0)
                ended.end = time
                # notes shorter than the time unit are lost
                if ended.end > ended.start:
                    tracks[-1][-1].append(ended)

        score.bar_lines = [0]
        for bar in range(n_bars):
            sig = TimeSignature(sigs.get(bar, piece_sig if bar == 0 else sig.time_sig))
            start = score.bar_lines[-1]
            score.time_signatures.append((start, sig.num, sig.denom))
            score.bar_lines.append(start + round(4 * resolution * sig.num / sig.denom))
        for track, bars in zip(score.tracks, tracks):
            for start, notes in zip(score.bar_lines, bars):
                for note in notes:
                    note.start = start + round(note.start * ticks_unit)
                    note.end = start + round(note.end * ticks_unit)
                track.notes.extend(sorted(notes, key=lambda n: n.start))

        midi = Musa.from_score(score, general_midi=True)
        if not absolute_timing:
            midi.absolute_timing = False
            for note in midi.notes:
                bar = midi.bars[note.bar_idx]
                note.start_ticks -= bar.start_ticks
                note.end_ticks -= bar.start_ticks
                note.start_sec -= bar.start_sec
                note.end_sec -= bar.start_sec
        return midi

    @classmethod
    def get_pieces_tokens(cls, tokens: str):
        return cls._get_pieces_tokens(tokens, "PIECE_START")

    @classmethod
    def get_tokens_analytics(cls, tokens: str) -> Dict[str, int]:
        return cls._get_tokens_analytics(tokens, "NOTE_ON", "PIECE_START")
