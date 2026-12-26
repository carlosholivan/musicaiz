"""Converters from and to the objects of other symbolic music libraries.

None of the libraries is needed to import this module: each function imports
its own one. All of them go through :class:`~musicaiz.io.ScoreData`.
"""

from __future__ import annotations

import io
import math
import warnings
from bisect import bisect_right
from fractions import Fraction
from importlib import import_module
from typing import TYPE_CHECKING, Any, Iterable, List, Optional

from musicaiz.io import GraceNote, NoteEvent, ScoreData, TrackData, dump_midi
from musicaiz.io.musicxml import DEFAULT_VELOCITY
from musicaiz.io.score_data import SUSTAIN, spell

if TYPE_CHECKING:
    from musicaiz.loaders import Musa


class LossyConversionWarning(UserWarning):
    """The source has data that musicaiz does not store, such as the pedals."""


def _import(package: str):
    try:
        return import_module(package)
    except ImportError as error:
        if (error.name or "").split(".")[0] != package:
            raise  # it is installed, but one of its own dependencies fails
        raise ImportError(f"This converter needs {package}: pip install {package}") from error


def _warn_lost(library: str, lost: Iterable[str]) -> None:
    lost = sorted(set(lost))
    if lost:
        # the frame that called the public converter
        warnings.warn(f"musicaiz does not store these data of {library}: {', '.join(lost)}.",
                      LossyConversionWarning, stacklevel=3)


def _musa(score: ScoreData, kwargs) -> Musa:
    from musicaiz.loaders import Musa

    return Musa.from_score(_tidy(score), **kwargs)


def _score(musa: Musa) -> ScoreData:
    return _tidy(musa.to_score())


def _tidy(score: ScoreData) -> ScoreData:
    # files with several tracks may repeat every change in each one
    score.time_signatures = score.meters()
    keys = {tick: (tick, fifths, mode) for tick, fifths, mode in score.key_signatures if abs(fifths) <= 7}
    score.key_signatures = [keys[tick] for tick in sorted(keys)]
    for track in score.tracks:
        track.notes.sort(key=lambda n: (n.start, n.pitch))
    return score


def _event(start: int, end: int, pitch: int, velocity: Optional[int], spelling=None) -> NoteEvent:
    velocity = DEFAULT_VELOCITY if velocity is None else int(velocity)
    return NoteEvent(int(start), max(int(end), int(start) + 1), int(pitch), velocity, spelling)


def _set_bar_lines(score: ScoreData, lines: List[int]) -> None:
    """Sets the bar lines (the final one too), completing a pickup bar with silence."""
    lines = sorted(set(lines))
    if len(lines) < 2 or lines[0] != 0:
        return
    _, num, den = score.meters()[0]
    pickup = max(0, round(num * 4 * score.resolution / den) - lines[1])
    if pickup:
        for track in score.tracks:
            for note in track.notes:
                note.start += pickup
                note.end += pickup
            track.move(lambda tick: tick + pickup)
        for name in ("tempos", "time_signatures", "key_signatures", "lyrics", "markers"):
            # what is written at the start also applies to the silence
            setattr(score, name, [(t + pickup if t else 0, *rest) for t, *rest in getattr(score, name)])
    score.bar_lines = [0] + [line + pickup for line in lines[1:]]
    score.pickup = pickup


# ---------------------------------------------------------------- symusic
def from_symusic(score: Any, **kwargs) -> Musa:
    """Builds a ``Musa`` object from a ``symusic.Score`` with any time unit.

    ``kwargs`` are the arguments of :func:`~musicaiz.loaders.Musa`. The pedals of symusic
    become control changes, if the track does not have the ones that they come from.
    """
    return _musa(_read_symusic(score), kwargs)


def _read_symusic(score: Any) -> ScoreData:
    score = score.to("tick")
    tracks, lyrics = [], []
    for t in score.tracks:
        words = [(x.time, x.text) for x in t.lyrics]
        if words and not len(t.notes) and not len(t.controls) and not len(t.pitch_bends):  # only a track of lyrics
            lyrics += words
            continue
        controls = [(c.time, c.number, c.value) for c in t.controls]
        if not any(number == SUSTAIN for _, number, _ in controls):
            for pedal in t.pedals:
                controls += [(pedal.time, SUSTAIN, 127), (pedal.time + pedal.duration, SUSTAIN, 0)]
            controls.sort(key=lambda c: c[0])
        tracks.append(TrackData(
            t.name, t.program, t.is_drum, [_event(n.time, n.end, n.pitch, n.velocity) for n in t.notes],
            controls, [(b.time, b.value) for b in t.pitch_bends], words,
        ))
    return ScoreData(
        resolution=score.tpq,
        tracks=tracks,
        tempos=[(t.time, t.qpm) for t in score.tempos],
        time_signatures=[(t.time, t.numerator, t.denominator) for t in score.time_signatures],
        key_signatures=[(k.time, k.key, "minor" if k.tonality else "major") for k in score.key_signatures],
        lyrics=lyrics,
        markers=[(m.time, m.text) for m in score.markers],
    )


def to_symusic(musa: Musa) -> Any:
    """Converts a ``Musa`` object into a ``symusic.Score`` in ticks."""
    symusic = _import("symusic")
    score = _score(musa)
    result = symusic.Score(score.resolution)
    for tick, bpm in score.tempos:
        result.tempos.append(symusic.Tempo(tick, bpm))
    for tick, num, den in score.time_signatures:
        result.time_signatures.append(symusic.TimeSignature(tick, num, den))
    for tick, fifths, mode in score.key_signatures:
        result.key_signatures.append(symusic.KeySignature(tick, fifths, int(mode == "minor")))
    for t in score.tracks:
        track = symusic.Track(t.name, t.program, t.is_drum)
        for n in t.notes:
            track.notes.append(symusic.Note(n.start, n.end - n.start, n.pitch, n.velocity))
        for tick, number, value in t.controls:
            track.controls.append(symusic.ControlChange(tick, number, value))
        for start, end in t.pedals:
            track.pedals.append(symusic.Pedal(start, end - start))
        for tick, value in t.pitch_bends:
            track.pitch_bends.append(symusic.PitchBend(tick, value))
        for tick, text in t.lyrics:
            track.lyrics.append(symusic.TextMeta(tick, text))
        result.tracks.append(track)
    if score.lyrics:
        track = symusic.Track()
        for tick, text in score.lyrics:
            track.lyrics.append(symusic.TextMeta(tick, text))
        result.tracks.append(track)
    for tick, text in score.markers:
        result.markers.append(symusic.TextMeta(tick, text))
    return result


# ---------------------------------------------------------------- miditok
def from_miditok(tokens: Any, tokenizer: Any, programs: Any = None, **kwargs) -> Musa:
    """Builds a ``Musa`` object from the tokens of a ``miditok`` tokenizer.

    Parameters
    ----------

    tokens
        Anything that ``tokenizer.decode`` accepts, such as a ``TokSequence`` or a list of ids.

    tokenizer
        The tokenizer that made the tokens.

    programs
        The (program, is_drum) of each track, for tokenizers that do not store them.

    kwargs
        The arguments of :func:`~musicaiz.loaders.Musa`.
    """
    return _musa(_read_symusic(tokenizer.decode(tokens, programs)), kwargs)


def to_miditok(musa: Musa, tokenizer: Any, **kwargs) -> Any:
    """Encodes a ``Musa`` object with a ``miditok`` tokenizer, configured or trained.

    ``kwargs`` are the arguments of ``tokenizer.encode``. Returns what the
    tokenizer does: a ``TokSequence``, or a list with one of them per track.
    """
    return tokenizer.encode(to_symusic(musa), **kwargs)


# ---------------------------------------------------------------- muspy
def from_muspy(music: Any, **kwargs) -> Musa:
    """Builds a ``Musa`` object from a ``muspy.Music``.

    ``kwargs`` are the arguments of :func:`~musicaiz.loaders.Musa`. The annotations
    are not kept.
    """
    _warn_lost("muspy", ["annotations" for item in (music, *music.tracks) if item.annotations])
    score = ScoreData(
        resolution=music.resolution,
        tracks=[
            TrackData(t.name or "", t.program, t.is_drum, [
                # the chords are only used by some of the readers of muspy
                *(_event(n.time, n.end, n.pitch, n.velocity) for n in t.notes),
                *(_event(c.time, c.end, pitch, c.velocity) for c in t.chords for pitch in c.pitches),
            ], lyrics=[(x.time, x.lyric) for x in t.lyrics])
            for t in music.tracks
        ],
        tempos=[(t.time, t.qpm) for t in music.tempos],
        time_signatures=[(t.time, t.numerator, t.denominator) for t in music.time_signatures],
        lyrics=[(x.time, x.lyric) for x in music.lyrics],
    )
    for key in music.key_signatures:
        minor = key.mode == "minor"
        fifths = key.fifths
        if fifths is None and key.root is not None:
            # 5 flats to 6 sharps
            fifths = ((key.root + 3 * minor) * 7 + 5) % 12 - 5
        if fifths is not None:
            score.key_signatures.append((key.time, fifths, "minor" if minor else "major"))
    if music.barlines:
        lines = sorted(b.time for b in music.barlines)
        num, den = next(m[1:] for m in reversed(score.meters()) if m[0] <= lines[-1])
        _set_bar_lines(score, [*lines, max(score.end, lines[-1] + round(num * 4 * score.resolution / den))])
    return _musa(score, kwargs)


def to_muspy(musa: Musa) -> Any:
    """Converts a ``Musa`` object into a ``muspy.Music``."""
    muspy = _import("muspy")
    score = _score(musa)
    return muspy.Music(
        resolution=score.resolution,
        tempos=[muspy.Tempo(tick, bpm) for tick, bpm in score.tempos],
        key_signatures=[
            muspy.KeySignature(tick, root=(fifths * 7 + 9 * (mode == "minor")) % 12, mode=mode, fifths=fifths)
            for tick, fifths, mode in score.key_signatures
        ],
        time_signatures=[muspy.TimeSignature(tick, num, den) for tick, num, den in score.time_signatures],
        barlines=[muspy.Barline(start) for start, *_ in score.bars()],
        lyrics=[muspy.Lyric(tick, text) for tick, text in score.lyrics],
        tracks=[
            muspy.Track(t.program, t.is_drum, t.name, [
                muspy.Note(n.start, n.pitch, n.end - n.start, n.velocity) for n in t.notes
            ], lyrics=[muspy.Lyric(tick, text) for tick, text in t.lyrics])
            for t in score.tracks
        ],
    )


# ---------------------------------------------------------------- pretty_midi
def from_pretty_midi(midi: Any, **kwargs) -> Musa:
    """Builds a ``Musa`` object from a ``pretty_midi.PrettyMIDI``.

    ``kwargs`` are the arguments of :func:`~musicaiz.loaders.Musa`. The text events are not kept.
    """
    _warn_lost("pretty_midi", ["text_events"] if getattr(midi, "text_events", None) else [])

    def tick(time) -> int:
        return int(midi.time_to_tick(time))

    score = ScoreData(
        resolution=midi.resolution,
        tracks=[
            TrackData(i.name, i.program, i.is_drum, [
                _event(tick(n.start), tick(n.end), n.pitch, n.velocity) for n in i.notes
            ], [(tick(c.time), c.number, c.value) for c in i.control_changes], [(tick(b.time), b.pitch) for b in i.pitch_bends])
            for i in midi.instruments
        ],
        tempos=[(tick(time), bpm) for time, bpm in zip(*midi.get_tempo_changes())],
        time_signatures=[(tick(t.time), t.numerator, t.denominator) for t in midi.time_signature_changes],
        lyrics=[(tick(x.time), x.text) for x in midi.lyrics],
    )
    for key in midi.key_signature_changes:
        # 0 to 11 are the major keys from C, and 12 to 23 the minor ones
        minor = key.key_number >= 12
        fifths = ((key.key_number + 3 * minor) * 7 + 5) % 12 - 5
        score.key_signatures.append((tick(key.time), fifths, "minor" if minor else "major"))
    return _musa(score, kwargs)


def to_pretty_midi(musa: Musa) -> Any:
    """Converts a ``Musa`` object into a ``pretty_midi.PrettyMIDI``."""
    pretty_midi = _import("pretty_midi")
    score = _score(musa)
    # pretty_midi keeps the tempo changes private, so they go through a file without notes
    # and a file stores whole microseconds per quarter
    tempos = [(tick, 60_000_000 / round(60_000_000 / bpm)) for tick, bpm in score.tempos]
    header = ScoreData(score.resolution, [], tempos, score.time_signatures, score.key_signatures)
    result = pretty_midi.PrettyMIDI(io.BytesIO(dump_midi(header)))

    def seconds(events) -> list:
        return header.tempo_map.to_sec([event[0] for event in events]).tolist()

    lyrics = sorted(score.lyrics + [x for t in score.tracks for x in t.lyrics], key=lambda x: x[0])
    result.lyrics = [pretty_midi.Lyric(text, time) for (_, text), time in zip(lyrics, seconds(lyrics))]
    for t in score.tracks:
        instrument = pretty_midi.Instrument(t.program, t.is_drum, t.name)
        # much faster than calling tick_to_time for each note
        starts = header.tempo_map.to_sec([n.start for n in t.notes]).tolist()
        ends = header.tempo_map.to_sec([n.end for n in t.notes]).tolist()
        instrument.notes = [
            pretty_midi.Note(n.velocity, n.pitch, start, end) for n, start, end in zip(t.notes, starts, ends)
        ]
        instrument.control_changes = [
            pretty_midi.ControlChange(number, value, time)
            for (_, number, value), time in zip(t.controls, seconds(t.controls))
        ]
        instrument.pitch_bends = [
            pretty_midi.PitchBend(value, time) for (_, value), time in zip(t.pitch_bends, seconds(t.pitch_bends))
        ]
        result.instruments.append(instrument)
    return result


# ---------------------------------------------------------------- music21
_MUSIC21_RESOLUTION = 480
_UNPITCHED = 38  # snare drum


def from_music21(stream: Any, **kwargs) -> Musa:
    """Builds a ``Musa`` object from a ``music21`` stream: a score, a part or a measure.

    ``kwargs`` are the arguments of :func:`~musicaiz.loaders.Musa`. Pitches are the sounding
    ones and tied notes are joined. As in :func:`~musicaiz.loaders.load`, the staves of a
    keyboard are one instrument, a pickup bar is completed with silence and the
    repeats are not unfolded: call ``expandRepeats`` before if you need it. The
    lyrics and marks of expression are not kept.
    """
    music21 = _import("music21")
    if isinstance(stream, music21.stream.Opus):
        raise ValueError("This stream has several scores. Convert each one of stream.scores.")
    source = stream.toSoundingPitch()
    parts = list(source.parts) if isinstance(source, music21.stream.Score) else []
    parts = parts or [source]
    flat = [part.flatten() for part in parts]
    # chord symbols are chords too, but they do not sound
    notes = [[n for n in f.notes if not isinstance(n, music21.harmony.Harmony)] for f in flat]
    # tuplets have fractions, and this keeps them exact when it is possible
    resolution = _MUSIC21_RESOLUTION
    for denominator in {Fraction(x).denominator for part in notes for n in part for x in (n.offset, n.quarterLength)}:
        candidate = math.lcm(resolution, denominator)
        if candidate <= 30720:
            resolution = candidate

    def tick(quarters) -> int:
        return round(quarters * resolution)

    staves = {}  # the staves of a keyboard share their track
    for group in source.getElementsByClass(music21.layout.StaffGroup):
        members = list(group.getSpannedElements())
        if all(isinstance(part, music21.stream.PartStaff) for part in members):
            staves.update((id(part), id(group)) for part in members)

    score = ScoreData(resolution)
    tracks = {}
    lost = set()
    for i, (part, elements) in enumerate(zip(parts, notes)):
        key = staves.get(id(part), i)
        if key not in tracks:
            instrument = part.getInstrument()
            name = getattr(part, "partName", None) or instrument.partName or ""
            tracks[key] = TrackData(name, instrument.midiProgram or 0, instrument.midiChannel == 9)
            score.tracks.append(tracks[key])
        tied = {}
        for element in elements:
            if element.lyrics:
                lost.add("lyrics")
            if not element.quarterLength:
                for i, (pitch, velocity, _) in enumerate(_music21_members(music21, element)):
                    if pitch is not None and pitch.alter == int(pitch.alter):
                        tracks[key].grace_notes.append(GraceNote(
                            tick(element.offset), pitch.midi, DEFAULT_VELOCITY if velocity is None else int(velocity),
                            (pitch.step, int(pitch.alter), pitch.implicitOctave), element.duration.type,
                            bool(getattr(element.duration, "slash", False)), i > 0,
                        ))
                continue
            start, end = tick(element.offset), tick(element.offset + element.quarterLength)
            for pitch, velocity, tie in _music21_members(music21, element):
                number, spelling = _UNPITCHED, None
                if pitch is not None:
                    number, alter = pitch.midi, pitch.alter
                    if alter == int(alter):  # not a quarter tone
                        spelling = pitch.step, int(alter), pitch.implicitOctave
                if not 0 <= number <= 127:
                    continue
                note = tied.pop(number, None) if tie in ("stop", "continue") else None
                if note is not None and abs(note.end - start) <= 1:
                    note.end = end
                else:
                    note = _event(start, end, number, velocity, spelling)
                    tracks[key].notes.append(note)
                if tie in ("start", "continue"):
                    tied[number] = note
    _warn_lost("music21", lost)

    for mark in source.flatten().getElementsByClass(music21.tempo.MetronomeMark):
        bpm = mark.getQuarterBPM()
        if bpm:
            score.tempos.append((tick(mark.offset), float(bpm)))
    for meter in flat[0].getElementsByClass(music21.meter.TimeSignature):
        score.time_signatures.append((tick(meter.offset), meter.numerator, meter.denominator))
    for key in flat[0].getElementsByClass(music21.key.KeySignature):
        minor = getattr(key, "mode", None) == "minor"
        score.key_signatures.append((tick(key.offset), key.sharps, "minor" if minor else "major"))
    measures = max((list(part.getElementsByClass(music21.stream.Measure)) for part in parts), key=len)
    if measures:
        end = measures[-1].offset + measures[-1].quarterLength
        _set_bar_lines(score, [tick(m.offset) for m in measures] + [max(score.end, tick(end))])
    return _musa(score, kwargs)


def _music21_members(music21, element) -> list:
    """(pitch, velocity, tie) of a note, or of each note of a chord. Unpitched notes have no pitch."""
    members = element.notes if isinstance(element, music21.chord.ChordBase) else [element]
    result = []
    for n in members:
        velocity = n.volume.velocity if n.volume.velocity is not None else element.volume.velocity
        tie = n.tie or element.tie
        result.append((getattr(n, "pitch", None), velocity, tie.type if tie else None))
    return result


def to_music21(musa: Musa) -> Any:
    """Converts a ``Musa`` object into a ``music21.stream.Score``.

    Each instrument is a flat part with the exact times of its notes. Call
    ``makeMeasures`` or ``makeNotation`` on a part to get its bars.
    """
    music21 = _import("music21")
    score = _score(musa)
    keys = score.key_signatures or [(0, 0, "major")]
    key_ticks = [k[0] for k in keys]

    def quarters(tick: int) -> Fraction:
        return Fraction(int(tick), score.resolution)

    result = music21.stream.Score()
    for i, t in enumerate(score.tracks):
        part = music21.stream.Part()
        part.partName = t.name
        if t.is_drum:
            instrument = music21.instrument.UnpitchedPercussion()
            instrument.midiProgram, instrument.midiChannel = t.program, 9
        else:
            instrument = music21.instrument.instrumentFromMidiProgram(t.program)
            instrument.midiProgram = t.program
        instrument.partName = t.name
        part.insert(0, instrument)
        if i == 0:
            for tick, bpm in score.tempos:
                part.insert(quarters(tick), music21.tempo.MetronomeMark(number=bpm))
        for tick, num, den in score.time_signatures:
            part.insert(quarters(tick), music21.meter.TimeSignature(f"{num}/{den}"))
        for tick, fifths, mode in score.key_signatures:
            part.insert(quarters(tick), music21.key.KeySignature(fifths).asKey(mode))
        chords = {}
        for n in t.notes:
            chords.setdefault((n.start, n.end), []).append(n)
        for (start, end), events in chords.items():
            members = []
            for n in events:
                fifths, mode = keys[max(0, bisect_right(key_ticks, start) - 1)][1:]
                step, alter, octave = n.spelling or spell(n.pitch, fifths, mode)
                pitch = music21.pitch.Pitch(step=step, octave=octave)
                pitch.accidental = music21.pitch.Accidental(alter) if alter else None
                member = music21.note.Note(pitch)
                member.volume.velocity = n.velocity
                members.append(member)
            element = members[0] if len(members) == 1 else music21.chord.Chord(members)
            element.quarterLength = quarters(end - start)
            part.insert(quarters(start), element)
        result.insert(0, part)
    return result


# ---------------------------------------------------------------- any of them
_READERS = {
    "symusic": from_symusic,
    "muspy": from_muspy,
    "pretty_midi": from_pretty_midi,
    "music21": from_music21,
}


def find_reader(obj: Any):
    """The converter for an object of a supported library, or None."""
    for cls in type(obj).__mro__:
        reader = _READERS.get(cls.__module__.split(".")[0])
        if reader is not None:
            return reader
    return None
