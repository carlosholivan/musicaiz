"""ABC notation. The reader needs the optional ``symusic`` package."""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Tuple, Union

from .musicxml import DIVISIONS, _key_alter, _notatable, _split_staves, _split_voices, _staff_notes
from .score_data import NoteEvent, ScoreData, TrackData, spell

_MAJOR_KEYS = "Cb Gb Db Ab Eb Bb F C G D A E B F# C#".split()
_MINOR_KEYS = "Abm Ebm Bbm Fm Cm Gm Dm Am Em Bm F#m C#m G#m D#m A#m".split()
_BARS_PER_LINE = 4


def read_abc(file: Union[str, Path]) -> ScoreData:
    try:
        import symusic
    except ImportError as error:
        raise ImportError("Reading ABC files needs symusic: pip install musicaiz[abc]") from error
    text = Path(file).read_text(encoding="utf-8", errors="replace")
    # without this, the notes of a chord do not start at the same time
    text = re.sub(r"^(K:.*)$", r"\1\n%%MIDI chordattack 0", text, count=1, flags=re.MULTILINE)
    source = symusic.Score.from_abc(text)
    grid = source.tpq // 48 or 1

    def snap(tick: int) -> int:
        # abc2midi shortens every note a little and delays its start by a tick
        return round(tick / grid) * grid

    score = ScoreData(resolution=source.tpq)
    score.tempos = [(t.time, t.qpm) for t in source.tempos]
    score.time_signatures = [(t.time, t.numerator, t.denominator) for t in source.time_signatures]
    score.key_signatures = [
        (k.time, k.key, "minor" if k.tonality else "major") for k in source.key_signatures
    ]
    for t in source.tracks:
        notes = [
            NoteEvent(snap(n.time), max(snap(n.time + n.duration), snap(n.time) + 1), n.pitch, n.velocity)
            for n in t.notes
        ]
        score.tracks.append(TrackData(t.name, t.program, t.is_drum, sorted(notes, key=lambda n: n.start)))
    return score


def build_abc(score: ScoreData, title: str = "") -> str:
    """Writes a score in ABC notation.

    ABC voices can only have one rhythm, so the tracks with several ones are
    divided in as many voices as needed. The tempos are rounded to integers,
    the times to 32nd notes or 16th triplets, and the velocities are lost.
    """
    bars = score.bars()
    scale = DIVISIONS / score.resolution
    lines = [round(b[0] * scale) for b in bars] + [round(bars[-1][1] * scale)] if bars else [0]
    keys = sorted(score.key_signatures)
    if not keys or keys[0][0] > 0:
        keys.insert(0, (0, 0, "major"))
    tempos = [(0, 120.0)] + sorted(score.tempos)
    first_tempo = [bpm for tick, bpm in tempos if tick <= 0][-1]

    out = ["X:1", f"T:{_text(title) or 'Untitled'}"]
    if bars:
        out.append(f"M:{bars[0][2]}/{bars[0][3]}")
    out += ["L:1/8", f"Q:1/4={round(first_tempo)}"]

    voices, groups = [], []
    for track in score.tracks:
        notes, triplets, piano = _staff_notes(track, scale)
        names = []
        staves = _split_staves(notes, piano)
        piano = len(staves) > 1
        for staff in staves:
            split = [voice for i, voice in enumerate(_split_voices(staff)) if voice or i == 0]
            first = len(voices) + 1
            voices += [(track, voice, triplets) for voice in split]
            numbers = [str(first + i) for i in range(len(split))]
            names.append(f"({' '.join(numbers)})" if len(numbers) > 1 else numbers[0])
        groups.append(f"{{{' '.join(names)}}}" if piano else names[0])
    if voices:
        out.append(f"%%score {' '.join(groups)}")
    out.append(f"K:{_key_name(keys[0])}")

    previous_track, channels = None, {}
    for number, (track, notes, triplets) in enumerate(voices, start=1):
        mean = sum(n[2].pitch for n in notes) / len(notes) if notes else 72
        clef = "perc" if track.is_drum else "bass" if mean < 57 else "treble"
        name = f' name="{_text(track.name)}"' if track.name and track is not previous_track else ""
        previous_track = track
        out.append(f"V:{number} clef={clef}{name}")
        # the voices of the same instrument share a channel, since there are only 16
        channel = channels.setdefault(track.program, len(channels) % 15 + 1)
        out.append(f"%%MIDI channel {10 if track.is_drum else channel + (channel > 9)}")
        out.append(f"%%MIDI program {track.program}")
        # only the first voice has the tempos
        changes = [(round(t * scale), round(bpm)) for t, bpm in tempos if t > 0] if number == 1 else []
        measures = _write_voice(notes, bars, lines, keys, triplets, changes, track.program)
        for i in range(0, len(measures), _BARS_PER_LINE):
            last = i + _BARS_PER_LINE >= len(measures)
            line = " | ".join(measures[i:i + _BARS_PER_LINE]) + (" |]" if last else " |")
            out += [part.strip() for part in line.split("\n") if part.strip()]
    return "\n".join(out) + "\n"


def write_abc(score: ScoreData, file: Union[str, Path], title: str = "") -> None:
    Path(file).write_text(build_abc(score, title or Path(file).stem), encoding="utf-8")


def _text(text: str) -> str:
    """Text for a field, which is a single line."""
    return " ".join(text.replace('"', "'").replace("%", " ").split())


def _key_name(key: Tuple[int, int, str]) -> str:
    _, fifths, mode = key
    return (_MINOR_KEYS if mode == "minor" else _MAJOR_KEYS)[max(-7, min(fifths, 7)) + 7]


def _write_voice(notes, bars, lines, keys, triplets, tempos, program) -> List[str]:
    """The text of each measure of a voice. The notes are (start, end, note), in divisions."""
    measures = []
    cursor, active = 0, []
    previous_key, previous_meter = keys[0], bars[0][2:] if bars else None
    tempos = list(tempos)
    for (bar_start, _, *meter), low, high in zip(bars, lines, lines[1:]):
        out = []
        key = [k for k in keys if k[0] <= bar_start][-1]
        if measures and (key[1:] != previous_key[1:] or tuple(meter) != tuple(previous_meter)):
            # without an event here, abc2midi moves the change to the last note before it
            out.append(f"\n%%MIDI program {program}\n")
        if key[1:] != previous_key[1:]:
            out.append(f"[K:{_key_name(key)}]")
        if tuple(meter) != tuple(previous_meter):
            out.append(f"[M:{meter[0]}/{meter[1]}]")
        previous_key, previous_meter = key, meter

        while cursor < len(notes) and notes[cursor][0] < high:
            active.append(notes[cursor])
            cursor += 1
        active = [n for n in active if n[1] > low]
        beats = {t - low // DIVISIONS for t in triplets} if low % DIVISIONS == 0 else set()
        points = sorted({low, high} | {p for n in active for p in n[:2] if low < p < high})
        # position in the bar, duration and notes of everything that is written
        items = []
        for a, b in zip(points, points[1:]):
            chord = {n[2].pitch: n for n in active if n[0] <= a and n[1] >= b}
            position = a - low
            for duration in _notatable(a - low, b - low, beats):
                items.append((position, duration, chord))
                position += duration

        alters: Dict[Tuple[str, int], int] = {}
        open_beat = None
        for i, (position, duration, chord) in enumerate(items):
            while tempos and tempos[0][0] <= low + position:
                out.append(f"[Q:1/4={tempos.pop(0)[1]}]")
            beat = position // DIVISIONS
            in_triplet = beat in beats and duration < DIVISIONS
            if in_triplet and beat != open_beat:
                open_beat = beat
                size = sum(1 for p, d, _ in items if p // DIVISIONS == beat and d < DIVISIONS)
                out.append(f"(3:2:{size}")
            length = Fraction(duration, DIVISIONS // 2) * (Fraction(3, 2) if in_triplet else 1)
            out.append(_write_chord(chord, low + position + duration, key, alters, _length(length)))
        measures.append(" ".join(out))
    return measures


def _length(length: Fraction) -> str:
    if length.denominator == 1:
        return str(length.numerator) if length != 1 else ""
    return f"{length.numerator}/{length.denominator}"


def _write_chord(chord, end: int, key, alters: Dict[Tuple[str, int], int], length: str) -> str:
    if not chord:
        return "z" + length
    names = []
    # the ones that started before go first, or abc2midi can read wrong notes after a tie
    for pitch in sorted(chord, key=lambda p: (chord[p][0], p)):
        step, alter, octave = chord[pitch][2].spelling or spell(pitch, key[1], key[2])
        accidental = ""
        if alters.get((step, octave), _key_alter(step, key[1])) != alter:
            accidental = {-2: "__", -1: "_", 0: "=", 1: "^", 2: "^^"}[alter]
            alters[(step, octave)] = alter
        letter = step + "," * (4 - octave) if octave < 5 else step.lower() + "'" * (octave - 5)
        names.append((accidental + letter, "-" if chord[pitch][1] > end else ""))
    if len(names) == 1:
        # the tie of a note goes after its length
        return names[0][0] + length + names[0][1]
    return f"[{''.join(name + tie for name, tie in names)}]{length}"
