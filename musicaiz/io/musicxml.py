"""Dependency-free MusicXML reader and writer (.musicxml, .xml and .mxl)."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import Dict, List, Set, Tuple, Union

from .repeats import RepeatMark
from .score_data import STEPS, GraceNote, NoteEvent, ScoreData, TrackData, spell

_LETTERS = "CDEFGAB"
_BEAT_UNITS = {
    "whole": 4, "half": 2, "quarter": 1, "eighth": 0.5, "16th": 0.25, "32nd": 0.125,
}
DEFAULT_VELOCITY = 80


# ---------------------------------------------------------------- reading
def load_tree(file: Union[str, Path]) -> ET.Element:
    """Returns the root of a MusicXML file, compressed (.mxl) or not."""
    path = Path(file)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            try:
                container = ET.fromstring(z.read("META-INF/container.xml"))
                name = next(e.get("full-path") for e in container.iter() if _tag(e) == "rootfile")
            except (KeyError, StopIteration):
                name = next(
                    (n for n in z.namelist() if n.endswith((".xml", ".musicxml")) and "META-INF" not in n), None
                )
                if name is None:
                    raise ValueError(f"{path} does not contain a score.") from None
            root = ET.fromstring(z.read(name))
    else:
        try:
            root = ET.fromstring(path.read_bytes())
        except ET.ParseError as error:
            raise ValueError(f"{path} is not valid XML: {error}") from error
    if _tag(root) == "score-timewise":
        raise ValueError("Timewise MusicXML is not supported. Export the score as partwise.")
    if _tag(root) != "score-partwise":
        raise ValueError(f"{path} is an XML file, but not a MusicXML score.")
    return root


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1] if isinstance(element.tag, str) else ""


def _number(element: ET.Element, path: str, default: float = 0) -> float:
    text = element.findtext(path)
    try:
        return float(text) if text is not None else default
    except ValueError:
        return default


@dataclass
class _Transposition:
    diatonic: int = 0
    chromatic: int = 0


def _transpose_spelling(step: str, alter: int, octave: int, t: _Transposition) -> Tuple[str, int, int]:
    sounding = 12 * (octave + 1) + STEPS[step] + alter + t.chromatic
    index = _LETTERS.index(step) + t.diatonic
    step, octave = _LETTERS[index % 7], octave + index // 7
    return step, sounding - (12 * (octave + 1) + STEPS[step]), octave


def read_musicxml(file: Union[str, Path]) -> ScoreData:
    """Reads a MusicXML file.

    Written names, ties, transposing instruments, pickups and irregular bars
    are supported. Every bar appears once, with the signs of repetition in
    ``repeats``, and the grace notes are apart, in the ``grace_notes`` of each
    track. Cue notes are read as normal ones, since many scores write cadenzas
    and small notes with them.
    """
    return parse_musicxml(load_tree(file))


def parse_musicxml(root: ET.Element) -> ScoreData:
    parts = root.findall("part")
    resolution = 96
    for d in root.iter("divisions"):
        value = float(d.text or 1)
        if value == int(value) and value > 0:
            candidate = math.lcm(resolution, int(value))
            resolution = candidate if candidate <= 30720 else math.lcm(48, int(value))
    score = ScoreData(resolution=resolution)

    info = {p.get("id"): p for p in root.iter("score-part")}
    # (measure, offset) positions first: bar lengths depend on every part
    lengths: List[int] = []
    nominal: List[int] = []
    # for each part of each measure: its length, the end of its last note and what its time signature says
    written: List[List[Tuple[int, int, int]]] = []
    parsed = []
    for part in parts:
        events, part_lengths, part_nominal = _read_part(part, info.get(part.get("id")), score, not parsed)
        parsed.append(events)
        for i, (length, bar) in enumerate(zip(part_lengths, part_nominal)):
            if i == len(written):
                written.append([])
                nominal.append(bar)
            written[i].append((*length, bar))
    for measure in written:
        longest = {length for length, _, _ in measure}
        if len(longest) == 1:
            lengths.append(longest.pop())
        else:
            # some files have rests that are longer than the bar in the parts that are silent
            lengths.append(max(max(end, min(length, bar)) for length, end, bar in measure))

    lines = [0]
    offsets = []  # tick of each measure's first written event
    for i, (length, bar) in enumerate(zip(lengths, nominal)):
        length = length or bar
        pickup = bar - length if i == 0 and length < bar else 0
        offsets.append(lines[-1] + pickup)
        lines.append(lines[-1] + pickup + length)
    score.bar_lines = lines if len(lines) > 1 else None
    score.pickup = offsets[0] if offsets else 0
    score.repeats = _read_repeats(parts)

    def absolute(position):
        measure, offset = position
        return offsets[measure] + offset

    for track, tempos, meters, keys in parsed:
        for note in track.notes:
            note.start, note.end = absolute(note.start), absolute(note.end)
        track.notes = sorted((n for n in track.notes if n.end > n.start), key=lambda n: n.start)
        track.grace_notes = [replace(g, tick=absolute(g.tick)) for g in track.grace_notes]
        score.tracks.append(track)
        score.tempos += [(absolute(p), bpm) for p, bpm in tempos]
        score.time_signatures += [(lines[p[0]], n, d) for p, n, d in meters]
        score.key_signatures += [(absolute(p), f, m) for p, f, m in keys]
    for name in ("tempos", "time_signatures", "key_signatures"):
        setattr(score, name, sorted(set(getattr(score, name)), key=lambda e: e[0]))
    # what is written at the start of a pickup applies from the first tick
    for events in (score.tempos, score.key_signatures):
        if events and offsets[0] and events[0][0] == offsets[0]:
            events[0] = (0, *events[0][1:])
    return score


def _read_part(part, info, score, first_part):
    track = TrackData()
    drum_pitches: Dict[str, int] = {}
    if info is not None:
        track.name = (info.findtext("part-name") or "").strip()
        track.program = min(127, max(0, int(_number(info, "midi-instrument/midi-program", 1)) - 1))
        track.is_drum = int(_number(info, "midi-instrument/midi-channel", 0)) == 10
        for instrument in info.findall("midi-instrument"):
            unpitched = instrument.findtext("midi-unpitched")
            if unpitched:
                drum_pitches[instrument.get("id")] = int(unpitched) - 1
    tempos, meters, keys = [], [], []
    lengths, nominal = [], []
    tied = []  # (note, whether a tie ends in it, whether a tie starts in it, voice)
    transposition = _Transposition()
    ticks = float(score.resolution)  # per division
    bar = 4 * score.resolution
    velocity = DEFAULT_VELOCITY

    for m, measure in enumerate(part.findall("measure")):
        cursor = longest = chord_start = last_note = 0
        for e in measure:
            tag = _tag(e)
            if tag == "note":
                duration = round(_number(e, "duration") * ticks)
                grace = e.find("grace")
                if grace is not None:
                    start = cursor
                elif e.find("chord") is not None:
                    start = chord_start
                else:
                    start = chord_start = cursor
                    cursor += duration
                    longest = max(longest, cursor)
                if e.find("rest") is not None:
                    continue
                if grace is None:
                    last_note = max(last_note, start + duration)
                spelling = None
                if e.find("unpitched") is not None:
                    instrument = e.find("instrument")
                    pitch = drum_pitches.get(instrument.get("id") if instrument is not None else None, 38)
                elif e.find("pitch") is not None:
                    spelling = _transpose_spelling(
                        e.findtext("pitch/step").strip(), int(round(_number(e, "pitch/alter"))),
                        int(_number(e, "pitch/octave", 4)), transposition,
                    )
                    pitch = 12 * (spelling[2] + 1) + STEPS[spelling[0]] + spelling[1]
                else:
                    continue
                if not 0 <= pitch <= 127:
                    continue
                dynamics = e.get("dynamics")
                vel = min(127, max(1, round(float(dynamics) * 0.9))) if dynamics else velocity
                if grace is not None:
                    track.grace_notes.append(GraceNote(
                        (m, start), pitch, vel, spelling, (e.findtext("type") or "eighth").strip(),
                        grace.get("slash") == "yes", e.find("chord") is not None, e.findtext("voice") or "1",
                    ))
                    continue
                ties = {t.get("type") for t in e.findall("tie")}
                note = NoteEvent((m, start), (m, start + duration), pitch, vel, spelling)
                track.notes.append(note)
                if ties:
                    tied.append((note, "stop" in ties, "start" in ties, e.findtext("voice")))
            elif tag == "backup":
                cursor = max(0, cursor - round(_number(e, "duration") * ticks))
            elif tag == "forward":
                cursor += round(_number(e, "duration") * ticks)
                longest = max(longest, cursor)
            elif tag == "attributes":
                divisions = _number(e, "divisions")
                if divisions > 0:
                    ticks = score.resolution / divisions
                time = e.find("time")
                if time is not None and time.find("beats") is not None:
                    # some files write (6) for a signature that is not printed
                    num = sum(int(n) for n in re.findall(r"\d+", time.findtext("beats")))
                    den = int(re.findall(r"\d+", time.findtext("beat-type"))[0])
                    if first_part:
                        meters.append(((m, 0), num, den))
                    bar = round(num * 4 * score.resolution / den)
                if first_part and e.find("key/fifths") is not None:
                    mode = (e.findtext("key/mode") or "major").strip()
                    keys.append(((m, cursor), int(_number(e, "key/fifths")), "minor" if mode == "minor" else "major"))
                t = e.find("transpose")
                if t is not None:
                    octaves = int(_number(t, "octave-change"))
                    chromatic = int(_number(t, "chromatic"))
                    diatonic = t.findtext("diatonic")
                    diatonic = int(diatonic) if diatonic else round(chromatic * 7 / 12)
                    transposition = _Transposition(diatonic + 7 * octaves, chromatic + 12 * octaves)
            elif tag in ("direction", "sound"):
                sound = e if tag == "sound" else e.find("sound")
                bpm = sound.get("tempo") if sound is not None else None
                if bpm is None:
                    unit = e.findtext("direction-type/metronome/beat-unit")
                    minute = e.findtext("direction-type/metronome/per-minute")
                    try:
                        bpm = float(minute) * _BEAT_UNITS[unit]
                        if e.find("direction-type/metronome/beat-unit-dot") is not None:
                            bpm *= 1.5
                    except (TypeError, ValueError, KeyError):
                        bpm = None
                if bpm is not None and float(bpm) > 0:
                    tempos.append(((m, cursor), float(bpm)))
                if sound is not None and sound.get("dynamics"):
                    velocity = min(127, max(1, round(float(sound.get("dynamics")) * 0.9)))
        lengths.append((longest, last_note))
        nominal.append(bar)
    _join_ties(track, tied, lengths)
    return (track, tempos, meters, keys), lengths, nominal


_JUMPS = ("segno", "coda", "tocoda", "fine", "dacapo", "dalsegno")
# for the files that only have the words. The first ones are more specific
_WORDS = (
    ("tocoda", re.compile(r"\s*(to|al(la)?)\s+coda\W*", re.I)),
    ("fine", re.compile(r"\s*fine\W*", re.I)),
    ("dalsegno", re.compile(r"(.*\W)?(d\. ?s\.|dal segno)(\W.*)?", re.I)),
    ("dacapo", re.compile(r"(.*\W)?(d\. ?c\.?|da capo)(\W.*)?", re.I)),
)


def _read_repeats(parts) -> List[RepeatMark]:
    """The signs of repetition. Each one can be in all the parts or only in one of them."""
    marks, words = set(), set()
    for part in parts:
        opened = None  # bar and numbers of the ending that has started
        before = 0  # number of the last bar
        for m, measure in enumerate(part.findall("measure")):
            number = measure.get("number", "")
            if number.isdigit():
                if int(number) <= 1 < before:  # the bars are counted again
                    marks.add(RepeatMark(m, "movement"))
                before = int(number)
            for e in measure:
                tag = _tag(e)
                if tag == "barline":
                    ending, repeat = e.find("ending"), e.find("repeat")
                    if ending is not None:
                        numbers = tuple(int(n) for n in re.findall(r"\d+", ending.get("number", "")) if int(n))
                        if ending.get("type") == "start":
                            opened = (m, numbers or (1,))
                        elif opened is not None:
                            marks.add(RepeatMark(opened[0], "ending", numbers=opened[1], last_bar=m))
                            opened = None
                    if repeat is not None and repeat.get("direction") in ("forward", "backward"):
                        times = repeat.get("times") or ""
                        times = int(times) if times.isdigit() and repeat.get("direction") == "backward" else 2
                        marks.add(RepeatMark(m, repeat.get("direction"), times))
                elif tag in ("direction", "sound"):
                    sound = e if tag == "sound" else e.find("sound")
                    if sound is not None:
                        marks |= {RepeatMark(m, kind) for kind in _JUMPS if sound.get(kind, "no") != "no"}
                    for kind in ("segno", "coda"):
                        if e.find(f"direction-type/{kind}") is not None:
                            words.add(RepeatMark(m, kind))
                    text = " ".join(w.text or "" for w in e.findall("direction-type/words"))
                    kind = next((k for k, pattern in _WORDS if pattern.fullmatch(text)), None)
                    if kind is not None:
                        words.add(RepeatMark(m, kind))
    written = {mark.kind for mark in marks}
    marks |= {mark for mark in words if mark.kind not in written}
    return sorted(marks, key=lambda mark: (mark.bar, mark.kind))


def _join_ties(track, tied, lengths):
    """Joins the tied notes that touch. A tie can also be drawn from an arpeggio or a grace note, or be left open.

    The second note can be written before the first one, when they are in different voices."""
    waiting: Dict[int, List[Tuple[NoteEvent, str]]] = {}  # notes of each pitch that wait for the rest of their tie
    joined = set()
    for note, stop, start, voice in sorted(tied, key=lambda t: t[0].start):
        whole = note
        if stop:
            m, position = note.start
            ends = {(m, position)} if position else {(m, 0), (m - 1, lengths[m - 1][0] if m else 0)}
            touching = [w for w in waiting.get(note.pitch, []) if w[0].end in ends]
            if touching:
                first = next((w for w in touching if w[1] == voice), touching[0])
                waiting[note.pitch].remove(first)
                whole = first[0]
                whole.end = note.end
                joined.add(id(note))
        if start:
            waiting.setdefault(note.pitch, []).append((whole, voice))
    track.notes = [n for n in track.notes if id(n) not in joined]


# ---------------------------------------------------------------- writing
DIVISIONS = 24  # per quarter: exact for 32nd notes and 16th triplets
_TYPES = {
    96: ("whole", 0), 72: ("half", 1), 48: ("half", 0), 36: ("quarter", 1), 24: ("quarter", 0),
    18: ("eighth", 1), 12: ("eighth", 0), 9: ("16th", 1), 6: ("16th", 0), 3: ("32nd", 0),
}
_TRIPLETS = {16: "quarter", 8: "eighth", 4: "16th"}
_FLAGS = {"eighth": 1, "16th": 2, "32nd": 3}
_ACCIDENTALS = {-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"}


def _sub(parent, tag, text=None, **attributes):
    e = ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attributes.items()})
    if text is not None:
        e.text = str(text)
    return e


def _notatable(start: int, end: int, triplet_beats) -> List[int]:
    """Splits a span (relative to its bar) into durations that can be written."""
    out = []
    while start < end:
        beat = start // DIVISIONS
        limit = end - start
        crossed = any(b in triplet_beats for b in range(beat, (end - 1) // DIVISIONS + 1))
        if crossed and start % DIVISIONS == 0 and limit >= DIVISIONS:
            # whole beats are written the same way over a triplet
            d = next(x for x in _TYPES if x <= limit and x % DIVISIONS == 0)
        elif beat in triplet_beats:
            limit = min(limit, (beat + 1) * DIVISIONS - start)
            d = next((x for x in _TRIPLETS if x <= limit and (x != 16 or start % 8 == 0)), limit)
        else:
            ahead = next((b for b in range(beat + 1, (end - 1) // DIVISIONS + 1) if b in triplet_beats), None)
            if ahead is not None:
                limit = min(limit, ahead * DIVISIONS - start)
            d = next(
                (x for x in _TYPES if x <= limit and start % (24 if x >= 48 else 12 if x >= 24 else 6 if x >= 12 else 3) == 0),
                limit,
            )
        out.append(d)
        start += d
    return out


def _snap(position: float, triplet: bool) -> int:
    beat, rest = divmod(position, DIVISIONS)
    step = 4 if triplet else 3
    return int(beat) * DIVISIONS + int(math.floor(rest / step + 0.5)) * step


def build_musicxml(score: ScoreData, title: str = "") -> ET.Element:
    """Engraves a score as MusicXML.

    Keyboard tracks are split in two hands, and each staff has up to two
    voices, so a held note does not cut the notes that move over it. Note
    times are rounded to 32nd notes or 16th triplets.
    """
    root = ET.Element("score-partwise", version="4.0")
    if title:
        _sub(_sub(root, "work"), "work-title", title)
    part_list = _sub(root, "part-list")
    bars = score.bars()
    scale = DIVISIONS / score.resolution
    keys = sorted(score.key_signatures) or [(0, 0, "major")]
    if keys[0][0] > 0:
        keys.insert(0, (0, 0, "major"))
    lines = [round(b[0] * scale) for b in bars] + [round(bars[-1][1] * scale)] if bars else [0]

    for number, track in enumerate(score.tracks, start=1):
        pid = f"P{number}"
        part_info = _sub(part_list, "score-part", id=pid)
        _sub(part_info, "part-name", track.name or f"Part {number}")
        drums = sorted({n.pitch for n in [*track.notes, *track.grace_notes]}) if track.is_drum else []
        for p in drums:
            _sub(_sub(part_info, "score-instrument", id=f"{pid}-I{p}"), "instrument-name", f"Percussion {p}")
        for p in drums or [None]:
            iid = f"{pid}-I{p}" if drums else f"{pid}-I1"
            if not drums:
                _sub(_sub(part_info, "score-instrument", id=iid), "instrument-name", track.name or f"Part {number}")
            midi = _sub(part_info, "midi-instrument", id=iid)
            _sub(midi, "midi-channel", 10 if track.is_drum else (number - 1) % 9 + 1)
            _sub(midi, "midi-program", track.program + 1)
            if drums:
                _sub(midi, "midi-unpitched", p + 1)
        _write_part(_sub(root, "part", id=pid), pid, track, score, bars, lines, keys, scale)
    return root


def _triplet_beats(notes, scale):
    """Quarter beats where the onsets fit triplets better than binary notes."""
    error: Dict[int, List[float]] = {}
    for n in notes:
        position = n.start * scale
        beat = int(position // DIVISIONS)
        e = error.setdefault(beat, [0.0, 0.0])
        for i in (0, 1):
            e[i] += abs(position - _snap(position, bool(i)))
    return {b for b, (binary, triplet) in error.items() if triplet < binary - 1e-9}


# start, end and note, in divisions
_Note = Tuple[int, int, NoteEvent]


def _split_hands(notes: List[_Note]) -> Tuple[List[_Note], List[_Note]]:
    """Gives each note to the hand that is closer and can reach it."""
    hands: Tuple[List[_Note], List[_Note]] = ([], [])
    centers = [72.0, 48.0]
    for _, group in groupby(notes, key=lambda x: x[0]):
        chord = list(group)
        held = [[x[2].pitch for x in hand[-10:] if x[1] > chord[0][0]] for hand in hands]
        best = None
        for cut in range(len(chord) + 1):
            cost = 0.0
            for hand, own in ((1, chord[:cut]), (0, chord[cut:])):
                pitches = [x[2].pitch for x in own]
                cost += sum(abs(p - centers[hand]) for p in pitches)
                if pitches:
                    span = max(pitches + held[hand]) - min(pitches + held[hand])
                    cost += 8 * max(0, span - 12)
            if best is None or cost < best[0]:
                best = (cost, cut)
        for hand, own in ((1, chord[:best[1]]), (0, chord[best[1]:])):
            hands[hand].extend(own)
            if own:
                mean = sum(x[2].pitch for x in own) / len(own)
                centers[hand] += 0.2 * (mean - centers[hand])
    return hands


def _split_voices(notes: List[_Note]) -> List[List[_Note]]:
    """Splits the notes of a staff in two voices when they overlap."""
    # a note that is struck again ends there
    last: Dict[int, int] = {}
    kept: List[_Note] = []
    for note in notes:
        i = last.get(note[2].pitch)
        if i is not None and kept[i][1] > note[0]:
            if kept[i][0] == note[0]:
                kept[i] = max(kept[i], note, key=lambda x: x[1])
                continue
            kept[i] = (kept[i][0], note[0], kept[i][2])
        last[note[2].pitch] = len(kept)
        kept.append(note)

    voices: List[List[_Note]] = [[], []]
    ends = [0, 0]
    for start, group in groupby(kept, key=lambda x: x[0]):
        chords: Dict[int, List[_Note]] = {}
        for note in group:
            chords.setdefault(note[1], []).append(note)
        # from the highest chord to the lowest
        ordered = sorted(chords.values(), key=lambda c: -sum(x[2].pitch for x in c) / len(c))
        free = [v for v in (0, 1) if ends[v] <= start]
        for i, chord in enumerate(ordered):
            if len(free) == 2:
                voice = min(i, 1)
            else:
                voice = free[0] if free else ends.index(min(ends))
            voices[voice].extend(chord)
        for v in (0, 1):
            ends[v] = max([ends[v]] + [x[1] for x in voices[v][-len(chords) * 10:]])
    return voices


def _staff_notes(track: TrackData, scale: float) -> Tuple[List[_Note], Set[int], bool]:
    """The notes of a track in divisions, the beats with triplets, and whether it needs two staves."""
    triplets = _triplet_beats(track.notes, scale)
    piano = not track.is_drum and track.program < 8 and track.notes and \
        min(n.pitch for n in track.notes) < 55 and max(n.pitch for n in track.notes) > 64
    notes: List[_Note] = []
    for n in track.notes:
        a, b = n.start * scale, n.end * scale
        start = _snap(a, int(a // DIVISIONS) in triplets)
        end = _snap(b, int(b // DIVISIONS) in triplets)
        if end <= start:
            end = start + (4 if start // DIVISIONS in triplets else 3)
        notes.append((start, end, n))
    notes.sort(key=lambda x: (x[0], x[2].pitch))
    return notes, triplets, bool(piano)


def _write_part(part, pid, track, score, bars, lines, keys, scale):
    notes, triplets, piano = _staff_notes(track, scale)
    staves = _split_hands(notes) if piano else (notes,)
    voices = [(s, v, voice) for s, staff in enumerate(staves) for v, voice in enumerate(_split_voices(staff))]
    cursors = [0] * len(voices)
    active: List[List[_Note]] = [[] for _ in voices]
    previous = (None, None)
    tempos = sorted(score.tempos)
    graces = _place_graces(track, voices, triplets, scale)
    signs: Dict[int, List[RepeatMark]] = {}  # of each bar
    for mark in score.repeats:
        signs.setdefault(mark.bar, []).append(mark)
        if mark.kind == "ending":
            signs.setdefault(mark.last_bar, []).append(replace(mark, kind="end of ending"))

    for index, (bar_start, bar_end, num, den) in enumerate(bars):
        low, high = lines[index], lines[index + 1]
        measure = _sub(part, "measure", number=index + 1)
        key = [k for k in keys if k[0] <= bar_start][-1]
        attributes = ET.Element("attributes")
        if index == 0:
            _sub(attributes, "divisions", DIVISIONS)
        if key[1:] != previous[0]:
            k = _sub(attributes, "key")
            _sub(k, "fifths", key[1])
            _sub(k, "mode", key[2])
        if (num, den) != previous[1]:
            t = _sub(attributes, "time")
            _sub(t, "beats", num)
            _sub(t, "beat-type", den)
        if index == 0:
            if piano:
                _sub(attributes, "staves", 2)
            for s, staff in enumerate(staves):
                clef = _sub(attributes, "clef", **({"number": s + 1} if piano else {}))
                if track.is_drum:
                    _sub(clef, "sign", "percussion")
                else:
                    mean = sum(x[2].pitch for x in staff) / len(staff) if staff else (48 if s else 72)
                    bass = mean < 57 if not piano else s == 1
                    _sub(clef, "sign", "F" if bass else "G")
                    _sub(clef, "line", 4 if bass else 2)
        if len(attributes):
            measure.append(attributes)
        previous = (key[1:], (num, den))
        marks = {mark.kind: mark for mark in signs.get(index, ())}
        _write_repeats(measure, marks, "left", part.get("id") == "P1")
        if part.get("id") == "P1":
            last = None
            for tick, bpm in tempos:
                if bar_start <= tick < bar_end and bpm != last:
                    last = bpm
                    d = _sub(measure, "direction", placement="above")
                    m = _sub(_sub(d, "direction-type"), "metronome")
                    _sub(m, "beat-unit", "quarter")
                    _sub(m, "per-minute", f"{bpm:g}")
                    if tick > bar_start:
                        _sub(d, "offset", round((tick - bar_start) * scale), sound="yes")
                    _sub(d, "sound", tempo=f"{bpm:g}")

        for i, (_, _, voice) in enumerate(voices):
            while cursors[i] < len(voice) and voice[cursors[i]][0] < high:
                active[i].append(voice[cursors[i]])
                cursors[i] += 1
            active[i] = [x for x in active[i] if x[1] > low]
        beats = {t - low // DIVISIONS for t in triplets} if low % DIVISIONS == 0 else set()
        for i, (s, v, _) in enumerate(voices):
            sounding, other = active[i], active[i - 1 if v else i + 1]
            if v and not sounding:
                continue
            if i:
                _sub(_sub(measure, "backup"), "duration", high - low)
            points = sorted({low, high} | {p for x in sounding for p in x[:2] if low < p < high})
            alters: Dict[Tuple[str, int], int] = {}
            written = []
            for a, b in zip(points, points[1:]):
                chord = {x[2].pitch: x for x in sounding if x[0] <= a and x[1] >= b}
                # the rests of a voice are hidden while the other one plays
                hidden = not chord and (v == 1 or any(x[0] <= a and x[1] >= b for x in other))
                position = a
                for grace in graces.pop((i, a), ()):
                    _write_pitch(measure, pid, grace, s, 2 * s + v + 1, piano, track, key)
                for d in _notatable(a - low, b - low, beats):
                    in_triplet = (position - low) // DIVISIONS in beats and d < DIVISIONS
                    note = _write_chord(
                        measure, pid, chord, position, d, in_triplet, s, 2 * s + v + 1, piano, track, key, alters,
                    )
                    if hidden:
                        note.set("print-object", "no")
                    written.append((note, position - low, d))
                    position += d
            _beam(written, 36 if den == 8 and num % 3 == 0 else DIVISIONS)
        _write_repeats(measure, marks, "right", part.get("id") == "P1")


_SOUNDS = {"segno": "segno", "coda": "coda", "tocoda": "coda", "dalsegno": "segno", "fine": "yes", "dacapo": "yes"}
_TEXTS = {"tocoda": "To Coda", "dalsegno": "D.S.", "fine": "Fine", "dacapo": "D.C."}


def _write_repeats(measure, marks: Dict[str, RepeatMark], side: str, first_part: bool) -> None:
    """The signs of the start (left) or of the end (right) of a bar. The words are only over the first part."""
    for kind in ("segno", "coda") if side == "left" else ("tocoda", "fine", "dacapo", "dalsegno"):
        if kind in marks and first_part:
            d = _sub(measure, "direction", placement="above")
            content = _sub(d, "direction-type")
            if kind in _TEXTS:
                _sub(content, "words", _TEXTS[kind])
            else:
                _sub(content, kind)
            _sub(d, "sound", **{kind: _SOUNDS[kind]})
    ending = marks.get("ending" if side == "left" else "end of ending")
    repeat = marks.get("forward" if side == "left" else "backward")
    if ending is None and repeat is None:
        return
    barline = _sub(measure, "barline", location=side)
    if repeat is not None:
        _sub(barline, "bar-style", "heavy-light" if side == "left" else "light-heavy")
    if ending is not None:
        numbers = ", ".join(str(n) for n in ending.numbers)
        _sub(barline, "ending", numbers if side == "left" else None, number=numbers,
             type="start" if side == "left" else "stop" if repeat is not None else "discontinue")
    if repeat is not None:
        times = {"times": repeat.times} if side == "right" and repeat.times != 2 else {}
        _sub(barline, "repeat", direction=repeat.kind, **times)


def _place_graces(track, voices, triplets, scale) -> Dict[Tuple[int, int], List[GraceNote]]:
    """The grace notes that go before each time of each voice: the one whose note is closer."""
    placed: Dict[Tuple[int, int], List[GraceNote]] = {}
    starts: Dict[int, List[Tuple[int, int]]] = {}
    for i, (_, _, voice) in enumerate(voices):
        for start, _, note in voice:
            starts.setdefault(start, []).append((note.pitch, i))
    groups: Dict[Tuple[int, str], List[GraceNote]] = {}
    for grace in track.grace_notes:
        groups.setdefault((grace.tick, grace.voice), []).append(grace)
    for (tick, _), group in groups.items():
        position = tick * scale
        position = _snap(position, int(position // DIVISIONS) in triplets)
        _, voice = min(starts.get(position, [(0, 0)]), key=lambda s: abs(s[0] - group[-1].pitch))
        placed.setdefault((voice, position), []).extend(group)
    return placed


def _write_pitch(measure, pid, grace: GraceNote, staff, voice, piano, track, key) -> None:
    note = _sub(measure, "note")
    _sub(note, "grace", **({"slash": "yes"} if grace.slash else {}))
    if grace.chord:
        _sub(note, "chord")
    if track.is_drum:
        u = _sub(note, "unpitched")
        _sub(u, "display-step", _LETTERS[grace.pitch % 7])
        _sub(u, "display-octave", 4 if grace.pitch % 7 > 1 else 5)
        _sub(note, "instrument", id=f"{pid}-I{grace.pitch}")
    else:
        step, alter, octave = grace.spelling or spell(grace.pitch, key[1], key[2])
        p = _sub(note, "pitch")
        _sub(p, "step", step)
        if alter:
            _sub(p, "alter", alter)
        _sub(p, "octave", octave)
    _sub(note, "voice", voice)
    _sub(note, "type", grace.type)
    if not track.is_drum and alter != _key_alter(step, key[1]):
        _sub(note, "accidental", _ACCIDENTALS.get(alter, "natural"))
    if piano:
        _sub(note, "staff", staff + 1)


def _write_chord(measure, pid, chord, position, duration, in_triplet, staff, voice, piano, track, key, alters):
    first = None
    for i, pitch in enumerate(sorted(chord) or [None]):
        note = _sub(measure, "note")
        if first is None:
            first = note
        if pitch is None:
            _sub(note, "rest")
            tie = (False, False)
        else:
            start, end, event = chord[pitch]
            tie = (start < position, end > position + duration)
            if i:
                _sub(note, "chord")
            if track.is_drum:
                u = _sub(note, "unpitched")
                _sub(u, "display-step", _LETTERS[pitch % 7])
                _sub(u, "display-octave", 4 if pitch % 7 > 1 else 5)
            else:
                step, alter, octave = event.spelling or spell(pitch, key[1], key[2])
                p = _sub(note, "pitch")
                _sub(p, "step", step)
                if alter:
                    _sub(p, "alter", alter)
                _sub(p, "octave", octave)
        _sub(note, "duration", duration)
        for kind, on in zip(("stop", "start"), tie):
            if on:
                _sub(note, "tie", type=kind)
        if pitch is not None and track.is_drum:
            _sub(note, "instrument", id=f"{pid}-I{pitch}")
        _sub(note, "voice", voice)
        name, dots = (_TRIPLETS.get(duration, "16th"), 0) if in_triplet else _TYPES.get(duration, ("32nd", 0))
        _sub(note, "type", name)
        for _ in range(dots):
            _sub(note, "dot")
        if pitch is not None and not track.is_drum:
            in_key = _key_alter(step, key[1])
            if alters.get((step, octave), in_key) != alter and not tie[0]:
                _sub(note, "accidental", _ACCIDENTALS.get(alter, "natural"))
                alters[(step, octave)] = alter
        if in_triplet:
            t = _sub(note, "time-modification")
            _sub(t, "actual-notes", 3)
            _sub(t, "normal-notes", 2)
        if piano:
            _sub(note, "staff", staff + 1)
        if any(tie):
            notations = _sub(note, "notations")
            for kind, on in zip(("stop", "start"), tie):
                if on:
                    _sub(notations, "tied", type=kind)
    return first


def _key_alter(step: str, fifths: int) -> int:
    i = "FCGDAEB".index(step)
    if fifths > 0:
        return int(i < fifths)
    return -int(6 - i < -fifths)


def _beam(written, group: int) -> None:
    """Beams the notes of a voice that share a beat."""
    runs, run = [], []
    for note, position, duration in written:
        flags = _FLAGS.get(note.findtext("type"), 0) if note.find("rest") is None else 0
        if run and (not flags or run[-1][1] // group != position // group):
            runs.append(run)
            run = []
        if flags:
            run.append((note, position, flags))
    runs.append(run)
    for run in runs:
        if len(run) < 2:
            continue
        for i, (note, _, flags) in enumerate(run):
            before = run[i - 1][2] if i else 0
            after = run[i + 1][2] if i + 1 < len(run) else 0
            # beams go before notations, right after staff
            children = list(note)
            at = next((k for k, c in enumerate(children) if c.tag == "notations"), len(children))
            for level in range(1, flags + 1):
                joined, joins = before >= level, after >= level
                value = "continue" if joined and joins else "end" if joined else "begin" if joins else \
                    "backward hook" if i else "forward hook"
                beam = ET.Element("beam", number=str(level))
                beam.text = value
                note.insert(at, beam)
                at += 1


@dataclass
class Mark:
    """A text to write over the score at a given bar and tick of that bar."""
    bar: int
    tick: int
    text: str
    kind: str = "words"  # "rehearsal" (boxed), "words" (above) or "below"


def annotate(root: ET.Element, marks: List[Mark], resolution: int, pickup: int = 0) -> None:
    """Writes marks in a MusicXML tree, leaving its engraving untouched.

    ``pickup`` is the position of the first note of the first measure.
    """
    parts = root.findall("part")
    if not parts:
        return
    for below, part in ((False, parts[0]), (True, parts[-1])):
        pending: Dict[int, List[Mark]] = {}
        for mark in marks:
            if (mark.kind == "below") == below:
                pending.setdefault(mark.bar, []).append(mark)
        divisions = 1.0
        staves = int(_number(part, "measure/attributes/staves", 1))
        for index, measure in enumerate(part.findall("measure")):
            todo = sorted(pending.get(index, []), key=lambda m: m.tick)
            cursor = float(pickup) if index == 0 else 0.0
            place = 0
            for e in list(measure):
                tag = _tag(e)
                if tag == "attributes":
                    divisions = _number(e, "divisions") or divisions
                if tag == "backup":
                    break  # one voice is enough to find the position
                if tag == "note" and e.find("chord") is None and e.find("grace") is None:
                    while todo and todo[0].tick <= cursor + 1e-6:
                        measure.insert(list(measure).index(e), _direction(todo.pop(0), staves if below else 1))
                    cursor += _number(e, "duration") * resolution / divisions
                elif tag == "forward":
                    cursor += _number(e, "duration") * resolution / divisions
                if tag in ("note", "forward", "attributes", "print", "direction"):
                    place = list(measure).index(e) + 1
            for mark in todo:
                measure.insert(place, _direction(mark, staves if below else 1))
                place += 1


def _direction(mark: Mark, staff: int) -> ET.Element:
    d = ET.Element("direction", placement="below" if mark.kind == "below" else "above")
    kind = _sub(d, "direction-type")
    if mark.kind == "rehearsal":
        _sub(kind, "rehearsal", mark.text)
    else:
        _sub(kind, "words", mark.text)
    if staff > 1:
        _sub(d, "staff", staff)
    return d


def to_string(root: ET.Element) -> str:
    ET.indent(root)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n' + ET.tostring(root, encoding="unicode") + "\n"
    )


def save_tree(root: ET.Element, file: Union[str, Path]) -> None:
    """Writes a MusicXML tree. The .mxl extension compresses it."""
    path = Path(file)
    text = to_string(root)
    if path.suffix.lower() != ".mxl":
        path.write_text(text, encoding="utf-8")
        return
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("META-INF/container.xml", (
            '<?xml version="1.0" encoding="UTF-8"?>\n<container><rootfiles>'
            '<rootfile full-path="score.musicxml"/></rootfiles></container>'
        ))
        z.writestr("score.musicxml", text)


def write_musicxml(score: ScoreData, file: Union[str, Path], title: str = "") -> None:
    save_tree(build_musicxml(score, title), file)
