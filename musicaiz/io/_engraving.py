"""A score as it is written: parts, bars, staves and voices.

MusicXML, Humdrum and MEI have the same things in a different order. The converters between them go through these classes,
so each format only needs to know how to read and write them. The times are quarter notes, as exact fractions.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from fractions import Fraction
from math import lcm
from typing import Any, Dict, List, Optional, Tuple

TYPES = {
    "maxima": Fraction(32), "long": Fraction(16), "breve": Fraction(8), "whole": Fraction(4), "half": Fraction(2),
    "quarter": Fraction(1), "eighth": Fraction(1, 2), "16th": Fraction(1, 4), "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16), "128th": Fraction(1, 32), "256th": Fraction(1, 64), "512th": Fraction(1, 128),
    "1024th": Fraction(1, 256),
}
CLEF_LINES = {"G": 2, "F": 4, "C": 3, "percussion": 3}


@dataclass
class Rhythm:
    """How a duration is written. ``actual`` notes are played in the time of ``normal`` ones."""
    type: str = "quarter"
    dots: int = 0
    actual: int = 1
    normal: int = 1

    @classmethod
    def of(cls, duration: Fraction) -> Rhythm:
        """The simplest way of writing a duration."""
        found = None
        for name, length in TYPES.items():
            for dots in range(4):
                ratio = duration / (length * (2 - Fraction(1, 2 ** dots)))
                if ratio == 1:
                    return cls(name, dots)
                # a tuplet has more notes than what is usual, but less than the double
                if Fraction(1, 2) < ratio < 1:
                    rank = (ratio.denominator, dots)
                    if found is None or rank < found[0]:
                        found = rank, cls(name, dots, ratio.denominator, ratio.numerator)
        return found[1] if found else cls("maxima")


@dataclass
class Pitch:
    step: str
    alter: int
    octave: int
    stop: bool = False  # if a tie ends in it
    start: bool = False
    accidental: str = ""  # the one that is drawn, with its MusicXML name
    fingering: str = ""
    drum: Optional[int] = None  # the MIDI pitch of a note without pitch


@dataclass
class Event:
    """A note, a chord, or a rest if it does not have pitches."""
    onset: Fraction
    duration: Fraction  # 0 for the grace notes
    pitches: List[Pitch] = field(default_factory=list)
    rhythm: Rhythm = field(default_factory=Rhythm)
    grace: str = ""  # "slash" or "plain"
    hidden: bool = False
    whole_bar: bool = False
    beams: List[str] = field(default_factory=list)  # of each level, with the MusicXML names
    stem: str = ""
    articulations: Tuple[str, ...] = ()
    ornaments: Tuple[str, ...] = ()
    slurs: List[Tuple[str, int]] = field(default_factory=list)  # ("start" or "stop", number)
    lyrics: Dict[int, str] = field(default_factory=dict)  # of each verse, with a hyphen if the word goes on

    @property
    def end(self) -> Fraction:
        return self.onset + self.duration


@dataclass
class Sign:
    """Something that is at a moment of a staff, or of the whole part if ``staff`` is None.

    ``key``: (fifths, mode). ``time``: (beats, unit). ``clef``: (sign, line, octaves). ``tempo``: quarters per minute.
    ``dynamics``, ``words``, ``rehearsal``: a text. ``wedge``: "crescendo", "diminuendo" or "stop". ``pedal``: "start"
    or "stop". ``jump``: a kind of :class:`~musicaiz.io.RepeatMark`.
    """
    onset: Fraction
    kind: str
    value: Any
    staff: Optional[int] = None


@dataclass
class Measure:
    number: str = ""
    length: Fraction = Fraction(0)
    signs: List[Sign] = field(default_factory=list)
    voices: Dict[Tuple[int, str], List[Event]] = field(default_factory=dict)  # by staff and voice
    forward: bool = False
    backward: int = 0  # how many times it is played, 0 if it does not go back
    ending_start: str = ""  # the numbers of the ending that starts here
    ending_stop: str = ""


@dataclass
class Part:
    name: str = ""
    program: int = 0
    is_drum: bool = False
    staves: int = 1
    transpose: Tuple[int, int] = (0, 0)  # what has to be added to get the sound: steps and semitones
    measures: List[Measure] = field(default_factory=list)


@dataclass
class Engraving:
    title: str = ""
    composer: str = ""
    parts: List[Part] = field(default_factory=list)


def draw_accidentals(part: Part) -> None:
    """Chooses which accidentals have to be drawn, for the formats that only say how each note sounds."""
    from .musicxml import _ACCIDENTALS, _key_alter

    fifths = 0
    for m in part.measures:
        keys = sorted((s.onset, s.value[0]) for s in m.signs if s.kind == "key")
        for staff in range(1, part.staves + 1):
            seen: Dict[Tuple[str, int], int] = {}
            events = [e for (s, _), voice in sorted(m.voices.items()) if s == staff for e in voice]
            for event in sorted(events, key=lambda e: e.onset):
                key = next((k for onset, k in reversed(keys) if onset <= event.onset), fifths)
                for p in event.pitches:
                    place = p.step, p.octave
                    if p.stop or p.drum is not None or seen.get(place, _key_alter(p.step, key)) == p.alter:
                        continue
                    seen[place] = p.alter
                    p.accidental = _ACCIDENTALS.get(p.alter, "")
        fifths = keys[-1][1] if keys else fifths


def tuplets(events: List[Event]) -> List[Tuple[int, int]]:
    """The first and the last event of each tuplet of a voice. The end is not included."""
    spans: List[Tuple[int, int]] = []
    begin, total = None, Fraction(0)
    for i, event in enumerate(events):
        if event.grace:
            continue
        ratio = event.rhythm.actual, event.rhythm.normal
        if begin is not None and ratio != (events[begin].rhythm.actual, events[begin].rhythm.normal):
            spans.append((begin, i))
            begin = None
        if ratio[0] == ratio[1]:
            continue
        if begin is None:
            begin, total = i, Fraction(0)
        total += event.duration
        if total.denominator & (total.denominator - 1) == 0:  # it fills a normal duration
            spans.append((begin, i + 1))
            begin = None
    if begin is not None:
        spans.append((begin, len(events)))
    return spans


def fill(events: List[Event], length: Fraction) -> List[List[Event]]:
    """The events of a voice without holes: hidden rests are added. The ones that overlap go to another voice."""
    voices: List[List[Event]] = []
    ends: List[Fraction] = []
    for event in sorted(events, key=lambda e: e.onset):  # the grace notes are already before their note
        i = next((i for i, end in enumerate(ends) if end <= event.onset), None)
        if i is None:
            i = len(voices)
            voices.append([])
            ends.append(Fraction(0))
        if event.onset > ends[i]:
            voices[i].append(_silence(ends[i], event.onset))
        voices[i].append(event)
        ends[i] = event.end
    for voice, end in zip(voices, ends):
        if end < length:
            voice.append(_silence(end, length))
    return voices


def _silence(start: Fraction, end: Fraction) -> Event:
    return Event(start, end - start, rhythm=Rhythm.of(end - start), hidden=True)


# ---------------------------------------------------------------- MusicXML
_JUMP_WORDS = {"tocoda": "To Coda", "dalsegno": "D.S.", "fine": "Fine", "dacapo": "D.C."}


def to_musicxml(score: Engraving) -> ET.Element:
    """Writes the score as a MusicXML tree."""
    from .musicxml import _sub, _write_mark

    root = ET.Element("score-partwise", version="4.0")
    if score.title:
        _sub(_sub(root, "work"), "work-title", score.title)
    if score.composer:
        _sub(_sub(root, "identification"), "creator", score.composer, type="composer")
    part_list = _sub(root, "part-list")
    for number, part in enumerate(score.parts, start=1):
        pid = f"P{number}"
        info = _sub(part_list, "score-part", id=pid)
        _sub(info, "part-name", part.name)
        drums = sorted({
            p.drum for m in part.measures for v in m.voices.values() for e in v for p in e.pitches if p.drum is not None
        })
        for p in drums or [None]:
            iid = f"{pid}-I{p or 1}"
            _sub(_sub(info, "score-instrument", id=iid), "instrument-name", f"Percussion {p}" if p else part.name)
        for p in drums or [None]:
            midi = _sub(info, "midi-instrument", id=f"{pid}-I{p or 1}")
            _sub(midi, "midi-channel", 10 if part.is_drum else (number - 1) % 9 + 1)
            _sub(midi, "midi-program", part.program + 1)
            if p:
                _sub(midi, "midi-unpitched", p + 1)

        element = _sub(root, "part", id=pid)
        divisions = lcm(*(
            t.denominator for m in part.measures for t in [
                m.length, *(s.onset for s in m.signs), *(x for v in m.voices.values() for e in v for x in (e.onset, e.duration)),
            ]
        ), 1)
        for index, m in enumerate(part.measures):
            measure = _sub(element, "measure", number=m.number or index + 1)
            if m.forward or m.ending_start:
                bar = _sub(measure, "barline", location="left")
                if m.forward:
                    _sub(bar, "bar-style", "heavy-light")
                if m.ending_start:
                    _sub(bar, "ending", m.ending_start, number=m.ending_start, type="start")
                if m.forward:
                    _sub(bar, "repeat", direction="forward")
            cursor = _Cursor(measure, divisions)
            _write_signs(measure, m, part, index == 0, divisions, cursor, _write_mark)
            for v, ((staff, voice), events) in enumerate(sorted(m.voices.items())):
                spans = tuplets(events)
                starts, stops = {a for a, _ in spans}, {b - 1 for _, b in spans}
                for i, event in enumerate(events):
                    cursor.go(event.onset)
                    limits = ["start"] * (i in starts) + ["stop"] * (i in stops)
                    _write_event(measure, event, staff, voice, part, pid, divisions, limits)
                    cursor.now += event.duration
            # so that a bar without notes, or with a silence at its end, has its length
            if m.length and cursor.last < m.length:
                cursor.go(m.length)
            if m.backward or m.ending_stop:
                bar = _sub(measure, "barline", location="right")
                if m.backward:
                    _sub(bar, "bar-style", "light-heavy")
                if m.ending_stop:
                    _sub(bar, "ending", number=m.ending_stop, type="stop" if m.backward else "discontinue")
                if m.backward:
                    _sub(bar, "repeat", direction="backward", **({"times": m.backward} if m.backward != 2 else {}))
    return root


class _Cursor:
    """Moves with ``forward`` and ``backup``."""

    def __init__(self, measure: ET.Element, divisions: int):
        self.measure, self.divisions = measure, divisions
        self._now = self.last = Fraction(0)

    @property
    def now(self) -> Fraction:
        return self._now

    @now.setter
    def now(self, value: Fraction) -> None:
        self._now, self.last = value, max(self.last, value)

    def go(self, onset: Fraction) -> None:
        if onset != self.now:
            move = ET.SubElement(self.measure, "forward" if onset > self.now else "backup")
            ET.SubElement(move, "duration").text = str(int(abs(onset - self.now) * self.divisions))
            self.now = onset


def _write_signs(measure, m: Measure, part: Part, first: bool, divisions: int, cursor: _Cursor, write_mark) -> None:
    from .musicxml import _sub

    onsets = sorted({s.onset for s in m.signs} | ({Fraction(0)} if first else set()))
    for onset in onsets:
        here = [s for s in m.signs if s.onset == onset]
        attributes = ET.Element("attributes")
        if first and onset == 0:
            _sub(attributes, "divisions", divisions)
        for sign in [s for s in here if s.kind == "key"][-1:]:
            key = _sub(attributes, "key")
            _sub(key, "fifths", sign.value[0])
            _sub(key, "mode", sign.value[1])
        for sign in [s for s in here if s.kind == "time"][-1:]:
            time = _sub(attributes, "time")
            _sub(time, "beats", sign.value[0])
            _sub(time, "beat-type", sign.value[1])
        if first and onset == 0 and part.staves > 1:
            _sub(attributes, "staves", part.staves)
        for sign in sorted((s for s in here if s.kind == "clef"), key=lambda s: s.staff or 1):
            clef = _sub(attributes, "clef", **({"number": sign.staff or 1} if part.staves > 1 else {}))
            _sub(clef, "sign", sign.value[0])
            _sub(clef, "line", sign.value[1])
            if sign.value[2]:
                _sub(clef, "clef-octave-change", sign.value[2])
        if first and onset == 0 and part.transpose != (0, 0):
            transpose = _sub(attributes, "transpose")
            _sub(transpose, "diatonic", part.transpose[0])
            _sub(transpose, "chromatic", part.transpose[1])
        marks = [s for s in here if s.kind not in ("key", "time", "clef")]
        if len(attributes) or marks:
            cursor.go(onset)
        if len(attributes):
            measure.append(attributes)
        for sign in marks:
            staff = min(sign.staff or 1, part.staves) if part.staves > 1 else None
            measure.append(write_mark(sign.kind, sign.value, staff))


def _write_event(measure, event: Event, staff: int, voice: str, part: Part, pid: str, divisions: int, limits: List[str]) -> None:
    from .musicxml import _sub, _write_notations, _write_syllable, _write_tuplet

    for i, pitch in enumerate(event.pitches or [None]):
        note = _sub(measure, "note", **({"print-object": "no"} if event.hidden else {}))
        if event.grace:
            _sub(note, "grace", **({"slash": "yes"} if event.grace == "slash" else {}))
        if i:
            _sub(note, "chord")
        if pitch is None:
            _sub(note, "rest", **({"measure": "yes"} if event.whole_bar else {}))
        elif pitch.drum is not None:
            unpitched = _sub(note, "unpitched")
            _sub(unpitched, "display-step", pitch.step)
            _sub(unpitched, "display-octave", pitch.octave)
        else:
            p = _sub(note, "pitch")
            _sub(p, "step", pitch.step)
            if pitch.alter:
                _sub(p, "alter", pitch.alter)
            _sub(p, "octave", pitch.octave)
        if not event.grace:
            _sub(note, "duration", int(event.duration * divisions))
        for kind, on in (("stop", pitch and pitch.stop), ("start", pitch and pitch.start)):
            if on:
                _sub(note, "tie", type=kind)
        if pitch is not None and pitch.drum is not None:
            _sub(note, "instrument", id=f"{pid}-I{pitch.drum}")
        _sub(note, "voice", voice)
        if not event.whole_bar:
            _sub(note, "type", event.rhythm.type)
            for _ in range(event.rhythm.dots):
                _sub(note, "dot")
        if pitch is not None and pitch.accidental:
            _sub(note, "accidental", pitch.accidental)
        if event.rhythm.actual != event.rhythm.normal and not event.whole_bar:
            change = _sub(note, "time-modification")
            _sub(change, "actual-notes", event.rhythm.actual)
            _sub(change, "normal-notes", event.rhythm.normal)
        if event.stem:
            _sub(note, "stem", event.stem)
        if part.staves > 1:
            _sub(note, "staff", staff)
        if i == 0:
            for level, beam in enumerate(event.beams, start=1):
                if beam:
                    _sub(note, "beam", beam, number=level)
        if pitch is not None:
            _write_notations(
                note, (pitch.stop, pitch.start), () if i else event.slurs, tuple(a for a in event.articulations if not i or a == "arpeggiate"),
                () if i else event.ornaments, pitch.fingering,
            )
        if i == 0:
            _write_tuplet(note, limits)
            for verse, text in sorted(event.lyrics.items()):
                _write_syllable(note, text, verse)


def from_musicxml(root: ET.Element) -> Engraving:
    """Reads a MusicXML tree, as the ones of :func:`~musicaiz.io.musicxml.load_tree`."""
    from .musicxml import _number, _read_part_info, bar_length, _read_repeats, _read_time, _read_transposition, _tag

    score = Engraving(
        (root.findtext("work/work-title") or root.findtext("movement-title") or "").strip(),
        next(((c.text or "").strip() for c in root.iter("creator") if c.get("type") == "composer"), ""),
    )
    info = {p.get("id"): p for p in root.iter("score-part")}
    elements = root.findall("part")
    written: List[List[Tuple[Fraction, Fraction, Fraction]]] = []  # of each bar of each part, as in parse_musicxml
    for element in elements:
        name, program, is_drum, drum_pitches = _read_part_info(info.get(element.get("id")))
        part = Part(name, program, is_drum)
        score.parts.append(part)
        divisions = Fraction(1)
        bar = Fraction(4)
        for index, e_measure in enumerate(element.findall("measure")):
            m = Measure(e_measure.get("number", ""))
            part.measures.append(m)
            cursor = chord_start = longest = Fraction(0)
            last: Optional[Event] = None
            for e in e_measure:
                tag = _tag(e)
                if tag == "note":
                    duration = Fraction(_number(e, "duration")).limit_denominator(100000) / divisions
                    grace = e.find("grace")
                    is_chord = e.find("chord") is not None and last is not None
                    onset = chord_start if is_chord else cursor
                    if grace is None and not is_chord:
                        chord_start = cursor
                        cursor += duration
                        longest = max(longest, cursor)
                    staff = e.findtext("staff") or "1"
                    staff = int(staff) if staff.strip().isdigit() else 1
                    part.staves = max(part.staves, staff)
                    if is_chord:
                        event = last
                    else:
                        event = _read_event(e, onset, duration if grace is None else Fraction(0), grace)
                        m.voices.setdefault((staff, (e.findtext("voice") or "1").strip()), []).append(event)
                        last = event
                    _read_pitch(e, event, drum_pitches)
                    _read_signs_of_note(e, event, onset, staff, m)
                elif tag == "backup":
                    cursor = max(Fraction(0), cursor - Fraction(_number(e, "duration")).limit_denominator(100000) / divisions)
                elif tag == "forward":
                    cursor += Fraction(_number(e, "duration")).limit_denominator(100000) / divisions
                    longest = max(longest, cursor)
                elif tag == "attributes":
                    value = _number(e, "divisions")
                    if value > 0:
                        divisions = Fraction(value).limit_denominator(1000)
                    part.staves = max(part.staves, int(_number(e, "staves", 1)))
                    if e.find("key/fifths") is not None:
                        mode = (e.findtext("key/mode") or "major").strip()
                        m.signs.append(Sign(cursor, "key", (int(_number(e, "key/fifths")), "minor" if mode == "minor" else "major")))
                    meter = _read_time(e.find("time"))
                    if meter is not None:
                        m.signs.append(Sign(cursor, "time", meter))
                        bar = Fraction(4 * meter[0], meter[1])
                    for clef in e.findall("clef"):
                        sign = (clef.findtext("sign") or "G").strip()
                        line = int(_number(clef, "line", CLEF_LINES.get(sign, 2)))
                        m.signs.append(Sign(
                            cursor, "clef", (sign, line, int(_number(clef, "clef-octave-change"))), int(clef.get("number", 1))))
                    if e.find("transpose") is not None:
                        part.transpose = _read_transposition(e.find("transpose"))
                elif tag in ("direction", "sound"):
                    _read_direction(e, cursor, m, divisions)
            last_note = max((e.end for v in m.voices.values() for e in v if e.pitches), default=Fraction(0))
            if index == len(written):
                written.append([])
            written[index].append((longest, last_note, bar))
        for mark in _read_repeats([element]):
            _place_mark(part.measures, mark)
    # the parts have the same bars
    for index in range(max((len(p.measures) for p in score.parts), default=0)):
        together = [p.measures[index] for p in score.parts if index < len(p.measures)]
        length = bar_length(written[index])
        for m in together:
            m.length = length
            for voice in m.voices.values():
                for event in voice:
                    if event.end > length:  # a rest that is longer than the bar
                        event.duration = max(length - event.onset, Fraction(0))
                        event.rhythm = Rhythm.of(event.duration) if event.duration else event.rhythm
            for name in ("forward", "backward", "ending_start", "ending_stop"):
                setattr(m, name, next((getattr(o, name) for o in together if getattr(o, name)), getattr(m, name)))
    return score


def _place_mark(measures: List[Measure], mark) -> None:
    if mark.kind == "forward":
        measures[mark.bar].forward = True
    elif mark.kind == "backward":
        measures[mark.bar].backward = mark.times
    elif mark.kind == "ending":
        numbers = ", ".join(map(str, mark.numbers))
        measures[mark.bar].ending_start = measures[mark.last_bar].ending_stop = numbers
    elif mark.kind != "movement":
        m = measures[mark.bar]
        at_end = mark.kind in _JUMP_WORDS
        m.signs.append(Sign(m.length if at_end else Fraction(0), "jump", mark.kind))


def _read_event(e: ET.Element, onset: Fraction, duration: Fraction, grace: Optional[ET.Element]) -> Event:
    from .musicxml import _number

    rest = e.find("rest")
    kind = (e.findtext("type") or "").strip()
    if kind in TYPES:
        rhythm = Rhythm(
            kind, len(e.findall("dot")), int(_number(e, "time-modification/actual-notes", 1)) or 1,
            int(_number(e, "time-modification/normal-notes", 1)) or 1,
        )
        written = TYPES[kind] * (2 - Fraction(1, 2 ** rhythm.dots)) * rhythm.normal / rhythm.actual
        if grace is None and written != duration and duration:
            rhythm = Rhythm.of(duration)
    else:
        rhythm = Rhythm.of(duration) if duration else Rhythm("eighth")
    beams: List[str] = []
    for beam in e.findall("beam"):
        level = int(beam.get("number", 1))
        beams += [""] * (level - len(beams))
        beams[level - 1] = (beam.text or "").strip()
    return Event(
        onset, duration, rhythm=rhythm, grace="" if grace is None else "slash" if grace.get("slash") == "yes" else "plain",
        hidden=e.get("print-object") == "no", beams=beams, stem=(e.findtext("stem") or "").strip(),
        whole_bar=rest is not None and rest.get("measure") == "yes" or rest is not None and not kind and onset == 0,
    )


def _read_pitch(e: ET.Element, event: Event, drum_pitches: Dict[str, int]) -> None:
    from .musicxml import _number

    ties = {t.get("type") for t in e.findall("tie")}
    if e.find("unpitched") is not None:
        instrument = e.find("instrument")
        drum = drum_pitches.get(instrument.get("id") if instrument is not None else None, 38)
        step, octave = e.findtext("unpitched/display-step") or "C", int(_number(e, "unpitched/display-octave", 5))
        pitch = Pitch(step.strip(), 0, octave, drum=drum)
    elif e.find("pitch") is not None:
        pitch = Pitch(e.findtext("pitch/step").strip(), int(round(_number(e, "pitch/alter"))), int(_number(e, "pitch/octave", 4)))
    else:
        return
    pitch.stop, pitch.start = "stop" in ties, "start" in ties
    pitch.accidental = (e.findtext("accidental") or "").strip()
    event.pitches.append(pitch)


def _read_signs_of_note(e: ET.Element, event: Event, onset: Fraction, staff: int, m: Measure) -> None:
    from .musicxml import _dynamics, _syllable, _written

    articulations, ornaments, fingering = _written(e)
    event.articulations += tuple(a for a in articulations if a not in event.articulations)
    event.ornaments += tuple(o for o in ornaments if o not in event.ornaments)
    if fingering and event.pitches:
        event.pitches[-1].fingering = fingering
    for slur in e.findall("notations/slur"):
        if slur.get("type") in ("start", "stop"):
            event.slurs.append((slur.get("type"), int(slur.get("number", 1))))
    for d in e.findall("notations/dynamics"):
        m.signs += [Sign(onset, "dynamics", text, staff) for text in _dynamics(d)]
    for i, lyric in enumerate(e.findall("lyric"), start=1):
        number = lyric.get("number", "")
        for text in _syllable(lyric):
            event.lyrics[int(number) if number.isdigit() else i] = text


def _read_direction(e: ET.Element, cursor: Fraction, m: Measure, divisions: Fraction) -> None:
    from .musicxml import _dynamics, _is_jump, _number, _read_tempo, _tag

    onset = max(Fraction(0), cursor + Fraction(int(_number(e, "offset"))) / divisions)
    staff = e.findtext("staff")
    staff = int(staff) if staff and staff.strip().isdigit() else None
    bpm = _read_tempo(e)
    if bpm is not None:
        m.signs.append(Sign(onset, "tempo", bpm))
    words = " ".join((w.text or "").strip() for w in e.findall("direction-type/words")).strip()
    if words and not _is_jump(words):
        m.signs.append(Sign(onset, "words", words, staff))
    for kind in e.findall("direction-type"):
        for sign in kind:
            tag = _tag(sign)
            if tag == "dynamics":
                m.signs += [Sign(onset, "dynamics", text, staff) for text in _dynamics(sign)]
            elif tag == "rehearsal" and (sign.text or "").strip():
                m.signs.append(Sign(onset, "rehearsal", sign.text.strip()))
            elif tag == "wedge" and sign.get("type") in ("crescendo", "diminuendo", "stop"):
                m.signs.append(Sign(onset, "wedge", sign.get("type"), staff))
            elif tag == "pedal" and sign.get("type") in ("start", "stop", "change"):
                if sign.get("type") != "start":
                    m.signs.append(Sign(onset, "pedal", "stop", staff))
                if sign.get("type") != "stop":
                    m.signs.append(Sign(onset, "pedal", "start", staff))
