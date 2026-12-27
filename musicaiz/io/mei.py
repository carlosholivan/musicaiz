"""Dependency-free MEI reader and writer (.mei)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

from ._engraving import (
    CLEF_LINES, TYPES, Engraving, Event, Measure, Part, Pitch, Rhythm, Sign, fill, from_musicxml, to_musicxml, tuplets
)
from .score_data import ScoreData

NAMESPACE = "http://www.music-encoding.org/ns/mei"
_ID = "{http://www.w3.org/XML/1998/namespace}id"
_DURATIONS = {
    "maxima": "maxima", "long": "long", "breve": "breve", "1": "whole", "2": "half", "4": "quarter", "8": "eighth",
    "16": "16th", "32": "32nd", "64": "64th", "128": "128th", "256": "256th", "512": "512th", "1024": "1024th",
}
_ALTERS = {
    "s": 1, "f": -1, "n": 0, "ss": 2, "x": 2, "ff": -2, "xs": 3, "sx": 3, "ts": 3, "tf": -3, "nf": -1, "ns": 1,
    "su": 1, "sd": 1, "fu": -1, "fd": -1, "nu": 0, "nd": 0,
}
_WRITTEN_ACCIDENTALS = {
    "s": "sharp", "f": "flat", "n": "natural", "ss": "sharp-sharp", "x": "double-sharp", "ff": "flat-flat", "nf": "natural-flat",
    "ns": "natural-sharp",
}
_ARTICULATIONS = {
    "acc": "accent", "stacc": "staccato", "ten": "tenuto", "stacciss": "staccatissimo", "marc": "strong-accent",
    "spicc": "spiccato", "ten-stacc": "detached-legato", "scoop": "scoop", "doit": "doit", "plop": "plop",
}
_JUMPS = {"coda": "coda", "segno": "segno", "dalSegno": "dalsegno", "daCapo": "dacapo", "fine": "fine"}
_ONE_OF = ("app", "choice", "subst")  # they have several versions of the same music
_TRANSPARENT = ("lem", "rdg", "sic", "corr", "orig", "reg", "add", "supplied", "unclear", "damage", "restore", "layerDef", "ligature")
_FLAGS = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4, "128th": 5, "256th": 6}


# ---------------------------------------------------------------- reading
def read_mei(file: Union[str, Path]) -> ScoreData:
    """Reads an MEI file with common Western notation.

    The staves inside a brace are one track. When there are several versions of a passage, the first one is read. Neumes,
    tablatures and mensural notation are not supported.
    """
    from .musicxml import parse_musicxml

    return parse_musicxml(load_mei_tree(file))


def load_mei_tree(file: Union[str, Path]) -> ET.Element:
    """An MEI file as a MusicXML tree."""
    try:
        root = ET.fromstring(Path(file).read_bytes())
    except ET.ParseError as error:
        raise ValueError(f"{file} is not valid XML: {error}") from error
    return to_musicxml(parse_mei(root))


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1] if isinstance(element.tag, str) else ""


def _find(element: ET.Element, name: str) -> Optional[ET.Element]:
    return next((e for e in element.iter() if _tag(e) == name), None)


def _text(element: Optional[ET.Element]) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _children(element: ET.Element) -> Iterator[ET.Element]:
    """The children, going into the first version of each passage and into the marks of the editor."""
    for child in element:
        tag = _tag(child)
        if tag in _ONE_OF:
            versions = [v for v in child if _tag(v)]
            best = next((v for v in versions if _tag(v) in ("lem", "corr", "reg", "add")), versions[0] if versions else None)
            if best is not None:
                yield from _children(best)
        elif tag in _TRANSPARENT:
            yield from _children(child)
        elif tag and tag != "del":
            yield child


@dataclass
class _Staff:
    part: int
    number: int  # inside of its part
    key: int = 0
    is_percussion: bool = False
    altered: Dict[Tuple[str, int], int] = field(default_factory=dict)  # by the accidentals of the bar


@dataclass
class _Place:
    """Where an element with an id is."""
    measure: int
    onset: Fraction
    event: Event
    part: int
    staff: int
    voice: str
    pitch: Optional[Pitch] = None


class _Reader:

    def __init__(self, root: ET.Element):
        self.score = Engraving(_text(_find(root, "title")), _text(_find(root, "composer")))
        self.staves: Dict[str, _Staff] = {}
        self.meter = (4, 4)
        self.pending: List[Tuple[Optional[str], str, object]] = []  # signs for the start of the next bar: (staff, kind, value)
        self.places: Dict[str, _Place] = {}
        self.controls: List[Tuple[int, ET.Element]] = []
        self.opens = False
        self.sounding = any("accid.ges" in e.attrib for e in root.iter())
        self.previous: Dict[Tuple[str, str], List[Event]] = {}  # for the signs that repeat a bar

    # ------------------------------------------------------- definitions
    def read_score(self, element: ET.Element) -> None:
        for e in _children(element):
            tag = _tag(e)
            if tag in ("scoreDef", "staffDef", "staffGrp"):
                self.read_definition(e)
            elif tag in ("section", "score", "body", "mdiv", "part", "parts"):
                self.read_score(e)
            elif tag == "ending":
                first = self.count
                self.read_score(e)
                if self.count > first:
                    number = re.findall(r"\d+", e.get("n", "")) or ["1"]
                    for part in self.score.parts:
                        part.measures[first].ending_start = part.measures[-1].ending_stop = ", ".join(number)
            elif tag == "measure":
                self.read_measure(e)

    @property
    def count(self) -> int:
        return len(self.score.parts[0].measures) if self.score.parts else 0

    def read_definition(self, e: ET.Element) -> None:
        if not self.staves:
            self.read_groups(e, None)
        self._attributes(e, None if _tag(e) != "staffDef" else e.get("n"))
        for child in e.iter():
            if child is not e and _tag(child) == "staffDef":
                self._attributes(child, child.get("n"))

    def read_groups(self, e: ET.Element, group: Optional[int]) -> None:
        for child in _children(e):
            tag = _tag(child)
            if tag == "staffGrp":
                symbol = next((s.get("symbol") for s in child if _tag(s) == "grpSym"), child.get("symbol"))
                staves = [s for s in _children(child) if _tag(s) == "staffDef"]
                named = [s for s in staves if _text(next((n for n in s if _tag(n) == "label"), None)) or s.get("label")]
                together = None
                if symbol == "brace" and len(staves) > 1 and len(named) < 2:
                    together = self._new_part(child, staves[0])
                self.read_groups(child, together)
            elif tag == "staffDef" and child.get("n"):
                part = group if group is not None else self._new_part(child, child)
                staff = sum(s.part == part for s in self.staves.values()) + 1
                self.staves[child.get("n")] = _Staff(part, staff)
                self.score.parts[part].staves = staff

    def _new_part(self, e: ET.Element, staff: ET.Element) -> int:
        name = next((_text(n) for n in [*e, *staff] if _tag(n) == "label"), "") or e.get("label", "")
        instrument = next((i for i in [*e, *staff] if _tag(i) == "instrDef"), None)
        program, is_drum = 0, False
        if instrument is not None:
            number = instrument.get("midi.instrnum", "")
            program = min(int(number), 127) if number.isdigit() else 0
            is_drum = instrument.get("midi.channel") == "10"
        transpose = tuple(int(float(staff.get(f"trans.{kind}", 0) or 0)) for kind in ("diat", "semi"))
        self.score.parts.append(Part(name, program, is_drum, transpose=transpose))
        return len(self.score.parts) - 1

    def _attributes(self, e: ET.Element, staff: Optional[str]) -> None:
        """The clef, the key, the metre and the tempo of a definition, in its attributes or in its children."""
        def child(name: str) -> Optional[ET.Element]:
            return next((c for c in e if _tag(c) == name), None)

        clef, key, meter = child("clef"), child("keySig"), child("meterSig")
        if clef is None and e.get("clef.shape"):
            clef = ET.Element("clef", {k[5:]: v for k, v in e.attrib.items() if k.startswith("clef.")})
        if clef is not None:
            self.pending.append((staff, "clef", self._clef(clef, staff)))
        signature = e.get("keysig") or e.get("key.sig") or (key.get("sig") if key is not None else None)
        if key is not None and signature is None:
            accidentals = [a.get("accid") for a in key if _tag(a) == "keyAccid"]
            signature = f"{len(accidentals)}{(accidentals or ['s'])[0]}"
        if signature:
            mode = e.get("key.mode") or (key.get("mode") if key is not None else None) or "major"
            self.pending.append((staff, "key", (_fifths(signature), "minor" if mode == "minor" else "major")))
        count = e.get("meter.count") or (meter.get("count") if meter is not None else None)
        unit = e.get("meter.unit") or (meter.get("unit") if meter is not None else None)
        symbol = e.get("meter.sym") or (meter.get("sym") if meter is not None else None)
        if not count and symbol in ("common", "cut"):
            count, unit = ("4", "4") if symbol == "common" else ("2", "2")
        if count and unit:
            self.meter = sum(int(float(n)) for n in re.findall(r"\d+\.?\d*", count)), int(float(unit))
            self.pending.append((staff, "time", self.meter))
        if e.get("midi.bpm"):
            self.pending.append((None, "tempo", float(e.get("midi.bpm"))))

    def _clef(self, e: ET.Element, staff: Optional[str]) -> Tuple[str, int, int]:
        shape = e.get("shape", "G")
        if shape == "GG":
            return "G", 2, -1
        is_percussion = shape == "perc"
        for name, s in self.staves.items():
            if staff in (None, name):
                s.is_percussion = is_percussion
        octaves = {"8": 1, "15": 2, "22": 3}.get(e.get("dis", ""), 0) * (-1 if e.get("dis.place") == "below" else 1)
        sign = "percussion" if is_percussion else shape if shape in CLEF_LINES else "G"
        line = e.get("line", "")
        return sign, int(line) if line.isdigit() else CLEF_LINES[sign], octaves

    # ------------------------------------------------------- bars
    def read_measure(self, e: ET.Element) -> None:
        if not self.staves:  # the definitions are missing
            for staff in e.iter():
                if _tag(staff) == "staff":
                    self.score.parts.append(Part())
                    self.staves[staff.get("n", "1")] = _Staff(len(self.score.parts) - 1, 1)
        index = self.count
        measures = [Measure(e.get("n", "")) for _ in self.score.parts]
        for part, m in zip(self.score.parts, measures):
            part.measures.append(m)
            m.forward = e.get("left") in ("rptstart", "rptboth") or self.opens
            m.backward = 2 if e.get("right") in ("rptend", "rptboth") else 0
            if index and e.get("left") in ("rptend", "rptboth"):
                part.measures[index - 1].backward = 2
        self.opens = e.get("right") == "rptboth"  # the next bar starts a repeat
        for staff, kind, value in self.pending:
            self._place_sign(measures, staff, kind, value, Fraction(0))
        self.pending = []
        for staff in self.staves.values():
            staff.altered = {}

        full = Fraction(4 * self.meter[0], self.meter[1])
        whole: List[Tuple[Event, List[Event]]] = []
        longest = Fraction(0)
        for staff_element in _children(e):
            tag = _tag(staff_element)
            if tag != "staff":
                self.controls.append((index, staff_element))
                continue
            name = staff_element.get("n", "1")
            staff = self.staves.get(name)
            if staff is None:
                continue
            m = measures[staff.part]
            layers = [layer for layer in _children(staff_element) if _tag(layer) == "layer"]
            for i, layer in enumerate(layers, start=1):
                number = layer.get("n", "")
                voice = str(4 * (staff.number - 1) + (int(number) if number.isdigit() and int(number) else i))
                events = m.voices.setdefault((staff.number, voice), [])
                reader = _Layer(self, name, staff, voice, index, events, m)
                reader.read(layer, Fraction(1), 1, 1, "")
                longest = max(longest, reader.now)
                whole += [(event, events) for event in events if event.whole_bar]
                if reader.repeats:
                    events += [replace(old, slurs=[], pitches=[replace(p) for p in old.pitches])
                               for old in self.previous.get((name, voice), [])]
                self.previous[name, voice] = events
        length = longest or full
        for event, _ in whole:
            event.duration = length
            event.rhythm = Rhythm.of(length)
        for m in measures:
            m.length = length

    def _place_sign(self, measures: List[Measure], staff: Optional[str], kind: str, value, onset: Fraction) -> None:
        for i, m in enumerate(measures):
            found = [s for n, s in self.staves.items() if s.part == i and staff in (None, n)]
            if kind == "tempo":
                found = found[:1] if i == 0 else []
            for s in found:
                if kind == "key":
                    s.key = value[0]
                if s.number == 1 or kind == "clef":
                    m.signs.append(Sign(onset, kind, value, s.number))

    # ------------------------------------------------------- what is written around the notes
    def finish(self) -> Engraving:
        slurs: Dict[int, List[Tuple[_Place, _Place]]] = {}
        for index, e in self.controls:
            self.read_control(index, e, slurs)
        for part, pairs in slurs.items():
            busy: Dict[int, Tuple[int, Fraction]] = {}  # until when each number is used
            for first, last in sorted(pairs, key=lambda p: (p[0].measure, p[0].onset)):
                number = 1
                while busy.get(number, (-1, Fraction(0))) >= (first.measure, first.onset):
                    number += 1
                busy[number] = last.measure, last.onset
                first.event.slurs.append(("start", number))
                last.event.slurs.insert(0, ("stop", number))
        return self.score

    def read_control(self, index: int, e: ET.Element, slurs) -> None:
        tag = _tag(e)
        start, end = (self.places.get((e.get(name) or "").lstrip("#")) for name in ("startid", "endid"))
        staff = self.staves.get((e.get("staff") or "").split(" ")[0])
        if staff is None:
            staff = _Staff(start.part, start.staff) if start else next(iter(self.staves.values()))
        if tag == "slur":
            start = start or self._note_at(staff, index, self._time(e.get("tstamp"), index))
            if end is None and e.get("tstamp2"):
                end = self._note_at(staff, *self._later(e.get("tstamp2"), index))
            if start and end and start.event is not end.event:
                slurs.setdefault(staff.part, []).append((start, end))
            return
        if tag == "tie":
            if start and end and start.event.pitches and end.event.pitches:
                first = start.pitch or start.event.pitches[0]
                last = end.pitch or next((p for p in end.event.pitches if (p.step, p.octave) == (first.step, first.octave)), None)
                if last is not None:
                    first.start = last.stop = True
            return
        onset = start.onset if start else self._time(e.get("tstamp"), index)
        if start:
            index = start.measure

        def add(kind: str, value, index: int = index, onset: Fraction = onset) -> None:
            part = 0 if kind == "tempo" else staff.part
            measures = self.score.parts[part].measures
            if index < len(measures):
                measures[index].signs.append(Sign(min(onset, measures[index].length), kind, value, staff.number if part == staff.part else 1))

        text = _text(e)
        if tag == "dynam" and text:
            add("dynamics", text)
        elif tag == "hairpin" and e.get("form") in ("cres", "dim"):
            if end is not None:
                stop = end.measure, end.event.end
            elif e.get("tstamp2"):
                stop = self._later(e.get("tstamp2"), index)
            else:
                return
            add("wedge", "crescendo" if e.get("form") == "cres" else "diminuendo")
            add("wedge", "stop", *stop)
        elif tag == "pedal" and e.get("func", "sustain") == "sustain":
            if e.get("dir") in ("up", "bounce", "half"):
                add("pedal", "stop")
            if e.get("dir") in ("down", "bounce", "half"):
                add("pedal", "start")
        elif tag == "tempo":
            bpm = e.get("midi.bpm")
            if bpm is None and e.get("mm") and e.get("mm.unit") in _DURATIONS:
                dots = int(e.get("mm.dots", 0))
                bpm = float(e.get("mm")) * float(TYPES[_DURATIONS[e.get("mm.unit")]] * (2 - Fraction(1, 2 ** dots)))
            if bpm is not None and float(bpm) > 0:
                add("tempo", float(bpm))
            words = re.sub(r"[^\w\s.,()'-]|=?\s*\d+", "", text).strip(" .,()")
            if len(words) > 2:
                add("words", words)
        elif tag == "dir" and text:
            from .musicxml import _WORDS

            jump = next((kind for kind, pattern in _WORDS if pattern.fullmatch(text)), None)
            add("jump" if jump else "words", jump or text)
        elif tag == "repeatMark" and e.get("func") in _JUMPS:
            jump = "tocoda" if text.lower().startswith("to") else _JUMPS[e.get("func")]
            add("jump", jump)
        elif tag == "reh" and text:
            add("rehearsal", text)
        elif tag == "breath" or tag == "caesura":
            place = start or self._note_before(staff, index, onset)
            if place:
                place.event.articulations += ("breath-mark" if tag == "breath" else "caesura",)
        elif tag in ("fermata", "trill", "mordent", "turn", "arpeg", "fing", "ornam"):
            places = [start] if start else [
                self.places[i.lstrip("#")] for i in (e.get("plist") or "").split() if i.lstrip("#") in self.places]
            places = places or [p for p in [self._note_at(staff, index, onset)] if p]
            for event in {id(p.event): p.event for p in places}.values():
                if tag in ("fermata", "arpeg"):
                    name = "fermata" if tag == "fermata" else "arpeggiate"
                    if name not in event.articulations:
                        event.articulations += (name,)
                elif tag == "fing":
                    if event.pitches:
                        (start and start.pitch or event.pitches[0]).fingering = text
                elif tag != "ornam":
                    lower, upper = {
                        "trill": ("trill-mark", "trill-mark"), "mordent": ("mordent", "inverted-mordent"),
                        "turn": ("inverted-turn", "turn"),
                    }[tag]
                    default = "lower" if tag == "mordent" else "upper"
                    event.ornaments += (lower if e.get("form", default) == "lower" else upper,)

    def _unit(self, index: int) -> int:
        """The unit of the metre of a bar."""
        for m in reversed(self.score.parts[0].measures[:index + 1]):
            for sign in m.signs:
                if sign.kind == "time":
                    return sign.value[1]
        return 4

    def _time(self, tstamp: Optional[str], index: int) -> Fraction:
        """The first beat is 1. What is before it is at the bar line."""
        beat = Fraction(tstamp).limit_denominator(1000) if tstamp else Fraction(1)
        return max((beat - 1) * 4 / self._unit(index), Fraction(0))

    def _later(self, tstamp: str, index: int) -> Tuple[int, Fraction]:
        bars, _, beat = tstamp.rpartition("m+")
        index = min(index + int(bars or 0), self.count - 1)
        return index, self._time(beat, index)

    def _note_at(self, staff: _Staff, index: int, onset: Fraction) -> Optional[_Place]:
        m = self.score.parts[staff.part].measures[index]
        for (number, voice), events in sorted(m.voices.items()):
            for event in events:
                if number == staff.number and event.onset == onset and event.pitches and not event.grace:
                    return _Place(index, onset, event, staff.part, number, voice)
        return None

    def _note_before(self, staff: _Staff, index: int, onset: Fraction) -> Optional[_Place]:
        m = self.score.parts[staff.part].measures[index]
        found = [
            (event.onset, event, voice) for (number, voice), events in m.voices.items() for event in events
            if number == staff.number and event.onset < onset and event.pitches
        ]
        if not found:
            return None
        _, event, voice = max(found, key=lambda f: f[0])
        return _Place(index, event.onset, event, staff.part, staff.number, voice)


class _Layer:
    """Reads the notes of a voice in a bar."""

    def __init__(self, reader: _Reader, name: str, staff: _Staff, voice: str, index: int, events: List[Event], measure: Measure):
        self.reader, self.name, self.staff, self.voice = reader, name, staff, voice
        self.index, self.events, self.measure = index, events, measure
        self.now = Fraction(0)
        self.repeats = False

    def read(self, element: ET.Element, ratio: Fraction, actual: int, normal: int, grace: str) -> None:
        for e in _children(element):
            tag = _tag(e)
            if tag in ("note", "chord", "rest", "space"):
                self.read_event(e, ratio, actual, normal, grace)
            elif tag in ("mRest", "mSpace", "multiRest"):
                self.events.append(Event(self.now, Fraction(0), hidden=tag == "mSpace", whole_bar=True))
            elif tag == "tuplet":
                num, base = int(e.get("num", 3)), int(e.get("numbase", 2))
                self.read(e, ratio * base / num, actual * num, normal * base, grace)
            elif tag == "beam":
                first = len(self.events)
                self.read(e, ratio, actual, normal, grace)
                _set_beams([x for x in self.events[first:] if not x.grace])
            elif tag == "graceGrp":
                kind = e.get("grace", "unacc")
                self.read(e, ratio, actual, normal, "slash" if kind == "unacc" else "plain")
            elif tag in ("bTrem", "fTrem"):
                first = len(self.events)
                # the two notes of a fingered tremolo are written with the duration of both together
                two = 2 if tag == "fTrem" else 1
                self.read(e, ratio / two, actual * two, normal, grace)
                stem = e.get("unitdur", "")
                for event in self.events[first:] if tag == "bTrem" else ():
                    strokes = {"8": 1, "16": 2, "32": 3, "64": 4}.get(stem, 3) - _FLAGS.get(event.rhythm.type, 0)
                    event.ornaments += (f"tremolo-{max(1, strokes)}",)
            elif tag == "clef":
                self.measure.signs.append(Sign(self.now, "clef", self.reader._clef(e, self.name), self.staff.number))
            elif tag == "mRpt":
                self.repeats = True

    def read_event(self, e: ET.Element, ratio: Fraction, actual: int, normal: int, grace: str) -> None:
        tag = _tag(e)
        notes = [n for n in _children(e) if _tag(n) == "note"] if tag == "chord" else [e] if tag == "note" else []
        kind = e.get("dur") or next((n.get("dur") for n in notes if n.get("dur")), None) or e.get("dur.ges", "4")
        dots = e.get("dots") or next((n.get("dots") for n in notes if n.get("dots")), None)
        dots = int(dots) if dots else sum(_tag(d) == "dot" for d in e)
        rhythm = Rhythm(_DURATIONS.get(kind, "quarter"), dots, actual, normal)
        written = e.get("grace") or next((n.get("grace") for n in notes if n.get("grace")), None)
        if written:
            # in MEI, "acc" takes its time from the note before, and "unacc" from the next one. What says if it is
            # drawn with a slash is its stem
            grace = "slash" if e.get("stem.mod") == "1slash" or written == "unacc" else "plain"
        event = Event(
            self.now, Fraction(0) if grace else TYPES[rhythm.type] * (2 - Fraction(1, 2 ** dots)) * ratio, rhythm=rhythm,
            grace=grace, hidden=tag == "space" or e.get("visible") == "false", stem=e.get("stem.dir", ""),
        )
        if event.stem not in ("up", "down"):
            event.stem = ""
        place = _Place(self.index, self.now, event, self.staff.part, self.staff.number, self.voice)
        for n in notes:
            pitch = self.read_pitch(n, e)
            if pitch is None:
                continue
            event.pitches.append(pitch)
            if n.get(_ID):
                self.reader.places[n.get(_ID)] = replace(place, pitch=pitch)
        if e.get(_ID) and tag != "note":
            self.reader.places[e.get(_ID)] = place
        for n in [e, *notes] if tag == "chord" else [e]:
            names = (n.get("artic") or "").split()
            names += [a for child in _children(n) if _tag(child) == "artic" for a in (child.get("artic") or "").split()]
            event.articulations += tuple(
                _ARTICULATIONS[a] for a in names if a in _ARTICULATIONS and _ARTICULATIONS[a] not in event.articulations)
            if n.get("fermata") and "fermata" not in event.articulations:
                event.articulations += ("fermata",)
            for verse in _children(n):
                if _tag(verse) == "verse":
                    text = _syllables([s for s in verse.iter() if _tag(s) == "syl"])
                    if text:
                        number = verse.get("n", "")
                        event.lyrics[int(number) if number.isdigit() else len(event.lyrics) + 1] = text
                elif _tag(verse) == "syl" and _syllables([verse]):
                    event.lyrics[1] = _syllables([verse])
        self.events.append(event)
        self.now += event.duration

    def read_pitch(self, n: ET.Element, chord: ET.Element) -> Optional[Pitch]:
        name, octave = n.get("pname"), n.get("oct.ges") or n.get("oct")
        drum = n.get("pnum")
        if self.staff.is_percussion and drum and drum.isdigit():
            return Pitch((name or "c").upper(), 0, int(octave or 5), drum=int(drum))
        if not name or not octave:
            if self.staff.is_percussion:
                return Pitch("C", 0, 5, drum=38)
            return None
        step, octave = name.upper(), int(octave)
        accid = next((a for a in n if _tag(a) == "accid"), None)
        drawn = n.get("accid") or (accid.get("accid") if accid is not None else None)
        sounding = n.get("accid.ges") or (accid.get("accid.ges") if accid is not None else None)
        place = step, octave
        if sounding or drawn:
            alter = _ALTERS.get(sounding or drawn, 0)
            self.staff.altered[place] = alter
        elif self.reader.sounding:
            alter = 0
        else:  # the file does not say it, so it depends on the key and on what is before in the bar
            from .musicxml import _key_alter

            alter = self.staff.altered.get(place, _key_alter(step, self.staff.key))
        tie = n.get("tie") or chord.get("tie") or ""
        fingering = next((_text(f) for f in n if _tag(f) == "fing"), "")
        return Pitch(
            step, alter, octave, stop=any(t in tie for t in "mt"), start=any(t in tie for t in "im"),
            accidental=_WRITTEN_ACCIDENTALS.get(drawn or "", ""), fingering=fingering,
        )


def _syllables(elements: List[ET.Element]) -> str:
    texts = [_text(s) for s in elements if _text(s)]
    if not texts:
        return ""
    first, last = elements[0], elements[-1]
    before = "-" if first.get("wordpos") in ("m", "t") else ""
    after = "-" if last.get("wordpos") in ("i", "m") or last.get("con") == "d" else ""
    return before + " ".join(texts) + after


def _fifths(signature: str) -> int:
    """The number of sharps, or of flats as a negative number, of a signature such as ``2f``."""
    found = re.match(r"(\d+)([sf]?)", signature)
    return 0 if found is None else int(found[1]) * (-1 if found[2] == "f" else 1)


def _set_beams(events: List[Event]) -> None:
    """The beams of each note, from its duration and the ones of its neighbours."""
    flags = [_FLAGS.get(e.rhythm.type, 0) if e.pitches else 0 for e in events]
    notes = [i for i, f in enumerate(flags) if f]
    if len(notes) < 2:
        return
    for k, i in enumerate(notes):
        before = flags[notes[k - 1]] if k else 0
        after = flags[notes[k + 1]] if k + 1 < len(notes) else 0
        events[i].beams = [
            "continue" if before >= level <= after else "end" if before >= level else "begin" if after >= level
            else "backward hook" if k else "forward hook" for level in range(1, flags[i] + 1)
        ]


def parse_mei(root: ET.Element) -> Engraving:
    """Reads an MEI tree."""
    if _tag(root) != "mei" or _find(root, "score") is None:
        raise ValueError("The file is XML, but not an MEI score.")
    reader = _Reader(root)
    for score in root.iter():
        if _tag(score) == "score":
            reader.read_score(score)
    return reader.finish()


# ---------------------------------------------------------------- writing
def write_mei(score: ScoreData, file: Union[str, Path], title: str = "") -> None:
    """Writes an MEI file, version 5."""
    from .musicxml import build_musicxml

    save_mei_tree(build_musicxml(score, title), file)


def save_mei_tree(root: ET.Element, file: Union[str, Path]) -> None:
    """Writes a MusicXML tree as an MEI file."""
    tree = build_mei(from_musicxml(root))
    ET.indent(tree)
    text = ET.tostring(tree, encoding="unicode")
    Path(file).write_text(f'<?xml version="1.0" encoding="UTF-8"?>\n{text}\n', encoding="utf-8")


def _sub(parent: ET.Element, tag: str, text: Optional[str] = None, **attributes) -> ET.Element:
    e = ET.SubElement(parent, tag, {k.replace("__", ":").replace("_", "."): str(v) for k, v in attributes.items() if v not in (None, "")})
    e.text = text
    return e


def build_mei(score: Engraving) -> ET.Element:
    """The MEI tree of a score."""
    from .musicxml import _Curves

    root = ET.Element("mei", {"xmlns": NAMESPACE, "meiversion": "5.0"})
    description = _sub(_sub(root, "meiHead"), "fileDesc")
    titles = _sub(description, "titleStmt")
    _sub(titles, "title", score.title or None)
    if score.composer:
        _sub(titles, "composer", score.composer)
    _sub(description, "pubStmt")
    body = _sub(_sub(_sub(_sub(root, "music"), "body"), "mdiv"), "score")

    first: List[int] = []  # the number of the first staff of each part
    for part in score.parts:
        first.append(sum(p.staves for p in score.parts[:len(first)]) + 1)
    initial = [[s for s in p.measures[0].signs if s.onset == 0] if p.measures else [] for p in score.parts]
    definition = _sub(body, "scoreDef")
    meter = next((s.value for signs in initial for s in signs if s.kind == "time"), None)
    groups = _sub(definition, "staffGrp", symbol="bracket" if len(score.parts) > 1 else None)
    for i, (part, signs, number) in enumerate(zip(score.parts, initial, first)):
        group = groups
        instrument = dict(midi_channel=10 if part.is_drum else None, midi_instrnum=part.program)
        if part.staves > 1:
            group = _sub(groups, "staffGrp", symbol="brace", bar_thru="true")
            _sub(group, "label", part.name or None)
            _sub(group, "instrDef", **instrument)
        for staff in range(1, part.staves + 1):
            diatonic, chromatic = part.transpose
            d = _sub(group, "staffDef", n=number + staff - 1, lines=5, trans_diat=diatonic or None, trans_semi=chromatic or None)
            if part.staves == 1:
                _sub(d, "label", part.name or None)
                _sub(d, "instrDef", **instrument)
            clef = next((s.value for s in signs if s.kind == "clef" and (s.staff or 1) == staff), ("G", 2, 0))
            _write_clef(d, clef)
            for key in [s.value for s in signs if s.kind == "key"][-1:]:
                _write_key(d, key)
            if meter:
                _sub(d, "meterSig", count=meter[0], unit=meter[1])

    # every note has a name, so that the slurs and the rest can say where they are
    names: Dict[int, str] = {}
    slurs: Dict[int, List[Tuple[Event, Event]]] = {}
    ties: Dict[int, List[Tuple[str, str]]] = {}  # the names of the two notes, by the first event
    for part in score.parts:
        curves = _Curves()
        for index, m in enumerate(part.measures):
            for (_, voice), events in sorted(m.voices.items()):
                for event in events:
                    names[id(event)] = f"n{len(names) + 1}"
                    curves.read(event.slurs, voice, event, (index, event.onset))
        _join_ties(part, names, ties)
        for start, end in curves.pairs:
            slurs.setdefault(id(start[1]), []).append((start[1], end[1]))

    section = _sub(body, "section")
    place = section
    for index in range(max((len(p.measures) for p in score.parts), default=0)):
        measures = [p.measures[index] if index < len(p.measures) else Measure() for p in score.parts]
        one = measures[0]
        if one.ending_start:
            place = _sub(section, "ending", n=one.ending_start)
        if index:
            _write_changes(place, score.parts, measures, first)
        signs = dict(left="rptstart" if one.forward else None, right="rptend" if one.backward else None)
        measure = _sub(place, "measure", n=one.number or index + 1, **signs)
        length = max(m.length for m in measures)
        after = ET.Element("after")  # the signs go after the staves
        beats, unit = _meter(score.parts[0].measures, index)
        # the length of a silent bar is the one of its time signature if nothing says another thing
        silent = not any(e.pitches for m in measures for events in m.voices.values() for e in events)
        short = silent and length != Fraction(4 * beats, unit)
        for part, m, number in zip(score.parts, measures, first):
            for staff in range(1, part.staves + 1):
                element = _sub(measure, "staff", n=number + staff - 1)
                clefs = [s for s in m.signs if s.kind == "clef" and (s.staff or 1) == staff and 0 < s.onset < length]
                streams = [
                    stream for (s, _), events in sorted(m.voices.items()) if s == staff
                    for stream in fill([e for e in events if e.duration or e.grace], length)
                ]
                for n, stream in enumerate(streams or [[]], start=1):
                    layer = _sub(element, "layer", n=n)
                    if short:
                        stream = stream or [Event(Fraction(0), length, rhythm=Rhythm.of(length))]
                        _write_layer(layer, stream, [], names)
                    elif not stream or len(stream) == 1 and not stream[0].pitches:
                        _sub(layer, "mRest" if not stream or not stream[0].hidden else "mSpace")
                    else:
                        _write_layer(layer, stream, clefs if n == 1 else [], names)
                    for event in stream:
                        _write_signs_of_note(after, event, number + staff - 1, names, slurs, ties)
            _write_signs(after, m, part, number, index, unit, score.parts)
        measure.extend(after)
        if one.ending_stop:
            place = section
    return root


def _join_ties(part: Part, names: Dict[int, str], ties: Dict[int, List[Tuple[str, str]]]) -> None:
    """Finds the note where each tie ends: the same one, just after it, and in the same voice if it can be."""
    now = Fraction(0)
    ends: Dict[Tuple[Fraction, str, int, int], List[Tuple[str, str]]] = {}  # by time and pitch: voice and name
    starts = []
    for m in part.measures:
        for (_, voice), events in sorted(m.voices.items()):
            for event in events:
                for i, p in enumerate(event.pitches, start=1):
                    name = f"#{names[id(event)]}" + (f"-{i}" if len(event.pitches) > 1 else "")
                    pitch = p.step, p.alter, p.octave
                    if p.stop:
                        ends.setdefault((now + event.onset, *pitch), []).append((voice, name))
                    if p.start:
                        starts.append((now + event.end, pitch, voice, name, event))
        now += m.length
    for time, pitch, voice, name, event in starts:
        found = ends.get((time, *pitch))
        if found:
            other = next((f for f in found if f[0] == voice), found[0])
            found.remove(other)
            ties.setdefault(id(event), []).append((name, other[1]))


def _meter(measures: List[Measure], index: int) -> Tuple[int, int]:
    """The time signature of a bar."""
    return next((s.value[:2] for m in reversed(measures[:index + 1]) for s in m.signs if s.kind == "time"), (4, 4))


def _write_clef(parent: ET.Element, clef: Tuple[str, int, int]) -> ET.Element:
    sign, line, octaves = clef
    if sign not in ("G", "F", "C"):
        return _sub(parent, "clef", shape="perc")
    displaced = {1: "8", 2: "15", 3: "22"}.get(abs(octaves))
    return _sub(parent, "clef", shape=sign, line=line, dis=displaced, dis_place=displaced and ("above" if octaves > 0 else "below"))


def _write_key(parent: ET.Element, key: Tuple[int, str]) -> None:
    fifths, mode = key
    _sub(parent, "keySig", sig=f"{abs(fifths)}{'s' if fifths > 0 else 'f' if fifths else ''}", mode=mode)


def _write_changes(parent: ET.Element, parts: List[Part], measures: List[Measure], first: List[int]) -> None:
    """The keys, the metres and the clefs that change at the start of a bar."""
    meter = next((s.value for m in measures for s in m.signs if s.kind == "time" and s.onset == 0), None)
    changes = []
    for part, m, number in zip(parts, measures, first):
        keys = [s.value for s in m.signs if s.kind == "key" and s.onset == 0][-1:]
        for staff in range(1, part.staves + 1):
            clefs = [s.value for s in m.signs if s.kind == "clef" and s.onset == 0 and (s.staff or 1) == staff][-1:]
            if keys or clefs:
                changes.append((number + staff - 1, clefs, keys))
    if meter is None and not changes:
        return
    definition = _sub(parent, "scoreDef")
    if meter:
        _sub(definition, "meterSig", count=meter[0], unit=meter[1])
    if changes:
        group = _sub(definition, "staffGrp")
        for number, clefs, keys in changes:
            d = _sub(group, "staffDef", n=number, lines=5)
            for clef in clefs:
                _write_clef(d, clef)
            for key in keys:
                _write_key(d, key)


def _write_layer(layer: ET.Element, stream: List[Event], clefs: List[Sign], names: Dict[int, str]) -> None:
    """The notes of a voice, inside of their beams and tuplets."""
    spans: List[Tuple[int, int, str]] = []
    begin = None
    for i, event in enumerate(stream):
        first = event.beams[0] if event.beams else ""
        if first == "begin":
            begin = i
        elif first == "end" and begin is not None:
            spans.append((begin, i + 1, "beam"))
            begin = None
    # a beam that crosses a tuplet cannot be written
    groups = [(a, b, "tuplet") for a, b in tuplets(stream)]
    spans = groups + [
        b for b in spans if not any(t[0] < b[0] < t[1] < b[1] or b[0] < t[0] < b[1] < t[1] for t in groups)]
    spans.sort(key=lambda s: (s[0], -s[1], s[2] != "tuplet"))
    clefs = sorted(clefs, key=lambda s: s.onset)

    stack: List[Tuple[int, ET.Element]] = [(len(stream), layer)]
    for i, event in enumerate(stream):
        while stack[-1][0] <= i:
            stack.pop()
        while clefs and clefs[0].onset <= event.onset:
            _write_clef(stack[-1][1], clefs.pop(0).value)
        while spans and spans[0][0] == i:
            _, end, kind = spans.pop(0)
            values = dict(num=event.rhythm.actual, numbase=event.rhythm.normal) if kind == "tuplet" else {}
            stack.append((end, _sub(stack[-1][1], kind, **values)))
        _write_event(stack[-1][1], event, names[id(event)] if id(event) in names else "")


def _write_event(parent: ET.Element, event: Event, name: str) -> None:
    kinds = {v: k for k, v in _DURATIONS.items()}
    values = dict(dur=kinds[event.rhythm.type], dots=event.rhythm.dots or None)
    if name:
        values["xml__id"] = name
    if not event.pitches:
        _sub(parent, "space" if event.hidden else "rest", **values)
        return
    tremolo = next((int(o.partition("-")[2]) for o in event.ornaments if re.fullmatch(r"tremolo-\d", o)), 0)
    if tremolo and not event.grace:
        units = {1: "8", 2: "16", 3: "32", 4: "64", 5: "128", 6: "256"}
        parent = _sub(parent, "bTrem", unitdur=units[min(6, max(1, tremolo + _FLAGS.get(event.rhythm.type, 0)))])
    if event.grace:
        values["grace"] = "unacc" if event.grace == "slash" else "acc"
    values.update(stem_dir=event.stem, visible="false" if event.hidden else None)
    signs = {v: k for k, v in _ARTICULATIONS.items()}
    values["artic"] = " ".join(signs[a] for a in event.articulations if a in signs)
    chord = _sub(parent, "chord", **values) if len(event.pitches) > 1 else None
    for i, pitch in enumerate(event.pitches, start=1):
        if chord is None:
            note = _sub(parent, "note", **values)
        else:
            note = _sub(chord, "note", **({"xml__id": f"{name}-{i}"} if name else {}))
        note.set("pname", pitch.step.lower())
        note.set("oct", str(pitch.octave))
        if pitch.drum is not None:
            note.set("pnum", str(pitch.drum))
        drawn = {"sharp-sharp": "ss", "double-sharp": "x"}.get(pitch.accidental) or next(
            (k for k, v in _WRITTEN_ACCIDENTALS.items() if v == pitch.accidental), None)
        if drawn:
            _sub(note, "accid", accid=drawn)
        if pitch.alter and not (drawn and _ALTERS[drawn] == pitch.alter) or drawn and _ALTERS[drawn] != pitch.alter:
            sounding = {-3: "tf", -2: "ff", -1: "f", 0: "n", 1: "s", 2: "ss", 3: "ts"}[pitch.alter]
            (note.find("accid") if drawn else note).set("accid.ges", sounding)
    owner = chord if chord is not None else note
    for verse, text in sorted(event.lyrics.items()):
        starts, ends = not text.startswith("-"), not text.endswith("-")
        position = {(True, True): None, (True, False): "i", (False, False): "m", (False, True): "t"}[starts, ends]
        _sub(_sub(owner, "verse", n=verse), "syl", text.strip("-"), wordpos=position, con=None if ends else "d")


def _write_signs_of_note(after: ET.Element, event: Event, staff: int, names: Dict[int, str], slurs, ties) -> None:
    name = f"#{names.get(id(event), '')}"
    for start, end in ties.get(id(event), ()):
        _sub(after, "tie", startid=start, endid=end, staff=staff)
    for start, end in slurs.get(id(event), ()):
        _sub(after, "slur", startid=name, endid=f"#{names[id(end)]}", staff=staff)
    here = dict(startid=name, staff=staff)
    for articulation in event.articulations:
        tag = {"fermata": "fermata", "arpeggiate": "arpeg", "breath-mark": "breath", "caesura": "caesura"}.get(articulation)
        if tag:
            _sub(after, tag, **here)
    for ornament in event.ornaments:
        tag, form = {
            "trill-mark": ("trill", None), "mordent": ("mordent", "lower"), "inverted-mordent": ("mordent", "upper"),
            "turn": ("turn", "upper"), "inverted-turn": ("turn", "lower"),
        }.get(ornament, (None, None))
        if tag:
            _sub(after, tag, form=form, **here)
    for i, pitch in enumerate(event.pitches, start=1):
        if pitch.fingering:
            target = name if len(event.pitches) == 1 else f"{name}-{i}"
            _sub(after, "fing", pitch.fingering, startid=target, staff=staff)


def _write_signs(after: ET.Element, m: Measure, part: Part, first: int, index: int, unit: int, parts: List[Part]) -> None:
    def beat(onset: Fraction, unit: int = unit) -> str:
        return f"{float(onset * unit / 4) + 1:.5g}"

    for sign in m.signs:
        here = dict(tstamp=beat(sign.onset), staff=first + min(sign.staff or 1, part.staves) - 1)
        if sign.kind == "dynamics":
            _sub(after, "dynam", sign.value, place="below", **here)
        elif sign.kind == "words":
            _sub(after, "dir", sign.value, place="above", **here)
        elif sign.kind == "rehearsal":
            _sub(after, "reh", sign.value, **here)
        elif sign.kind == "tempo":
            _sub(after, "tempo", None, place="above", midi_bpm=f"{sign.value:g}", mm=f"{sign.value:g}", mm_unit=4, **here)
        elif sign.kind == "pedal":
            here["staff"] = first + (sign.staff or part.staves) - 1
            _sub(after, "pedal", dir="down" if sign.value == "start" else "up", **here)
        elif sign.kind == "jump":
            func = {v: k for k, v in _JUMPS.items()}.get(sign.value, "coda")
            _sub(after, "repeatMark", "To Coda" if sign.value == "tocoda" else None, func=func, **here)
        elif sign.kind == "wedge" and sign.value != "stop":
            for later, other in enumerate(part.measures[index:]):
                stops = [
                    s.onset for s in other.signs if s.kind == "wedge" and s.value == "stop" and (s.staff or 1) == (sign.staff or 1)
                    and (later or s.onset > sign.onset)
                ]
                if stops:
                    end = f"{later}m+{beat(min(stops), _meter(parts[0].measures, index + later)[1])}"
                    _sub(after, "hairpin", form="cres" if sign.value == "crescendo" else "dim", tstamp2=end, **here)
                    break
