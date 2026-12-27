"""Dependency-free Humdrum reader and writer, for the ``**kern`` representation (.krn and .kern)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

from ._engraving import (
    CLEF_LINES, TYPES, Engraving, Event, Measure, Part, Pitch, Rhythm, Sign, draw_accidentals, fill, from_musicxml, to_musicxml
)
from .repeats import RepeatMark, play_order
from .score_data import ScoreData

# the codes of the most usual instruments, with their General MIDI programs. The first one of each program is the one to write
_INSTRUMENTS = {
    "piano": 0, "forte": 0, "cemba": 6, "clavi": 7, "celes": 8, "vibra": 11, "marim": 12, "xylo": 13, "organ": 19,
    "accor": 21, "guitr": 24, "liuto": 24, "lute": 24, "bguit": 33, "violn": 40, "viola": 41, "cello": 42, "gamba": 42,
    "vox": 52, "soprn": 52, "mezzo": 52, "calto": 52, "alto": 52, "tenor": 52, "barit": 52, "bass": 52, "canto": 52,
    "cbass": 43, "arpa": 46, "harp": 46, "timpa": 47, "tromp": 56, "tromb": 57, "tuba": 58, "cor": 60, "corno": 60,
    "sopsx": 64, "altsx": 65, "tensx": 66, "barsx": 67, "oboe": 68, "cangl": 69, "fagot": 70, "clars": 71, "picco": 72,
    "flt": 73, "flds": 74, "recor": 74, "sitar": 104, "banjo": 105, "koto": 107,
}
_KEYBOARDS = {"piano", "forte", "cemba", "clavi", "celes", "organ", "accor", "arpa", "harp", "marim"}
_ARTICULATIONS = (  # in the order in which they are looked for
    ("^^", "strong-accent"), ("^", "accent"), ("'", "staccato"), ("~", "tenuto"), ("`", "staccatissimo"),
    (";", "fermata"), (":", "arpeggiate"), (",", "breath-mark"), ("s", "spiccato"),
)
_ORNAMENTS = {
    "T": "trill-mark", "t": "trill-mark", "S": "turn", "$": "inverted-turn", "M": "mordent", "m": "mordent",
    "W": "inverted-mordent", "w": "inverted-mordent",
}
_ACCIDENTALS = {"-": -1, "#": 1, "n": 0}
_DYNAMICS = re.compile(r"(p{1,6}|m[pf]|s?f{1,6}[pz]?p?|rfz?|fz|fp|n)(?![a-z])")
_SHARPS, _FLATS = "fcgdaeb", "beadgcf"
_KEY = re.compile(r"\*([A-Ga-g])([#-]?):.*")


# ---------------------------------------------------------------- reading
def read_kern(file: Union[str, Path]) -> ScoreData:
    """Reads the ``**kern`` spines of a Humdrum file, with their dynamics and lyrics.

    The staves of a keyboard, or the ones with the same ``*part``, are one track. The repeats come from the bar lines and
    from the expansion list (``*>[A,A,B]``). The analytical spines, such as ``**harm``, are not read.
    """
    from .musicxml import parse_musicxml

    return parse_musicxml(load_kern_tree(file))


def load_kern_tree(file: Union[str, Path]) -> ET.Element:
    """A Humdrum file as a MusicXML tree."""
    data = Path(file).read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return to_musicxml(parse_kern(text))


@dataclass
class _Column:
    """A spine of the start of the file, with everything that comes from it."""
    kind: str
    owner: Optional["_Column"] = None  # the staff of a spine of dynamics or lyrics
    verse: int = 1
    voices: Dict[str, List[Event]] = field(default_factory=dict)  # with the time from the start of the piece
    signs: List[Sign] = field(default_factory=list)
    code: str = ""
    name: str = ""
    part: str = ""
    slurs: List[int] = field(default_factory=list)  # the numbers of the ones that are open


@dataclass
class _Path:
    """One of the paths of a spine, which can be split."""
    column: _Column
    end: Fraction = Fraction(0)  # of its last note
    beams: int = 0


def parse_kern(text: str) -> Engraving:
    """Reads the text of a Humdrum file."""
    score = Engraving()
    columns: List[_Column] = []
    paths: List[_Path] = []
    now = last = Fraction(0)  # the time of the next row with notes, and the one of the last row
    bars: List[Tuple[Fraction, str]] = []  # the time and the text of each bar line
    sections: List[Tuple[Fraction, str]] = []
    expansion: List[str] = []
    ended = False

    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if line.startswith("!"):
            if line.startswith("!!!OTL") and not score.title:
                score.title = line.partition(":")[2].strip()
            elif line.startswith("!!!COM") and not score.composer:
                score.composer = line.partition(":")[2].strip()
            continue
        tokens = re.split(r"\t+", line.rstrip("\r\n"))
        if line.startswith("**"):
            if paths and not ended:
                raise ValueError(f"Line {number}: a new spine starts before the end of the others.")
            if not columns:
                columns = _columns(tokens)
            # when a piece has several movements, their spines are the same ones again
            paths = [_Path(c, now) for c in columns] if len(tokens) == len(columns) else []
            ended = not paths
            continue
        if ended or not columns:
            continue
        if len(tokens) != len(paths):
            raise ValueError(f"Line {number} has {len(tokens)} columns, but there are {len(paths)} spines.")
        if tokens[0].startswith("="):
            now = max([p.end for p in paths if p.column.kind == "**kern"], default=now)
            bars.append((now, next((t for p, t in zip(paths, tokens) if p.column.kind == "**kern"), tokens[0])))
        elif tokens[0].startswith("*"):
            for path, token in zip(paths, tokens):
                if token.startswith("*>"):
                    if path is paths[0]:
                        if token.startswith("*>["):
                            expansion = token[3:].rstrip("]").split(",")
                        elif "[" not in token:
                            sections.append((now, token[2:]))
                else:
                    _interpret(token, path.column, now)
            paths = _move_paths(paths, tokens, number)
            ended = not paths
        else:
            row = [(p, t) for p, t in zip(paths, tokens) if p.column.kind == "**kern" and t not in (".", "")]
            timed = [(p, t) for p, t in row if not re.search(r"q", t)]
            if timed:
                last = now
            place = now if row else last
            seen: Counter = Counter()
            for path, token in zip(paths, tokens):
                column = path.column
                seen[id(column)] += 1
                if token in (".", ""):
                    continue
                if column.kind == "**kern":
                    _read_token(token, path, str(seen[id(column)]), now, columns, number)
                elif column.kind == "**dynam" and column.owner is not None:
                    _read_dynamics(token, column, place)
                elif column.owner is not None:
                    column.signs.append(Sign(place, "syllable", token))
            ends = [p.end for p in paths if p.column.kind == "**kern" and p.end > now]
            if timed and ends:
                now = min(ends)

    staves = [c for c in columns if c.kind == "**kern"]
    if not staves:
        raise ValueError("There are not any **kern spines in the file.")
    for column in columns:
        if column.owner is not None:
            _join_text(column)
    end = max((e.end for c in staves for v in c.voices.values() for e in v), default=Fraction(0))
    _build(score, staves, bars, sections, expansion, end)
    for part in score.parts:
        draw_accidentals(part)
    return score


def _columns(tokens: List[str]) -> List[_Column]:
    columns: List[_Column] = []
    staff, verses = None, 0
    for token in tokens:
        column = _Column(token.strip())
        if column.kind == "**kern":
            staff, verses = column, 0
        elif column.kind in ("**text", "**silbe", "**dynam"):
            column.owner = staff
            if column.kind != "**dynam":
                verses += 1
                column.verse = verses
        columns.append(column)
    return columns


def _move_paths(paths: List[_Path], tokens: List[str], line: int) -> List[_Path]:
    """The paths after a row with ``*^``, ``*v``, ``*x``, ``*+`` or ``*-``."""
    if not any(t in ("*^", "*v", "*x", "*+", "*-") for t in tokens):
        return paths
    result: List[_Path] = []
    exchange = [i for i, t in enumerate(tokens) if t == "*x"]
    if len(exchange) == 2:
        a, b = exchange
        paths = list(paths)
        paths[a], paths[b] = paths[b], paths[a]
    joining: Optional[_Path] = None
    for path, token in zip(paths, tokens):
        if token == "*v" and joining is not None and joining.column is path.column:
            joining.end = max(joining.end, path.end)
            continue
        joining = None
        if token == "*-":
            continue
        result.append(path)
        if token == "*^":
            result.append(replace(path, beams=0))
        elif token == "*v":
            joining = path
        elif token == "*+":
            raise ValueError(f"Line {line}: spines that are added with *+ are not supported.")
    return result


def _interpret(token: str, column: _Column, now: Fraction) -> None:
    if column.kind != "**kern":
        return
    clef = re.fullmatch(r"\*clef([GFCX])(v*|\^*)(\d?)", token)
    if clef:
        sign = "percussion" if clef[1] == "X" else clef[1]
        octaves = len(clef[2]) * (-1 if "v" in clef[2] else 1)
        column.signs.append(Sign(now, "clef", (sign, int(clef[3] or CLEF_LINES[sign]), octaves)))
    elif token.startswith("*k["):
        names = token[3:].partition("]")[0]
        column.signs.append(Sign(now, "key", names.count("#") - names.count("-")))
    elif _KEY.fullmatch(token):
        column.signs.append(Sign(now, "mode", "minor" if token[1].islower() else "major"))
    elif re.match(r"\*M\d+/\d+", token):
        beats, unit = re.findall(r"\d+", token)[:2]
        if int(unit):
            column.signs.append(Sign(now, "time", (int(beats), int(unit))))
    elif re.match(r"\*MM\d", token):
        column.signs.append(Sign(now, "tempo", float(re.findall(r"\d+\.?\d*", token)[0])))
    elif token.startswith("*MM["):
        column.signs.append(Sign(now, "words", token[4:].rstrip("]")))
    elif token.startswith('*I"') or token.startswith("*I:"):
        column.name = column.name or token[3:].strip("[]")
    elif token.startswith("*I") and token[2:3].islower():
        column.code = column.code or token[2:].rstrip("0123456789 ")
    elif token in ("*ped", "*Xped", "*ped*"):
        column.signs.append(Sign(now, "pedal", "start" if token == "*ped" else "stop"))
    elif re.fullmatch(r"\*part\d+", token):
        column.part = column.part or token


def _duration(token: str) -> Optional[Tuple[Fraction, int]]:
    """Quarters and dots of a rhythm such as ``4.``, ``12`` or ``3%2``."""
    found = re.search(r"(\d+)(?:%(\d+))?(\.*)", token)
    if not found:
        return None
    base = int(found[1])
    if base:
        length = Fraction(4 * int(found[2] or 1), base)
    else:  # 0 is a breve, 00 a long and 000 a maxima
        length = Fraction(4) * 2 ** len(found[1])
    dots = len(found[3])
    return length * (2 - Fraction(1, 2 ** dots)), dots


def _read_token(token: str, path: _Path, voice: str, now: Fraction, columns: List[_Column], line: int) -> None:
    """Reads a note, a chord or a rest."""
    column = path.column
    grace = "q" in token
    event = Event(now, Fraction(0), grace="" if not grace else "plain" if "qq" in token else "slash")
    parts = [p for p in token.split(" ") if p]
    found = next((d for d in map(_duration, parts) if d), None)
    if grace:
        event.rhythm = Rhythm.of(found[0]) if found and found[0] else Rhythm("eighth")
    elif found is None:
        raise ValueError(f"Line {line}: '{token}' does not have a duration.")
    else:
        event.duration = found[0]
        event.rhythm = Rhythm.of(found[0])
    for part in parts:
        name = re.search(r"([a-gA-G])\1*", part)
        if name is None or re.search(r"\d*r", part):
            continue
        letter, times = name[0][0], len(name[0])
        after = re.match(r"#+|-+|n", part[name.end():])
        alter = _ACCIDENTALS[after[0][0]] * len(after[0]) if after else 0
        event.pitches.append(Pitch(
            letter.upper(), alter, 3 + times if letter.islower() else 4 - times,
            stop="]" in part or "_" in part, start="[" in part or "_" in part,
        ))
    signs = set(token)
    if "yy" in token:
        event.hidden = True
    if "/" in signs or "\\" in signs:
        event.stem = "up" if "/" in signs else "down"
    rest = token
    for sign, articulation in _ARTICULATIONS:
        if sign in rest:
            event.articulations += (articulation,)
            rest = rest.replace(sign, "")
    event.ornaments = tuple(dict.fromkeys(_ORNAMENTS[s] for s in token if s in _ORNAMENTS))

    # the same slur can be written in every note of a chord
    opens, closes = max(p.count("(") for p in parts), max(p.count(")") for p in parts)
    for _ in range(min(closes, len(column.slurs))):
        event.slurs.append(("stop", column.slurs.pop()))
    for _ in range(opens):
        busy = {n for c in columns for n in c.slurs} | {n for _, n in event.slurs}
        column.slurs.append(next(n for n in range(1, len(busy) + 2) if n not in busy))
        event.slurs.append(("start", column.slurs[-1]))

    if event.pitches and not grace:
        first = parts[0] if any(s in parts[0] for s in "LJKk") else token
        starts, stops = first.count("L"), first.count("J")
        path.beams += starts
        event.beams = [
            "begin" if level > path.beams - starts else "end" if level > path.beams - stops else "continue"
            for level in range(1, path.beams + 1)
        ]
        event.beams += ["forward hook"] * first.count("K") + ["backward hook"] * first.count("k")
        path.beams = max(0, path.beams - stops)
    column.voices.setdefault(voice, []).append(event)
    if not grace:
        path.end = now + event.duration


def _read_dynamics(token: str, column: _Column, now: Fraction) -> None:
    staff = column.owner
    text = re.sub(r"[Xx]", "", token)
    if "[" in text or "]" in text:
        staff.signs.append(Sign(now, "wedge", "stop"))
    if "<" in text or ">" in text:
        staff.signs.append(Sign(now, "wedge", "crescendo" if "<" in text else "diminuendo"))
    staff.signs += [Sign(now, "dynamics", d[0]) for d in _DYNAMICS.finditer(text)]


def _join_text(column: _Column) -> None:
    """Gives each syllable to the note that starts with it."""
    if column.kind == "**dynam":
        return
    notes: Dict[Fraction, Event] = {}
    for voice in sorted(column.owner.voices):
        for event in column.owner.voices[voice]:
            if event.pitches and not event.grace:
                notes.setdefault(event.onset, event)
    for sign in column.signs:
        text = sign.value.replace("|", "").replace("_", " ").strip()
        if sign.kind == "syllable" and text.strip("-") and sign.onset in notes:
            notes[sign.onset].lyrics[column.verse] = text


def _groups(staves: List[_Column]) -> List[List[_Column]]:
    """The staves of each instrument, from the highest to the lowest one."""
    groups: List[List[_Column]] = []
    unknown = len(staves) == 2 and not any(s.code or s.name or s.part for s in staves)
    for staff in reversed(staves):  # Humdrum goes from the lowest to the highest
        before = groups[-1][-1] if groups else None
        same_part = before is not None and staff.part and staff.part == before.part
        keyboard = before is not None and not staff.part and staff.code in _KEYBOARDS and staff.code == before.code
        if same_part or keyboard or (before is not None and unknown):
            groups[-1].append(staff)
        else:
            groups.append([staff])
    return groups


def _build(score: Engraving, staves, bars, sections, expansion, end: Fraction) -> None:
    """Divides the voices in bars."""
    lines: List[Fraction] = [Fraction(0)]
    texts: Dict[Fraction, str] = {}
    for time, text in bars:
        texts[time] = texts.get(time, "") + text
        if time > lines[-1]:
            lines.append(time)
    if end > lines[-1]:
        lines.append(end)
    marks = _marks(lines, texts, sections, expansion)

    # what is written once is for everybody
    shared = {kind: {s.onset: s for staff in staves for s in staff.signs if s.kind == kind} for kind in ("time", "tempo")}
    for group in _groups(staves):
        part = Part(
            next((s.name for s in group if s.name), "") or next((s.code.capitalize() for s in group if s.code), ""),
            next((_INSTRUMENTS[s.code] for s in group if s.code in _INSTRUMENTS), 0), staves=len(group),
        )
        score.parts.append(part)
        numbers = [re.match(r"=+(\d+[a-z]?)", texts.get(line, "")) for line in lines[:-1]]
        for i, (a, b) in enumerate(zip(lines, lines[1:])):
            part.measures.append(Measure(numbers[i][1] if numbers[i] else "" if any(numbers) and i else str(i), b - a))
        if not part.measures:
            part.measures.append(Measure(length=Fraction(4)))

        def place(time: Fraction) -> Tuple[int, Fraction]:
            index = min(max(bisect_right(lines, time) - 1, 0), len(part.measures) - 1)
            return index, time - lines[index]

        for number, staff in enumerate(group, start=1):
            modes = {s.onset: s.value for s in staff.signs if s.kind == "mode"}
            signs = [s for s in staff.signs if s.kind not in ("mode", "time", "tempo", "syllable")]
            if number == 1:
                signs += shared["time"].values()
                if not score.parts[:-1]:
                    signs += shared["tempo"].values()
            for sign in signs:
                value = sign.value
                if sign.kind == "key":
                    if number > 1:
                        continue
                    value = (value, modes.get(sign.onset, "major"))
                index, onset = place(sign.onset)
                if sign.onset == end and index and sign.kind in ("key", "time", "clef"):
                    continue
                part.measures[index].signs.append(Sign(onset, sign.kind, value, number))
            for voice, events in staff.voices.items():
                name = str(4 * (number - 1) + int(voice))
                for event in events:
                    for piece in _cut(event, lines):
                        index, piece.onset = place(piece.onset)
                        part.measures[index].voices.setdefault((number, name), []).append(piece)
        for mark in marks:
            if mark.kind in ("dacapo", "fine"):
                part.measures[mark.bar].signs.append(Sign(part.measures[mark.bar].length, "jump", mark.kind))
            elif mark.kind == "forward":
                part.measures[mark.bar].forward = True
            elif mark.kind == "backward":
                part.measures[mark.bar].backward = mark.times
            else:
                text = ", ".join(map(str, mark.numbers))
                part.measures[mark.bar].ending_start = part.measures[mark.last_bar].ending_stop = text


def _cut(event: Event, lines: List[Fraction]) -> List[Event]:
    """A note that goes over a bar line is several tied ones."""
    pieces = [event]
    while pieces[-1].duration:
        whole = pieces[-1]
        line = lines[min(bisect_right(lines, whole.onset), len(lines) - 1)]
        if whole.end <= line or line <= whole.onset:
            break
        rest = Event(
            line, whole.end - line, [replace(p, stop=True) for p in whole.pitches], Rhythm.of(whole.end - line),
            hidden=whole.hidden, stem=whole.stem, slurs=[s for s in whole.slurs if s[0] == "stop"],
        )
        whole.slurs = [s for s in whole.slurs if s[0] == "start"]
        whole.duration = line - whole.onset
        whole.rhythm = Rhythm.of(whole.duration)
        for pitch in whole.pitches:
            pitch.start = True
        whole.beams = []
        pieces.append(rest)
    return pieces


def _marks(lines, texts, sections, expansion) -> List[RepeatMark]:
    """The repeats of the bar lines, and the ones that are only in the expansion list."""
    count = len(lines) - 1
    marks: Set[RepeatMark] = set()
    for i, line in enumerate(lines):
        text = texts.get(line, "")
        if re.search(r"[|!]:", text) and i < count:
            marks.add(RepeatMark(i, "forward"))
        if re.search(r":[|!]", text) and i:
            marks.add(RepeatMark(i - 1, "backward"))

    # the bars of each section, in the order of the file
    starts: Dict[str, int] = {}
    for time, name in sections:
        index = next((i for i, line in enumerate(lines[:-1]) if line >= time), None)
        if index is not None:
            starts.setdefault(name, index)
    order = [name for name in expansion if name in starts]
    if len(order) != len(expansion) or not order:
        return sorted(marks, key=lambda m: (m.bar, m.kind))
    names = sorted(starts, key=lambda n: starts[n])
    last = {n: (starts[names[i + 1]] if i + 1 < len(names) else count) - 1 for i, n in enumerate(names)}
    wanted = [bar for name in order for bar in range(starts[name], last[name] + 1)]
    if play_order(sorted(marks, key=lambda m: (m.bar, m.kind)), count) == wanted:
        return sorted(marks, key=lambda m: (m.bar, m.kind))

    marks = set()
    i = furthest = 0
    while i < len(order):
        name = order[i]
        if i and starts[name] == starts[order[0]] and furthest == len(names):  # from the start, once everything has been played
            if starts[name] == 0:
                marks |= {RepeatMark(last[names[-1]], "dacapo"), RepeatMark(last[order[-1]], "fine")}
            break
        furthest = max(furthest, names.index(name) + 1)
        times = 1
        while i + times < len(order) and order[i + times] == name:
            times += 1
        if times > 1:
            marks |= {RepeatMark(starts[name], "forward"), RepeatMark(last[name], "backward", times)}
            i += times
            continue
        # A, A1, A, A2: the same section with different endings
        endings = []
        while i + 1 < len(order) and order[i] == name and order[i + 1] != name:
            endings.append(order[i + 1])
            i += 2
        if len(endings) > 1 and len(set(endings)) == len(endings):
            marks.add(RepeatMark(starts[name], "forward"))
            for k, ending in enumerate(endings, start=1):
                marks.add(RepeatMark(starts[ending], "ending", numbers=(k,), last_bar=last[ending]))
                if k < len(endings):
                    marks.add(RepeatMark(last[ending], "backward"))
                furthest = max(furthest, names.index(ending) + 1)
        else:
            i -= 2 * len(endings)
            i += 1
    return sorted(marks, key=lambda m: (m.bar, m.kind))


# ---------------------------------------------------------------- writing
def write_kern(score: ScoreData, file: Union[str, Path], title: str = "") -> None:
    """Writes a Humdrum file with a ``**kern`` spine for each staff, and its dynamics and lyrics."""
    from .musicxml import build_musicxml

    save_kern_tree(build_musicxml(score, title), file)


def save_kern_tree(root: ET.Element, file: Union[str, Path]) -> None:
    """Writes a MusicXML tree as a Humdrum file."""
    Path(file).write_text(build_kern(from_musicxml(root)), encoding="utf-8")


def build_kern(score: Engraving) -> str:
    """The text of a Humdrum file. The pitches are the ones that sound, as it is usual in ``**kern``."""
    writer = _Writer(score)
    return "\n".join(writer.lines) + "\n"


@dataclass
class _Spine:
    kind: str
    part: Part
    number: int  # of the part, from 1
    staff: int = 1
    verse: int = 1


class _Writer:

    def __init__(self, score: Engraving):
        self.lines: List[str] = []
        if score.composer:
            self.lines.append(f"!!!COM: {score.composer}")
        if score.title:
            self.lines.append(f"!!!OTL: {score.title}")
        self.spines: List[_Spine] = []
        for number, part in reversed(list(enumerate(score.parts, start=1))):
            events = [(s, e) for m in part.measures for (s, _), v in m.voices.items() for e in v]
            for staff in range(part.staves, 0, -1):
                self.spines.append(_Spine("**kern", part, number, staff))
                for verse in sorted({k for s, e in events if s == staff for k in e.lyrics}):
                    self.spines.append(_Spine("**text", part, number, staff, verse))
            if any(s.kind in ("dynamics", "wedge") for m in part.measures for s in m.signs):
                self.spines.append(_Spine("**dynam", part, number))
        self.paths = [1] * len(self.spines)
        if not self.spines:
            return
        self.write_header(score)
        count = max(len(p.measures) for p in score.parts)
        for index in range(count):
            self.write_measure(index, count)
        self.row(["*-"] * len(self.spines))

    def row(self, tokens: List[str]) -> None:
        """A token for each spine, which is repeated in its paths."""
        if any(t not in ("*", ".") for t in tokens):
            self.lines.append("\t".join(t for t, n in zip(tokens, self.paths) for _ in range(n)))

    def write_header(self, score: Engraving) -> None:
        codes: Dict[int, str] = {}
        for code, program in _INSTRUMENTS.items():
            codes.setdefault(program, code)
        self.row([s.kind for s in self.spines])
        self.row([f"*part{s.number}" for s in self.spines])
        first = {}
        total = 0
        for i, part in enumerate(score.parts, start=1):
            first[i] = total
            total += part.staves
        self.row([f"*staff{first[s.number] + s.staff}" for s in self.spines])
        self.row([
            f"*I{codes[s.part.program]}" if s.kind == "**kern" and s.part.program in codes and not s.part.is_drum else "*"
            for s in self.spines])
        self.row([f'*I"{_clean(s.part.name)}' if s.kind == "**kern" and s.part.name else "*" for s in self.spines])

        # the repeats, as the order of the sections
        measures = score.parts[0].measures
        marks = _find_marks(measures)
        self.sections: Dict[int, str] = {}
        if any(m.kind != "movement" for m in marks):
            order = play_order(marks, len(measures))
            cuts = {0} | {bar for before, bar in zip([-1, *order], order) if bar != before + 1}
            cuts |= {before + 1 for before, bar in zip(order, order[1:]) if bar != before + 1 and before + 1 < len(measures)}
            endings = {m.bar: m for m in marks if m.kind == "ending"}
            cuts |= set(endings)
            letter = -1
            for bar in sorted(cuts):
                if bar in endings and letter >= 0:
                    name = f"{_letters(letter)}{endings[bar].numbers[0]}"
                    if name not in self.sections.values():
                        self.sections[bar] = name
                        continue
                letter += 1
                self.sections[bar] = _letters(letter)
            played = [self.sections[bar] for bar in order if bar in self.sections]
            self.row([f"*>[{','.join(played)}]"] * len(self.spines))

    def write_measure(self, index: int, count: int) -> None:
        measures = [s.part.measures[index] if index < len(s.part.measures) else Measure() for s in self.spines]
        length = max(m.length for m in measures)
        one = measures[0]
        before = self.spines[0].part.measures[index - 1] if index else None
        back, forward = before is not None and before.backward, any(m.forward for m in measures)
        shape = ":|!|:" if back and forward else ":|!" if back else "!|:" if forward else ""
        if index or forward:
            number = one.number if re.fullmatch(r"\d+[a-z]?", one.number) else ""
            self.row([f"={number}{shape}"] * len(self.spines))
        else:
            self.row([f"={one.number if one.number.isdigit() else 1}-"] * len(self.spines))
        if index in self.sections:
            self.row([f"*>{self.sections[index]}"] * len(self.spines))

        voices: List[List[List[Event]]] = []
        for spine, m in zip(self.spines, measures):
            streams = []
            if spine.kind == "**kern":
                for (staff, _), events in sorted(m.voices.items(), key=lambda v: (v[0][0], _voice_order(v[0][1]))):
                    if staff == spine.staff:
                        streams += fill([e for e in events if e.duration or e.grace], length)
                streams = streams or fill([], length) or [[Event(Fraction(0), length, rhythm=Rhythm.of(length), hidden=True)]]
            voices.append(streams)
        signs = sorted({s.onset for m in measures for s in m.signs if s.onset < length})
        if Fraction(0) in signs:
            self.write_signs(measures, Fraction(0))
        self.split([max(1, len(v)) for v in voices])

        onsets = {e.onset for v in voices for stream in v for e in stream}
        texts = {s.onset for spine, m in zip(self.spines, measures) if spine.kind == "**dynam" for s in m.signs
                 if s.kind in ("dynamics", "wedge")}
        for onset in sorted(onsets | set(signs) | {t for t in texts if t < length}):
            if onset:
                self.write_signs(measures, onset)
            here = [[[e for e in stream if e.onset == onset] for stream in v] for v in voices]
            graces = [[[e for e in stream if e.grace] for stream in v] for v in here]
            rows = max((len(stream) for v in graces for stream in v), default=0)
            for r in range(rows):
                self.write_row([
                    [_token(stream[r - rows + len(stream)], s.part) if r >= rows - len(stream) else "." for stream in v] or ["."]
                    for s, v in zip(self.spines, graces)
                ])
            row = []
            for i, (spine, m) in enumerate(zip(self.spines, measures)):
                if spine.kind == "**kern":
                    events = [next((e for e in stream if not e.grace), None) for stream in here[i]]
                    row.append([_token(e, spine.part) if e else "." for e in events])
                elif spine.kind == "**text":
                    text = next((
                        e.lyrics[spine.verse] for (staff, _), events in sorted(m.voices.items()) if staff == spine.staff
                        for e in events if e.onset == onset and spine.verse in e.lyrics
                    ), ".")
                    row.append([_clean(text) or "."])
                else:
                    row.append([_dynamics(m, onset, last=False) or "."])
            self.write_row(row)
        closing = [_dynamics(m, length, last=True) if s.kind == "**dynam" else "" for s, m in zip(self.spines, measures)]
        self.split([1] * len(self.spines))
        self.closing = closing
        if index + 1 == count:
            back = any(m.backward for m in measures)
            self.row(["=:|!" if back else "=="] * len(self.spines))

    def write_row(self, tokens: List[List[str]]) -> None:
        if any(t != "." for v in tokens for t in v):
            self.lines.append("\t".join(t for v in tokens for t in v))

    def write_signs(self, measures: List[Measure], onset: Fraction) -> None:
        """The clefs, the keys, the times and the rest of the interpretations."""
        def tokens(kind: str, make) -> List[str]:
            row = []
            for spine, m in zip(self.spines, measures):
                found = [s for s in m.signs if s.kind == kind and s.onset == onset] if spine.kind == "**kern" else []
                if kind in ("clef", "pedal"):
                    found = [s for s in found if (s.staff or 1) == spine.staff]
                row.append(make(found[-1].value, spine) if found else "*")
            return row

        def key(value, spine) -> str:
            fifths = _sounding_key(value[0], spine.part)
            names = _SHARPS[:fifths] if fifths > 0 else _FLATS[:-fifths]
            return f"*k[{''.join(n + ('#' if fifths > 0 else '-') for n in names)}]"

        def mode(value, spine) -> str:
            line = _sounding_key(value[0], spine.part) + (3 if value[1] == "minor" else 0) + 1  # F is 0
            name = "FCGDAEB"[line % 7]
            name += "#" * (line // 7) if line >= 0 else "-" * -(line // 7)
            return f"*{name.lower() if value[1] == 'minor' else name}:"

        def clef(value, spine) -> str:
            sign, line, octaves = value
            if sign not in ("G", "F", "C"):
                return "*clefX"
            return f"*clef{sign}{('v' if octaves < 0 else '^') * abs(octaves)}{line}"

        self.row(tokens("clef", clef))
        self.row(tokens("key", key))
        self.row(tokens("key", mode))
        self.row(tokens("time", lambda v, s: f"*M{v[0]}/{v[1]}"))
        tempo = next((s.value for m in measures for s in m.signs if s.kind == "tempo" and s.onset == onset), None)
        if tempo is not None:
            self.row([f"*MM{tempo:g}" if s.kind == "**kern" else "*" for s in self.spines])
        for value, token in (("stop", "*Xped"), ("start", "*ped")):
            row = [
                token if spine.kind == "**kern" and any(
                    s.kind == "pedal" and s.value == value and s.onset == onset and (s.staff or spine.part.staves) == spine.staff
                    for s in m.signs) else "*"
                for spine, m in zip(self.spines, measures)
            ]
            self.row(row)

    def split(self, wanted: List[int]) -> None:
        """Splits or joins each spine until it has the paths that are wanted."""
        for i, number in enumerate(wanted):
            while self.paths[i] < number:
                row = ["*"] * sum(self.paths)
                row[sum(self.paths[:i + 1]) - 1] = "*^"
                self.lines.append("\t".join(row))
                self.paths[i] += 1
            if self.paths[i] > number:
                row = ["*"] * sum(self.paths)
                end = sum(self.paths[:i + 1])
                row[end - 1 - (self.paths[i] - number):end] = ["*v"] * (self.paths[i] - number + 1)
                self.lines.append("\t".join(row))
                self.paths[i] = number


def _find_marks(measures: List[Measure]) -> List[RepeatMark]:
    marks, opened = [], None
    for i, m in enumerate(measures):
        if m.forward:
            marks.append(RepeatMark(i, "forward"))
        if m.backward:
            marks.append(RepeatMark(i, "backward", m.backward))
        if m.ending_start:
            opened = i, tuple(int(n) for n in re.findall(r"\d+", m.ending_start)) or (1,)
        if m.ending_stop and opened:
            marks.append(RepeatMark(opened[0], "ending", numbers=opened[1], last_bar=i))
            opened = None
        marks += [RepeatMark(i, s.value) for s in m.signs if s.kind == "jump"]
    return marks


def _letters(number: int) -> str:
    return (_letters(number // 26 - 1) if number >= 26 else "") + chr(65 + number % 26)


def _voice_order(voice: str) -> Tuple[int, str]:
    return (int(voice) if voice.isdigit() else 99, voice)


def _clean(text: str) -> str:
    return " ".join(text.split())


def _sounding_key(fifths: int, part: Part) -> int:
    diatonic, chromatic = part.transpose
    return fifths + 7 * chromatic - 12 * diatonic


def _dynamics(m: Measure, onset: Fraction, last: bool) -> str:
    signs = [s for s in m.signs if s.onset == onset]
    wedges = {s.value for s in signs if s.kind == "wedge"}
    text = "[" if "stop" in wedges else ""
    text += "".join(s.value for s in signs if s.kind == "dynamics" and _DYNAMICS.fullmatch(s.value))
    return text + ("<" if "crescendo" in wedges else ">" if "diminuendo" in wedges else "")


def _recip(duration: Fraction) -> str:
    whole = duration / 4
    for dots in range(4):
        base = whole / (2 - Fraction(1, 2 ** dots))
        if base.numerator == 1:
            return f"{base.denominator}{'.' * dots}"
        if base in (2, 4, 8):
            return "0" * {2: 1, 4: 2, 8: 3}[int(base)] + "." * dots
    return f"{whole.denominator}%{whole.numerator}"


def _token(event: Event, part: Part) -> str:
    from .musicxml import _Transposition, _transpose_spelling

    if event.grace:
        length = f"{_recip(TYPES[event.rhythm.type])}{'q' if event.grace == 'slash' else 'qq'}"
    else:
        length = _recip(event.duration)
    opens = "(" * sum(kind == "start" for kind, _ in event.slurs)
    closes = ")" * sum(kind == "stop" for kind, _ in event.slurs)
    signs = "".join(next((s for s, name in _ARTICULATIONS if name == a), "") for a in event.articulations)
    names = {name: sign for sign, name in reversed(list(_ORNAMENTS.items()))}
    signs += "".join(names.get(o, "") for o in event.ornaments)
    beams = "".join({"begin": "L", "end": "J", "forward hook": "K", "backward hook": "k"}.get(b, "") for b in event.beams)
    stem = {"up": "/", "down": "\\"}.get(event.stem, "")
    if not event.pitches:
        return f"{length}r{'yy' if event.hidden else ''}{';' if ';' in signs else ''}"
    tokens = []
    for i, p in enumerate(event.pitches):
        step, alter, octave = _transpose_spelling(p.step, p.alter, p.octave, _Transposition(*part.transpose))
        name = step.lower() * (octave - 3) if octave > 3 else step * (4 - octave)
        name += "#" * alter if alter > 0 else "-" * -alter
        tie = "_" if p.start and p.stop else "[" if p.start else "]" if p.stop else ""
        before, after = (tie, "") if tie == "[" else ("", tie)
        first, last = i == 0, i + 1 == len(event.pitches)
        tokens.append(
            f"{opens if first else ''}{before}{length}{name}{'yy' if event.hidden else ''}{signs if first else ''}{stem}"
            f"{beams if first else ''}{after}{closes if last else ''}"
        )
    return " ".join(tokens)
