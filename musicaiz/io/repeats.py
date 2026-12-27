"""The bars of a score in the order in which they are played, with its repeats, endings and jumps."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

if TYPE_CHECKING:
    from .score_data import GraceNote, ScoreData, TrackData

#: What a :class:`RepeatMark` can be. ``segno``, ``coda``, ``forward`` and the start of an ``ending`` are at the start of
#: their bar, and the rest at its end. ``movement`` is the first bar of another movement in the same file.
KINDS = ("forward", "backward", "ending", "segno", "coda", "tocoda", "fine", "dacapo", "dalsegno", "movement")
AT_END = ("backward", "tocoda", "fine", "dacapo", "dalsegno")
_LIMIT = 100  # a piece is never longer than this number of times the written one


@dataclass(frozen=True)
class RepeatMark:
    """A sign of repetition of a bar, which counts from 0.

    ``times`` is how many times a ``backward`` sign asks for the passage, 2 if it is not written. An ``ending`` goes until
    ``last_bar`` and is played in the passes of ``numbers``.
    """
    bar: int
    kind: str
    times: int = 2
    numbers: Tuple[int, ...] = ()
    last_bar: int = -1


def play_order(marks: List[RepeatMark], bars: int) -> List[int]:
    """The written bars in the order in which they are played.

    After a jump (D.C. or D.S.) the repeats are not made again and the last ending is played, which is the custom.
    """
    at: Dict[str, Dict[int, RepeatMark]] = {kind: {} for kind in KINDS}
    for mark in marks:
        at[mark.kind].setdefault(mark.bar, mark)
    endings: List[Optional[RepeatMark]] = [None] * bars  # of each bar
    for mark in at["ending"].values():
        for bar in range(mark.bar, min(mark.last_bar + 1, bars)):
            endings[bar] = mark

    def is_last(ending: RepeatMark) -> bool:
        return ending.last_bar + 1 >= bars or endings[ending.last_bar + 1] is None

    def is_only(ending: RepeatMark) -> bool:
        return is_last(ending) and (ending.bar == 0 or endings[ending.bar - 1] is None)

    def is_played(ending: RepeatMark, turn: int, jumped: bool) -> bool:
        if is_only(ending):
            # it goes back, so the last time it is not played. Without a sign to go back, nobody would play it
            return ending.last_bar not in at["backward"] or not jumped and turn in ending.numbers
        if jumped or not is_last(ending):
            return is_last(ending) if jumped else turn in ending.numbers
        covered: Set[int] = set()  # the last one also has the passes that no other ending has
        before = endings[ending.bar - 1]
        while before is not None:
            covered.update(before.numbers)
            before = endings[before.bar - 1] if before.bar else None
        return turn in ending.numbers or turn not in covered

    def next_movement(bar: int) -> int:
        return min((b for b in at["movement"] if b > bar), default=bars)

    order: List[int] = []
    done: Set[int] = set()  # the jumps that have been made
    bar = start = 0  # start is where a repeat goes back to
    turn, jumped = 1, False
    entered: Set[int] = set()  # movements
    while bar < bars and len(order) < _LIMIT * bars:
        if bar in at["movement"] and bar not in entered:
            entered.add(bar)
            start, turn, jumped = bar, 1, False
        elif bar and endings[bar - 1] and not endings[bar] and start < endings[bar - 1].bar:
            start, turn = bar, 1
        ending = endings[bar]
        if ending is not None and ending.bar == bar:
            # nothing went back from the ending before this one, so the music goes on
            follows = bool(bar and endings[bar - 1] and order and order[-1] == bar - 1)
            if not follows and not is_played(ending, turn, jumped):
                bar = ending.last_bar + 1
                if is_last(ending):
                    start, turn = bar, 1
                continue
        if bar in at["forward"] and bar != start:
            start, turn = bar, 1
        order.append(bar)

        back = at["backward"].get(bar)
        if back is not None and not jumped:
            if ending is None:
                again = turn < back.times
            else:
                again = turn < max(ending.numbers) or not is_last(ending) or is_only(ending)
            if again:
                bar, turn = start, turn + 1
                continue
            if bar + 1 == bars or endings[bar + 1] is None:
                start, turn = bar + 1, 1
        if jumped and bar in at["fine"]:
            # a minuet can have a coda for after its repetition, without any "To Coda"
            end = next_movement(bar)
            bar = min((b for b in at["coda"] if bar < b < end), default=end)
            continue
        if jumped and bar in at["tocoda"]:
            coda = min((b for b in at["coda"] if bar < b < next_movement(bar)), default=None)
            if coda is not None:
                bar = start = coda
                turn = 1
                continue
        if bar not in done and (bar in at["dacapo"] or bar in at["dalsegno"]):
            movement = max((b for b in at["movement"] if b <= bar), default=0)
            target = movement
            if bar in at["dalsegno"]:
                target = max((b for b in at["segno"] if movement <= b <= bar), default=None)
            if target is not None:
                done.add(bar)
                bar = start = target
                turn, jumped = 1, True
                continue
        bar += 1
    return order


def unfold(score: ScoreData) -> ScoreData:
    """The same score with its repeats written one after the other. The result has no signs of repetition."""
    from .score_data import TrackData

    lines = score.bar_lines
    if not score.repeats or not lines:
        return score
    runs: List[List[int]] = []  # bars that are played without any jump: first and last
    for bar in play_order(score.repeats, len(lines) - 1):
        if runs and runs[-1][1] == bar - 1:
            runs[-1][1] = bar
        else:
            runs.append([bar, bar])

    tracks = [TrackData(t.name, t.program, t.is_drum) for t in score.tracks]
    result = replace(score, tracks=tracks, repeats=[], tempos=[], time_signatures=[], key_signatures=[],
                     lyrics=[], markers=[], bar_lines=[0])
    now = 0
    for first, last in runs:
        # the silence that completes a pickup is only at the start of the piece
        low, high = lines[first], lines[last + 1]
        if first == 0 and now:
            low += score.pickup
        shift = now - low

        def moved(events):
            return [(tick + shift, *values) for tick, *values in events if low <= tick < high]

        for old, new in zip(score.tracks, tracks):
            for n in old.notes:
                # a note that is held over the start of the passage sounds again when it is repeated
                if n.start < high and n.end > low:
                    new.notes.append(replace(n, start=max(n.start, low) + shift, end=min(n.end, high) + shift))
            new.controls += moved(old.controls)
            new.pitch_bends += moved(old.pitch_bends)
            new.lyrics += moved(old.lyrics)
            new.grace_notes += [replace(g, tick=g.tick + shift) for g in old.grace_notes if low <= g.tick < high]
            new.slurs += [
                replace(s, start_tick=s.start_tick + shift, end_tick=s.end_tick + shift)
                for s in old.slurs if low <= s.start_tick and s.end_tick < high
            ]
            new.directions += [
                replace(d, tick=d.tick + shift, end_tick=None if d.end_tick is None else min(d.end_tick, high) + shift)
                for d in old.directions if low <= d.tick < high
            ]
        result.lyrics += moved(score.lyrics)
        result.markers += moved(score.markers)
        for name in ("tempos", "time_signatures", "key_signatures"):
            events = sorted(getattr(score, name), key=lambda e: e[0])
            state = events[:bisect_right([e[0] for e in events], low)][-1:]
            new = [(now, *e[1:]) for e in state] + [e for e in moved(events) if e[0] > now]
            getattr(result, name).extend(new)
        result.bar_lines += [line + shift for line in lines[first + 1:last + 2]]
        now += high - low
    for name in ("tempos", "time_signatures", "key_signatures"):  # without the ones that change nothing
        events = getattr(result, name)
        setattr(result, name, [e for i, e in enumerate(events) if not i or e[1:] != events[i - 1][1:]])
    return result


def play_grace_notes(score: ScoreData) -> ScoreData:
    """The same score with its grace notes as normal notes.

    One that has no slash and goes alone takes half of the next note, which is how an appoggiatura is played. The others
    are short and sound just before the beat.
    """
    from .score_data import TrackData

    tracks = []
    for t in score.tracks:
        track = replace(t, notes=[replace(n) for n in t.notes], grace_notes=[], slurs=[
            s for s in t.slurs if s.start_tick < s.end_tick  # not the ones that join a grace note with its note
        ])
        groups: Dict[Tuple[int, str], List[List[GraceNote]]] = {}  # the chords before each note, in order
        for g in t.grace_notes:
            chords = groups.setdefault((g.tick, g.voice), [])
            if g.chord and chords:
                chords[-1].append(g)
            else:
                chords.append([g])
        for (tick, _), chords in groups.items():
            _play_group(track, tick, chords, score.resolution)
        track.notes.sort(key=lambda n: n.start)
        tracks.append(track)
    return replace(score, tracks=tracks)


def _play_group(track: TrackData, tick: int, chords: List[List[GraceNote]], resolution: int) -> None:
    from .score_data import NoteEvent

    pitch = chords[-1][0].pitch
    main = min((n for n in track.notes if n.start == tick), key=lambda n: abs(n.pitch - pitch), default=None)
    if main is not None:
        mains = [n for n in track.notes if (n.start, n.end) == (main.start, main.end)]
    if main is not None and len(chords) == 1 and not chords[0][0].slash:
        length, start = (main.end - tick) // 2, tick
    else:
        length = min(resolution // 8, resolution // (2 * len(chords)))
        start = tick - length * len(chords)
        if start < 0:  # there is no place before the first note
            start = tick
            if main is not None:
                length = min(length, (main.end - tick) // (2 * len(chords)))
    length = max(length, 1)
    for i, chord in enumerate(chords):
        a = start + i * length
        track.notes += [NoteEvent(a, a + length, g.pitch, g.velocity, g.spelling) for g in chord]
    if start == tick and main is not None:
        for n in mains:
            n.start = min(tick + length * len(chords), n.end - 1)
