"""Beats, bars and quantization of performances that do not follow the grid of their file.

A MIDI file recorded from a performance has the right seconds, but its bars mean nothing.
There are three steps, all of them only with numpy:

1. A small temporal convolutional network gives how likely a beat and a downbeat are in each
   moment. The architecture comes from beat tracking in audio, and using it on notes from the
   second paper:

   Davies, M. E. P., & Böck, S. (2019). Temporal convolutional networks for musical audio beat
   tracking. EUSIPCO. https://doi.org/10.23919/EUSIPCO.2019.8902578
   Liu, L., Kong, Q., Morfi, V., & Benetos, E. (2022). Performance MIDI-to-score conversion by
   neural beat tracking. ISMIR, 395-402.

2. The best sequence of beats is found with dynamic programming over the tempo, the metre and the
   position in the bar, as in the bar pointer model of:

   Krebs, F., Böck, S., & Widmer, G. (2015). An efficient state-space model for joint tempo and
   meter tracking. ISMIR, 72-78.

3. Each beat is divided in 1, 2, 3, 4, 6 or 8 parts. The best division is a balance between how
   close the notes are and how simple it is, which is the idea of:

   Cemgil, A. T., Desain, P., & Kappen, B. (2000). Rhythm quantization for transcription.
   Computer Music Journal, 24(2), 60-76. https://doi.org/10.1162/014892600559218

The weights are written by ``scripts/train_beats.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import numpy as np

from musicaiz._results import AsDict
from musicaiz._nn import conv1d, load_weights, relu, sigmoid

if TYPE_CHECKING:
    from musicaiz.loaders import Musa

FRAMES = 50  # per second
START, END, PITCH, VELOCITY = range(4)
METERS = (2, 3, 4)  # beats per bar
# Frames between two beats, from 300 to 25 beats per minute
PERIODS = np.unique(np.round(10 * 1.055 ** np.arange(46)).astype(int))
SNAP = 0.05  # seconds. A beat moves to the closest note if it is not further
RESOLUTION = 480

# Parts of a beat, and the cost of using each one
DIVISIONS = {1: 0.0, 2: 0.25, 3: 1.0, 4: 1.0, 6: 3.0, 8: 6.0}
DEVIATION = 0.03  # seconds that a note is usually away from its place


@dataclass
class BeatTrack(AsDict):
    """The beats of a performance."""
    times: np.ndarray  # in seconds
    positions: np.ndarray  # in the bar. 0 is the downbeat
    beats_per_bar: np.ndarray  # of the bar of each beat

    @property
    def downbeats(self) -> np.ndarray:
        """The seconds where each bar starts."""
        return self.times[self.positions == 0]

    @property
    def tempo(self) -> float:
        """The median number of beats per minute."""
        return float(60 / np.median(np.diff(self.times))) if len(self.times) > 1 else 120.0

    def __len__(self) -> int:
        return len(self.times)


def beat_features(notes: np.ndarray, n_frames: int) -> np.ndarray:
    """What starts in each frame, given the start and end in seconds, the pitch and the velocity of each note."""
    x = np.zeros((n_frames, 41), np.float32)
    frames = np.round(notes[:, START] * FRAMES).astype(int)
    inside = (frames >= 0) & (frames < n_frames)
    notes, frames = notes[inside], frames[inside]
    pitches, velocities = notes[:, PITCH].astype(int), notes[:, VELOCITY] / 127
    # notes and strength of 12 registers, and pitch classes
    register = np.clip((pitches - 24) // 7, 0, 11)
    np.add.at(x, (frames, register), 1)
    np.add.at(x, (frames, 12 + register), velocities)
    x[:, :24] = np.log1p(x[:, :24])
    x[frames, 24 + pitches % 12] = 1
    # the longest and the lowest note, and the loudest one
    length = np.clip(notes[:, END] - notes[:, START], 0.02, 4)
    np.maximum.at(x[:, 36], frames, (np.log(length / 0.02) / 5).astype(np.float32))
    lowest = np.full(n_frames, 200)
    np.minimum.at(lowest, frames, pitches)
    onsets = np.flatnonzero(lowest < 200)
    x[onsets, 37], x[onsets, 38] = (60 - lowest[onsets]) / 24, 1
    # how many notes are sounding
    changes = np.zeros(n_frames + 1)
    np.add.at(changes, frames, 1)
    np.add.at(changes, np.clip(np.round(notes[:, END] * FRAMES).astype(int), 0, n_frames), -1)
    x[:, 39] = np.log1p(np.maximum(np.cumsum(changes)[:n_frames], 0)) / 2
    np.maximum.at(x[:, 40], frames, velocities.astype(np.float32))
    return x


def beat_probabilities(notes: np.ndarray) -> np.ndarray:
    """The probability of a beat and of a downbeat in each frame [frame, 2]."""
    w = load_weights("beats")
    x = beat_features(notes, int(notes[:, END].max() * FRAMES) + FRAMES)
    x = relu(conv1d(x, w["input.weight"], w["input.bias"]))
    for i, dilation in enumerate(w["dilations"]):
        name = f"blocks.{i}."
        y = conv1d(x, w[name + "time.weight"], w[name + "time.bias"], int(dilation))
        x = x + relu(y) @ w[name + "output.weight"].T + w[name + "output.bias"]
    return sigmoid(relu(x) @ w["output.weight"].T + w["output.bias"])


def track_beats(probabilities: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The frame of each beat, its position in the bar and the beats of its bar."""
    w_tempo, w_meter, w_bar, bias = load_weights("beats")["decoder"].astype(float)
    n_frames, n_periods, slowest = len(probabilities), len(PERIODS), int(PERIODS.max())
    beat, downbeat = np.clip(probabilities, 1e-4, 1 - 1e-4).T
    # one state for each position of each metre
    meter = np.repeat(METERS, METERS)
    first = np.cumsum([0, *METERS[:-1]])
    last = first + METERS - 1
    position = np.arange(len(meter)) - np.repeat(first, METERS)
    previous = np.where(position == 0, np.repeat(last, METERS), np.arange(len(meter)) - 1)
    reward = np.log(beat / (1 - beat)) + bias
    reward = reward[:, None] + w_bar * np.where(position == 0, np.log(downbeat)[:, None], np.log(1 - downbeat)[:, None])
    # the tempo changes little by little
    changes = -w_tempo * abs(np.log(PERIODS[:, None] / PERIODS))

    arriving = np.full((n_frames + slowest, len(meter), n_periods), -1e9, np.float32)
    from_period = np.zeros((n_frames, len(meter), n_periods), np.int16)
    from_state = np.zeros((n_frames, len(meter), n_periods), np.int8)
    periods, margin = np.arange(n_periods), 3 * FRAMES
    end, best_end = None, -np.inf
    # the previous beat is always before the block, so its frames can be computed together
    for block in range(0, n_frames, int(PERIODS.min())):
        t = np.arange(block, min(n_frames, block + int(PERIODS.min())))
        before = arriving[t[:, None] - PERIODS + slowest, :, periods].transpose(0, 2, 1)
        scores = before[:, previous]
        origin = np.broadcast_to(previous[None, :, None], scores.shape).astype(np.int8).copy()
        # the metre can only change at the bar line
        other, other_score = last[before[:, last].argmax(1)], before[:, last].max(1) - w_meter
        for state in first:
            better = other_score > scores[:, state]
            scores[:, state][better], origin[:, state][better] = other_score[better], other[better]
        # the first beat is near the start, and the last one near the end
        start = np.where(t < margin, -t / FRAMES, -1e8)[:, None, None]
        origin[np.broadcast_to(start > scores, scores.shape)] = -1
        scores = np.maximum(scores, start) + reward[t][:, :, None]
        options = scores[:, :, :, None] + changes
        from_period[t], from_state[t] = options.argmax(2), origin
        arriving[t + slowest] = options.max(2)
        final = scores - ((n_frames - 1 - t) / FRAMES)[:, None, None]
        if final.max() > best_end and t[-1] >= n_frames - margin:
            best_end = final.max()
            i, state, period = np.unravel_index(final.argmax(), final.shape)
            end = int(t[i]), int(state), int(period)

    t, state, period = end
    path = [(t, state)]
    while from_state[t, state, period] >= 0:
        state, t = int(from_state[t, state, period]), t - int(PERIODS[period])
        period = int(from_period[t, state, period])
        path.append((t, state))
    frames, states = np.array(path[::-1]).T
    return frames, position[states], meter[states]


def _notes_table(musa: Musa) -> np.ndarray:
    notes = [(n.start_sec, n.end_sec, n.pitch, n.velocity) for n in musa.notes]
    return np.array(sorted(notes), dtype=float).reshape(-1, 4)


def detect_beats(musa: Musa) -> BeatTrack:
    """
    Finds the beats and the bars of a performance, from the seconds of its notes.

    The tempo and the time signatures of the file are ignored.

    Parameters
    ----------

    musa: Musa

    Returns
    -------

    beats: BeatTrack
        The seconds of each beat and its position in the bar.
    """
    notes = _notes_table(musa)
    if not len(notes):
        return BeatTrack(np.zeros(0), np.zeros(0, int), np.zeros(0, int))
    origin = notes[0, START]
    notes[:, :2] -= origin
    frames, positions, beats_per_bar = track_beats(beat_probabilities(notes))
    times, onsets = frames / FRAMES, np.unique(notes[:, START])
    right = np.clip(np.searchsorted(onsets, times), 1, max(len(onsets) - 1, 1))
    closest = onsets[np.minimum(right, len(onsets) - 1)]
    left = onsets[right - 1]
    closest = np.where(abs(left - times) < abs(closest - times), left, closest)
    times = np.where(abs(closest - times) <= SNAP, closest, times)
    return BeatTrack(times + origin, positions, beats_per_bar)


def _cover(beats: BeatTrack, start: float, end: float) -> BeatTrack:
    """Adds beats at both sides until they cover all the notes."""
    times, positions, sizes = (list(x) for x in (beats.times, beats.positions, beats.beats_per_bar))
    if len(times) == 1:
        times.append(times[0] + 0.5)
        positions.append((positions[0] + 1) % sizes[0])
        sizes.append(sizes[0])
    step = times[1] - times[0]
    while times[0] > start + 1e-6:
        times.insert(0, times[0] - step)
        positions.insert(0, (positions[0] - 1) % sizes[0])
        sizes.insert(0, sizes[0])
    step = times[-1] - times[-2]
    while times[-1] < end or positions[-1] != 0:
        times.append(times[-1] + step)
        positions.append((positions[-1] + 1) % sizes[-1])
        sizes.append(sizes[-1])
    return BeatTrack(np.array(times), np.array(positions), np.array(sizes))


def quantize_onsets(places: np.ndarray, periods: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Moves each onset to the best division of its beat.

    Parameters
    ----------

    places: np.ndarray
        The onsets, in beats, sorted.

    periods: np.ndarray
        The seconds of each beat.

    Returns
    -------

    places: np.ndarray
        In beats too.

    divisions: np.ndarray
        The parts of each beat.
    """
    result, divisions = np.array(places, dtype=float), np.ones(len(periods), dtype=int)
    beats = np.clip(np.floor(places).astype(int), 0, len(periods) - 1)
    cuts = np.flatnonzero(np.r_[True, np.diff(beats) > 0, True]) if len(places) else []
    for a, b in zip(cuts, cuts[1:]):
        beat = beats[a]
        inside = places[a:b] - beat
        best = np.inf
        for division, cost in DIVISIONS.items():
            moved = np.round(inside * division) / division
            # different onsets should not become the same one
            joined = np.sum((np.diff(moved) == 0) & (np.diff(inside) * periods[beat] > DEVIATION * 1.5))
            error = np.sum(((moved - inside) * periods[beat] / DEVIATION) ** 2) / 2
            if error + cost + 3 * joined < best:
                best, divisions[beat] = error + cost + 3 * joined, division
                result[a:b] = beat + moved
    return result, divisions


def align(musa: Musa, beats: Optional[BeatTrack] = None) -> Musa:
    """
    Writes a performance again on the grid of its real beats, with the notes quantized.

    The seconds stay the same, with a change of tempo in each beat, except for the small movements of the
    quantization. The pedals are kept. The original piece is not modified.

    Parameters
    ----------

    musa: Musa

    beats: Optional[BeatTrack]
        The beats, if you know them. By default, the ones of :func:`detect_beats`.

    Returns
    -------

    aligned: Musa
        A new object with bars, so ``segment()`` and ``harmony()`` work as with a score. The beats are quarter
        notes, or dotted quarter notes when most of them are divided in three parts.
    """
    from musicaiz.io import NoteEvent, ScoreData, TrackData
    from musicaiz.loaders import Musa

    notes = _notes_table(musa)
    if not len(notes):
        return musa
    if beats is None:
        beats = detect_beats(musa)
    if len(beats) == 0:
        raise ValueError("At least one beat is needed.")
    beats = _cover(beats, notes[0, START], notes[:, END].max())
    periods = np.diff(beats.times)

    def place(seconds: Sequence[float]) -> np.ndarray:
        return np.interp(seconds, beats.times, np.arange(len(beats)))

    onsets = np.unique(notes[:, START])
    places, divisions = quantize_onsets(place(onsets), periods)
    new_place = dict(zip(onsets.tolist(), places.tolist()))

    used = divisions[divisions > 1]
    compound = len(used) > 0 and np.mean(used % 3 == 0) > 0.5
    ticks_per_beat = RESOLUTION * 3 // 2 if compound else RESOLUTION
    clock = np.maximum(beats.times, 0)  # the first beat can be before the recording
    # the bar where the piece starts is complete. If there is silence before it, it is another bar
    lead = int(beats.positions[0])
    if lead == 0 and clock[0] > 1e-3:
        lead = int(beats.beats_per_bar[0])
    beat_ticks = (np.arange(len(beats)) + lead) * ticks_per_beat
    quarters = ticks_per_beat / RESOLUTION
    score = ScoreData(resolution=RESOLUTION)
    score.tempos = [(int(t), 60 * quarters / p) for t, p in zip(beat_ticks, np.diff(clock))]
    if lead:
        score.tempos.insert(0, (0, 60 * quarters * lead / max(clock[0], 1e-3)))

    signatures: List[Tuple[int, int, int]] = []
    for tick, position, size in zip(beat_ticks, beats.positions, beats.beats_per_bar):
        signature = (3 * int(size), 8) if compound else (int(size), 4)
        if not signatures:
            signatures.append((0, *signature))
        elif position == 0 and signature != signatures[-1][1:]:
            signatures.append((int(tick), *signature))
    score.time_signatures = signatures

    score.tracks = [TrackData(i.name or "", int(i.program), bool(i.is_drum)) for i in musa.instruments] or [TrackData()]
    for note in musa.notes:
        start = new_place[float(note.start_sec)]
        end = float(place([note.end_sec])[0])
        division = max(int(divisions[min(int(end), len(divisions) - 1)]), 2)
        end = max(round(end * division) / division, start + 1 / division)
        start_tick, end_tick = (int(round((x + lead) * ticks_per_beat)) for x in (start, end))
        score.tracks[note.instrument_idx or 0].notes.append(NoteEvent(start_tick, end_tick, note.pitch, note.velocity))
    played = musa.to_score()
    seconds = played.tempo_map.to_sec
    for track, before in zip(score.tracks, played.tracks):
        # the pedals, that are not quantized
        for name in ("controls", "pitch_bends"):
            events = getattr(before, name)
            if events:
                ticks = np.rint((place(seconds([e[0] for e in events])) + lead) * ticks_per_beat).astype(int)
                setattr(track, name, [(tick, *e[1:]) for tick, e in zip(ticks.tolist(), events)])
        track.notes.sort(key=lambda n: (n.start, n.pitch))
    aligned = Musa.from_score(score)
    aligned.file = musa.file
    return aligned


def is_aligned(musa: Musa) -> bool:
    """False if the notes do not follow the beats of the file, as in most recorded performances."""
    onsets = np.unique([n.start_ticks for n in musa.notes if not n.is_drum])
    if len(onsets) < 16 or not musa.resolution:
        return True
    places = (onsets / musa.resolution) % 1

    def near(divisions: Tuple[int, ...], tolerance: float) -> float:
        grid = np.concatenate([np.arange(d + 1) / d for d in divisions])
        return float(np.mean(abs(places[:, None] - grid).min(1) < tolerance))

    # by chance, 0.5 and 0.2 of the notes would be this close. The first one is for scores that were played
    # softly out of the grid, and the second one for those with short notes
    return near((3, 4), 1 / 24) > 0.65 or near((6, 8), 0.01) > 0.35
