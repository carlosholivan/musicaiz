"""Dependency-free Standard MIDI File reader and writer."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np

from .score_data import CONTROL_DTYPE, NOTE_DTYPE, PITCH_BEND_DTYPE, NoteEvent, ScoreData, TrackData

try:
    from musicaiz import _fast
except ImportError:  # it was installed without a C compiler
    _fast = None

DRUM_CHANNEL = 9
# data bytes that follow each channel message (0x8 ... 0xE)
_DATA_BYTES = {0x8: 2, 0x9: 2, 0xA: 2, 0xB: 2, 0xC: 1, 0xD: 1, 0xE: 2}


def _varlen(data: bytes, i: int) -> Tuple[int, int]:
    value = 0
    for _ in range(4):
        byte = data[i]
        i += 1
        value = (value << 7) | (byte & 0x7F)
        if byte < 0x80:
            break
    return value, i


def read_midi(file: Union[str, Path]) -> ScoreData:
    """Reads a MIDI file (formats 0 and 1).

    Damaged files are read as far as possible: a truncated track keeps the
    notes found before the damage.
    """
    return parse_midi(Path(file).read_bytes())


def parse_midi(data: bytes) -> ScoreData:
    if _fast is None:
        return _parse_midi(data)
    (
        resolution, rows, tracks, tempos, time_signatures, key_signatures, controls, bends, lyrics, markers
    ) = _fast.parse_midi(data, False)
    score = ScoreData(resolution, tempos=tempos, time_signatures=time_signatures, key_signatures=key_signatures)
    score._rows = rows  # for the tokenizers in C
    notes = np.frombuffer(rows, dtype=NOTE_DTYPE)
    controls = np.frombuffer(controls, dtype=CONTROL_DTYPE)
    bends = np.frombuffer(bends, dtype=PITCH_BEND_DTYPE)
    note = control = bend = 0
    for name, program, is_drum, n_notes, n_controls, n_bends in tracks:
        score.tracks.append(TrackData.from_rows(
            name.decode("utf-8", "replace").strip("\0 "), program, is_drum, notes=notes[note:note + n_notes],
            controls=controls[control:control + n_controls], pitch_bends=bends[bend:bend + n_bends],
        ))
        note, control, bend = note + n_notes, control + n_controls, bend + n_bends
    for track, tick, text in lyrics:
        (score if track < 0 else score.tracks[track]).lyrics.append((tick, text.decode("utf-8", "replace")))
    score.markers = [(tick, text.decode("utf-8", "replace")) for tick, text in markers]
    return score


def read_midi_notes(file: Union[str, Path]) -> np.ndarray:
    """The same as ``read_midi(file).note_array()``, without the steps in between."""
    with open(file, "rb") as f:
        data = f.read()
    if _fast is None:
        return _parse_midi(data).note_array()
    return np.frombuffer(_fast.parse_midi(data, True), dtype=NOTE_DTYPE)


def _parse_midi(data: bytes) -> ScoreData:
    """The version in Python of the reader of ``_fast.c``. Both give the same result."""
    start = data.find(b"MThd")  # tolerates RIFF (.rmi) wrappers
    if start < 0 or len(data) < start + 14:
        raise ValueError("Not a MIDI file: the MThd header is missing.")
    header_len, _, _, division = struct.unpack(">IHHH", data[start + 4:start + 14])
    if division & 0x8000:
        raise ValueError("MIDI files with SMPTE time division are not supported.")
    score = ScoreData(resolution=division)

    i = start + 8 + header_len
    chunks = []
    while i + 8 <= len(data):
        kind, size = data[i:i + 4], struct.unpack(">I", data[i + 4:i + 8])[0]
        if kind == b"MTrk":
            chunks.append(data[i + 8:i + 8 + size])
        i += 8 + size

    # Some files set every program in the first track, so programs are kept
    # as a fallback for the tracks that do not set their own.
    shared_programs: Dict[int, int] = {}
    for chunk in chunks:
        _read_track(chunk, score, shared_programs)
    return score


def _read_track(data: bytes, score: ScoreData, shared_programs: Dict[int, int]) -> None:
    tracks: Dict[Tuple[int, int], TrackData] = {}
    programs: Dict[int, int] = {}
    sounding: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
    controls: List[Tuple[int, int, tuple]] = []  # channel, program and (tick, number, value) or (tick, value)
    started: Dict[Tuple[int, int], int] = {}  # how many controls were before the first note
    lyrics: List[Tuple[int, str]] = []
    name = ""
    tick = status = i = 0
    size = len(data)
    try:
        while i < size:
            delta = data[i]
            i += 1
            if delta >= 0x80:
                delta, i = _varlen(data, i - 1)
            tick += delta
            byte = data[i]
            if byte >= 0x80:
                i += 1
                if byte == 0xFF:
                    kind = data[i]
                    length, i = _varlen(data, i + 1)
                    body = data[i:i + length]
                    i += length
                    if kind == 0x2F:
                        break
                    if kind == 0x51 and length == 3:
                        us = int.from_bytes(body, "big")
                        if us:
                            score.tempos.append((tick, 60_000_000 / us))
                    elif kind == 0x58 and length >= 2 and body[0] and body[1] <= 7:
                        score.time_signatures.append((tick, body[0], 2 ** body[1]))
                    elif kind == 0x59 and length == 2:
                        fifths = body[0] - 256 if body[0] > 127 else body[0]
                        if -7 <= fifths <= 7:
                            score.key_signatures.append((tick, fifths, "minor" if body[1] else "major"))
                    elif kind == 0x03 and not name:
                        name = body.decode("utf-8", "replace").strip("\0 ")
                    elif kind == 0x05 and body:
                        lyrics.append((tick, body.decode("utf-8", "replace")))
                    elif kind == 0x06 and body:
                        score.markers.append((tick, body.decode("utf-8", "replace")))
                    continue
                if byte in (0xF0, 0xF7):
                    length, i = _varlen(data, i)
                    i += length
                    continue
                if byte > 0xF0:
                    continue
                status = byte
            elif not status:
                raise ValueError("MIDI data without a status byte.")
            command, channel = status >> 4, status & 0x0F
            if _DATA_BYTES[command] == 1:
                value = data[i] & 0x7F
                i += 1
                if command == 0xC:
                    programs[channel] = value
                    shared_programs.setdefault(channel, value)
                continue
            first, second = data[i] & 0x7F, data[i + 1] & 0x7F
            i += 2
            program = programs.get(channel, shared_programs.get(channel, 0))
            if command == 0xB:
                controls.append((channel, program, (tick, first, second)))
            elif command == 0xE:
                controls.append((channel, program, (tick, (second << 7 | first) - 8192)))
            elif command == 0x9 and second:
                started.setdefault((channel, program), len(controls))
                sounding.setdefault((channel, first), []).append((tick, second, program))
            elif command in (0x8, 0x9):
                key = (channel, first)
                pending = sounding.get(key)
                if not pending:
                    continue
                # A note that starts at this very tick is not the one that ends
                still = [n for n in pending if n[0] == tick]
                for start, velocity, program in pending:
                    if start != tick:
                        track = tracks.get((channel, program))
                        if track is None:
                            track = tracks[(channel, program)] = TrackData(
                                program=program, is_drum=channel == DRUM_CHANNEL
                            )
                        track.notes.append(NoteEvent(start, tick, first, velocity))
                sounding[key] = still
    except IndexError:
        pass  # truncated track
    for i, (channel, program, event) in enumerate(controls):
        track = tracks.get((channel, program))
        if track is None or started[channel, program] > i:
            # the ones before the first note go to the track that starts after them
            track = next((tracks[key] for key, n in started.items() if key[0] == channel and n > i and key in tracks), None)
        if track is not None:
            (track.controls if len(event) == 3 else track.pitch_bends).append(event)
    (next(iter(tracks.values()), score)).lyrics.extend(lyrics)
    for track in tracks.values():
        track.name = name
        track.notes.sort(key=lambda n: n.start)
        score.tracks.append(track)


def _encode_varlen(value: int) -> bytes:
    out = [value & 0x7F]
    while value > 0x7F:
        value >>= 7
        out.append((value & 0x7F) | 0x80)
    return bytes(reversed(out))


def _chunk(events: List[Tuple[int, int, bytes]]) -> bytes:
    """Encodes (tick, order, message) events as a MIDI track."""
    body, last = bytearray(), 0
    for tick, _, message in sorted(events, key=lambda e: e[:2]):
        body += _encode_varlen(tick - last) + message
        last = tick
    body += b"\x00\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def _texts(kind: int, texts: List[Tuple[int, str]]) -> List[Tuple[int, int, bytes]]:
    encoded = ((tick, text.encode("utf-8")) for tick, text in texts)
    return [(tick, 1, bytes([0xFF, kind]) + _encode_varlen(len(text)) + text) for tick, text in encoded]


def dump_midi(score: ScoreData) -> bytes:
    """Encodes a score as a format 1 MIDI file."""
    meta = []
    for tick, bpm in score.tempos or [(0, 120.0)]:
        us = min(max(round(60_000_000 / bpm), 1), 0xFFFFFF)
        meta.append((tick, 0, b"\xff\x51\x03" + us.to_bytes(3, "big")))
    for tick, num, den in score.time_signatures:
        meta.append((tick, 1, b"\xff\x58\x04" + bytes([num, den.bit_length() - 1, 24, 8])))
    for tick, fifths, mode in score.key_signatures:
        meta.append((tick, 2, b"\xff\x59\x02" + bytes([fifths % 256, int(mode == "minor")])))
    meta += _texts(5, score.lyrics) + _texts(6, score.markers)
    chunks = [_chunk(meta)]

    channels = [c for c in range(16) if c != DRUM_CHANNEL]
    melodic = 0
    for track in score.tracks:
        if track.is_drum:
            channel = DRUM_CHANNEL
        else:
            # each track is its own chunk, so sharing a channel past the 15th
            # melodic track is still read back correctly
            channel = channels[melodic % len(channels)]
            melodic += 1
        name = track.name.encode("utf-8")
        events = [
            (0, 0, b"\xff\x03" + _encode_varlen(len(name)) + name),
            (0, 1, bytes([0xC0 | channel, track.program & 0x7F])),
        ]
        for tick, number, value in track.controls:
            events.append((tick, 1, bytes([0xB0 | channel, number & 0x7F, max(0, min(127, value))])))
        for tick, value in track.pitch_bends:
            value = max(0, min(16383, value + 8192))
            events.append((tick, 1, bytes([0xE0 | channel, value & 0x7F, value >> 7])))
        events += _texts(5, track.lyrics)
        for n in track.notes:
            events.append((n.start, 3, bytes([0x90 | channel, n.pitch, max(1, min(127, n.velocity))])))
            events.append((max(n.end, n.start + 1), 2, bytes([0x80 | channel, n.pitch, 0])))
        chunks.append(_chunk(events))
    return b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), score.resolution) + b"".join(chunks)


def write_midi(score: ScoreData, file: Union[str, Path]) -> None:
    Path(file).write_bytes(dump_midi(score))
