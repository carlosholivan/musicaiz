"""Dependency-free Standard MIDI File reader and writer."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np

from .score_data import NOTE_DTYPE, NoteEvent, ScoreData, TrackData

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
    resolution, rows, tracks, tempos, time_signatures, key_signatures = _fast.parse_midi(data, False)
    score = ScoreData(resolution, tempos=tempos, time_signatures=time_signatures, key_signatures=key_signatures)
    score._rows = rows  # for the tokenizers in C
    notes, first = np.frombuffer(rows, dtype=NOTE_DTYPE), 0
    for name, program, is_drum, count in tracks:
        name = name.decode("utf-8", "replace").strip("\0 ")
        score.tracks.append(TrackData.from_rows(name, program, is_drum, notes[first:first + count]))
        first += count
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
            if command == 0x9 and second:
                program = programs.get(channel)
                if program is None:
                    program = shared_programs.get(channel, 0)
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
        for n in track.notes:
            events.append((n.start, 3, bytes([0x90 | channel, n.pitch, max(1, min(127, n.velocity))])))
            events.append((max(n.end, n.start + 1), 2, bytes([0x80 | channel, n.pitch, 0])))
        chunks.append(_chunk(events))
    return b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), score.resolution) + b"".join(chunks)


def write_midi(score: ScoreData, file: Union[str, Path]) -> None:
    Path(file).write_bytes(dump_midi(score))
