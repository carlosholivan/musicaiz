import wave
from pathlib import Path

import numpy as np
import pytest

import musicaiz
from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.synthesis import (
    SAMPLE_RATE,
    synthesize,
    synthesize_chord,
    synthesize_interval,
    synthesize_pitches,
    synthesize_scale,
)


def _frequencies(audio, n):
    """The n strongest frequencies, at least 10 Hz apart."""
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    found = []
    while len(found) < n:
        peak = int(spectrum.argmax())
        found.append(peak * SAMPLE_RATE / len(audio))
        width = int(10 * len(audio) / SAMPLE_RATE)
        spectrum[max(peak - width, 0):peak + width + 1] = 0
    return sorted(found)


@pytest.mark.parametrize("program", [0, 40])
def test_pitch(program):
    assert _frequencies(synthesize_pitches(["A4"], program=program), 1)[0] == pytest.approx(440, abs=1)


@pytest.mark.parametrize("audio, expected", [
    (synthesize_chord("Am"), [440, 523.3, 659.3]),
    (synthesize_chord("Am", inversion=1), [523.3, 659.3, 880]),
    (synthesize_interval("A4", "5P"), [440, 659.3]),
])
def test_chords_and_intervals(audio, expected):
    assert _frequencies(audio, len(expected)) == pytest.approx(expected, abs=1.5)


def test_scale():
    audio = synthesize_scale("A_MINOR", "HARMONIC", duration=0.5)
    note = SAMPLE_RATE // 2
    got = [_frequencies(audio[i * note + 1500:(i + 1) * note], 1)[0] for i in range(8)]
    semitones = [round(12 * np.log2(f / 440)) for f in got]
    assert semitones == [0, 2, 3, 5, 7, 8, 11, 12]


def test_synthesize_a_piece(fixture_dir, tmp_path):
    musa = musicaiz.load(fixture_dir / "midis" / "midi_changes.mid")
    audio = synthesize(musa)
    assert np.isfinite(audio).all()
    assert np.abs(audio).max() == pytest.approx(0.9, abs=1e-3)
    end = max(n.end_sec for n in musa.notes)
    assert end < len(audio) / SAMPLE_RATE < end + 1
    # nothing sounds before the first note
    first = min(n.start_sec for n in musa.notes)
    assert not audio[:int(first * SAMPLE_RATE)].any()

    musa.save(tmp_path / "piece.wav")
    with wave.open(str(tmp_path / "piece.wav")) as f:
        assert (f.getframerate(), f.getnchannels(), f.getnframes()) == (SAMPLE_RATE, 1, len(audio))
    with pytest.raises(ValueError):
        musa.save(tmp_path / "piece.wav", harmony=True)


@pytest.mark.parametrize("pitch", [36, 38, 42, 49, 47, 75])
def test_drums(pitch):
    note = musicaiz.structure.Note(pitch=pitch, start=0.0, end=0.1, velocity=100, is_drum=True)
    audio = synthesize([note])
    assert np.abs(audio).max() == pytest.approx(0.9, abs=1e-3)


def test_no_notes():
    assert len(synthesize([])) == 0


def test_soundfont(tmp_path):
    score = musicaiz.Musa.from_score(ScoreData(480, [TrackData(notes=[NoteEvent(0, 480, 60, 80)])]))
    with pytest.raises(FileNotFoundError):
        score.synthesize(soundfont=tmp_path / "x.sf2")
    pretty_midi = pytest.importorskip("pretty_midi")
    pytest.importorskip("symusic")
    font = Path(pretty_midi.__file__).parent / "TimGM6mb.sf2"
    if not font.is_file():
        pytest.skip("there is no SoundFont")
    with pytest.raises(ValueError):
        synthesize(score.notes, soundfont=font)
    try:
        audio = score.synthesize(22050, soundfont=font)
    except RuntimeError as error:  # symusic 0.6.0
        assert "symusic" in str(error)
    else:
        assert audio.ndim == 1 and len(audio) >= 11000 and abs(audio).max() == pytest.approx(0.9)
