import wave
from pathlib import Path

import numpy as np
import pytest

import musicaiz
from musicaiz import _nn
from musicaiz.audio import basic_pitch, read_audio, transcribe, transkun, yourmt3
from musicaiz.audio.reader import resample
from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.plotters.html import annotated_musicxml
from musicaiz.synthesis import synthesize

WEIGHTS = Path(__file__).parents[4] / "third_party_weights" / "basic-pitch-1.npz"


@pytest.fixture(autouse=True)
def weights(monkeypatch, tmp_path):
    """The weights come from the file of the repository."""
    monkeypatch.setenv("MUSICAIZ_CACHE", str(tmp_path))
    address, *rest = _nn.DOWNLOADS["basic-pitch"]
    assert address.endswith("/main/third_party_weights/" + WEIGHTS.name)
    monkeypatch.setitem(_nn.DOWNLOADS, "basic-pitch", (WEIGHTS.as_uri(), *rest))
    _nn.load_weights.cache_clear()
    yield
    _nn.load_weights.cache_clear()


@pytest.fixture
def minuet():
    """The notes and the sound of a simple piece in G major."""
    chords = [(43, 71), (48, 72), (50, 69), (43, 67), (52, 67), (48, 64), (50, 66), (43, 67)]
    notes = []
    for bar, (bass, melody) in enumerate(chords):
        notes.append(NoteEvent(bar * 1440, bar * 1440 + 1300, bass, 80))
        for beat, step in enumerate((0, 3 if melody in (64, 66, 69, 71) else 4, 7)):
            notes.append(NoteEvent(bar * 1440 + beat * 480, bar * 1440 + beat * 480 + 440, melody + step, 90))
    track = TrackData(notes=sorted(notes, key=lambda n: (n.start, n.pitch)))
    score = musicaiz.Musa.from_score(ScoreData(480, [track], [(0, 110)], [(0, 3, 4)]))
    return score.notes, (synthesize(score, 22050), 22050)


def _found(notes, transcription, tolerance=0.05):
    others = [(n.pitch, n.start_sec) for n in transcription.notes]
    return np.mean([any(p == n.pitch and abs(s - n.start_sec) < tolerance for p, s in others) for n in notes])


def test_finds_the_notes(minuet):
    notes, audio = minuet
    transcription = transcribe(audio, align=False)
    assert _found(notes, transcription) > 0.8
    assert len(transcription.notes) < 1.6 * len(notes)
    assert all(1 <= n.velocity <= 127 for n in transcription.notes)


def test_aligned_transcription_can_be_analyzed(minuet, tmp_path):
    score = transcribe(minuet[1])
    assert score.key() == "G_MAJOR"
    assert score.key_signature_changes[0]["fifths"] == 1
    assert "G major" in {c.key for c in score.harmony()}
    assert score.segment().phrases
    score.save(tmp_path / "minuet.musicxml")
    assert len(musicaiz.load(tmp_path / "minuet.musicxml").notes) == len(score.notes)


def test_higher_threshold_finds_fewer_notes(minuet):
    assert len(transcribe(minuet[1], align=False, onset_threshold=0.9).notes) < len(
        transcribe(minuet[1], align=False).notes)


@pytest.mark.parametrize("size", [0, 1, 100, 30000])
def test_silence_has_no_notes(size):
    for align in (True, False):
        assert transcribe((np.zeros(size, np.float32), 22050), align=align).notes == []


def test_short_and_stereo_sound():
    time = np.arange(8000) / 16000
    tone = 0.5 * np.sin(2 * np.pi * 440 * time) * np.exp(-3 * time)
    score = transcribe((np.stack([tone, tone], axis=1), 16000))
    assert 69 in [n.pitch for n in score.notes]


def test_score_of_a_performance_has_one_tempo(minuet):
    score = transcribe(minuet[1])
    assert len(score.tempo_changes) > len(score.bars)

    def tempos(**options):
        return len(list(annotated_musicxml(score, **options).iter("sound")))

    assert tempos() > len(score.bars)
    assert tempos(all_tempos=False) == 1


def test_wrong_arguments(tmp_path):
    with pytest.raises(ValueError, match="basic-pitch, piano, multi"):
        transcribe("song.wav", "other")
    with pytest.raises(FileNotFoundError):
        transcribe(tmp_path / "missing.wav")
    with pytest.raises(ValueError, match="decimal"):
        transcribe((np.zeros(100, np.int16), 22050))
    (tmp_path / "text.mp3").write_text("this is not music")
    with pytest.raises(ValueError, match="cannot be read"):
        transcribe(tmp_path / "text.mp3")
    with pytest.raises(ValueError, match="musicaiz.transcribe"):
        musicaiz.load(tmp_path / "text.mp3")


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_read_wav(tmp_path, width):
    expected = np.array([[0, 0.5], [-0.5, 0.25], [-1, 0]])
    if width == 1:
        contents = (expected * 128 + 128).astype(np.uint8).tobytes()
    else:
        integers = (expected * 2 ** (8 * width - 1)).astype("<i8")
        contents = integers.reshape(-1, 1).view(np.uint8)[:, :width].tobytes()
    with wave.open(str(tmp_path / "a.wav"), "wb") as file:
        file.setparams((2, width, 8000, 0, "NONE", ""))
        file.writeframes(contents)
    audio, sample_rate = read_audio(tmp_path / "a.wav")
    assert sample_rate == 8000
    np.testing.assert_array_equal(audio, expected)


@pytest.mark.parametrize("name", ["a.flac", "decimals.wav", "a.mp3"])
def test_read_other_formats(tmp_path, name):
    soundfile = pytest.importorskip("soundfile")
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(22050) / 22050)
    soundfile.write(tmp_path / name, tone, 22050, subtype="FLOAT" if name == "decimals.wav" else None)
    audio, sample_rate = read_audio(tmp_path / name)
    assert sample_rate == 22050 and audio.shape[1] == 1
    assert abs(audio[5000:15000]).max() == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("origin, target", [(44100, 22050), (48000, 22050), (22050, 44100), (16000, 22050)])
def test_resample(origin, target):
    def tones(sample_rate):
        time = np.arange(sample_rate) / sample_rate
        return 0.4 * np.sin(2 * np.pi * 440 * time) + 0.3 * np.sin(2 * np.pi * 5000 * time)

    got = resample(tones(origin).astype(np.float32)[:, None], origin, target)[:, 0]
    assert len(got) == target
    np.testing.assert_allclose(got[500:-500], tones(target)[500:-500], atol=1e-4)


def test_find_notes():
    notes, onsets = np.zeros((100, 88)), np.zeros((100, 88))
    notes[10:40, 48], onsets[10, 48] = 0.8, 0.9
    notes[50:80, 20] = 0.6  # without an onset
    notes[60:65, 70], onsets[60, 70] = 0.9, 0.9  # too short
    found = sorted(basic_pitch.find_notes(notes, onsets, 0.5, 0.3, 11), key=lambda n: -n[2])
    assert [n[2] for n in found] == [69, 41]
    assert found[0][:2] == (10, 40)
    assert found[0][3] == pytest.approx(0.8)
    assert abs(found[1][0] - 50) <= 1 and abs(found[1][1] - 80) <= 1


def test_best_intervals():
    """The same example as the one of the authors of the network in ONNX."""
    scores = np.full((6, 6, 4), -5.0, np.float32)
    scores[3, 1, 0] = scores[5, 5, 0] = 4
    scores[4, 0, 1] = 6
    scores[2, 2, 2] = 3
    assert transkun.best_intervals(scores, [0] * 4) == [[(1, 3), (5, 5)], [(0, 4)], [(2, 2)], []]
    assert transkun.best_intervals(scores, [4, 0, 0, 0])[0] == [(5, 5)]


def _fake_segment(audio, first):
    """A note that sounds from the second 1 to the 11 of the recording, and a pedal. The first segment starts at -8."""
    place = _fake_segment.calls * 8 - 8
    _fake_segment.calls += 1
    events = [[] for _ in transkun.TRACKS]
    start, end = 1 - place, 11 - place
    if start < 16 and end > 0:
        events[50].append(transkun.Event(max(start, 0), min(end, 16), 69, 80, start >= 0, end <= 16))
        events[0].append(transkun.Event(max(start, 0), min(end, 16), -64, 100, start >= 0, end <= 16))
    return events, [0] * len(events)


def test_piano_joins_the_segments(monkeypatch):
    _fake_segment.calls = 0
    monkeypatch.setattr(transkun, "_segment", _fake_segment)
    noise = np.random.default_rng(0).normal(size=44100 * 20) / 10
    score = transcribe((noise, 44100), "piano", align=False)
    assert [(n.pitch, n.velocity) for n in score.notes] == [(69, 80)]
    assert score.notes[0].start_sec == pytest.approx(1, abs=0.03)
    assert score.notes[0].end_sec == pytest.approx(11, abs=0.03)
    assert len(score.instruments[0].pedals) == 1


def _tokens(*events):
    first = {"shift": yourmt3.SHIFT, "pitch": yourmt3.PITCH, "on": yourmt3.STRENGTH, "tie": yourmt3.TIE,
             "program": yourmt3.PROGRAM, "drum": yourmt3.DRUM}
    return [yourmt3.END if name == "end" else first[name] + value for name, value in events]


def test_read_tokens():
    first = _tokens(("tie", 0), ("shift", 100), ("program", 40), ("on", 1), ("pitch", 60), ("pitch", 64), ("drum", 36),
                    ("shift", 150), ("on", 0), ("pitch", 60), ("end", 0), ("pitch", 70))
    # the 64 is still sounding, and ends 0.5 seconds later. The segment starts at 2.05
    second = _tokens(("program", 40), ("pitch", 64), ("tie", 0), ("shift", 50), ("on", 0), ("pitch", 64),
                     ("program", 42), ("on", 1), ("pitch", 48), ("pitch", 50), ("end", 0))
    # the 50 is not sounding any more
    third = _tokens(("program", 42), ("pitch", 48), ("tie", 0), ("end", 0))
    notes = sorted(yourmt3.read_tokens([first, second, third], 6), key=lambda n: (n.program, n.pitch))
    assert [(n.program, n.pitch) for n in notes] == [(40, 60), (40, 64), (42, 48), (42, 50), (yourmt3.DRUMS, 36)]
    times = [(1, 1.5), (1, 2.55), (2.55, 6), (2.55, 4.1), (1, 1.01)]
    assert [(n.start, n.end) for n in notes] == [pytest.approx(t) for t in times]


def test_read_wrong_tokens():
    """What does not follow the grammar is ignored, but the notes that were sounding end."""
    good = _tokens(("tie", 0), ("pitch", 50), ("shift", 10), ("program", 0), ("pitch", 50), ("on", 1), ("pitch", 60), ("end", 0))
    without_tie = _tokens(("shift", 10), ("program", 0), ("on", 1), ("pitch", 72), ("end", 0))
    notes = yourmt3.read_tokens([good, without_tie, []], 6)
    assert [(n.pitch, n.start, n.end) for n in notes] == [(60, 0.1, 2.05)]


class _FakeNetwork:
    """In every segment, the channel 0 has a violin, the 5 has drums that start later, and the 12 repeats the violin."""
    violin = _tokens(("tie", 0), ("shift", 20), ("program", 40), ("on", 1), ("pitch", 69), ("shift", 120), ("on", 0),
                     ("pitch", 69), ("end", 0))
    drums = _tokens(("tie", 0), *[("shift", 1 + i) for i in range(70)], ("drum", 38), ("end", 0))
    voice = _tokens(("tie", 0), ("shift", 30), ("program", 100), ("on", 1), ("pitch", 72), ("shift", 60), ("on", 0),
                    ("pitch", 72), ("end", 0))

    def __init__(self, name):
        self.name = name

    def run(self, _, inputs):
        if self.name == "yourmt3-encoder":
            assert inputs["spec"].shape[1:] == (110, 1024)
            rows = np.arange(len(inputs["spec"]) * 13, dtype=np.float32)[:, None, None, None]
            return [rows] * 16
        channels = (inputs["ck_0"].ravel() % 13).astype(int)
        lists = {0: self.violin, 5: self.drums, 7: self.voice, 12: self.violin}
        position = int(inputs["pos"][0])
        assert inputs["pk_0"].shape[3] > position
        ids = np.array([(lists.get(c, _tokens(("tie", 0), ("end", 0))))[position] for c in channels])
        n = len(ids)
        return [ids, None] + [np.zeros((n, 6, 64), np.float32)] * 16


def test_instruments_have_their_tracks(monkeypatch):
    monkeypatch.setattr(yourmt3, "_session", _FakeNetwork)
    noise = np.random.default_rng(0).normal(size=(16000 * 12, 2)) / 10
    score = transcribe((noise, 16000), "multi", align=False)
    assert [(i.name, i.program, i.is_drum) for i in score.instruments] == [
        ("Violin", 40, False), ("Voice", 53, False), ("Drums", 0, True),
    ]
    starts = [[n.start_sec for n in score.notes if n.instrument_idx == i] for i in range(3)]
    assert [len(s) for s in starts] == [6, 6, 6]  # 6 segments of 2.05 seconds
    assert starts[0][:2] == pytest.approx([0.2, 2.25], abs=0.01)
    assert len(transcribe((noise, 16000), "multi").instruments) == 3


def test_only_drums(monkeypatch):
    drums = [yourmt3.Note(i / 2, i / 2 + 0.01, 36 + 2 * (i % 2), yourmt3.DRUMS) for i in range(16)]
    monkeypatch.setattr(yourmt3, "transcribe_instruments", lambda audio: drums)
    noise = np.random.default_rng(0).normal(size=16000 * 8) / 10
    assert len(transcribe((noise, 16000), "multi").notes) == 16
