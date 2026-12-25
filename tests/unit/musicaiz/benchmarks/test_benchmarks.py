import importlib.util
from pathlib import Path

import numpy as np
import pytest

from musicaiz import benchmarks
from musicaiz.benchmarks import Benchmark, Chord, Piece
from musicaiz.harmony.analysis import _VOCABULARY, ChordLabel
from musicaiz.io import NoteEvent, ScoreData, TrackData

CHORDS = [
    Chord(-1, 4, "C", "1", "M", 0), Chord(4, 6, "C", "7/5", "d7", 1), Chord(6, 8, "C", "5", "D7", 0),
    Chord(8, 12, "a", "1", "m", 0),
]


def _piece(number, chords=CHORDS):
    notes = [NoteEvent(480 * i, 480 * (i + 1), 60 + i % 12) for i in range(3, 16)]
    score = ScoreData(480, [TrackData(notes=notes)], [(0, 120)], [(0, 4, 4)])
    return Piece(str(number), number % 4, 4.0, 4.0, score, list(chords), [4.0, 8.0], [2.0, 4.0, 6.0, 8.0], 12.0)


@pytest.fixture
def benchmark():
    return Benchmark("bps-fh", [_piece(i) for i in range(1, 9)])


def _same(benchmark, **tasks):
    return {task: {p.id: value for p in benchmark} for task, value in tasks.items()}


def test_perfect_predictions(benchmark):
    score = benchmark.score(_same(benchmark, harmony=CHORDS, phrases=[4, 8], motifs=[2, 4, 6, 8]))
    for task in benchmarks.TASKS:
        assert set(score[task].values()) == {1.0}
        assert set(score.intervals[task].values()) == {(1.0, 1.0)}
    assert "roman" in score.summary()


def test_harmony_accuracy_by_hand(benchmark):
    predicted = [
        Chord(-1, 2, "C", "1", "M", 0), Chord(2, 4, "C", "1", "M", 1),  # 2 quarters with the wrong inversion
        Chord(4, 6, "G", "7", "d7", 1),                                 # another key and degree
        Chord(6, 8, "C", "5", "M", 0),                                  # another quality
        # from 8 to 12, nothing
    ]
    values = benchmark.score(_same(benchmark, harmony=predicted))["harmony"]
    expected = {"key": 7, "degree": 7, "quality": 7, "inversion": 7, "roman": 3, "all": 3}
    assert values == pytest.approx({k: v / 13 for k, v in expected.items()}, abs=1e-6)


def test_the_folds_count_the_same():
    long = [Chord(0, 100, "C", "1", "M", 0)]
    pieces = [_piece(1, long), _piece(2), _piece(3), _piece(4)]
    predictions = {"harmony": {"1": long, **{str(i): [] for i in (2, 3, 4)}}}
    assert Benchmark("bps-fh", pieces).score(predictions)["harmony"]["roman"] == pytest.approx(0.25)


@pytest.mark.parametrize("a, b", [("f+", "f#"), ("B-", "Bb"), ("C+", "D-"), ("E", "F-")])
def test_enharmonic_keys_are_equal(a, b):
    assert benchmarks._parse_key(a) == benchmarks._parse_key(b)
    assert benchmarks._parse_key(a) != benchmarks._parse_key(a.swapcase() if len(a) == 1 else a[0].swapcase() + a[1:])


def test_boundaries_by_hand(benchmark):
    # 5 is 1 beat away from 4 or 6, only one of them counts. 0 and 12 are the start and the end
    values = benchmark.score(_same(benchmark, phrases=[0, 5, 12], motifs=[1, 5, 11]))
    assert values["phrases"] == pytest.approx({"f1_beat": 2 / 3, "f1_bar": 2 / 3}, abs=1e-6)
    assert values["motifs"] == pytest.approx({"f1_beat": 4 / 7, "f1_bar": 6 / 7}, abs=1e-6)


def test_f1_is_the_best_matching():
    random = np.random.RandomState(0)
    for _ in range(50):
        a, b = (sorted(random.choice(20, 5, replace=False).tolist()) for _ in range(2))

        def best(i, j):
            if i == 5 or j == 5:
                return 0
            hit = 1 + best(i + 1, j + 1) if abs(a[i] - b[j]) <= 2 else 0
            return max(hit, best(i + 1, j), best(i, j + 1))

        assert benchmarks._f1(a, b, 2) == pytest.approx(2 * best(0, 0) / 10)


@pytest.mark.parametrize("chords, message", [
    ([(0, 4, "H", "1", "M", 0)], "not a key"),
    ([(0, 4, "C", "8", "M", 0)], "not a degree"),
    ([(0, 4, "C", "1", "sus4", 0)], "not one of"),
    ([(0, 4, "C", "1", "M", 4)], "not an inversion"),
    ([(4, 4, "C", "1", "M", 0)], "start and the end"),
    ([(0, 4, "C", "1", "M", 0), (3, 5, "C", "5", "M", 0)], "overlap"),
])
def test_wrong_chords(benchmark, chords, message):
    with pytest.raises(ValueError, match=message):
        benchmark.score(_same(benchmark, harmony=chords))


def test_wrong_predictions(benchmark):
    with pytest.raises(ValueError, match="missing in 'phrases'"):
        benchmark.score({"phrases": {"1": [4]}})
    with pytest.raises(ValueError, match="tasks"):
        benchmark.score({"melody": {}})
    with pytest.raises(ValueError, match="Unknown benchmark"):
        benchmarks.load("beatles")


def test_save_and_read(benchmark, tmp_path):
    predictions = benchmark.predict(lambda piece: {"harmony": CHORDS, "motifs": np.array([4.0, 8.0])})
    score = benchmark.save(predictions, tmp_path / "a.json", system="Mine", url="https://example.com")
    data = benchmarks.read(tmp_path / "a.json")
    assert data["system"] == "Mine" and data["trained_on_test"] is False
    assert benchmark.score(data["predictions"]) == score
    (tmp_path / "b.json").write_text("{}")
    with pytest.raises(ValueError, match="not found"):
        benchmarks.read(tmp_path / "b.json")


def test_every_chord_of_the_analysis_can_be_written():
    for mode, vocabulary in _VOCABULARY.items():
        for name, root, quality, *_ in vocabulary:
            label = ChordLabel(0, 480, 0.0, 0.5, 0, f"Bb {mode}", "", name, quality, (10 + root) % 12, 0)
            chord = benchmarks._from_label(label, 0.0, 1.0)
            benchmarks._comparable(chord)
            assert chord.key == ("B-" if mode == "major" else "b-")
    label = ChordLabel(0, 480, 0.0, 0.5, 0, "F# minor", "viio7/V", "viio7/V", "d7", 0, 2)
    assert benchmarks._from_label(label, 0.0, 1.0) == (0.0, 1.0, "f+", "7/5", "d7", 2)


def test_analysis_of_a_piece(benchmark):
    piece = benchmark["1"]
    chords = piece.chords_from(piece.musa.harmony())
    assert chords[-1].end == pytest.approx(12)
    assert piece.beats(480 * 4) == 0


def test_read_files(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    directory = tmp_path / "2"
    directory.mkdir()
    # a pickup, an ornament without duration, and a bar of 3/4 at the end
    notes = [(-1, 60, 60, 1, 0, -1), (0, 48, 53, 4, 1, 1), (0, 64, 62, 0, 0, 1), (4, 64, 62, 4, 0, 2), (8, 67, 64, 6, 0, 3)]
    pd.DataFrame(notes).to_csv(directory / "notes.csv", header=False, index=False)
    chords = [(-1, 4, "C", 1, "M", 0, "I"), (4, 9, "C", "7/5", "d7", 0, "x"), (8, 16, "a", "+4", "a6", 1, "x")]
    pd.DataFrame(chords).to_excel(directory / "chords.xlsx", header=False, index=False)
    phrases = [(-1, 4, "exp", "1st", "a"), (4, 8, "exp", "1st", "b"), (8, 14, "dev", "2nd", "c")]
    pd.DataFrame(phrases).to_excel(directory / "phrases.xlsx", header=False, index=False)
    # the name of this file changes in the dataset
    pd.DataFrame([0, 4, 8, 11]).to_excel(directory / "dBeats.xlsx", header=False, index=False)

    piece = benchmarks._read_bps_fh(tmp_path, 2)
    assert (piece.fold, piece.bar, piece.offset) == (2, 4.0, 4.0)
    assert [len(t.notes) for t in piece.score.tracks] == [3, 1]
    assert piece.score.time_signatures == [(0, 4, 4), (12 * 480, 3, 4), (15 * 480, 4, 4)]
    # the first chord counts where two overlap, and the last one ends with the music
    assert piece.chords == [
        (-1, 4, "C", "1", "M", 0), (4, 9, "C", "7/5", "d7", 0), (9, 14, "a", "+4", "a6", 1)
    ]
    assert (piece.phrases, piece.motifs, piece.phrases_end) == ([8], [4, 8], 14)


def test_the_table_does_not_trust_the_texts(benchmark, tmp_path):
    script = Path(__file__).parents[4] / "scripts" / "benchmark_table.py"
    spec = importlib.util.spec_from_file_location("benchmark_table", script)
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    predictions = _same(benchmark, phrases=[4, 8])
    benchmark.save(predictions, tmp_path / "a.json", system="<b>A|B</b>", description="[x](javascript:1)\n# T")
    row = table.tables(benchmark, [tmp_path / "a.json"])["phrases"].splitlines()[2]
    assert "<b>" not in row and "A\\|B" in row and "\\[x\\]" in row
    benchmark.save(predictions, tmp_path / "b.json", system="A", url="javascript:alert(1)")
    with pytest.raises(ValueError, match="not a valid address"):
        table.tables(benchmark, [tmp_path / "b.json"])
