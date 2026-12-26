import json
import math

import numpy as np
import pytest

import musicaiz as mz
from musicaiz.__main__ import main
from musicaiz.evaluation import GROUPS, Report, compare, describe, evaluate
from musicaiz.io import NoteEvent, ScoreData, TrackData

pytestmark = pytest.mark.filterwarnings("ignore:Less than")

SCALE = [0, 2, 4, 5, 7, 9, 11]


def _piece(seed, transpose=0, chromatic=False, bars=8):
    """A melody and a bass in C major."""
    random = np.random.RandomState(seed)
    tracks = []
    for base, lengths in ((60, [1, 2, 4]), (36, [4, 8])):
        notes, tick, step = [], 0, 3
        while tick < bars * 16:
            length = min(int(random.choice(lengths)), bars * 16 - tick)
            step = min(max(step + int(random.randint(-2, 3)), 0), 13)
            pitch = base + (step if chromatic else 12 * (step // 7) + SCALE[step % 7]) + transpose
            notes.append(NoteEvent(tick * 120, (tick + length) * 120, pitch))
            tick += length
        tracks.append(TrackData(notes=notes))
    return ScoreData(resolution=480, tracks=tracks)


@pytest.fixture(scope="module")
def real():
    return [_piece(i) for i in range(20)]


@pytest.fixture(scope="module")
def similar():
    return [_piece(i) for i in range(100, 120)]


def _score(*tracks, **kwargs):
    return ScoreData(resolution=480, tracks=[
        TrackData(notes=[NoteEvent(int(a * 480), int(b * 480), p) for a, b, p in notes]) for notes in tracks
    ], **kwargs)


def test_describe_by_hand():
    # two bars of 4/4: C E G C in quarters, and a half note with a chord
    piece = _score([(0, 1, 60), (1, 2, 64), (2, 3, 67), (3, 4, 72), (4, 6, 60), (4, 6, 64)])
    features = describe(piece)
    assert features["pitch_count"] == 4
    assert features["pitch_range"] == 12
    assert features["note_count"] == 6
    assert features["pitch_interval"] == pytest.approx((4 + 3 + 5 + 12 + 4) / 5)
    assert features["ioi"] == 1
    assert features["polyphony"] == pytest.approx(8 / 6)
    assert features["scale_consistency"] == 1
    assert features["empty_bars"] == 0
    assert features["pitch_class_histogram"][[0, 4, 7]] == pytest.approx([4 / 8, 3 / 8, 1 / 8])
    assert features["note_length_histogram"][[1, 2]] == pytest.approx([2 / 6, 4 / 6])
    assert features["pitch_class_transitions"].reshape(12, 12)[0, 4] == pytest.approx(2 / 5)
    assert features["pitch_entropy_1"] == pytest.approx((1.5 + 1) / 2)
    # the bars differ in 3 of 16 positions
    assert features["groove_similarity"] == pytest.approx(13 / 16)


def test_describe_drums_only():
    piece = _score([(i, i + 0.5, 36) for i in range(8)])
    piece.tracks[0].is_drum = True
    features = describe(piece)
    assert math.isnan(features["pitch_range"])
    assert math.isnan(features["polyphony"])
    assert features["note_count"] == 8
    assert features["groove_similarity"] == 1


def test_describe_does_not_depend_on_the_resolution(real):
    other = real[0]
    fine = ScoreData(resolution=960, tracks=[
        TrackData(notes=[NoteEvent(2 * n.start, 2 * n.end, n.pitch) for n in t.notes]) for t in other.tracks
    ])
    for a, b in zip(describe(other).values(), describe(fine).values()):
        assert a == pytest.approx(b)


def test_similar_music_is_close_to_the_floor(real, similar):
    report = evaluate(similar, real, "all")
    assert set(report.results) == {name for group in GROUPS.values() for name in group}
    for r in report:
        if r.name != "copied_notes":
            assert r.oa > r.oa_floor - 0.15, r
            assert 0 <= r.oa_interval[0] <= r.oa <= r.oa_interval[1] <= 1
            assert r.kld >= 0


def test_notices_the_wrong_notes(real):
    report = evaluate([_piece(i, chromatic=True) for i in range(100, 120)], real)
    for name in ("pitch_class_histogram", "pitch_entropy_4", "scale_consistency"):
        assert report[name].oa < report[name].oa_floor - 0.15
    # the rhythm is the same
    assert report["note_length_histogram"].oa > report["note_length_histogram"].oa_floor - 0.15


def test_notices_a_model_that_always_writes_the_same(real, similar):
    report = evaluate(similar[:1] * 20, real)
    assert report["pitch_class_histogram"].oa < 0.3
    assert report["pitch_range"].oa < 0.5


def test_copies_are_found_in_any_key(real, similar):
    new = evaluate(similar, real)["copied_notes"]
    copied = evaluate([_piece(i, transpose=3) for i in range(20)], real)["copied_notes"]
    half = evaluate([_piece(i, transpose=3) for i in range(10)] + similar[:10], real)["copied_notes"]
    assert new.generated < 0.05
    assert copied.generated > 0.95
    assert 0.45 < half.generated < 0.55
    assert copied.reference < 0.05


def test_the_results_of_the_protocol_never_change(real, similar):
    """If this fails, the formulas have changed: that needs a new protocol, not new numbers."""
    report = evaluate(similar, real)
    found = {r.name: (r.oa, r.kld, r.oa_floor, r.oa_interval[0]) for r in report if r.oa is not None}
    assert found.keys() == GOLDEN.keys()
    for name, expected in GOLDEN.items():
        assert found[name] == pytest.approx(expected, abs=1e-4), name
    assert report.reference_sha256 == GOLDEN_SHA256


def test_order_does_not_matter(real, similar):
    a, b = evaluate(similar, real), evaluate(similar[::-1], real[::-1])
    assert a == b


def test_files_objects_and_errors(tmp_path, real, similar):
    for name, pieces in (("generated", similar), ("reference", real)):
        (tmp_path / name).mkdir()
        for i, piece in enumerate(pieces):
            mz.Musa.from_score(piece).save(tmp_path / name / f"{i}.mid")
    (tmp_path / "generated" / "broken.mid").write_bytes(b"MThd")
    with pytest.warns(UserWarning, match="could not be read"):
        files = evaluate(tmp_path / "generated", tmp_path / "reference", workers=1)
    objects = evaluate([mz.Musa.from_score(p) for p in similar], real)
    assert files.results == objects.results
    assert files.generated_sha256 == objects.generated_sha256
    assert files.generated_pieces == 20
    assert [e.endswith("broken.mid") for e in files.errors] == [True]
    with pytest.warns(UserWarning, match="could not be read"):
        report = evaluate([*similar, _score([])], real, "pitch_range")
    assert list(report.errors) == ["generated 20"]


def test_report(tmp_path, real, similar):
    report = evaluate(similar, real, label="my_model")
    report.save(tmp_path / "report.json")
    assert Report.load(tmp_path / "report.json") == report
    assert "pitch_range" in report.summary()
    latex = report.to_latex()
    assert "my\\_model" in latex and "Pitch range" in latex
    assert latex == compare([report])
    assert compare([report, report]).count("my\\_model") == 2


def test_compare_needs_the_same_reference(real, similar):
    with pytest.raises(ValueError, match="reference_sha256"):
        compare([evaluate(similar, real, "ioi"), evaluate(similar, real[:-1], "ioi")])
    with pytest.raises(ValueError, match="metrics"):
        compare([evaluate(similar, real, "ioi"), evaluate(similar, real, "pitch_range")])


@pytest.mark.parametrize("kwargs, message", [
    ({"protocol": "mz-0"}, "Unknown protocol"),
    ({"metrics": "beauty"}, "Unknown metric"),
])
def test_wrong_arguments(real, similar, kwargs, message):
    with pytest.raises(ValueError, match=message):
        evaluate(similar, real, **kwargs)


def test_few_pieces(real):
    with pytest.raises(ValueError, match="at least 4"):
        evaluate(real[:3], real)
    with pytest.warns(UserWarning, match="Less than 100 pieces"):
        evaluate(real, real, "ioi")


def test_command(tmp_path, capsys, real, similar):
    for name, pieces in (("model", similar), ("reference", real)):
        (tmp_path / name).mkdir()
        for i, piece in enumerate(pieces):
            mz.Musa.from_score(piece).save(tmp_path / name / f"{i}.mid")
    result = tmp_path / "model.json"
    options = ["--metrics", "pitch_range", "ioi", "--workers", "1", "--save", str(result)]
    assert main(["evaluate", str(tmp_path / "model"), str(tmp_path / "reference"), *options]) == 0
    assert "model: 20 pieces against 20" in capsys.readouterr().out
    assert set(json.loads(result.read_text())["results"]) == {"pitch_range", "ioi"}
    assert main(["compare", str(result), str(result)]) == 0
    assert "\\toprule" in capsys.readouterr().out
    assert main(["evaluate", str(tmp_path / "nothing"), str(tmp_path / "reference")]) == 2


def test_same_values_as_muspy(real):
    muspy = pytest.importorskip("muspy")
    for piece in real[:5]:
        musa = mz.Musa.from_score(piece)
        features, music = describe(musa), musa.to_muspy()
        assert features["pitch_count"] == muspy.n_pitches_used(music)
        assert features["pitch_range"] == muspy.pitch_range(music)
        assert features["polyphony"] == pytest.approx(muspy.polyphony(music))
        assert features["scale_consistency"] == pytest.approx(muspy.scale_consistency(music))


# name: OA, KLD, floor of the OA and lower end of its interval
GOLDEN_SHA256 = "80bf5f9779c2509868290ea27f28faa94738403410eb8d5ab814514c7f4008f6"
GOLDEN = {
    "pitch_count": (0.782457, 0.155754, 0.892048, 0.626847),
    "pitch_class_histogram": (0.937412, 0.024017, 0.869804, 0.864405),
    "pitch_class_transitions": (0.900279, 0.053893, 0.857169, 0.808111),
    "pitch_range": (0.927348, 0.033934, 0.870937, 0.818756),
    "pitch_interval": (0.859428, 0.055336, 0.892804, 0.744052),
    "note_count": (0.897433, 0.047282, 0.89315, 0.791677),
    "ioi": (0.934745, 0.020178, 0.873751, 0.847712),
    "note_length_histogram": (0.918741, 0.025493, 0.869852, 0.824979),
    "note_length_transitions": (0.90031, 0.034682, 0.862333, 0.80272),
    "pitch_entropy_1": (0.953753, 0.010998, 0.887841, 0.878721),
    "pitch_entropy_4": (0.930165, 0.020988, 0.818022, 0.832456),
    "groove_similarity": (0.883734, 0.050802, 0.833837, 0.745872),
    "polyphony": (1.0, 0.0, 1.0, 1.0),
    "scale_consistency": (1.0, 0.0, 1.0, 1.0),
    "empty_bars": (1.0, 0.0, 1.0, 1.0),
}


def test_the_motifs_of_mz1_do_not_change(fixture_dir):
    """They are the ones of version 0.8, and ``segment()`` has other ones since version 1.0."""
    piece = fixture_dir / "datasets" / "jsbchorales" / "test" / "14.mid"
    assert describe(piece, ["motif_repetition"])["motif_repetition"] == pytest.approx(0.3265511449)
