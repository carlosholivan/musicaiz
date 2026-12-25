import pytest

from musicaiz.features import compute_ssm


@pytest.mark.parametrize("ssm_type, measures", [("louie", None), ("measure", "PR"), ("measures", "all")])
def test_compute_ssm(fixture_dir, ssm_type, measures):
    pytest.importorskip("scipy")
    got = compute_ssm(fixture_dir / "midis" / "midi_data.mid", ssm_type, measures)
    assert got.ndim == 2 and got.shape[0] == got.shape[1] > 0
