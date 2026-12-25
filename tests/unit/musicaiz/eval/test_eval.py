import numpy as np
import pytest
import matplotlib.pyplot as plt

from musicaiz import eval
from musicaiz.eval import _DEFAULT_MEASURES


@pytest.fixture
def dataset_path(fixture_dir):
    return fixture_dir / "datasets" / "jsbchorales" / "train"


@pytest.fixture
def dataset2_path(fixture_dir):
    return fixture_dir / "datasets" / "jsbchorales" / "test"


def test_get_all_dataset_measures(dataset_path):
    measures = eval.get_all_dataset_measures(
        dataset_path
    )
    assert len(measures) != 0


def test_get_average_dataset_measures(dataset_path):
    avgs = eval.get_average_dataset_measures(
        dataset_path
    )
    assert set(avgs.keys()) == set(_DEFAULT_MEASURES)


def test_get_distribution_all(dataset_path, dataset2_path):
    measures_1 = eval.get_all_dataset_measures(
        dataset_path
    )
    measures_2 = eval.get_all_dataset_measures(
        dataset2_path
    )

    # Compute the distances
    dataset_measures_dist = eval.euclidean_distance(measures_1)
    dataset2_measures_dist = eval.euclidean_distance(measures_2)
    inter_measures_dist = eval.euclidean_distance(measures_1, measures_2)

    keys = set(["0-1", "1-0", "1-2", "2-1", "0-2", "2-0"])
    assert set(dataset_measures_dist.keys()) == keys
    assert set(dataset2_measures_dist.keys()) == keys
    # between two datasets, the pieces with the same index are also compared
    assert set(inter_measures_dist.keys()) == keys | {"0-0", "1-1", "2-2"}

    for v in dataset_measures_dist.values():
        set(v.keys()) == set(_DEFAULT_MEASURES)
    for v in dataset2_measures_dist.values():
        set(v.keys()) == set(_DEFAULT_MEASURES)
    for v in inter_measures_dist.values():
        set(v.keys()) == set(_DEFAULT_MEASURES)

    # Plot the distributions
    eval.get_distribution(
        (dataset_measures_dist, "Dataset 1 intra"),
        (dataset2_measures_dist, "Dataset 2 intra"),
        (inter_measures_dist, "Dataset 1 - Dataset 2 inter"),
        measure="all",
        show=False
    )
    plt.close('all')

    eval.model_features_violinplot(
        dataset_measures_dist, dataset2_measures_dist,
        "Dataset 1", "Dataset 2",
        show=False
    )
    plt.close('all')

    eval.plot_measures(
        dataset_measures_dist, dataset2_measures_dist,
        "Dataset 1", "Dataset 2",
        show=False
    )
    plt.close('all')

    # Compute the overlapping area between the distributions
    ov_area = eval.compute_overlapped_area(
        dataset_measures_dist, dataset2_measures_dist, "PR"
    )

    assert ov_area <= 1.0

    kld = eval.compute_kld(
        dataset_measures_dist, dataset2_measures_dist, "PR"
    )


def _distances(values):
    return {str(i): {"PR": float(v)} for i, v in enumerate(values)}


@pytest.fixture
def samples():
    rng = np.random.default_rng(0)
    return rng.normal(20, 4, 300), rng.normal(26, 4, 120)


def test_get_average_dataset_measures_pads_iois(dataset_path):
    iois = [m["IOI"] for m in eval.get_all_dataset_measures(dataset_path)]
    longest = max(map(len, iois))
    expected = sum(np.pad(i, (0, longest - len(i))) for i in iois) / len(iois)

    avgs = eval.get_average_dataset_measures(dataset_path)

    np.testing.assert_allclose(avgs["IOI"], expected)


def test_euclidean_distance_between_datasets():
    a, b = [{"PR": 1}, {"PR": 2}], [{"PR": 1}, {"PR": 5}, {"PR": 9}]
    dist = eval.euclidean_distance(a, b)
    assert {k: v["PR"] for k, v in dist.items()} == {
        "0-0": 0, "0-1": 4, "0-2": 8, "1-0": 1, "1-1": 3, "1-2": 7,
    }


def test_euclidean_distance_within_dataset():
    a = [{"PR": 1}, {"PR": 2}]
    expected = {"0-1": {"PR": 1}, "1-0": {"PR": 1}}
    assert eval.euclidean_distance(a) == expected
    assert eval.euclidean_distance(a, a) == expected


def test_compute_kld_ignores_the_order(samples):
    a, _ = samples
    shuffled = np.random.default_rng(1).permutation(a)
    kld = eval.compute_kld(_distances(a), _distances(shuffled), "PR")
    assert kld == pytest.approx(0, abs=1e-9)


def test_compute_kld_of_normal_distributions():
    # large samples of two normals: KLD = (mean difference)^2 / (2 * variance)
    rng = np.random.default_rng(0)
    a, b = rng.normal(20, 4, 5000), rng.normal(24, 4, 3000)
    assert eval.compute_kld(_distances(a), _distances(b), "PR") == pytest.approx(0.5, abs=0.07)


def test_compute_kld_grows_with_the_shift(samples):
    a, _ = samples
    klds = [eval.compute_kld(_distances(a), _distances(a[:100] + d), "PR") for d in (0, 4, 8, 1000)]
    assert np.isfinite(klds).all()
    assert klds == sorted(klds)


def test_compute_oa_kld_labels(samples):
    a, b = map(_distances, samples)
    result = eval.compute_oa_kld(a, b, "model", "data")
    assert result["model"]["PR"]["KLD"] == eval.compute_kld(a, b, "PR")
    assert result["data"]["PR"]["KLD"] == eval.compute_kld(b, a, "PR")
    assert result["model"]["PR"]["KLD"] != result["data"]["PR"]["KLD"]
    assert result["model"]["PR"]["OA"] == pytest.approx(result["data"]["PR"]["OA"])
