import numpy as np
import pytest
import scipy.io

from fibrin_tda.distances import total_wasserstein
from fibrin_tda.io import MAT_VARIABLE, find_samples, load_stack
from fibrin_tda.persistence import cubical_persistence, filter_persistence
from fibrin_tda.preprocess import preprocess
from fibrin_tda.stats import permanova
from fibrin_tda.synthetic import fibre_stack
from fibrin_tda.vectorise import VECTORISATIONS, rank_function


def test_find_samples_parses_filenames(tmp_path):
    for name in ["17_sample_1.mat", "17_sample_4.mat", "notes.mat"]:
        (tmp_path / name).touch()
    samples = find_samples(tmp_path, {"17": "standard"})
    assert [(s.sample_id, s.timepoint) for s in samples] == [("17_1", "pre"), ("17_4", "day30")]


def test_total_wasserstein_combines_dimensions():
    a = {0: np.array([[0.0, 1.0]]), 1: np.array([[0.2, 0.6]])}
    b = {0: np.array([[0.0, 0.7]]), 1: np.array([[0.2, 0.2]])}
    assert total_wasserstein(a, b) == pytest.approx(np.hypot(0.3, np.sqrt(0.08)))


def test_rank_function():
    ranks = rank_function(np.array([[0.0, 1.0], [0.4, 0.6]]), np.array([0.0, 0.5, 1.0]))
    assert ranks[0, 0] == 1 and ranks[1, 1] == 2 and ranks[2, 2] == 1 and ranks[1, 0] == 0


def test_permanova():
    rng = np.random.default_rng(0)
    points = np.vstack([rng.normal(0, 1, (5, 2)), rng.normal(5, 1, (5, 2))])
    d = np.linalg.norm(points[:, None] - points[None], axis=-1)
    result = permanova(d, ["a"] * 5 + ["b"] * 5)
    assert result.exact and result.permutations == 252
    assert result.p_value == pytest.approx(2 / 252)  # only the true split and its swap


def test_pipeline_runs_on_synthetic_stacks():
    stack = fibre_stack(shape=(12, 120, 120), n_fibres=80, rng=1)
    diagrams = [filter_persistence(cubical_persistence(preprocess(stack, centre=(60, x), size=60)))
                for x in (50, 60, 70)]
    for vectorise in VECTORISATIONS.values():
        assert len(vectorise(diagrams)) == 3
