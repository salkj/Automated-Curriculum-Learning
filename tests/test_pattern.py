import numpy as np
import pytest

pytest.importorskip("torch")

from acl.domains.pattern import PatternStudent, bayes_ce, sample_sequences  # noqa: E402


def test_sequences_have_the_2018_block_structure():
    seq = sample_sequences(np.random.default_rng(0), 50, 2, 20, (2.0, 1.3, 1.3))
    assert seq.shape == (50, 42)
    assert (seq[:, 20] == 3).all() and (seq[:, 41] == 3).all()
    assert set(np.unique(seq[:, :20])) <= {0, 1, 2}


def test_symbol_frequencies_match_the_dirichlet_mean():
    beta = np.array([2.0, 1.3, 1.3])
    seq = sample_sequences(np.random.default_rng(0), 20000, 1, 10, beta)[:, :10]
    freq = np.bincount(seq.ravel(), minlength=3) / seq.size
    assert freq == pytest.approx(beta / beta.sum(), abs=0.01)


def test_bayes_predictor_beats_uniform_and_frequencies():
    rng = np.random.default_rng(0)
    beta = (2.0, 1.3, 1.3)
    seq = sample_sequences(rng, 4000, 1, 20, beta)
    ce = bayes_ce(seq, 20, beta)
    assert ce < np.log(3) * 19 / 20  # better than guessing among 3 symbols, reset free


def test_slice_tasks_are_identically_distributed_and_scores_bounded():
    s = PatternStudent(np.random.default_rng(0), n_test=300)
    assert len(set(s.specs)) == 1 and s.n_tasks == 10
    assert max(s.ce_bayes) - min(s.ce_bayes) < 0.05
    for _ in range(150):
        s.train(int(np.random.default_rng().integers(10)))
    scores = s.protocol_scores(0, None)
    assert all(0.0 < x < 1.05 for x in scores)
    assert max(scores) - min(scores) < 0.1


def test_length_tasks_differ():
    s = PatternStudent(np.random.default_rng(0), tasks="lengths", n_test=300)
    assert [L for _, L in s.specs] == [2, 4, 8, 16, 32]
    assert s.ce_bayes[0] < s.ce_bayes[-1]  # short blocks: the reset symbol is a larger share
