import numpy as np
import pytest

from acl import teachers as T


def _bandit(teacher, means, steps, rng, switch_at=None):
    """Stationary (or switching) Bernoulli rewards; returns choice counts per phase."""
    counts = np.zeros((2, len(means)))
    for t in range(steps):
        m = means if switch_at is None or t < switch_at else means[::-1]
        a = teacher.choose()
        teacher.update(a, float(rng.random() < m[a]), None)
        counts[int(switch_at is not None and t >= switch_at), a] += 1
    return counts


@pytest.mark.parametrize("kind", list(T.REGISTRY))
def test_probs_are_a_distribution(kind):
    t = T.make(kind, 5, np.random.default_rng(0))
    for i in range(50):
        p = t.probs()
        assert p.shape == (5,) and np.all(p >= 0) and p.sum() == pytest.approx(1.0)
        a = t.choose()
        assert 0 <= a < 5
        t.update(a, float(np.sin(i)), 0.1 * (i % 10))


def test_uniform_is_uniform():
    t = T.Uniform(4, np.random.default_rng(0))
    counts = np.bincount([t.choose() for _ in range(40000)], minlength=4)
    np.testing.assert_allclose(counts / 40000, 0.25, atol=0.01)


def test_fixed_defaults_to_target():
    t = T.Fixed(6, np.random.default_rng(0))
    assert {t.choose() for _ in range(20)} == {5}


def test_exp3_no_overflow_with_extreme_rewards():
    """Regression: the 2018 EXP3 multiplied raw weights and overflowed to inf/nan."""
    t = T.EXP3(3, np.random.default_rng(0), gamma=0.5)
    for _ in range(20000):
        a = t.choose()
        t.update(a, 1e6 if a == 0 else -1e6, None)
    assert np.all(np.isfinite(t.logw)) and np.all(np.isfinite(t.probs()))


@pytest.mark.parametrize("cls", [T.EXP3, T.EXP3S])
def test_exp3_finds_best_arm(cls):
    t = cls(4, np.random.default_rng(1), gamma=0.1, use_abs=False)
    counts = _bandit(t, [0.2, 0.2, 0.8, 0.2], 3000, np.random.default_rng(2))
    assert counts[0].argmax() == 2


def test_exp3s_tracks_a_switching_arm_better_than_exp3():
    means = [0.9, 0.1, 0.1]
    res = {}
    for cls in (T.EXP3, T.EXP3S):
        c = _bandit(
            cls(3, np.random.default_rng(3), gamma=0.1, use_abs=False), means, 4000, np.random.default_rng(4), 2000
        )
        res[cls.__name__] = c[1, 2] / c[1].sum()  # share of the new best arm after the switch
    assert res["EXP3S"] > res["EXP3"]


def test_quantile_normaliser_range_and_window():
    n = T.QuantileNormalizer(window=10)
    out = [n(float(x)) for x in range(100)]
    assert all(-1.0 <= o <= 1.0 for o in out)
    assert len(n.hist) == 10
    assert out[-1] == 1.0
    assert T.QuantileNormalizer()(5.0) == 0.0


def test_manual_advances_on_threshold_and_mixes():
    t = T.Manual(3, np.random.default_rng(0), threshold=0.5, mix=0.2)
    assert t.choose() == 0
    t.update(0, 0.0, 0.4)
    assert t.stage == 0
    t.update(0, 0.0, 0.6)
    assert t.stage == 1
    np.testing.assert_allclose(t.probs(), [0.2, 0.8, 0.0])
    t.update(2, 0.0, 1.0)  # score of a task that is not the current stage is ignored
    assert t.stage == 1


def test_online_credits_the_chosen_task():
    """Regression: TSCL Window teacher credited every reward to task 0."""
    t = T.OnlineEpsGreedy(3, np.random.default_rng(0), epsilon=0.0)
    t.update(2, 1.0, None)
    assert t.q[2] > 0 and t.q[0] == 0
    assert t.choose() == 2


def test_thompson_visits_unseen_tasks_first_then_prefers_progress():
    t = T.ThompsonWindow(3, np.random.default_rng(0), window=5)
    first = []
    for _ in range(3):
        a = t.choose()
        first.append(a)
        t.update(a, 0.0, None)
    assert sorted(first) == [0, 1, 2]
    for _ in range(5):
        t.update(1, 0.5, None)
    assert np.mean([t.choose() == 1 for _ in range(200)]) > 0.9


def test_alp_prefers_task_with_changing_score():
    t = T.ALP(3, np.random.default_rng(0), epsilon=0.0)
    for task, first in enumerate([0.5, 0.0, 0.0]):
        t.update(task, 0.0, first)
    for k in range(10):
        t.update(0, 0.0, 0.5)  # flat
        t.update(1, 0.0, 0.1 * k)  # improving
        t.update(2, 0.0, 0.0)  # flat
    p = t.probs()
    assert p[1] > 0.9
    with pytest.raises(ValueError):
        t.update(0, 0.0, None)


def test_alp_detects_forgetting():
    t = T.ALP(2, np.random.default_rng(0), epsilon=0.0)
    for _ in range(50):
        t.update(0, 0.0, 0.9)
        t.update(1, 0.0, 0.9)
    for k in range(5):
        t.update(1, 0.0, 0.9 - 0.15 * k)  # task 1 being forgotten
    assert t.probs()[1] > 0.9


def test_unknown_teacher():
    with pytest.raises(ValueError):
        T.make("oracle_of_delphi", 3, np.random.default_rng(0))
