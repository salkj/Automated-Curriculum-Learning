import numpy as np
import pytest

from acl.domains.lockkey import LockKey, LockKeyDQNStudent
from acl.domains.thesis_grids import HALLWAY, SPIRAL, SPIRAL_GOALS, ThesisGrid, make_student
from acl.nets import DQN, MLP
from acl.runner import run
from acl.teachers import DeepQ

# ---- maps match the 2018 code


def test_long_hallway_matches_2018_layout_and_tasks():
    assert HALLWAY.shape == (5, 33) and (HALLWAY != -1).sum() == 93
    env = ThesisGrid(map="long_hallway", goals="columns")
    assert env.n_tasks == 7 and env.horizon == 93 and env.start == (1, 1)
    assert [sorted(g)[0][1] for g in env.goal_sets] == [5, 9, 13, 17, 21, 25, 29]
    assert all(len(g) == 3 for g in env.goal_sets) and env.values == [101.0] * 7
    cells = ThesisGrid(map="long_hallway", goals="cells")
    assert all(g == {(1, c)} for g, c in zip(cells.goal_sets, range(5, 30, 4), strict=True))
    # each task is its own map: the view only ever shows that task's goal
    assert (env.layouts[0] == 101).sum() == 3 and (env.layouts[0][1:4, 9] == 0).all()


def test_spiral_matches_2018_layout_and_tasks():
    env = ThesisGrid(map="spiral", goals="cells")
    assert env.horizon == SPIRAL.size == 221 and env.n_tasks == 10
    assert env.values == [float(v) for v in range(1, 11)]
    # one map with every goal drawn, only the task's own goal ends an episode
    assert all((env.layouts[0][g] == v) for g, v in zip(SPIRAL_GOALS, range(1, 11), strict=True))
    assert env.shortest == sorted(env.shortest)  # goals further along the spiral are further away
    pos = (2, 1)
    n, r, done = env.step(pos, 1, task=5)  # step onto goal 0's cell while on task 5
    assert n == SPIRAL_GOALS[0] and not done


def test_dfs_distance_reproduces_2018_search_not_shortest_paths():
    env = ThesisGrid(map="long_hallway", goals="columns", rules="thesis", shaping="positive", distance="dfs")
    # the 2018 DFS reports 6, 7, 8 for cells 3, 2, 1 steps from the first goal column
    assert [env.dist[0][(1, c)] for c in (2, 3, 4)] == [6, 7, 8]
    assert [env.bfs[0][(1, c)] for c in (2, 3, 4)] == [3, 2, 1]


@pytest.mark.parametrize(
    "kw,reaches",
    [
        ({"map": "long_hallway", "goals": "columns", "shaping": "positive", "distance": "bfs"}, False),
        ({"map": "long_hallway", "goals": "columns", "shaping": "positive", "distance": "dfs"}, True),
        ({"map": "long_hallway", "goals": "cells", "shaping": "positive", "distance": "dfs"}, False),
        ({"map": "spiral", "goals": "cells", "shaping": "proportional", "distance": "bfs"}, False),
        ({"map": "spiral", "goals": "cells", "shaping": "none", "distance": "bfs"}, True),
    ],
)
def test_optimal_policy_under_2018_rewards(kw, reaches):
    env = ThesisGrid(rules="thesis", **kw)
    assert all(env.optimal_reaches_goal(t)[0] == reaches for t in range(env.n_tasks))


def test_fixed_rules_pay_only_at_the_goal_and_optimal_policy_reaches_it():
    env = ThesisGrid(map="spiral", goals="cells", rules="fixed")
    assert env.step((1, 1), 0, 0) == ((1, 1), 0.0, False)  # wall bump is free
    assert env.step((1, 1), 2, 0) == ((2, 1), 0.0, False)
    assert all(env.optimal_reaches_goal(t)[0] for t in range(env.n_tasks))


def test_scores_are_normalised_by_shortest_path():
    s = make_student({"env": {"map": "long_hallway", "goals": "columns", "rules": "fixed"}}, np.random.default_rng(0))
    for _ in range(300):
        s.train(0)
    # 1.0 for a shortest path, gamma^k for k extra steps
    assert s.evaluate(0, 3, np.random.default_rng(1))[0] >= 0.98**2


# ---- networks


def test_mlp_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    net = MLP([3, 5, 2], rng, activation="tanh", init=0.5)
    x, a, y = rng.normal(size=(4, 3)), np.array([0, 1, 1, 0]), rng.normal(size=4)

    def loss():
        q = net(x)
        return np.mean((q[np.arange(4), a] - y) ** 2)

    # numerical gradient of W1[0, 0]
    W = net.params[0]
    eps = 1e-6
    W[0, 0] += eps
    lp = loss()
    W[0, 0] -= 2 * eps
    lm = loss()
    W[0, 0] += eps
    num = (lp - lm) / (2 * eps)
    # one RMSProp step from zero state moves the weight by -lr * g / (sqrt(0.1 g^2) + eps)
    before = W[0, 0]
    net.fit_actions(x, a, y)
    step = W[0, 0] - before
    assert np.sign(step) == -np.sign(num)
    assert abs(step) == pytest.approx(net.lr / np.sqrt(0.1), rel=1e-4)


def test_dqn_learns_a_two_state_chain():
    rng = np.random.default_rng(0)
    d = DQN(2, 2, rng, hidden=(8,), lr=0.01, replay=8)
    s0, s1 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    for _ in range(3000):
        d.learn(s0, 1, 0.0, s1, False, 0.9, rng)  # right -> s1
        d.learn(s1, 1, 1.0, s1, True, 0.9, rng)  # right at s1 -> reward 1, done
        d.learn(s0, 0, 0.0, s0, False, 0.9, rng)  # left stays
    q0, q1 = d.net(s0)[0], d.net(s1)[0]
    assert q1[1] == pytest.approx(1.0, abs=0.1) and q0[1] == pytest.approx(0.9, abs=0.1)
    assert d.greedy(s0, rng) == 1


def test_lockkey_dqn_student_sees_2018_layout_values_and_key_bit():
    env = LockKey(rules="fixed")
    s = LockKeyDQNStudent(env, np.random.default_rng(0), obs_scale=1.0)
    x = s._state((9, 2), True, 0)  # just below the key
    assert x.shape == (10,) and x[1] == 10.0 and x[-1] == 1.0
    thesis = LockKeyDQNStudent(LockKey(rules="thesis"), np.random.default_rng(0))
    assert thesis._state((9, 2), True, 0).shape == (9,)  # 2018: the key is not observed


# ---- teachers


def test_deepq_teacher_learns_to_pick_the_rewarding_task():
    rng = np.random.default_rng(0)
    t = DeepQ(3, rng, history=2, hidden=16, discount=0.0, epsilon=0.1, lr=0.01)
    for _ in range(1500):
        a = t.choose()
        t.update(a, 1.0 if a == 2 else 0.0, None)
    assert np.argmax(t.probs()) == 2


def test_frozen_deepq_teacher_stops_learning():
    rng = np.random.default_rng(0)
    t = DeepQ(3, rng, history=2, hidden=4)
    t.freeze()
    w = [p.copy() for p in t.net.params]
    for _ in range(50):
        a = t.choose()
        t.update(a, 1.0, None)
    assert all(np.array_equal(a, b) for a, b in zip(w, t.net.params, strict=True))
    assert t.hist.any()  # the state still tracks the rewards


def test_pretrained_teacher_run_is_reproducible_and_not_charged():
    dom = {"kind": "lockkey", "env": {"rules": "fixed"}, "student": {"kind": "dqn", "hidden": [30, 30]}}
    spec = {
        "kind": "dqn",
        "signal": "self",
        "signal_window": 5,
        "pretrain": {"student": {"kind": "dqn"}, "budget": 3000},
    }
    a = run(dom, spec, seed=0, budget=2000, eval_every=1000, n_eval=1, n_signal_eval=1)
    b = run(dom, spec, seed=0, budget=2000, eval_every=1000, n_eval=1, n_signal_eval=1)
    assert [c["scores"] for c in a["curve"]] == [c["scores"] for c in b["curve"]]
    assert [c["counts"] for c in a["curve"]] == [c["counts"] for c in b["curve"]]
    assert a["curve"][0]["budget"] == 0.0  # pretraining is not charged to the run


def test_frozen_epsilon_sets_teacher_exploration_after_pretraining(monkeypatch):
    seen = {}
    orig = DeepQ.freeze

    def spy(self):
        orig(self)
        seen["teacher"] = self

    monkeypatch.setattr(DeepQ, "freeze", spy)
    dom = {"kind": "thesis_grids", "env": {"map": "long_hallway", "goals": "cells"}, "student": {"kind": "tabular"}}
    spec = {"kind": "dqn", "pretrain": {"student": {"kind": "tabular"}, "budget": 500, "frozen_epsilon": 0.0}}
    run(dom, spec, seed=0, budget=500, eval_every=500, n_eval=1, n_signal_eval=1)
    assert seen["teacher"].frozen and seen["teacher"].epsilon == 0.0


def test_dqn_target_network_lags_and_syncs():
    rng = np.random.default_rng(0)
    q = DQN(2, 2, rng, hidden=(4,), target_sync=3)
    x = np.array([1.0, 0.0])
    before = [p.copy() for p in q.target]
    for _ in range(2):
        q.learn(x, 0, 1.0, x, True, 0.9, rng)
    assert all(np.array_equal(a, b) for a, b in zip(before, q.target, strict=True))  # not yet synced
    q.learn(x, 0, 1.0, x, True, 0.9, rng)
    assert all(np.array_equal(a, b) for a, b in zip(q.net.params, q.target, strict=True))


def test_grid_protocol_scores_goal_reaching_even_when_teacher_sees_raw_returns():
    st = make_student(
        {
            "env": {"map": "long_hallway", "goals": "columns", "rules": "thesis", "shaping": "positive"},
            "student": {"kind": "tabular", "score": "raw"},
        },
        np.random.default_rng(0),
    )
    raw, _ = st.evaluate(0, 1, np.random.default_rng(1))
    proto = st.protocol_scores(1, lambda j: np.random.default_rng(j))
    assert raw != 0.0  # shaping and wall bumps enter the raw return
    assert all(0.0 <= p <= 1.0 for p in proto)


def test_reward_scale_only_changes_what_the_dqn_learns_from():
    seen = []
    st = make_student(
        {"env": {"map": "long_hallway", "goals": "cells"}, "student": {"kind": "dqn", "reward_scale": 0.01}},
        np.random.default_rng(0),
    )
    st.dqn.learn = lambda s, a, r, s2, d, g, rng: seen.append(r)
    env = st.env
    pos = (1, 4)  # next to the first goal (1, 5)
    st._learn(st._state(pos, 0), 1, env.step(pos, 1, 0)[1], st._state((1, 5), 0), True, st.rng)
    assert seen == [pytest.approx(1.01)]
