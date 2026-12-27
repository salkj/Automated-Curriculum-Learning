import numpy as np
import pytest

from acl import teachers
from acl.domains.lockkey import DOOR_GOAL, GOALS, KEY, START, LockKey, LockKeyStudent
from acl.runner import Signal, run

FIXED = {"kind": "lockkey", "env": {"rules": "fixed"}, "student": {"replay": 5}}


def test_layout_matches_thesis_notebook():
    env = LockKey()
    assert env.grid.shape == (13, 18) and env.shortest[KEY] == 9
    assert LockKey(rules="thesis").horizon == 13 * 18
    assert env.grid[START] == "." and all(env.grid[g] == "." for g in GOALS)
    # the door-enclosed goal is unreachable without the key
    pos, key = (5, 13), False
    _, r, done, _ = LockKey(rules="thesis").step(pos, 2, DOOR_GOAL, key)  # down into a door
    assert r == -2.0 and not done


@pytest.mark.parametrize(
    "rules,shaping,door,task,key,reaches",
    [
        ("thesis", "positive", None, KEY, False, False),  # hovering beats the goal
        ("thesis", "positive", None, DOOR_GOAL, True, False),
        ("thesis", "negative", None, KEY, False, False),  # bumping a wall (-1) beats it
        ("thesis", "none", None, DOOR_GOAL, True, False),  # +5 door farming beats it
        ("thesis", "none", 0.0, DOOR_GOAL, True, True),
        ("fixed", "none", None, DOOR_GOAL, True, True),
        ("fixed", "potential", None, KEY, False, True),
        ("fixed", "potential", None, DOOR_GOAL, True, True),
    ],
)
def test_which_reward_functions_make_reaching_the_goal_optimal(rules, shaping, door, task, key, reaches):
    env = LockKey(rules=rules, shaping=shaping, door_reward=door)
    assert env.optimal_reaches_goal(task, key)[0] is reaches


def _shortest_path_student(env):
    """A frozen student whose greedy policy follows BFS shortest paths: to the key
    without it, to the door-enclosed goal with it."""
    st = LockKeyStudent(env, np.random.default_rng(0), epsilon=0.0, replay=0)
    for key in (False, True):
        task = DOOR_GOAL if key else KEY
        for pos in env.cells:
            best = None
            for a in range(4):
                n, _, _, _ = env.step(pos, a, task, key)
                if n != pos and (best is None or env.dist[task][n] < env.dist[task][best[1]]):
                    best = (a, n)
            if best:
                st.Q[env.encode(pos, key, task), best[0]] = 1.0
    st.alpha = 0.0
    return st


@pytest.mark.parametrize("task_in_state", [False, True])
def test_key_persists_until_door_goal_and_score_is_normalised(task_in_state):
    st = _shortest_path_student(LockKey(task_in_state=task_in_state))
    st.train(KEY)
    assert st.key is True
    sc, _ = st.evaluate(KEY, 1, np.random.default_rng(1), key=False)
    assert sc == pytest.approx(1.0)
    st.train(DOOR_GOAL)
    assert st.key is False and st.successes[DOOR_GOAL] == 1
    scores = st.protocol_scores(2, lambda j: np.random.default_rng(j))
    assert len(scores) == st.n_eval_tasks
    assert scores[KEY] == pytest.approx(1.0) and scores[DOOR_GOAL] == pytest.approx(1.0)
    assert scores[-1] == pytest.approx(1.0)  # key, then door


def test_evaluation_side_effects_only_under_thesis_rules():
    # thesis rules: an evaluation episode on the key task hands the student the key
    th = _shortest_path_student(LockKey(rules="thesis"))
    th.evaluate(KEY, 1, np.random.default_rng(0))
    assert th.key is True
    th.evaluate(DOOR_GOAL, 1, np.random.default_rng(0))
    assert th.key is False
    # fixed rules: evaluations leave the inventory alone
    fx = _shortest_path_student(LockKey(rules="fixed"))
    fx.evaluate(KEY, 1, np.random.default_rng(0))
    assert fx.key is False
    # the measurement protocol never changes it, under either rules
    for st in (th, fx):
        st.key = True
        st.protocol_scores(2, lambda j: np.random.default_rng(j))
        assert st.key is True


def test_self_signal_under_fixed_rules_measures_each_task_from_its_natural_key_state():
    # a learned student scores 1 on the key task (without the key) and on the door
    # task (with it), whatever inventory the last training episode left behind
    st = _shortest_path_student(LockKey(rules="fixed"))
    sig = Signal("self", st, st.n_tasks, DOOR_GOAL, 1, np.random.default_rng(0))
    st.train(KEY)
    assert st.key is True
    assert sig(KEY)[1] == pytest.approx(1.0) and st.key is True
    st.train(DOOR_GOAL)
    assert st.key is False
    assert sig(DOOR_GOAL)[1] == pytest.approx(1.0) and st.key is False


def test_signal_history_is_per_context_for_contextual_teachers():
    class Fake:
        n_tasks = 2
        last_train_score = 0.0

    f = Fake()
    sig = Signal("train", f, 2, 1, 1, np.random.default_rng(0))
    f.last_train_score = 0.0
    assert sig(0, ctx=0)[0] == 0.0
    f.last_train_score = 1.0
    assert sig(0, ctx=1)[0] == 0.0  # first score in context 1: baseline only
    f.last_train_score = 0.5
    assert sig(0, ctx=0)[0] == pytest.approx(0.5)  # compared with context 0's 0.0
    assert sig(0)[0] == 0.0  # non-contextual history is separate


def test_potential_shaping_telescopes_on_every_transition():
    # sum_t gamma^t F_t = -phi(s_0) for any trajectory ending at the goal, including
    # wall bumps and blocked doors (phi(goal) = 0): optimal policies are unchanged
    env = LockKey(rules="fixed", shaping="potential")
    base = LockKey(rules="fixed")
    rng = np.random.default_rng(0)
    for task, key in ((KEY, False), (DOOR_GOAL, True), (1, False)):
        pos, total, t = START, 0.0, 0
        while True:
            a = int(rng.integers(4))
            n, r, done, _ = env.step(pos, a, task, key)
            r0 = base.step(pos, a, task, key)[1]
            total += env.gamma**t * (r - r0)
            t += 1
            if done:
                break
            pos = n
        phi0 = -env.dist[task][START] / env.d_max
        assert total == pytest.approx(-phi0)


def test_key_not_in_state_under_thesis_rules():
    assert LockKey(rules="thesis").n_states == 13 * 18
    assert LockKey(rules="fixed").n_states == 13 * 18 * 2
    env = LockKey(rules="fixed", task_in_state=True)
    assert env.n_states == 13 * 18 * 2 * 4
    codes = {env.encode(p, k, t) for p in env.cells for k in (0, 1) for t in range(4)}
    assert len(codes) == len(env.cells) * 8 and max(codes) < env.n_states
    with pytest.raises(ValueError):
        LockKey(rules="fixed", shaping="positive")


def test_signal_window_is_least_squares_slope():
    class Fake:
        last_train_score = 0.0

    sig = Signal("train", Fake(), 2, 1, 1, np.random.default_rng(0), window=5)
    rewards = []
    for t in range(8):
        Fake.last_train_score = 3.0 * t + 1.0
        rewards.append(sig(0)[0])
    assert rewards[0] == 0.0 and rewards[1] == pytest.approx(3.0)
    assert all(r == pytest.approx(3.0) for r in rewards[2:])
    with pytest.raises(ValueError):
        Signal("train", Fake(), 2, 1, 1, np.random.default_rng(0), window=1)


def test_contextual_teacher_keeps_one_copy_per_context():
    t = teachers.make("contextual", 3, np.random.default_rng(0), base={"kind": "online", "epsilon": 0.0})
    for _ in range(50):
        a = t.choose(0)
        t.update(a, 1.0 if a == 2 else 0.0, None)
        b = t.choose(1)
        t.update(b, 1.0 if b == 0 else 0.0, None)
    assert t.choose(0) == 2 and t.choose(1) == 0
    assert set(t.copies) == {0, 1}
    r = teachers.make("contextual", 3, np.random.default_rng(0), random_context=True)
    ctxs = []
    for _ in range(40):
        r.choose(7)  # the real context (7) is ignored
        ctxs.append(r.ctx)
    assert set(ctxs) == {0, 1} and set(r.copies) == {0, 1}
    with pytest.raises(ValueError):
        teachers.make("contextual", 3, np.random.default_rng(0), base={"kind": "contextual"})


def test_reinforce_prefers_the_rewarded_arm():
    t = teachers.make("reinforce", 3, np.random.default_rng(0), lr=0.2, normalize=False)
    for _ in range(500):
        a = t.choose()
        t.update(a, 1.0 if a == 1 else 0.0, None)
    p = t.probs()
    assert p.sum() == pytest.approx(1.0) and p.argmax() == 1 and p[1] > 0.8


def test_raw_exp3_locks_on_with_large_rewards():
    """Unnormalised rewards (as in the 2018 code) make EXP3 near-deterministic fast."""
    raw = teachers.make("exp3", 4, np.random.default_rng(0), gamma=0.2, normalize=False)
    norm = teachers.make("exp3", 4, np.random.default_rng(0), gamma=0.2)
    for t in (raw, norm):
        for _ in range(30):
            a = t.choose()
            t.update(a, 20.0 * t.rng.random(), None)  # same reward law for every arm
    assert raw.probs().max() > 0.84  # max possible: 1 - gamma + gamma / K = 0.85
    assert norm.probs().max() < 0.6


def test_runner_end_to_end_on_lockkey():
    spec = {"kind": "contextual", "base": {"kind": "thompson"}, "signal": "self"}
    r = run(FIXED, spec, 0, budget=6000, eval_every=2000, n_eval=2, n_signal_eval=1)
    last = r["curve"][-1]
    assert r["target_index"] == 4 and len(last["scores"]) == 5
    assert set(last["ctx_counts"]) <= {"0", "1"}
    assert sum(map(sum, last["ctx_counts"].values())) == sum(last["counts"]) == last["step"]
    again = run(FIXED, spec, 0, budget=6000, eval_every=2000, n_eval=2, n_signal_eval=1)
    strip = lambda x: [{k: v for k, v in c.items() if k != "time"} for c in x["curve"]]  # noqa: E731
    assert strip(r) == strip(again)
