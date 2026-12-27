import numpy as np
import pytest

from acl.domains.gridworld import DOOR_KEY_TASKS, KeyDoorGrid, QLearningStudent, Task

UP, RIGHT, DOWN, LEFT = range(4)
RNG = np.random.default_rng(0)


@pytest.fixture
def env():
    return KeyDoorGrid(slip=0.0)


def test_layout_parsed(env):
    assert (env.h, env.w) == (13, 17)
    assert env.goal == (8, 13) and env.default_start == (11, 8)
    assert env.keys == {(8, 2)} and env.doors == {(6, 12), (6, 13), (6, 14)}


def test_encode_decode_roundtrip(env):
    for s in range(env.n_states):
        assert env.encode(*env.decode(s)) == s


def test_walls_block(env):
    s = env.encode(11, 8, False)
    ns, r, done = env.step(s, DOWN, RNG)  # row 12 is wall
    assert ns == s and r == 0 and not done


def test_door_needs_key_and_key_is_markov(env):
    below_door = env.encode(7, 13, False)
    assert env.step(below_door, UP, RNG)[0] == below_door  # locked
    with_key = env.encode(7, 13, True)
    assert env.decode(env.step(with_key, UP, RNG)[0]) == (6, 13, True)


def test_key_pickup_sets_flag_without_reward(env):
    s = env.encode(7, 2, False)
    ns, r, done = env.step(s, DOWN, RNG)
    assert env.decode(ns) == (8, 2, True) and r == 0 and not done
    # stepping off and back on gives nothing more (the old code paid +10 every time)
    ns2, r2, _ = env.step(env.step(ns, UP, RNG)[0], DOWN, RNG)
    assert r2 == 0 and env.decode(ns2)[2]


def test_goal_terminates_with_reward(env):
    ns, r, done = env.step(env.encode(7, 13, True), DOWN, RNG)
    assert done and r == 1.0


def test_all_tasks_valid_and_ordered_by_difficulty(env):
    dists = [env.shortest_path(t) for t in DOOR_KEY_TASKS]
    assert dists[0] == 1
    assert dists[-1] == max(dists)  # the target is the hardest
    with pytest.raises(ValueError):
        env.start_state(Task("in_wall", (0, 0)))


def test_slip_transitions_sum_to_one():
    env = KeyDoorGrid(slip=0.2)
    probs = sum(p for p, *_ in env.transitions(env.encode(4, 6, False), UP))
    assert probs == pytest.approx(1.0)


def test_slip_frequency_matches_model():
    env = KeyDoorGrid(slip=0.4)
    rng = np.random.default_rng(1)
    s = env.encode(4, 6, False)
    n = 20000
    moved_up = sum(env.decode(env.step(s, UP, rng)[0])[:2] == (3, 6) for _ in range(n)) / n
    # up succeeds with 1 - slip + slip/4, unless (3, 6) is a wall
    expected = 0.0 if env.grid[3, 6] == "#" else 1 - 0.4 + 0.1
    assert moved_up == pytest.approx(expected, abs=0.01)


def test_q_learning_converges_to_value_iteration():
    small = ("#######", "#S...G#", "#######")
    env = KeyDoorGrid(layout=small, gamma=0.9, slip=0.2, max_steps=100)
    task = Task("t", (1, 1))
    st = QLearningStudent(env, [task], np.random.default_rng(0), alpha=0.05, epsilon=1.0, replay=0, normalize=False)
    for _ in range(4000):
        st.train(0)
    Qstar = env.value_iteration()
    reachable = [env.encode(1, c, False) for c in range(1, 5)]
    np.testing.assert_allclose(st.Q[reachable], Qstar[reachable], atol=0.03)


def test_greedy_optimal_policy_scores_gamma_power_distance():
    env = KeyDoorGrid(slip=0.0)
    st = QLearningStudent(env, DOOR_KEY_TASKS, np.random.default_rng(0), normalize=False)
    st.Q = env.value_iteration()
    for i, t in enumerate(DOOR_KEY_TASKS):
        score, steps = st.evaluate(i, 3, np.random.default_rng(0))
        assert steps == 3 * env.shortest_path(t)
        assert score == pytest.approx(env.gamma ** (env.shortest_path(t) - 1))


def test_student_is_seeded():
    def trace(seed):
        st = QLearningStudent(KeyDoorGrid(), DOOR_KEY_TASKS, np.random.default_rng(seed), replay=5)
        return [st.train(i % 7) for i in range(30)], st.Q.copy()

    a, qa = trace(3)
    b, qb = trace(3)
    assert a == b and np.array_equal(qa, qb)
    assert trace(4)[0] != a


def test_evaluation_does_not_learn():
    st = QLearningStudent(KeyDoorGrid(), DOOR_KEY_TASKS, np.random.default_rng(0))
    st.train(0)
    q = st.Q.copy()
    st.evaluate(0, 5, np.random.default_rng(1))
    np.testing.assert_array_equal(q, st.Q)


def test_normalised_score_of_optimal_policy_is_one():
    env = KeyDoorGrid(slip=0.1)
    st = QLearningStudent(env, DOOR_KEY_TASKS, np.random.default_rng(0))
    st.Q = env.value_iteration()
    score, _ = st.evaluate(len(DOOR_KEY_TASKS) - 1, 2000, np.random.default_rng(0))
    assert score == pytest.approx(1.0, abs=0.03)
