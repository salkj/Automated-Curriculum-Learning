"""The thesis' long-hallway and spiral gridworlds, with switchable 2018 / fixed rules.

Maps, goals, goal values, start, discount and episode length follow the code that
produced the thesis figures:

* ``long_hallway`` (``Grid_Experiments_LONG_HALLWAY_LEAN_REWARD_SHAPED``, commit
  ``e67c702``): a corridor 3 cells high and 31 long, start at its left end, 7 tasks with
  goals worth 101 at columns 5, 9, ..., 29. ``goals="columns"`` (the tabular
  experiments) makes a task's goal the whole column; ``goals="cells"`` (the deep
  experiments) only its top cell. Each task is its own map holding only its goal, and
  episodes last as many steps as the map has open cells (93).
* ``spiral`` (``Results/SINGLE_ENV/end_teacher_episode_on_success_any_task/
  positive_proportional_reward_shaping/..._SPIRAL_...-Copy2.html``): a 2-wide spiral
  corridor with 10 goals worth 1, ..., 10 from the start inwards, all drawn on one map;
  only the current task's goal ends an episode (the others are walked over). Episodes
  last ``rows * cols`` = 221 steps.

``rules="thesis"``: a wall bump pays -1; reaching the task's goal pays its value; every
other step pays the 2018 shaping towards the task's goal at distance ``d``:
``positive`` ``R e^{-d}``, ``proportional`` ``R e^{-d/D}`` (``D`` = distance from the
start), ``negative`` ``R (e^{-d} - 1)`` or ``none``. ``distance="dfs"`` reproduces the
long hallway's depth-first search (the length of the first path a DFS finds, not the
shortest; it can point away from the goal), ``"bfs"`` uses shortest paths (the spiral
code's Dijkstra).

``rules="fixed"``: the goal's value at the goal and nothing else (walls pay 0).

Scores are ``gamma ** (t - t*)`` for reaching the goal in ``t`` steps (``t*`` = shortest
path) and 0 otherwise, so tasks are comparable whatever their goal values; with
``score: raw`` students report the raw return instead (what the 2018 teachers saw).

Students: ``tabular`` Q-learning on the position (the thesis' index state; one table
for all tasks unless ``task_in_state``), or ``dqn``: a network on the 3x3 view around
the student (the 2018 layout values: wall -1, empty 0, goals their value), optionally
with the task one-hot appended.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..nets import DQN

ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left (2018 order)

HALLWAY = np.full((5, 33), -1.0)
HALLWAY[1:4, 1:32] = 0.0

SPIRAL = np.array(
    [
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [-1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [-1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1],
        [-1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1],
        [-1, 0, 0, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1],
        [-1, 0, 0, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1],
        [-1, 0, 0, -1, 0, 0, -1, -1, -1, -1, 0, 0, -1, 0, 0, -1, -1],
        [-1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, -1, -1],
        [-1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, -1, -1],
        [-1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1],
        [-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1],
        [-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    ],
    dtype=float,
)
SPIRAL_GOALS = ((2, 2), (6, 2), (10, 2), (10, 8), (10, 13), (6, 13), (2, 13), (2, 8), (7, 8), (6, 10))


def _map(name: str, goals: str):
    """Return ``(base layout, start, [(goal cells, value)], one_map, horizon)``."""
    if name == "long_hallway":
        cols = range(5, 30, 4)
        rows = range(1, 4) if goals == "columns" else (1,)
        tasks = [([(r, c) for r in rows], 101.0) for c in cols]
        return HALLWAY, (1, 1), tasks, False, int((HALLWAY != -1).sum())
    if name == "spiral":
        tasks = [([g], float(v)) for v, g in enumerate(SPIRAL_GOALS, start=1)]
        return SPIRAL, (1, 1), tasks, True, SPIRAL.size
    raise ValueError(f"unknown map {name!r}")


class ThesisGrid:
    def __init__(
        self,
        map: str = "long_hallway",
        goals: str = "columns",
        rules: str = "fixed",
        shaping: str = "none",
        distance: str = "bfs",
        gamma: float = 0.98,
        horizon: int | None = None,
    ):
        if rules not in ("thesis", "fixed"):
            raise ValueError(f"unknown rules {rules!r}")
        if goals not in ("columns", "cells"):
            raise ValueError(f"unknown goals {goals!r}")
        allowed = ("positive", "proportional", "negative", "none") if rules == "thesis" else ("none",)
        if shaping not in allowed:
            raise ValueError(f"shaping {shaping!r} not available with rules={rules!r}; choose from {allowed}")
        if distance not in ("bfs", "dfs"):
            raise ValueError(f"unknown distance {distance!r}")
        base, self.start, self.tasks, one_map, h = _map(map, goals)
        self.rules, self.shaping, self.distance, self.gamma = rules, shaping, distance, gamma
        self.horizon = int(horizon or h)
        self.wall = -1.0 if rules == "thesis" else 0.0
        self.n_tasks = len(self.tasks)
        self.goal_sets = [set(cells) for cells, _ in self.tasks]
        self.values = [v for _, v in self.tasks]
        # the map each task is played on (what the 3x3 view sees)
        self.layouts = []
        for t in range(self.n_tasks):
            lay = base.copy()
            for cells, v in self.tasks if one_map else [self.tasks[t]]:
                for c in cells:
                    lay[c] = v
            self.layouts.append(lay)
        self.base = base
        self.h, self.w = base.shape
        self.cells = [(r, c) for r in range(self.h) for c in range(self.w) if base[r, c] != -1]
        self.bfs = [self._bfs(cells) for cells, _ in self.tasks]
        self.dist = self.bfs if distance == "bfs" else [self._dfs(t) for t in range(self.n_tasks)]
        self.shortest = [self.bfs[t][self.start] for t in range(self.n_tasks)]

    # ---- geometry
    def _bfs(self, goals):
        d = {g: 0 for g in goals}
        q = deque(goals)
        while q:
            r, c = q.popleft()
            for dr, dc in ACTIONS:
                n = (r + dr, c + dc)
                if self.base[n] != -1 and n not in d:
                    d[n] = d[(r, c)] + 1
                    q.append(n)
        return d

    def _dfs_from(self, src, goals):
        # the 2018 ``distanceToNearestGoal``: depth-first search with a stack, pushing
        # down, up, right, left; a cell's distance is fixed when it is first popped, so the
        # result is the length of whatever path the search happened to take
        found, visited, stack = [], set(), [(src[0], src[1], 0)]
        while stack:
            r, c, dist = stack.pop()
            if (r, c) in visited:
                continue
            visited.add((r, c))
            if (r, c) in goals:
                found.append(dist)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (r + dr, c + dc)
                if 0 <= n[0] < self.h and 0 <= n[1] < self.w and self.base[n] != -1:
                    stack.append((n[0], n[1], dist + 1))
        return min(found)

    def _dfs(self, t):
        return {p: self._dfs_from(p, self.goal_sets[t]) for p in self.cells}

    # ---- dynamics
    def step(self, pos, a: int, task: int):
        """Return ``(new_pos, reward, done)``."""
        dr, dc = ACTIONS[a]
        n = (pos[0] + dr, pos[1] + dc)
        thesis = self.rules == "thesis"
        if self.base[n] == -1:
            return pos, self.wall, False
        R = self.values[task]
        if n in self.goal_sets[task]:
            return n, R, True
        if not thesis or self.shaping == "none":
            return n, 0.0, False
        d = float(self.dist[task][n])
        if self.shaping == "positive":
            return n, R * np.exp(-d), False
        if self.shaping == "proportional":
            return n, R * np.exp(-d / self.shortest[task]), False
        return n, R * (np.exp(-d) - 1.0), False

    def view(self, pos, task: int) -> np.ndarray:
        r, c = pos
        return self.layouts[task][r - 1 : r + 2, c - 1 : c + 2].reshape(-1)

    def optimal_reaches_goal(self, task: int, tol: float = 1e-9, max_iter: int = 5000) -> tuple[bool, float]:
        """Value-iterate the task's MDP and follow the greedy policy from the start for
        one episode. Returns ``(reaches_goal_within_horizon, V(start))``."""
        V = {p: 0.0 for p in self.cells}

        def q(p, V):
            out = []
            for a in range(4):
                n, r, done = self.step(p, a, task)
                out.append((r + (0.0 if done else self.gamma * V[n]), n, done))
            return out

        for _ in range(max_iter):
            Vn = {p: max(x[0] for x in q(p, V)) for p in self.cells}
            diff = max(abs(Vn[p] - V[p]) for p in self.cells)
            V = Vn
            if diff < tol:
                break
        p = self.start
        for _ in range(self.horizon):
            _, p, done = max(q(p, V), key=lambda x: x[0])
            if done:
                return True, V[self.start]
        return False, V[self.start]


class GridStudent:
    """Shared episode logic; subclasses define the state, greedy action and update."""

    def __init__(self, env: ThesisGrid, rng: np.random.Generator, epsilon: float = 0.1, score: str = "normalized"):
        if score not in ("normalized", "raw"):
            raise ValueError(f"unknown score {score!r}")
        self.env, self.rng, self.epsilon, self.score = env, rng, epsilon, score
        self.n_tasks = env.n_tasks
        self.task_names = tuple(f"goal_{t}" for t in range(env.n_tasks))
        self.last_train_score = 0.0

    def _episode(self, task: int, rng, learn: bool):
        """Return ``(normalized score, raw return, steps)``."""
        env, pos, raw = self.env, self.env.start, 0.0
        s = self._state(pos, task)
        for t in range(env.horizon):
            if learn and rng.random() < self.epsilon:
                a = int(rng.integers(4))
            else:
                a = self._greedy(s, rng)
            n, r, done = env.step(pos, a, task)
            raw += r
            s2 = self._state(n, task)
            if learn:
                self._learn(s, a, r, s2, done, rng)
            if done:
                return env.gamma ** (t + 1 - env.shortest[task]), raw, t + 1
            pos, s = n, s2
        return 0.0, raw, env.horizon

    def _value(self, score: float, raw: float) -> float:
        return score if self.score == "normalized" else raw

    def train(self, task: int) -> int:
        score, raw, steps = self._episode(task, self.rng, learn=True)
        self.last_train_score = self._value(score, raw)
        return steps

    def evaluate(self, task: int, n_episodes: int, rng: np.random.Generator):
        """Greedy episodes; what the teacher's signal sees (raw returns if ``score: raw``)."""
        total, steps = 0.0, 0
        for _ in range(n_episodes):
            sc, raw, n = self._episode(task, rng, learn=False)
            total += self._value(sc, raw)
            steps += n
        return float(total / n_episodes), steps

    def protocol_scores(self, n_episodes: int, rng_for) -> list[float]:
        """Teacher-independent measurement: always the normalized score (reaching the
        goal, discounted by the detour), whatever the teacher sees."""
        out = []
        for j in range(self.n_tasks):
            r = rng_for(j)
            out.append(float(np.mean([self._episode(j, r, learn=False)[0] for _ in range(n_episodes)])))
        return out


class TabularStudent(GridStudent):
    """Q-learning with replay (2018 tabular student: index state, epsilon 0.1)."""

    def __init__(
        self, env, rng, alpha: float = 0.1, replay: int = 30, capacity: int = 5000, task_in_state: bool = False, **kw
    ):
        super().__init__(env, rng, **kw)
        self.alpha, self.replay, self.task_in_state = alpha, replay, task_in_state
        n_states = env.h * env.w * (env.n_tasks if task_in_state else 1)
        self.Q = np.zeros((n_states, 4))
        self.buffer: deque = deque(maxlen=capacity)

    def _state(self, pos, task):
        s = pos[0] * self.env.w + pos[1]
        return s * self.env.n_tasks + task if self.task_in_state else s

    def _greedy(self, s, rng):
        q = self.Q[s]
        best = np.flatnonzero(q == q.max())
        return int(best[0] if best.size == 1 else rng.choice(best))

    def _update(self, s, a, r, s2, done):
        target = r if done else r + self.env.gamma * self.Q[s2].max()
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

    def _learn(self, s, a, r, s2, done, rng):
        self._update(s, a, r, s2, done)
        if self.replay:
            self.buffer.append((s, a, r, s2, done))
            for j in rng.integers(len(self.buffer), size=self.replay):
                self._update(*self.buffer[j])


class DQNStudent(GridStudent):
    """A network on the 3x3 view (2018 deep student: 9 -> 30 -> 4 tanh in the spiral,
    9 -> 100 -> 4 ReLU in the long hallway; RMSProp 0.01, epsilon 0.1, 25 replayed
    transitions per step). ``obs_scale`` multiplies the view
    (1 = the raw 2018 layout values), ``reward_scale`` the rewards it learns from, and
    ``target_sync > 0`` adds a target network (2018: none)."""

    def __init__(
        self,
        env,
        rng,
        hidden=(30,),
        lr: float = 0.01,
        replay: int = 25,
        capacity: int = 10000,
        obs_scale: float = 1.0,
        reward_scale: float = 1.0,
        target_sync: int = 0,
        activation: str = "tanh",
        task_in_state: bool = False,
        **kw,
    ):
        super().__init__(env, rng, **kw)
        self.obs_scale, self.task_in_state = obs_scale, task_in_state
        self.reward_scale = reward_scale
        n_in = 9 + (env.n_tasks if task_in_state else 0)
        self.dqn = DQN(
            n_in,
            4,
            rng,
            hidden=tuple(hidden),
            activation=activation,
            lr=lr,
            replay=replay,
            capacity=capacity,
            target_sync=target_sync,
        )

    def _state(self, pos, task):
        x = self.env.view(pos, task) * self.obs_scale
        if self.task_in_state:
            x = np.concatenate([x, np.eye(self.env.n_tasks)[task]])
        return x

    def _greedy(self, s, rng):
        return self.dqn.greedy(s, rng)

    def _learn(self, s, a, r, s2, done, rng):
        self.dqn.learn(s, a, r * self.reward_scale, s2, done, self.env.gamma, rng)


def make_student(cfg: dict, rng: np.random.Generator) -> GridStudent:
    env = ThesisGrid(**cfg.get("env", {}))
    spec = dict(cfg.get("student", {}))
    kind = spec.pop("kind", "tabular")
    if kind == "tabular":
        return TabularStudent(env, rng, **spec)
    if kind == "dqn":
        return DQNStudent(env, rng, **spec)
    raise ValueError(f"unknown student {kind!r}")
