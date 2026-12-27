"""The thesis' "Lock and Key" gridworld, re-implemented with switchable fixes.

Tasks are *goals* on one map (as in the thesis), not start states: 0 = key, 1 and 2 =
low-value distractor goals, 3 = the high-value goal inside a room enclosed by doors.
Picking up the key ends the episode and the key stays with the student until it reaches
the door-enclosed goal, so the intended curriculum is *across* episodes: key task, then
door task.

``rules="thesis"`` reproduces the 2018 notebook dynamics
(``Experiments_Reward_Shaping/NEVER_END_EPISODE_TEACHER/..._Door_Key_..._POSITIVE``):

* wall bump -1; door without the key -2 (blocked); door *with* the key +5 on every entry
  (adjacent door cells can be walked along for +5 a step);
* every other non-goal step pays a shaping reward towards the current task's goal ``g``
  at BFS distance ``d``: ``positive`` = ``R_g e^{-d}`` (0 towards the door goal without the
  key), ``negative`` = ``R_g (e^{-d} - 1)``, ``none`` = 0;
* episodes last ``rows * cols`` = 234 steps;
* the student's state is its position only (the key is not observed), and evaluation
  episodes pick up / consume the key like training episodes.

None of these rewards make reaching the goal optimal: positive shaping is maximised by
hovering next to the goal, negative shaping by bumping into a wall (-1 a step), and with
the key the door's +5 a step is worth more than the goal (see ``optimal_reaches_goal``).

``rules="fixed"``: reward ``R_g`` at the goal only, optional potential-based shaping
(``F = gamma Phi(s') - Phi(s)``, ``Phi = -d / d_max``, which leaves optimal policies
unchanged; Ng et al., 1999), no wall or door rewards, the key is part of the state
(``key_in_state``), and evaluations never change the student's inventory.
``task_in_state`` adds the task to the state (a goal-conditioned student); the thesis
student shares one Q-table across all four goals, so the tasks interfere.

Scores are normalised so tasks with different goal values are comparable: an episode
scores ``gamma ** (t - t*)`` if it reaches the goal in ``t`` steps (``t*`` = shortest
path), else 0. The extra evaluation-only task ``sequence`` (index ``n_tasks``) is the
thesis' actual objective: from the start without the key, run the key task, then the
door task; it scores the product of the two scores.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..nets import DQN

ROOMS = (
    "##################",
    "#...............##",
    "#...............##",
    "#...............##",
    "#...............##",
    "#...............##",
    "#...........DDDD##",
    "#...........D...##",
    "#...........D...##",
    "#...........D...##",
    "######.....#######",
    "######.....#######",
    "##################",
)
START = (11, 8)
GOALS = ((8, 2), (2, 2), (2, 14), (8, 14))  # key, distractor, distractor, door-enclosed goal
TASK_NAMES = ("key", "distractor_left", "distractor_right", "door_goal")
THESIS_VALUES = (10.0, 1.0, 1.0, 100.0)
KEY, DOOR_GOAL = 0, 3
ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))


class LockKey:
    def __init__(
        self,
        rules: str = "fixed",
        shaping: str = "none",
        values=THESIS_VALUES,
        gamma: float = 0.98,
        horizon: int | None = None,
        door_reward: float | None = None,
        key_in_state: bool | None = None,
        task_in_state: bool = False,
    ):
        if rules not in ("thesis", "fixed"):
            raise ValueError(f"unknown rules {rules!r}")
        allowed = ("positive", "negative", "none") if rules == "thesis" else ("none", "potential")
        if shaping not in allowed:
            raise ValueError(f"shaping {shaping!r} not available with rules={rules!r}; choose from {allowed}")
        self.rules, self.shaping, self.gamma = rules, shaping, gamma
        self.values = tuple(float(v) for v in values)
        self.grid = np.array([list(r) for r in ROOMS])
        self.h, self.w = self.grid.shape
        self.horizon = int(horizon or self.h * self.w)
        thesis = rules == "thesis"
        self.door_reward = (5.0 if thesis else 0.0) if door_reward is None else float(door_reward)
        self.key_in_state = (not thesis) if key_in_state is None else bool(key_in_state)
        self.task_in_state = bool(task_in_state)
        self.cells = [(r, c) for r in range(self.h) for c in range(self.w) if self.grid[r, c] != "#"]
        # BFS distances over all non-wall cells (doors count as passable, as in the thesis)
        self.dist = [self._bfs(g) for g in GOALS]
        self.d_max = float(max(max(d.values()) for d in self.dist))
        self.shortest = [self.dist[g][START] for g in range(len(GOALS))]

    # ---- geometry
    def _bfs(self, src):
        d, q = {src: 0}, deque([src])
        while q:
            r, c = q.popleft()
            for dr, dc in ACTIONS:
                n = (r + dr, c + dc)
                if self.grid[n] != "#" and n not in d:
                    d[n] = d[(r, c)] + 1
                    q.append(n)
        return d

    @property
    def n_states(self) -> int:
        return self.h * self.w * (2 if self.key_in_state else 1) * (len(GOALS) if self.task_in_state else 1)

    def encode(self, pos, key: bool, task: int = 0) -> int:
        s = pos[0] * self.w + pos[1]
        if self.key_in_state:
            s = s * 2 + int(key)
        if self.task_in_state:
            s = s * len(GOALS) + task
        return s

    # ---- dynamics
    def step(self, pos, a: int, task: int, key: bool):
        """Return ``(new_pos, reward, done, picked_key)``."""
        n, r, done, picked = self._step(pos, a, task, key)
        if self.rules != "thesis" and self.shaping == "potential":
            # F = gamma * phi(s') - phi(s) on every transition, phi(terminal) = 0 (Ng et al. 1999)
            phi = lambda p: -self.dist[task][p] / self.d_max  # noqa: E731
            r += (0.0 if done else self.gamma * phi(n)) - phi(pos)
        return n, r, done, picked

    def _step(self, pos, a: int, task: int, key: bool):
        dr, dc = ACTIONS[a]
        n = (pos[0] + dr, pos[1] + dc)
        cell = self.grid[n]
        goal = GOALS[task]
        thesis = self.rules == "thesis"
        if cell == "#":
            return pos, (-1.0 if thesis else 0.0), False, False
        if cell == "D":
            if not key:
                return pos, (-2.0 if thesis else 0.0), False, False
            return n, self.door_reward, False, False
        if n == goal:
            return n, self.values[task], True, task == KEY
        if thesis:
            d = float(self.dist[task][n])
            R = self.values[task]
            if self.shaping == "positive":
                rew = 0.0 if (task == DOOR_GOAL and not key) else R * np.exp(-d)
            elif self.shaping == "negative":
                rew = R * (np.exp(-d) - 1.0)
            else:
                rew = 0.0
            return n, float(rew), False, False
        return n, 0.0, False, False

    def optimal_reaches_goal(self, task: int, key: bool, tol: float = 1e-9, max_iter: int = 5000) -> tuple[bool, float]:
        """Value-iterate the task's MDP (holding ``key``) and follow the greedy policy
        from the start. Returns ``(reaches_goal_within_horizon, V(start))``."""
        V = {p: 0.0 for p in self.cells}

        def backup(p, V):
            best = -np.inf
            for a in range(4):
                n, r, done, _ = self.step(p, a, task, key)
                best = max(best, r + (0.0 if done else self.gamma * V[n]))
            return best

        for _ in range(max_iter):
            Vn = {p: backup(p, V) for p in self.cells}
            diff = max(abs(Vn[p] - V[p]) for p in self.cells)
            V = Vn
            if diff < tol:
                break
        p = START
        for _ in range(self.horizon):
            q = []
            for a in range(4):
                n, r, done, _ = self.step(p, a, task, key)
                q.append((r + (0.0 if done else self.gamma * V[n]), n, done))
            _, p, done = max(q, key=lambda x: x[0])
            if done:
                return True, V[START]
        return False, V[START]


class LockKeyStudent:
    """Tabular Q-learning over the lock-and-key tasks (one Q-table shared by all tasks,
    as in the thesis: the task is not part of the state).

    The key persists across episodes until the door-enclosed goal is reached.
    ``train`` runs one episode on the chosen task and returns the steps used.
    ``evaluate`` runs greedy episodes and returns ``(mean score, steps)``; with
    ``rules="thesis"`` evaluations update the inventory as the 2018 code did, otherwise
    they leave it untouched. ``context()`` (``has_key``) is what a contextual teacher sees.
    """

    def __init__(
        self,
        env: LockKey,
        rng: np.random.Generator,
        alpha: float = 0.1,
        epsilon: float = 0.1,
        replay: int = 10,
        replay_capacity: int = 5000,
        score: str = "normalized",
    ):
        if score not in ("normalized", "raw"):
            raise ValueError(f"unknown score {score!r}")
        self.env, self.rng = env, rng
        self.alpha, self.epsilon, self.replay, self.score = alpha, epsilon, replay, score
        self.Q = np.zeros((env.n_states, 4))
        self.buffer: deque = deque(maxlen=replay_capacity)
        self.key = False
        self.last_train_score = 0.0
        self.successes = np.zeros(len(GOALS), dtype=int)

    n_tasks = len(GOALS)
    n_eval_tasks = len(GOALS) + 1  # + the "sequence" objective
    task_names = TASK_NAMES + ("sequence",)

    def context(self) -> int:
        return int(self.key)

    def _greedy(self, s, rng) -> int:
        q = self.Q[s]
        best = np.flatnonzero(q == q.max())
        return int(best[0] if best.size == 1 else rng.choice(best))

    def _state(self, pos, key: bool, task: int):
        return self.env.encode(pos, key, task)

    def _update(self, s, a, r, ns, done):
        target = r if done else r + self.env.gamma * self.Q[ns].max()
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

    def _learn(self, s, a, r, ns, done, rng):
        self._update(s, a, r, ns, done)
        if self.replay:
            self.buffer.append((s, a, r, ns, done))
            for j in rng.integers(len(self.buffer), size=self.replay):
                self._update(*self.buffer[j])

    def _episode(self, task: int, key: bool, rng, learn: bool):
        """Run one episode; returns ``(score, raw_return, steps, key_after, success)``."""
        env, pos, raw = self.env, START, 0.0
        for t in range(env.horizon):
            s = self._state(pos, key, task)
            if learn and rng.random() < self.epsilon:
                a = int(rng.integers(4))
            else:
                a = self._greedy(s, rng)
            n, r, done, picked = env.step(pos, a, task, key)
            raw += r
            nkey = key or picked
            if learn:
                self._learn(s, a, r, self._state(n, nkey, task), done, rng)
            if done:
                if task == DOOR_GOAL:
                    nkey = False  # the key is used up at the door-enclosed goal
                score = env.gamma ** (t + 1 - env.shortest[task])
                return score, raw, t + 1, nkey, True
            pos, key = n, nkey
        return 0.0, raw, env.horizon, key, False

    def _value(self, score, raw):
        return score if self.score == "normalized" else raw

    def train(self, task: int) -> int:
        score, raw, steps, self.key, ok = self._episode(task, self.key, self.rng, learn=True)
        self.successes[task] += ok
        self.last_train_score = self._value(score, raw)
        return steps

    def evaluate(self, task: int, n_episodes: int, rng: np.random.Generator, key: bool | None = None):
        """Greedy evaluation. ``task == n_tasks`` is the key-then-door sequence.

        With ``key=None``: under the thesis rules the current inventory is used and
        changed, as in the 2018 code; otherwise each task starts from its natural key
        state (the door goal with the key, the others without), as in
        ``protocol_scores``, and the student is never changed."""
        side_effects = self.env.rules == "thesis" and key is None
        total, steps = 0.0, 0
        for _ in range(n_episodes):
            if task == self.n_tasks:
                s1, r1, n1, k1, _ = self._episode(KEY, False, rng, learn=False)
                s2, r2, n2, _, _ = self._episode(DOOR_GOAL, k1, rng, learn=False)
                total += self._value(s1 * s2, r1 + r2)
                steps += n1 + n2
                continue
            if key is not None:
                k0 = key
            elif self.env.rules == "thesis":
                k0 = self.key
            else:
                k0 = task == DOOR_GOAL
            sc, raw, n, k_after, _ = self._episode(task, k0, rng, learn=False)
            if side_effects:
                self.key = k_after
            total += self._value(sc, raw)
            steps += n
        return float(total / n_episodes), steps

    def protocol_scores(self, n_episodes: int, rng_for) -> list[float]:
        """Teacher-independent measurement: each task from its natural key state (the
        door goal *with* the key, the others without), plus the sequence objective.
        Never changes the student."""
        saved = self.key
        out = []
        for j in range(self.n_eval_tasks):
            r, sc = rng_for(j), 0.0
            for _ in range(n_episodes):
                if j == self.n_tasks:
                    s1, _, _, k1, _ = self._episode(KEY, False, r, learn=False)
                    sc += s1 * self._episode(DOOR_GOAL, k1, r, learn=False)[0]
                else:
                    sc += self._episode(j, j == DOOR_GOAL, r, learn=False)[0]
            out.append(sc / n_episodes)
        self.key = saved
        return out


class LockKeyDQNStudent(LockKeyStudent):
    """The thesis' deep lock-and-key student: a network on the 3x3 view around it (the
    2018 layout values: wall -1, door -2, key 10, distractors 1, door goal 100), 9 -> 30
    -> 4 tanh, RMSProp 0.01, epsilon 0.1, 25 replayed transitions per step. With
    ``key_in_state`` (the fixed rules) the "holds the key" bit is appended, and with
    ``task_in_state`` the task one-hot. ``obs_scale`` multiplies the view (1 = raw), ``reward_scale`` the rewards it
    learns from; ``target_sync > 0`` adds a target network (2018: none).
    ``hidden`` sets the hidden layers (``[30, 30]`` is the one-shot "testing" student)."""

    def __init__(
        self,
        env: LockKey,
        rng: np.random.Generator,
        hidden=(30,),
        lr: float = 0.01,
        epsilon: float = 0.1,
        replay: int = 25,
        capacity: int = 10000,
        obs_scale: float = 1.0,
        reward_scale: float = 1.0,
        target_sync: int = 0,
        activation: str = "tanh",
        score: str = "normalized",
    ):
        super().__init__(env, rng, epsilon=epsilon, replay=0, score=score)
        self.Q = None
        self.obs_scale, self.reward_scale = obs_scale, reward_scale
        lay = np.zeros(env.grid.shape)
        lay[env.grid == "#"] = -1.0
        lay[env.grid == "D"] = -2.0
        for g, v in zip(GOALS, THESIS_VALUES, strict=True):
            lay[g] = v
        self.layout = lay
        n_in = 9 + int(env.key_in_state) + (len(GOALS) if env.task_in_state else 0)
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

    def _state(self, pos, key: bool, task: int):
        r, c = pos
        x = [self.layout[r - 1 : r + 2, c - 1 : c + 2].reshape(-1) * self.obs_scale]
        if self.env.key_in_state:
            x.append([float(key)])
        if self.env.task_in_state:
            x.append(np.eye(len(GOALS))[task])
        return np.concatenate(x)

    def _greedy(self, s, rng) -> int:
        return self.dqn.greedy(s, rng)

    def _learn(self, s, a, r, ns, done, rng):
        self.dqn.learn(s, a, r * self.reward_scale, ns, done, self.env.gamma, rng)


def make_student(cfg: dict, rng: np.random.Generator) -> LockKeyStudent:
    env = LockKey(**cfg.get("env", {}))
    spec = dict(cfg.get("student", {}))
    kind = spec.pop("kind", "tabular")
    if kind == "tabular":
        return LockKeyStudent(env, rng, **spec)
    if kind == "dqn":
        return LockKeyDQNStudent(env, rng, **spec)
    raise ValueError(f"unknown student {kind!r}")
