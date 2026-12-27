"""Key-door gridworld and a tabular Q-learning student.

The layout is the "hallway" from the thesis experiments. Compared with the 2018 code:

* the agent's state is ``(row, col, has_key)``, so the problem is Markov; the old
  code kept the key in an inventory that was never cleared between episodes (or
  tasks), so after the first pick-up the door was open forever;
* the key is collected once per episode and the door gives no reward, so rewards can't
  be farmed (stepping on the key repeatedly paid +10 each time, the door +5);
* reward is sparse: +1 at the goal, discounted by ``gamma`` per step, so a task's score
  ``gamma ** steps`` on success (0 on time-out) lies in [0, 1] and is comparable across tasks;
* transitions can be slippery (``slip`` probability of a uniformly random action), so
  evaluation over several episodes means something, and ``transitions`` exposes the
  exact model, so the Q-learner can be tested against value iteration.

A *task* is a start state ``(row, col, has_key)``; all tasks share the map, the
goal and the state space, which is what makes transfer between them possible.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

HALLWAY = (
    "#################",
    "#...########...##",
    "#...########...##",
    "#...########...##",
    "##.............##",
    "##.#..#..#.....##",
    "##..........DDD##",
    "#...###..###...##",
    "#.K.###..###.G.##",
    "#...##....##...##",
    "######....#######",
    "######..S.#######",
    "#################",
)

ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left


@dataclass(frozen=True)
class Task:
    name: str
    start: tuple[int, int]
    has_key: bool = False


class KeyDoorGrid:
    def __init__(self, layout=HALLWAY, gamma: float = 0.98, slip: float = 0.1, max_steps: int = 200):
        rows = [list(r) for r in layout]
        if len({len(r) for r in rows}) != 1:
            raise ValueError("layout rows must all have the same width")
        self.grid = np.array(rows)
        self.h, self.w = self.grid.shape
        self.gamma, self.slip, self.max_steps = gamma, slip, max_steps
        find = lambda ch: [tuple(int(v) for v in p) for p in np.argwhere(self.grid == ch)]  # noqa: E731
        (self.goal,) = find("G")
        (self.default_start,) = find("S")
        self.keys = set(find("K"))
        self.doors = set(find("D"))

    # ---- state encoding
    @property
    def n_states(self) -> int:
        return self.h * self.w * 2

    def encode(self, r: int, c: int, k: bool) -> int:
        return (r * self.w + c) * 2 + int(k)

    def decode(self, s: int) -> tuple[int, int, bool]:
        pos, k = divmod(s, 2)
        r, c = divmod(pos, self.w)
        return r, c, bool(k)

    def passable(self, r: int, c: int, k: bool) -> bool:
        if self.grid[r, c] == "#":
            return False
        return k or (r, c) not in self.doors

    # ---- dynamics
    def _move(self, s: int, a: int) -> tuple[int, float, bool]:
        r, c, k = self.decode(s)
        dr, dc = ACTIONS[a]
        nr, nc = r + dr, c + dc
        if not self.passable(nr, nc, k):
            nr, nc = r, c
        nk = k or (nr, nc) in self.keys
        done = (nr, nc) == self.goal
        return self.encode(nr, nc, nk), (1.0 if done else 0.0), done

    def transitions(self, s: int, a: int) -> list[tuple[float, int, float, bool]]:
        """Exact model: ``[(prob, next_state, reward, done), ...]``."""
        out = [(1.0 - self.slip, *self._move(s, a))]
        if self.slip:
            out += [(self.slip / 4, *self._move(s, b)) for b in range(4)]
        return out

    def step(self, s: int, a: int, rng: np.random.Generator) -> tuple[int, float, bool]:
        if self.slip and rng.random() < self.slip:
            a = int(rng.integers(4))
        return self._move(s, a)

    def start_state(self, task: Task) -> int:
        r, c = task.start
        if not self.passable(r, c, task.has_key) or (r, c) == self.goal:
            raise ValueError(f"task {task.name!r} starts on an invalid cell {task.start}")
        return self.encode(r, c, task.has_key or (r, c) in self.keys)

    def value_iteration(self, tol: float = 1e-10) -> np.ndarray:
        """Optimal Q-values (states that cannot be occupied stay 0)."""
        Q = np.zeros((self.n_states, 4))
        valid = [s for s in range(self.n_states) if self.passable(*self.decode(s)) and self.decode(s)[:2] != self.goal]
        model = {(s, a): self.transitions(s, a) for s in valid for a in range(4)}
        while True:
            V = Q.max(1)
            Qn = Q.copy()
            for (s, a), outs in model.items():
                Qn[s, a] = sum(p * (rew + (0.0 if d else self.gamma * V[ns])) for p, ns, rew, d in outs)
            if np.max(np.abs(Qn - Q)) < tol:
                return Qn
            Q = Qn

    def shortest_path(self, task: Task) -> int:
        """BFS distance from the task's start to the goal (slip ignored)."""
        start = self.start_state(task)
        seen, q = {start}, deque([(start, 0)])
        while q:
            s, d = q.popleft()
            for a in range(4):
                ns, _, done = self._move(s, a)
                if done:
                    return d + 1
                if ns not in seen:
                    seen.add(ns)
                    q.append((ns, d + 1))
        raise ValueError(f"goal unreachable from {task.name!r}")


DOOR_KEY_TASKS = (
    Task("goal_room", (7, 13), has_key=True),
    Task("at_door", (5, 13), has_key=True),
    Task("hallway_with_key", (4, 6), has_key=True),
    Task("start_with_key", (11, 8), has_key=True),
    Task("near_key", (7, 2)),
    Task("hallway_no_key", (4, 6)),
    Task("target", (11, 8)),
)


# --------------------------------------------------------------------------- student
class QLearningStudent:
    """Tabular Q-learning with epsilon-greedy exploration and optional experience replay.

    ``train(task_id)`` runs ``episodes_per_step`` training episodes and returns the number
    of environment steps used; ``evaluate`` runs greedy episodes and returns the mean
    score and the steps it cost. All randomness comes from generators passed in or
    seeded at construction.
    """

    def __init__(
        self,
        env: KeyDoorGrid,
        tasks,
        rng: np.random.Generator,
        alpha: float = 0.2,
        epsilon: float = 0.1,
        episodes_per_step: int = 1,
        replay: int = 0,
        replay_capacity: int = 10000,
        normalize: bool = True,
    ):
        """With ``normalize`` the evaluation score is divided by the optimal policy's
        expected discounted return from the task's start (exact, by value iteration),
        so 1.0 means optimal on every task regardless of its length."""
        self.env, self.tasks, self.rng = env, list(tasks), rng
        self.alpha, self.epsilon = alpha, epsilon
        self.episodes_per_step, self.replay = episodes_per_step, replay
        self.Q = np.zeros((env.n_states, 4))
        self.buffer: deque = deque(maxlen=replay_capacity)
        if normalize:
            V = env.value_iteration(tol=1e-8).max(1)
            self.optimal = np.array([V[env.start_state(t)] for t in self.tasks])
        else:
            self.optimal = np.ones(len(self.tasks))

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)

    def _greedy(self, s: int, rng: np.random.Generator) -> int:
        q = self.Q[s]
        best = np.flatnonzero(q == q.max())
        return int(best[0] if best.size == 1 else rng.choice(best))

    def _update(self, s, a, r, ns, done):
        target = r if done else r + self.env.gamma * self.Q[ns].max()
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

    def train(self, task_id: int) -> int:
        """Run training episodes; ``last_train_score`` is their mean normalised return
        (behaviour policy, so a noisy, slightly pessimistic but free progress signal)."""
        env, rng, steps, ret = self.env, self.rng, 0, 0.0
        for _ in range(self.episodes_per_step):
            s = env.start_state(self.tasks[task_id])
            for t in range(env.max_steps):
                a = int(rng.integers(4)) if rng.random() < self.epsilon else self._greedy(s, rng)
                ns, r, done = env.step(s, a, rng)
                self._update(s, a, r, ns, done)
                steps += 1
                if self.replay:
                    self.buffer.append((s, a, r, ns, done))
                    for j in rng.integers(len(self.buffer), size=self.replay):
                        self._update(*self.buffer[j])
                if done:
                    ret += env.gamma**t
                    break
                s = ns
        self.last_train_score = ret / self.episodes_per_step / self.optimal[task_id]
        return steps

    def evaluate(self, task_id: int, n_episodes: int, rng: np.random.Generator) -> tuple[float, int]:
        env, total, steps = self.env, 0.0, 0
        for _ in range(n_episodes):
            s = env.start_state(self.tasks[task_id])
            for t in range(env.max_steps):
                s, _, done = env.step(s, self._greedy(s, rng), rng)
                steps += 1
                if done:
                    total += env.gamma**t
                    break
        return float(total / n_episodes / self.optimal[task_id]), steps


def make_student(cfg: dict, rng: np.random.Generator) -> QLearningStudent:
    env = KeyDoorGrid(gamma=cfg.get("gamma", 0.98), slip=cfg.get("slip", 0.1), max_steps=cfg.get("max_steps", 200))
    names = cfg.get("tasks")
    by_name = {t.name: t for t in DOOR_KEY_TASKS}
    tasks = [by_name[n] for n in names] if names else list(DOOR_KEY_TASKS)
    return QLearningStudent(env, tasks, rng, **cfg.get("student", {}))
