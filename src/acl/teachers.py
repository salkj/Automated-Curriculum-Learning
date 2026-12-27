"""Curriculum teachers: choose which task the student trains on next.

Every teacher implements::

    choose() -> int                         # task to train on
    update(task, reward, score) -> None     # reward: learning-progress signal
                                            # score: latest evaluation of `task` (or None)
    probs() -> np.ndarray                   # current task distribution (for logging)

Fixes relative to the 2018 bandits:

* EXP3 / EXP3.S keep **log-weights** (the old multiplicative weights overflowed on long
  runs) and map rewards to [0, 1] as the regret analysis assumes;
* the "visit every arm once first" trick is gone: it returned an arm with probability 1
  but importance-weighted its reward by the *policy's* probability, biasing the estimate;
* the reward quantile normaliser (Graves et al., 2017) uses a bounded window instead of
  re-sorting the whole history every step (O(n log n) per step, and slow to adapt);
* the TSCL sampling teacher is back (its class had been deleted, so the script crashed),
  and the windowed teacher updates the arm it actually chose (``chosen_action`` was
  never reassigned from 0, so every reward was credited to task 0).
"""

from __future__ import annotations

from collections import deque

import numpy as np


def logsumexp(x: np.ndarray) -> float:
    m = float(x.max())
    return m + float(np.log(np.exp(x - m).sum()))


class Teacher:
    #: which learning-progress signal the runner computes for this teacher by default;
    #: "none" means the teacher ignores feedback, so no evaluation budget is spent on it
    default_signal = "self"

    def freeze(self) -> None:
        raise NotImplementedError(f"{type(self).__name__} cannot be frozen")

    def __init__(self, n_tasks: int, rng: np.random.Generator):
        self.n, self.rng = n_tasks, rng

    def choose(self) -> int:
        p = self.probs()
        return int(self.rng.choice(self.n, p=p))

    def update(self, task: int, reward: float, score: float | None) -> None:
        pass

    def probs(self) -> np.ndarray:
        return np.full(self.n, 1.0 / self.n)


class Uniform(Teacher):
    """Sample tasks uniformly: the baseline every teacher must beat."""

    default_signal = "none"


class Fixed(Teacher):
    """Always train on one task (``task=-1``: the target). The no-curriculum baseline."""

    default_signal = "none"

    def __init__(self, n_tasks, rng, task: int = -1):
        super().__init__(n_tasks, rng)
        self.task = task % n_tasks

    def probs(self):
        p = np.zeros(self.n)
        p[self.task] = 1.0
        return p

    def choose(self):
        return self.task


class Manual(Teacher):
    """Hand-designed curriculum: move to the next task once its score reaches ``threshold``.

    ``mix`` > 0 spends that fraction of steps on uniformly chosen *earlier* tasks to limit
    forgetting (TSCL's "combined" curriculum).
    """

    def __init__(self, n_tasks, rng, threshold: float = 0.8, mix: float = 0.0, order=None):
        super().__init__(n_tasks, rng)
        self.order = list(order) if order is not None else list(range(n_tasks))
        self.threshold, self.mix, self.stage = threshold, mix, 0

    def probs(self):
        p = np.zeros(self.n)
        cur = self.order[self.stage]
        if self.mix and self.stage:
            p[self.order[: self.stage]] = self.mix / self.stage
            p[cur] = 1.0 - self.mix
        else:
            p[cur] = 1.0
        return p

    def update(self, task, reward, score):
        if score is not None and task == self.order[self.stage] and score >= self.threshold:
            self.stage = min(self.stage + 1, len(self.order) - 1)


class QuantileNormalizer:
    """Map raw rewards to [-1, 1] by their 20th/80th percentiles over a sliding window."""

    def __init__(self, window: int = 1000, lo: float = 20, hi: float = 80):
        self.buf = np.empty(window)
        self.size = self.pos = 0
        self.lo, self.hi = lo, hi

    @property
    def hist(self) -> np.ndarray:
        return self.buf[: self.size]

    def __call__(self, r: float) -> float:
        self.buf[self.pos] = r
        self.pos = (self.pos + 1) % self.buf.size
        self.size = min(self.size + 1, self.buf.size)
        if self.size < 2:
            return 0.0
        q_lo, q_hi = np.percentile(self.hist, [self.lo, self.hi])
        if q_hi <= q_lo:
            return 0.0
        return float(np.clip(2.0 * (r - q_lo) / (q_hi - q_lo) - 1.0, -1.0, 1.0))


class EXP3(Teacher):
    """EXP3 (Auer et al., 2002) on normalised learning progress.

    ``use_abs`` rewards |progress|, so tasks being forgotten are also revisited.
    """

    def __init__(
        self, n_tasks, rng, gamma: float = 0.1, use_abs: bool = True, window: int = 1000, normalize: bool = True
    ):
        """``normalize=False`` feeds the raw reward to the update, as the 2018 code did;
        EXP3's guarantees assume rewards in [0, 1], and large raw rewards make the
        importance-weighted update lock onto one arm (kept only to reproduce that)."""
        super().__init__(n_tasks, rng)
        self.gamma, self.use_abs, self.normalize = gamma, use_abs, normalize
        self.logw = np.zeros(n_tasks)
        self.norm = QuantileNormalizer(window)

    def probs(self):
        w = np.exp(self.logw - logsumexp(self.logw))
        return (1.0 - self.gamma) * w + self.gamma / self.n

    def _xhat(self, task, reward):
        r = abs(reward) if self.use_abs else reward
        r01 = 0.5 * (self.norm(r) + 1.0) if self.normalize else r
        xhat = np.zeros(self.n)
        xhat[task] = r01 / self.probs()[task]
        return xhat

    def update(self, task, reward, score):
        self.logw += self.gamma * self._xhat(task, reward) / self.n
        self.logw -= self.logw.max()


class EXP3S(EXP3):
    """EXP3.S: EXP3 plus weight sharing, for a non-stationary best arm (Auer et al., 2002)."""

    def __init__(self, n_tasks, rng, gamma: float = 0.1, alpha: float = 1e-3, **kw):
        super().__init__(n_tasks, rng, gamma=gamma, **kw)
        self.alpha = alpha

    def update(self, task, reward, score):
        xhat = self._xhat(task, reward)
        share = np.log(np.e * self.alpha / self.n) + logsumexp(self.logw)
        self.logw = np.logaddexp(self.logw + self.gamma * xhat / self.n, share)
        self.logw -= self.logw.max()


class OnlineEpsGreedy(Teacher):
    """TSCL "Online": EMA of progress per task, epsilon-greedy on |EMA| (Matiisen et al., 2017)."""

    def __init__(self, n_tasks, rng, lr: float = 0.1, epsilon: float = 0.1, use_abs: bool = True):
        super().__init__(n_tasks, rng)
        self.lr, self.epsilon, self.use_abs = lr, epsilon, use_abs
        self.q = np.zeros(n_tasks)

    def _value(self):
        return np.abs(self.q) if self.use_abs else self.q

    def probs(self):
        v = self._value()
        best = np.flatnonzero(v == v.max())
        p = np.full(self.n, self.epsilon / self.n)
        p[best] += (1.0 - self.epsilon) / best.size
        return p

    def update(self, task, reward, score):
        self.q[task] += self.lr * (reward - self.q[task])


class ThompsonWindow(Teacher):
    """TSCL "Sampling": keep the last ``window`` rewards per task, draw one from each
    buffer, and train on the task with the largest |draw|. Unvisited tasks go first."""

    def __init__(self, n_tasks, rng, window: int = 10, use_abs: bool = True):
        super().__init__(n_tasks, rng)
        self.buffers = [deque(maxlen=window) for _ in range(n_tasks)]
        self.use_abs = use_abs

    def choose(self):
        empty = [i for i, b in enumerate(self.buffers) if not b]
        if empty:
            return int(self.rng.choice(empty))
        draws = np.array([b[self.rng.integers(len(b))] for b in self.buffers])
        if self.use_abs:
            draws = np.abs(draws)
        best = np.flatnonzero(draws == draws.max())
        return int(self.rng.choice(best))

    def probs(self):
        # not available in closed form; report the visit-free greedy choice distribution
        means = np.array([np.mean(np.abs(b)) if b else np.inf for b in self.buffers])
        p = np.zeros(self.n)
        p[np.flatnonzero(means == means.max())] = 1.0
        return p / p.sum()

    def update(self, task, reward, score):
        self.buffers[task].append(reward)


class ALP(Teacher):
    """Absolute learning progress from two moving averages of each task's *score*.

    ``ALP_i = |EMA_fast_i - EMA_slow_i|``: a smoothed estimate of how fast the score is
    changing, in either direction. Tasks are sampled with probability proportional to
    ALP, mixed with ``epsilon`` uniform exploration (Portelas et al., 2019; Kanitscheider
    et al., 2021). Differences from the bandits above:

    * it uses **levels** of the score rather than one-step differences, whose variance
      is twice the evaluation noise and swamps the signal late in training;
    * it needs no reward normalisation or importance weights, and has no learning rate
      that decides how fast old evidence is forgotten beyond the two EMA horizons;
    * sampling proportionally (not greedily) keeps every task with progress in play.
    """

    default_signal = "train"

    def __init__(self, n_tasks, rng, fast: float = 0.3, slow: float = 0.05, epsilon: float = 0.1, power: float = 1.0):
        super().__init__(n_tasks, rng)
        self.fast, self.slow, self.epsilon, self.power = fast, slow, epsilon, power
        self.ema_f = np.zeros(n_tasks)
        self.ema_s = np.zeros(n_tasks)
        self.seen = np.zeros(n_tasks, dtype=bool)

    def alp(self) -> np.ndarray:
        return np.abs(self.ema_f - self.ema_s)

    def probs(self):
        if not self.seen.all():
            p = (~self.seen).astype(float)
            return p / p.sum()
        a = self.alp() ** self.power
        base = a / a.sum() if a.sum() > 0 else np.full(self.n, 1.0 / self.n)
        return (1.0 - self.epsilon) * base + self.epsilon / self.n

    def update(self, task, reward, score):
        if score is None:
            raise ValueError("ALP needs the chosen task's score (use signal: train or self)")
        if not self.seen[task]:
            # start both averages at the first observation, so the (arbitrary) initial
            # value does not register as progress
            self.seen[task] = True
            self.ema_f[task] = self.ema_s[task] = score
            return
        self.ema_f[task] += self.fast * (score - self.ema_f[task])
        self.ema_s[task] += self.slow * (score - self.ema_s[task])


class Reinforce(Teacher):
    """Gradient bandit / REINFORCE with a running-average baseline (Sutton & Barto, 2018,
    sec. 2.8; Williams, 1992), the thesis' "REINFORCE" teacher:
    ``H_a += lr (r - rbar) (1[a = A] - pi_a)``, ``pi = softmax(H)``."""

    def __init__(self, n_tasks, rng, lr: float = 0.1, use_abs: bool = True, normalize: bool = True, window: int = 1000):
        super().__init__(n_tasks, rng)
        self.lr, self.use_abs, self.normalize = lr, use_abs, normalize
        self.h = np.zeros(n_tasks)
        self.rbar, self.t = 0.0, 0
        self.norm = QuantileNormalizer(window)

    def probs(self):
        return np.exp(self.h - logsumexp(self.h))

    def update(self, task, reward, score):
        r = abs(reward) if self.use_abs else reward
        if self.normalize:
            r = self.norm(r)
        self.t += 1
        self.rbar += (r - self.rbar) / self.t
        onehot = np.zeros(self.n)
        onehot[task] = 1.0
        self.h += self.lr * (r - self.rbar) * (onehot - self.probs())


class Contextual(Teacher):
    """One independent copy of a base teacher per student context (e.g. "has the key").

    The runner calls ``choose(context)``; ``update`` goes to the copy that chose.
    ``random_context=True`` replaces the context by a coin flip (an ablation: same
    teacher capacity, no information). ``bases`` gives a different base teacher for
    particular contexts, e.g. a hand-written "key task without the key, door task
    with it" oracle: ``bases: {0: {kind: fixed, task: 0}, 1: {kind: fixed, task: 3}}``.
    """

    contextual = True

    def __init__(self, n_tasks, rng, base: dict | None = None, random_context: bool = False, bases: dict | None = None):
        super().__init__(n_tasks, rng)
        self.base = dict(base or {"kind": "thompson"})
        self.bases = {int(k): dict(v) for k, v in (bases or {}).items()}
        for b in (self.base, *self.bases.values()):
            if b.get("kind") in (None, "contextual"):
                raise ValueError("contextual teacher needs a non-contextual base teacher kind")
        self.random_context = random_context
        signals = {REGISTRY[b["kind"]].default_signal for b in (self.base, *self.bases.values())} - {"none"}
        self.default_signal = signals.pop() if len(signals) == 1 else ("none" if not signals else "self")
        self.copies: dict = {}
        self.ctx = None

    def _copy(self, ctx):
        if ctx not in self.copies:
            spec = self.bases.get(ctx, self.base)
            kw = {k: v for k, v in spec.items() if k != "kind"}
            self.copies[ctx] = make(spec["kind"], self.n, self.rng, **kw)
        return self.copies[ctx]

    def choose(self, context=None):
        self.ctx = int(self.rng.integers(2)) if self.random_context else context
        return self._copy(self.ctx).choose()

    def probs(self):
        return self._copy(self.ctx).probs()

    def update(self, task, reward, score):
        self._copy(self.ctx).update(task, reward, score)


class DeepQ(Teacher):
    """The thesis' "Hyper DQN" / "Hyper Neural-Sarsa" teacher.

    State: the last ``history`` learning-progress rewards of every task (zeros before a
    task's first reward), flattened (``n_tasks * history`` features, as in 2018). Action:
    the task. The teacher's own reward is the learning-progress signal (its absolute
    value with ``use_abs``, raw unless ``normalize``), and it learns online with
    one-step Q-learning (``alg="dqn"``) or Sarsa (``alg="sarsa"``) in a never-ending
    episode, through a one-hidden-layer network with ``replay`` minibatch updates from a
    replay buffer per step (2018: 100 ReLU units, RMSProp 0.01, epsilon 0.1, discount
    0.98, 25 replayed transitions).

    Differences from the 2018 code: replayed transitions recompute their targets with
    the current network (2018 stored the target computed when the transition was first
    seen), and replay is one minibatch rather than 25 single-transition updates.
    """

    def __init__(
        self,
        n_tasks,
        rng,
        alg: str = "dqn",
        history: int = 5,
        hidden: int = 100,
        activation: str = "relu",
        lr: float = 0.01,
        epsilon: float = 0.1,
        discount: float = 0.98,
        replay: int = 25,
        capacity: int = 10000,
        use_abs: bool = True,
        normalize: bool = False,
        window: int = 1000,
    ):
        from .nets import MLP

        super().__init__(n_tasks, rng)
        if alg not in ("dqn", "sarsa"):
            raise ValueError(f"unknown alg {alg!r}")
        self.alg, self.history, self.epsilon, self.discount = alg, history, epsilon, discount
        self.replay, self.use_abs, self.normalize = replay, use_abs, normalize
        self.net = MLP([n_tasks * history, hidden, n_tasks], rng, activation=activation, lr=lr)
        self.hist = np.zeros((history, n_tasks))
        self.buf: deque = deque(maxlen=capacity)
        self.norm = QuantileNormalizer(window)
        self.next_task: int | None = None
        self.frozen = False

    def freeze(self) -> None:
        """Stop learning (the network stays fixed; the reward history still updates the
        state, and actions stay epsilon-greedy)."""
        self.frozen = True

    def _state(self) -> np.ndarray:
        return self.hist.reshape(-1).copy()

    def _act(self, s) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n))
        q = self.net(s)[0]
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def probs(self):
        q = self.net(self._state())[0]
        p = np.full(self.n, self.epsilon / self.n)
        p[np.flatnonzero(q == q.max())] += (1.0 - self.epsilon) / np.sum(q == q.max())
        return p

    def choose(self):
        if self.next_task is None:
            self.next_task = self._act(self._state())
        return self.next_task

    def update(self, task, reward, score):
        r = abs(reward) if self.use_abs else reward
        if self.normalize:
            r = self.norm(r)
        s = self._state()
        self.hist[:-1, task] = self.hist[1:, task]
        self.hist[-1, task] = r
        s2 = self._state()
        a2 = self._act(s2)  # the next task (Sarsa bootstraps on it; DQN on the max)
        self.next_task = a2
        if self.frozen:
            return
        self.buf.append((s, task, float(r), s2, a2))
        idx = self.rng.integers(len(self.buf), size=self.replay)
        batch = [self.buf[-1]] + [self.buf[i] for i in idx]
        S = np.array([b[0] for b in batch])
        A = np.array([b[1] for b in batch])
        R = np.array([b[2] for b in batch])
        S2 = np.array([b[3] for b in batch])
        q2 = self.net(S2)
        boot = q2.max(1) if self.alg == "dqn" else q2[np.arange(len(batch)), [b[4] for b in batch]]
        self.net.fit_actions(S, A, R + self.discount * boot)


REGISTRY = {
    "dqn": DeepQ,
    "uniform": Uniform,
    "fixed": Fixed,
    "manual": Manual,
    "exp3": EXP3,
    "exp3s": EXP3S,
    "online": OnlineEpsGreedy,
    "thompson": ThompsonWindow,
    "alp": ALP,
    "reinforce": Reinforce,
    "contextual": Contextual,
}


def make(kind: str, n_tasks: int, rng: np.random.Generator, **kw) -> Teacher:
    try:
        cls = REGISTRY[kind]
    except KeyError:
        raise ValueError(f"unknown teacher {kind!r}; choose from {sorted(REGISTRY)}") from None
    return cls(n_tasks, rng, **kw)
