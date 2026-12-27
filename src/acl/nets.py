"""A small NumPy multilayer perceptron for Q-learning, as in the thesis' deep agents.

The 2018 students and "Hyper" teachers were one-hidden-layer TensorFlow networks
(9 -> 30 -> 4 tanh students in lock and key and the spiral, 9 -> 100 -> 4 ReLU in the
long hallway; ``n_tasks * 5 -> 100 -> n_tasks`` ReLU teachers), initialised uniformly in
[-0.05, 0.05] and trained with RMSProp (decay 0.9, epsilon 1e-10) on the squared TD error
of the chosen action. One difference: TF1's RMSProp starts its mean-square accumulator
at 1, this one at 0, so the first few dozen updates here are larger (close to
``lr * sign(g)``).
Networks this small are faster in NumPy than in a deep-learning framework, and NumPy
keeps runs bit-for-bit reproducible from the seed.
"""

from __future__ import annotations

import numpy as np

ACTIVATIONS = {
    "tanh": (np.tanh, lambda h: 1.0 - h * h),
    "relu": (lambda z: np.maximum(z, 0.0), lambda h: (h > 0).astype(float)),
}


class MLP:
    """``x -> act(W1 x + b1) -> ... -> W_out h + b_out`` (linear output)."""

    def __init__(
        self,
        sizes,
        rng: np.random.Generator,
        activation: str = "tanh",
        lr: float = 0.01,
        init: float = 0.05,
        decay: float = 0.9,
        eps: float = 1e-10,
    ):
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}")
        self.sizes = [int(s) for s in sizes]
        self.act, self.dact = ACTIVATIONS[activation]
        self.params = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:], strict=True):
            self.params += [rng.uniform(-init, init, (a, b)), rng.uniform(-init, init, b)]
        self.ms = [np.zeros_like(p) for p in self.params]
        self.lr, self.decay, self.eps = lr, decay, eps

    def forward(self, x: np.ndarray, keep: bool = False):
        hs = [np.atleast_2d(x)]
        n_layers = len(self.params) // 2
        for i in range(n_layers):
            z = hs[-1] @ self.params[2 * i] + self.params[2 * i + 1]
            hs.append(self.act(z) if i < n_layers - 1 else z)
        return hs if keep else hs[-1]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)

    def fit_actions(self, x: np.ndarray, actions: np.ndarray, targets: np.ndarray) -> float:
        """One RMSProp step on ``mean((Q(x)[a] - target)^2)``; returns the loss."""
        hs = self.forward(x, keep=True)
        q = hs[-1]
        idx = np.arange(q.shape[0])
        err = q[idx, actions] - targets
        g = np.zeros_like(q)
        g[idx, actions] = 2.0 * err / q.shape[0]
        grads = []
        n_layers = len(self.params) // 2
        for i in reversed(range(n_layers)):
            W = self.params[2 * i]
            grads.append(g.sum(0))  # bias
            grads.append(hs[i].T @ g)  # weights
            if i:
                g = (g @ W.T) * self.dact(hs[i])
        grads = grads[::-1]  # back to (W1, b1, W2, b2, ...)
        for p, m, gr in zip(self.params, self.ms, grads, strict=True):
            m *= self.decay
            m += (1.0 - self.decay) * gr * gr
            p -= self.lr * gr / (np.sqrt(m) + self.eps)
        return float(np.mean(err * err))


class DQN:
    """Online Q-learning through an :class:`MLP` with a replay buffer (the thesis'
    deep student: 9 -> 30 -> 4 tanh, RMSProp 0.01, 25 replayed transitions per step).

    Each step fits one minibatch made of the newest transition plus ``replay`` random
    ones, with targets recomputed from the current network. ``target_sync = 0`` (the
    default) bootstraps from the online network, as the 2018 code did (it replayed stale
    targets stored when each transition was first seen, one transition at a time);
    ``target_sync = k > 0`` bootstraps from a copy refreshed every ``k`` updates.
    """

    def __init__(
        self,
        n_in: int,
        n_actions: int,
        rng: np.random.Generator,
        hidden=(30,),
        activation: str = "tanh",
        lr: float = 0.01,
        replay: int = 25,
        capacity: int = 10000,
        target_sync: int = 0,
    ):
        self.net = MLP([n_in, *hidden, n_actions], rng, activation=activation, lr=lr)
        self.target_sync = int(target_sync)
        self.target = [p.copy() for p in self.net.params] if self.target_sync else None
        self.steps = 0
        self.replay = replay
        self.capacity = capacity
        self.X = np.zeros((capacity, n_in))
        self.A = np.zeros(capacity, dtype=int)
        self.R = np.zeros(capacity)
        self.X2 = np.zeros((capacity, n_in))
        self.D = np.zeros(capacity)
        self.size = self.pos = 0

    def greedy(self, x: np.ndarray, rng: np.random.Generator) -> int:
        q = self.net(x)[0]
        best = np.flatnonzero(q == q.max())
        return int(best[0] if best.size == 1 else rng.choice(best))

    def learn(self, x, a, r, x2, done, gamma: float, rng: np.random.Generator) -> None:
        i = self.pos
        self.X[i], self.A[i], self.R[i], self.X2[i], self.D[i] = x, a, r, x2, float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        idx = np.concatenate([[i], rng.integers(self.size, size=self.replay)])
        q2 = self._bootstrap(self.X2[idx]).max(1)
        target = self.R[idx] + gamma * (1.0 - self.D[idx]) * q2
        self.net.fit_actions(self.X[idx], self.A[idx], target)
        self.steps += 1
        if self.target_sync and self.steps % self.target_sync == 0:
            self.target = [p.copy() for p in self.net.params]

    def _bootstrap(self, x: np.ndarray) -> np.ndarray:
        if not self.target_sync:
            return self.net(x)
        live = self.net.params
        self.net.params = self.target
        try:
            return self.net(x)
        finally:
            self.net.params = live
