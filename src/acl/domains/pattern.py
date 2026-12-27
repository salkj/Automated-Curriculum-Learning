"""The thesis' "multi-task categorical pattern recognition" experiment.

Data (as in the 2018 notebook): a sequence is ``n_blocks`` blocks; each block draws
``b ~ Dirichlet(beta)``, then ``block_len`` i.i.d. symbols from ``Categorical(b)`` over
3 symbols, then a 4th "reset" symbol. An LSTM (32 ReLU units, a 64-unit ReLU layer,
softmax over 4 symbols, Adam) predicts each next symbol.

The 2018 "tasks" were consecutive time slices of one long sequence, each fed to the
LSTM from a zero state, so every task has the same distribution: there is no
curriculum to find. We keep that definition (``tasks="slices"``) and score each task
honestly, on held-out sequences, as the fraction of the achievable log-likelihood gain
the model realises::

    score = (log 4 - CE_model) / (log 4 - CE_bayes)

where ``CE_bayes`` is the cross-entropy of the exact Bayesian predictor (the
Dirichlet-categorical posterior predictive within each block, and certainty about the
reset symbol). 0 = no better than guessing uniformly, 1 = optimal. (The 2018
"validation accuracy" compared sampled predictions with the *inputs* on training data.)

``tasks="lengths"`` is a variant with a real difficulty ordering: task ``i`` uses blocks
of ``lengths[i]`` symbols (longer blocks reward inferring ``b`` for longer).

Cost unit: training sequences.
"""

from __future__ import annotations

import numpy as np


def sample_sequences(rng, n, n_blocks, block_len, beta):
    """``(n, n_blocks * (block_len + 1))`` int symbols in {0, 1, 2, 3}; 3 = reset."""
    beta = np.asarray(beta, dtype=float)
    b = rng.dirichlet(beta, size=(n, n_blocks))  # (n, B, 3)
    u = rng.random((n, n_blocks, block_len, 1))
    # inverse-CDF sampling (capped at 2 in case rounding leaves the cumsum just below u)
    sym = np.minimum((u > np.cumsum(b, -1)[:, :, None, :]).sum(-1), 2)
    seq = np.concatenate([sym, np.full((n, n_blocks, 1), 3)], axis=2)
    return seq.reshape(n, -1)


def bayes_ce(seq, block_len, beta):
    """Mean cross-entropy (nats) of the exact predictor of ``seq[:, 1:]`` from
    ``seq[:, :-1]`` (the reset symbol and the block structure are known)."""
    beta = np.asarray(beta, dtype=float)
    n, T = seq.shape
    period = block_len + 1
    total = 0.0
    counts = np.zeros((n, 3))
    for t in range(T):
        pos = t % period
        if pos == 0:
            counts[:] = 0.0
        if t > 0:  # predict seq[:, t]
            if pos == block_len:  # reset symbol, predicted with certainty
                pass
            else:
                p = (counts + beta) / (counts.sum(1, keepdims=True) + beta.sum())
                total -= np.log(p[np.arange(n), seq[:, t]]).sum()
        if pos < block_len:
            counts[np.arange(n), seq[:, t]] += 1
    return total / (n * (T - 1))


class PatternStudent:
    def __init__(
        self,
        rng: np.random.Generator,
        tasks: str = "slices",
        n_tasks: int = 10,
        n_blocks: int = 1,
        block_len: int = 20,
        lengths=(2, 4, 8, 16, 32),
        beta=(2.0, 1.3, 1.3),
        units: int = 32,
        dense: int = 64,
        lr: float = 0.01,
        batch: int = 100,
        n_test: int = 500,
        device: str = "cpu",
        threads: int = 1,
    ):
        import torch

        torch.set_num_threads(threads)
        self.torch = torch
        self.rng = rng
        self.beta, self.batch, self.device = tuple(beta), batch, device
        if tasks == "slices":
            # one long sequence of n_tasks * n_blocks blocks, cut into n_tasks slices; each
            # slice is an independent draw from the same distribution
            self.specs = [(n_blocks, block_len)] * n_tasks
        elif tasks == "lengths":
            self.specs = [(n_blocks, int(L)) for L in lengths]
        else:
            raise ValueError(f"unknown tasks {tasks!r}")
        self.n_tasks = len(self.specs)
        self.task_names = tuple(f"task_{i}" for i in range(self.n_tasks))
        torch.manual_seed(int(rng.integers(2**31)))

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = torch.nn.LSTM(4, units, batch_first=True)
                self.h1 = torch.nn.Linear(units, dense)
                self.out = torch.nn.Linear(dense, 4)

            def forward(self, x):
                h, _ = self.lstm(x)
                return self.out(torch.relu(self.h1(torch.relu(h))))

        self.net = Net().to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        # fixed held-out sets per task, and their optimal cross-entropies
        test_rng = np.random.default_rng(int(rng.integers(2**31)))
        self.test = [sample_sequences(test_rng, n_test, B, L, self.beta) for B, L in self.specs]
        self.ce_bayes = [bayes_ce(s, L, self.beta) for s, (_, L) in zip(self.test, self.specs, strict=True)]
        self.last_train_score = 0.0

    def _xy(self, seq):
        torch = self.torch
        s = torch.as_tensor(seq, device=self.device)
        x = torch.nn.functional.one_hot(s[:, :-1], 4).float()
        return x, s[:, 1:]

    def _ce(self, seq) -> float:
        torch = self.torch
        with torch.no_grad():
            x, y = self._xy(seq)
            logits = self.net(x)
            return float(torch.nn.functional.cross_entropy(logits.reshape(-1, 4), y.reshape(-1)))

    def _score(self, ce, task) -> float:
        lo = np.log(4.0)
        return float((lo - ce) / (lo - self.ce_bayes[task]))

    def train(self, task: int) -> int:
        torch = self.torch
        B, L = self.specs[task]
        seq = sample_sequences(self.rng, self.batch, B, L, self.beta)
        x, y = self._xy(seq)
        logits = self.net(x)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 4), y.reshape(-1))
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        # score on the training batch after the step (the free "train" signal)
        self.last_train_score = self._score(self._ce(seq), task)
        return self.batch

    def evaluate(self, task: int, n_episodes: int, rng: np.random.Generator):
        """Score on ``n_episodes`` fresh sequences (charged as that many examples)."""
        B, L = self.specs[task]
        seq = sample_sequences(rng, n_episodes, B, L, self.beta)
        return self._score(self._ce(seq), task), n_episodes

    def protocol_scores(self, n_episodes: int, rng_for) -> list[float]:
        """Teacher-independent measurement on the fixed held-out sets."""
        return [self._score(self._ce(s), t) for t, s in enumerate(self.test)]


def make_student(cfg: dict, rng: np.random.Generator) -> PatternStudent:
    return PatternStudent(rng, **cfg.get("student", {}))
