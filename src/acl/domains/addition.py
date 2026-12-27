"""Multi-digit addition with an LSTM sequence-to-sequence student (TSCL's benchmark).

Task ``i`` is "add two numbers of up to ``i + 1`` digits". The target is the longest.
A PyTorch port of the Keras model in TSCL's ``addition_rnn_model.py`` (encoder LSTM,
repeated context, decoder LSTM, per-position softmax), with seeded data generation.

Cost unit: training examples, plus examples used for signal evaluation.
Requires ``torch`` (``pip install -e ".[torch]"``).
"""

from __future__ import annotations

import os

import numpy as np

CHARS = "0123456789+ "
CHAR_IDX = {c: i for i, c in enumerate(CHARS)}


def make_batch(rng: np.random.Generator, n: int, digits: int, max_digits: int, invert: bool = True):
    """Return ``(X, Y, a, b)``: token ids of the padded queries and answers.

    Each operand has ``digits`` random decimal digits (leading zeros allowed, as in TSCL).
    """
    a = rng.integers(0, 10**digits, size=n, dtype=np.int64)
    b = rng.integers(0, 10**digits, size=n, dtype=np.int64)
    qlen, alen = 2 * max_digits + 1, max_digits + 1
    X = np.empty((n, qlen), dtype=np.int64)
    Y = np.empty((n, alen), dtype=np.int64)
    for i in range(n):
        q = f"{a[i]}+{b[i]}".ljust(qlen)
        if invert:
            q = q[::-1]
        X[i] = [CHAR_IDX[c] for c in q]
        Y[i] = [CHAR_IDX[c] for c in str(a[i] + b[i]).ljust(alen)]
    return X, Y, a, b


def decode(ids) -> str:
    return "".join(CHARS[i] for i in ids)


def _build_model(max_digits: int, hidden: int):
    import torch
    from torch import nn

    class Seq2Seq(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(len(CHARS), len(CHARS))
            self.emb.weight.data = torch.eye(len(CHARS))  # one-hot inputs, as in the Keras model
            self.emb.weight.requires_grad_(False)
            self.enc = nn.LSTM(len(CHARS), hidden, batch_first=True)
            self.dec = nn.LSTM(hidden, hidden, batch_first=True)
            self.out = nn.Linear(hidden, len(CHARS))
            self.alen = max_digits + 1

        def forward(self, x):
            _, (h, _) = self.enc(self.emb(x))
            ctx = h[-1].unsqueeze(1).expand(-1, self.alen, -1)
            y, _ = self.dec(ctx)
            return self.out(y)

    return Seq2Seq()


class AdditionStudent:
    def __init__(
        self,
        rng: np.random.Generator,
        max_digits: int = 9,
        hidden: int = 128,
        batch_size: int = 4096,
        batches_per_step: int = 10,
        lr: float = 1e-3,
        clipnorm: float = 2.0,
        device: str | None = None,
        deterministic: bool = True,
    ):
        import torch

        self.torch = torch
        self.rng = rng
        self.max_digits, self.batch_size, self.batches_per_step = max_digits, batch_size, batches_per_step
        self.clipnorm = clipnorm
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(int(rng.integers(2**31)))
        if deterministic:
            # cuDNN LSTM kernels are otherwise nondeterministic on GPU
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
        self.model = _build_model(max_digits, hidden).to(self.device)
        self.opt = torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad], lr=lr)

    @property
    def n_tasks(self) -> int:
        return self.max_digits

    def _tensors(self, X, Y):
        t = self.torch
        return t.as_tensor(X, device=self.device), t.as_tensor(Y, device=self.device)

    def train(self, task_id: int) -> int:
        t = self.torch
        self.model.train()
        for _ in range(self.batches_per_step):
            X, Y, _, _ = make_batch(self.rng, self.batch_size, task_id + 1, self.max_digits)
            x, y = self._tensors(X, Y)
            logits = self.model(x)
            loss = t.nn.functional.cross_entropy(logits.reshape(-1, len(CHARS)), y.reshape(-1))
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            t.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipnorm)
            self.opt.step()
        # exact-match accuracy on the last training batch, from the logits already computed
        # for its loss (i.e. before that batch's update): a free signal
        self.last_train_score = float((logits.detach().argmax(-1) == y).all(1).float().mean().item())
        return self.batch_size * self.batches_per_step

    def evaluate(self, task_id: int, n_episodes: int, rng: np.random.Generator) -> tuple[float, int]:
        """Exact-match accuracy on ``n_episodes`` fresh problems of this length."""
        X, Y, _, _ = make_batch(rng, n_episodes, task_id + 1, self.max_digits)
        x, y = self._tensors(X, Y)
        self.model.eval()
        with self.torch.no_grad():
            pred = self.model(x).argmax(-1)
        return float((pred == y).all(1).float().mean().item()), n_episodes


def make_student(cfg: dict, rng: np.random.Generator) -> AdditionStudent:
    return AdditionStudent(rng, **cfg.get("student", {}))
