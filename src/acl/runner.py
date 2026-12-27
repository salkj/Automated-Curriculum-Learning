"""Teacher-student loop with honest budget accounting and a teacher-independent evaluation.

Methodology (what changed from the thesis notebooks):

1. **One budget, everything charged.** The budget is in the student's native cost unit
   (environment steps, training samples). Training *and* the evaluations a teacher needs
   to compute its learning-progress signal are charged to it. The old code ran an extra
   greedy episode per step for the signal and didn't count it, which flatters signals
   like "mean progress over all tasks" that need many evaluations.
2. **Measurement is separate from teaching.** Every ``eval_every`` units, every task is
   evaluated with ``n_eval`` episodes from a *separate* random stream that does not touch
   the training stream, and is not charged. Curricula are compared on the **target
   task** (and the mean over tasks) under this protocol. The old plots summed the
   signal-evaluation reward of whichever task the teacher happened to pick, so teachers
   that picked easy tasks looked better.
3. **Paired seeds.** For a given seed every teacher gets the same student initialisation
   and training random stream (common random numbers), so per-seed differences between
   teachers are paired and can be tested as such (see :mod:`acl.analysis`).
"""

from __future__ import annotations

import importlib
import time

import numpy as np

from . import teachers

DOMAINS = {
    "gridworld": "acl.domains.gridworld",
    "synthetic": "acl.domains.synthetic",
    "addition": "acl.domains.addition",
    "lockkey": "acl.domains.lockkey",
    "thesis_grids": "acl.domains.thesis_grids",
    "pattern": "acl.domains.pattern",
}


def make_student(domain: dict, rng: np.random.Generator):
    kind = domain["kind"]
    if kind not in DOMAINS:
        raise ValueError(f"unknown domain {kind!r}; choose from {sorted(DOMAINS)}")
    return importlib.import_module(DOMAINS[kind]).make_student(domain, rng)


def teacher_label(spec: dict) -> str:
    if "label" in spec:
        return spec["label"]
    extras = ",".join(f"{k}={v}" for k, v in sorted(spec.items()) if k not in ("kind", "label"))
    return f"{spec['kind']}({extras})" if extras else spec["kind"]


class Signal:
    """Computes the teacher's reward after a training step, charging evaluation cost.

    * ``none``   - no feedback (uniform / fixed baselines): costs nothing;
    * ``train``  - progress in the score of the training step itself
      (``student.last_train_score``): free, but noisier and measured under the
      behaviour policy;
    * ``self``   - progress on the task just trained (TSCL / Graves "self prediction gain");
    * ``target`` - progress on the target task (Graves "target prediction gain");
    * ``mean``   - mean progress over all tasks (Graves "mean prediction gain"):
      most informative and most expensive.

    Progress is ``score_now - score_at_previous_evaluation`` of the same task. A task's
    first observation only sets its baseline (reward 0): an untrained gridworld student
    already scores ~0.56 on the easiest task, and measuring that against 0 would hand
    easy tasks a large, fake first reward.

    With ``window`` > 2, progress is instead the least-squares slope of the task's last
    ``window`` scores (the thesis' and TSCL's "window" signal; ``window=2`` is the
    one-step difference).

    For a contextual teacher, histories are kept per ``(context, task)``, so progress is
    never measured across scores taken in different contexts.
    """

    def __init__(
        self,
        kind: str,
        student,
        n_tasks: int,
        target: int,
        n_episodes: int,
        rng: np.random.Generator,
        window: int = 2,
    ):
        if kind not in ("none", "train", "self", "target", "mean"):
            raise ValueError(f"unknown signal {kind!r}")
        if window < 2:
            raise ValueError("window must be >= 2")
        self.kind, self.student, self.target, self.n_episodes, self.rng = kind, student, target, n_episodes, rng
        self.window = window
        self.n_hist = n_tasks + 1  # +1: the target may be evaluation-only
        self.hist: dict[tuple, list[float]] = {}
        self.ctx = None

    def _progress(self, task: int, score: float) -> float:
        h = self.hist.setdefault((self.ctx, task), [])
        h.append(float(score))
        del h[: -self.window]
        if len(h) < 2:
            return 0.0  # first observation only sets the baseline
        if len(h) == 2:
            return h[1] - h[0]
        x = np.arange(len(h), dtype=float)
        return float(np.polyfit(x, np.asarray(h), 1)[0])

    def _eval(self, task: int) -> tuple[float, float, int]:
        score, cost = self.student.evaluate(task, self.n_episodes, self.rng)
        return self._progress(task, score), score, cost

    def __call__(self, task: int, ctx=None) -> tuple[float, float | None, int]:
        """Return ``(reward, score_of_task_or_None, cost)``. ``ctx`` is the context the
        task was chosen in (``None`` for non-contextual teachers)."""
        self.ctx = ctx
        if self.kind == "none":
            return 0.0, None, 0
        if self.kind == "train":
            score = float(self.student.last_train_score)
            return self._progress(task, score), score, 0
        if self.kind == "self":
            return self._eval(task)
        if self.kind == "target":
            delta, score, cost = self._eval(self.target)
            return delta, (score if task == self.target else None), cost
        deltas, total, own = [], 0, None
        for j in range(self.n_hist - 1):
            d, sc, c = self._eval(j)
            deltas.append(d)
            total += c
            if j == task:
                own = sc
        return float(np.mean(deltas)), own, total


def _child_rng(ss: np.random.SeedSequence, *key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(ss.entropy, spawn_key=(*ss.spawn_key, *key)))


def _teach(student, teacher, signal, budget: float) -> None:
    """The teaching loop without measurement (used to pretrain a teacher)."""
    used = 0.0
    contextual = getattr(teacher, "contextual", False)
    while used < budget:
        ctx = student.context() if contextual else None
        task = teacher.choose(ctx) if contextual else teacher.choose()
        c = student.train(task)
        reward, score, sc = signal(task, ctx)
        teacher.update(task, reward, score)
        used += c + sc


def run(
    domain: dict,
    teacher_spec: dict,
    seed: int,
    budget: float,
    eval_every: float,
    n_eval: int = 20,
    n_signal_eval: int = 5,
    target: int = -1,
    signal_window: int = 2,
) -> dict:
    ss = np.random.SeedSequence(seed)
    student_ss, teacher_ss, signal_ss, eval_ss = ss.spawn(4)
    student = make_student(domain, np.random.default_rng(student_ss))
    n_tasks = student.n_tasks
    # some domains evaluate extra, untrainable objectives (e.g. lock-and-key's
    # "key then door" sequence); the target may be one of them
    n_eval_tasks = getattr(student, "n_eval_tasks", n_tasks)
    target = target % n_eval_tasks
    contextual = hasattr(student, "context")
    skip = ("kind", "label", "signal", "signal_window", "pretrain")
    kw = {k: v for k, v in teacher_spec.items() if k not in skip}
    teacher = teachers.make(teacher_spec["kind"], n_tasks, np.random.default_rng(teacher_ss), **kw)
    signal_kind = teacher_spec.get("signal", teacher.default_signal)
    window = int(teacher_spec.get("signal_window", signal_window))
    if "pretrain" in teacher_spec:
        # one-shot teaching (thesis sec. "Teaching Arbitrary Student Agents"): the teacher
        # first learns with a different student, on its own streams and budget (not
        # charged to this run), and is then frozen; ``frozen_epsilon`` sets its exploration
        # from then on (the 2018 code used 0). The teacher keeps its state (the recent
        # rewards of the pretraining student, refilled within ``history`` steps).
        pre = teacher_spec["pretrain"]
        pre_ss = ss.spawn(1)[0]
        a, b = pre_ss.spawn(2)
        pre_student = make_student({**domain, "student": pre["student"]}, np.random.default_rng(a))
        pre_signal = Signal(signal_kind, pre_student, n_tasks, target, n_signal_eval, np.random.default_rng(b), window)
        _teach(pre_student, teacher, pre_signal, float(pre["budget"]))
        teacher.freeze()
        if "frozen_epsilon" in pre:
            teacher.epsilon = float(pre["frozen_epsilon"])
    signal = Signal(
        signal_kind,
        student,
        n_tasks,
        target,
        n_signal_eval,
        np.random.default_rng(signal_ss),
        window=window,
    )

    def protocol():
        # a fresh stream per (budget-grid point, task): for a given seed, every teacher's
        # measurement at the same grid point sees the same evaluation noise (common random
        # numbers), however many draws earlier evaluations happened to consume
        k = int(round(used / eval_every))
        if hasattr(student, "protocol_scores"):
            return student.protocol_scores(n_eval, lambda j: _child_rng(eval_ss, k, j))
        return [student.evaluate(j, n_eval, _child_rng(eval_ss, k, j))[0] for j in range(n_eval_tasks)]

    used, train_used, step = 0.0, 0.0, 0
    counts = np.zeros(n_tasks, dtype=int)
    ctx_counts: dict[int, np.ndarray] = {}
    curve = []
    t0 = time.perf_counter()

    def log():
        scores = protocol()
        curve.append(
            {
                "budget": used,
                "train_budget": train_used,
                "step": step,
                "target": scores[target],
                "mean": float(np.mean(scores[:n_tasks])),
                "scores": scores,
                "probs": teacher.probs().round(4).tolist(),
                "counts": counts.tolist(),
                **({"ctx_counts": {str(c): v.tolist() for c, v in ctx_counts.items()}} if contextual else {}),
                "time": time.perf_counter() - t0,
            }
        )

    log()
    next_eval = eval_every
    while used < budget:
        ctx = student.context() if contextual else None
        task = teacher.choose(ctx) if getattr(teacher, "contextual", False) else teacher.choose()
        if contextual:
            ctx_counts.setdefault(ctx, np.zeros(n_tasks, dtype=int))[task] += 1
        c = student.train(task)
        reward, score, sc = signal(task, ctx if getattr(teacher, "contextual", False) else None)
        teacher.update(task, reward, score)
        used += c + sc
        train_used += c
        counts[task] += 1
        step += 1
        while used >= next_eval:  # log at most once per step, but keep the grid aligned
            next_eval += eval_every
            if curve[-1]["step"] != step:
                log()
    if curve[-1]["step"] != step:
        log()
    return {
        "teacher": teacher_label(teacher_spec),
        "seed": seed,
        "signal": signal.kind,
        "n_tasks": n_tasks,
        "target_index": target,
        "curve": curve,
    }
