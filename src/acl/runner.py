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
    """

    def __init__(self, kind: str, student, n_tasks: int, target: int, n_episodes: int, rng: np.random.Generator):
        if kind not in ("none", "train", "self", "target", "mean"):
            raise ValueError(f"unknown signal {kind!r}")
        self.kind, self.student, self.target, self.n_episodes, self.rng = kind, student, target, n_episodes, rng
        self.last = np.full(n_tasks, np.nan)  # no baseline until first observed

    def _progress(self, task: int, score: float) -> float:
        delta = 0.0 if np.isnan(self.last[task]) else score - self.last[task]
        self.last[task] = score
        return float(delta)

    def _eval(self, task: int) -> tuple[float, float, int]:
        score, cost = self.student.evaluate(task, self.n_episodes, self.rng)
        return self._progress(task, score), score, cost

    def __call__(self, task: int) -> tuple[float, float | None, int]:
        """Return ``(reward, score_of_task_or_None, cost)``."""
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
        for j in range(len(self.last)):
            d, sc, c = self._eval(j)
            deltas.append(d)
            total += c
            if j == task:
                own = sc
        return float(np.mean(deltas)), own, total


def _child_rng(ss: np.random.SeedSequence, *key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(ss.entropy, spawn_key=(*ss.spawn_key, *key)))


def run(
    domain: dict,
    teacher_spec: dict,
    seed: int,
    budget: float,
    eval_every: float,
    n_eval: int = 20,
    n_signal_eval: int = 5,
    target: int = -1,
) -> dict:
    ss = np.random.SeedSequence(seed)
    student_ss, teacher_ss, signal_ss, eval_ss = ss.spawn(4)
    student = make_student(domain, np.random.default_rng(student_ss))
    n_tasks = student.n_tasks
    target = target % n_tasks
    kw = {k: v for k, v in teacher_spec.items() if k not in ("kind", "label", "signal")}
    teacher = teachers.make(teacher_spec["kind"], n_tasks, np.random.default_rng(teacher_ss), **kw)
    signal = Signal(
        teacher_spec.get("signal", teacher.default_signal),
        student,
        n_tasks,
        target,
        n_signal_eval,
        np.random.default_rng(signal_ss),
    )

    def protocol():
        # a fresh stream per (budget-grid point, task): for a given seed, every teacher's
        # measurement at the same grid point sees the same evaluation noise (common random
        # numbers), however many draws earlier evaluations happened to consume
        k = int(round(used / eval_every))
        return [student.evaluate(j, n_eval, _child_rng(eval_ss, k, j))[0] for j in range(n_tasks)]

    used, train_used, step = 0.0, 0.0, 0
    counts = np.zeros(n_tasks, dtype=int)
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
                "mean": float(np.mean(scores)),
                "scores": scores,
                "probs": teacher.probs().round(4).tolist(),
                "counts": counts.tolist(),
                "time": time.perf_counter() - t0,
            }
        )

    log()
    next_eval = eval_every
    while used < budget:
        task = teacher.choose()
        c = student.train(task)
        reward, score, sc = signal(task)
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
