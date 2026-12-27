"""A synthetic student with known learning dynamics.

Each task ``i`` has a skill ``s_i`` in [0, 1]. Training on task ``i`` raises ``s_i`` at
a rate gated by mastery of its prerequisite ``i - 1`` (a chain), transfers a little to
neighbouring tasks, and every task the student is *not* trained on is slowly forgotten.
Evaluation draws ``n`` Bernoulli(``s_i``) trials, so scores are noisy exactly as real
evaluations are.

Because the ground truth is cheap and known, this domain is for testing teachers and
checking the methodology (e.g. "does the teacher beat uniform sampling, and by how much
at equal cost?") in seconds, before spending GPU hours on a real student.
"""

from __future__ import annotations

import numpy as np


class SyntheticStudent:
    def __init__(
        self,
        rng: np.random.Generator,
        n_tasks: int = 6,
        lr: float = 0.05,
        gate_power: float = 4.0,
        transfer: float = 0.1,
        forgetting: float = 0.002,
        cost_per_step: int = 100,
        distractors: int = 0,
        train_score_trials: int = 10,
    ):
        """``distractors`` extra tasks are unlearnable (skill stays 0): a teacher that
        follows raw reward rather than progress wastes budget on them only if it is
        fooled by their noise."""
        self.rng = rng
        self.n_chain = n_tasks
        self.n_tasks = n_tasks + distractors
        self.lr, self.gate_power, self.transfer, self.forgetting = lr, gate_power, transfer, forgetting
        self.cost_per_step = cost_per_step
        self.train_score_trials = train_score_trials
        self.skill = np.zeros(self.n_tasks)
        self.last_train_score = 0.0

    def _gate(self, i: int) -> float:
        if i >= self.n_chain:
            return 0.0
        return 1.0 if i == 0 else float(self.skill[i - 1] ** self.gate_power)

    def train(self, task_id: int) -> int:
        gain = self.lr * self._gate(task_id) * (1.0 - self.skill[task_id])
        others = np.arange(self.n_tasks) != task_id
        self.skill[others] *= 1.0 - self.forgetting
        self.skill[task_id] += gain
        for j in (task_id - 1, task_id + 1):
            if 0 <= j < self.n_chain:
                self.skill[j] += self.transfer * gain * self._gate(j) * (1.0 - self.skill[j])
        np.clip(self.skill, 0.0, 1.0, out=self.skill)
        # outcome of the training trials themselves: a free, noisy score
        self.last_train_score = float(self.rng.binomial(self.train_score_trials, self.skill[task_id]))
        self.last_train_score /= self.train_score_trials
        return self.cost_per_step

    def evaluate(self, task_id: int, n_episodes: int, rng: np.random.Generator) -> tuple[float, int]:
        return float(rng.binomial(n_episodes, self.skill[task_id]) / n_episodes), n_episodes


def make_student(cfg: dict, rng: np.random.Generator) -> SyntheticStudent:
    return SyntheticStudent(rng, **cfg.get("student", {}))
