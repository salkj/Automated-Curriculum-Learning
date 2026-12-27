# Automated Curriculum Learning

A *teacher* decides which task a learning *student* practises next, using the
student's learning progress. This repository has bandit and learning-progress teachers,
three students, and a seeded experiment runner that compares teachers at equal cost
with proper statistics.

It started as the code for my MSc thesis (Computational Statistics and Machine
Learning, UCL, 2018). The original notebooks, HTML exports and TSCL scripts are in the
git history at `c7efdd6`. This version replaces them with a tested package, fixes bugs
that affected the thesis results, and changes the evaluation methodology (both
described below).

## Quick start

```bash
pip install -e ".[dev]"            # add ",torch" for the addition domain
pytest                             # 50 tests, about a minute
python -m acl run configs/smoke.yaml
python -m acl run configs/synthetic_chain.yaml   --workers 8   # minutes
python -m acl run configs/gridworld_doorkey.yaml --workers 8   # tens of minutes
python -m acl run configs/addition.yaml          --workers 1   # GPU-hours
```

Each run writes `results/<name>/` containing:

* `runs.jsonl`: per (teacher, seed), the full curve of per-task scores, task
  distribution and selection counts against budget;
* `meta.json`: config, git commit and versions;
* `summary.json` and `report.md`: tables with CIs and paired tests;
* `target_score.png`, `mean_score.png` and `task_selection.png`.

## Components

**Students** (`acl/domains/`): each exposes `train(task) -> cost`,
`evaluate(task, n, rng) -> (score, cost)` and `last_train_score`.

| domain | student | tasks | cost unit |
|---|---|---|---|
| `gridworld` | tabular Q-learning (ε-greedy, optional replay) | 7 start states of the thesis' key-door hallway, from "in the goal room" to the target "fetch the key, open the door, reach the goal" | environment steps |
| `synthetic` | known learning dynamics: prerequisite chain, transfer, forgetting, noisy Bernoulli evaluation, optional unlearnable distractors | chain of *k* tasks | training samples |
| `addition` | PyTorch LSTM seq2seq (port of TSCL's Keras model) | add numbers of 1..9 digits | training examples |

Gridworld scores are normalised by the optimal policy's expected discounted return
(computed exactly by value iteration), so 1.0 means optimal on every task.

**Teachers** (`acl/teachers.py`):

| teacher | idea |
|---|---|
| `fixed` | always the target task: the no-curriculum baseline |
| `uniform` | uniform over tasks: the baseline every teacher must beat |
| `manual` | hand-ordered curriculum that advances past a score threshold, optionally mixing in earlier tasks (TSCL "combined") |
| `exp3`, `exp3s` | adversarial bandits on quantile-normalised (absolute) progress (Graves et al., 2017) |
| `online` | TSCL Online: EMA of progress, ε-greedy on its absolute value |
| `thompson` | TSCL Sampling: sample from recent progress per task, train on the largest |
| `alp` | **new:** absolute learning progress from fast/slow EMAs of each task's *score*, sampled proportionally, with ε-exploration |

**Learning-progress signals** (the `signal:` key on any teacher):

| signal | progress measured on | extra cost |
|---|---|---|
| `train` | the training episodes or batches just run (**new**) | none |
| `self` | a fresh evaluation of the task just trained | `n_signal_eval` episodes |
| `target` | a fresh evaluation of the target task | `n_signal_eval` episodes |
| `mean` | fresh evaluations of every task | `n_tasks × n_signal_eval` |

## Bugs fixed from the thesis code

1. **The key never left the inventory.** The inventory was cleared only when an
   episode's reward was exactly 100, so after the first pick-up the door stayed open
   for every later episode and task, and the environment wasn't Markov in the agent's
   state. The state is now `(row, col, has_key)`.
2. **Reward farming.** Stepping on the key paid +10 every time and the door paid +5
   every time, so "collect the key" tasks rewarded walking back and forth. Now the key
   is collected once per episode and the door pays nothing.
3. **Double Q-learning replay updated the wrong table.** In the B branch, replayed
   updates wrote to `Q_A`. The non-double branch read a `Q_B` that didn't exist.
4. **The "prediction gain" signals weren't gains.** The *before* evaluation was
   commented out, so the signal was the score after training minus that task's
   all-time average, and `PG` and `SPG` were the same code.
5. **EXP3 / EXP3.S overflowed** on long runs, because multiplicative weights were never
   normalised. The "pick every unvisited arm first" shortcut chose an arm with
   probability 1 but importance-weighted its reward by the policy's probability.
6. **The reward normaliser re-sorted the entire history** every step: quadratic time,
   and slow to adapt.
7. **The TSCL script didn't run.** It referenced deleted teacher classes, defaulted to
   a policy that wasn't among its choices, and hard-coded the `MPG` signal. Its window
   teacher never updated `chosen_action`, so every reward went to task 0. `UCB.reset`
   referenced an undefined name.
8. **No seeding anywhere.** Not NumPy, TensorFlow or the environments.

## Methodology changes

1. **Every evaluation is charged to the budget.** Signals that need extra evaluations
   (`self`, `target`, `mean`) pay for them in the same unit as training. The thesis
   code ran an uncounted greedy episode after every training episode, which hides the
   main cost of `mean`/`target`-style signals. On the gridworld, an unsuccessful
   evaluation episode runs the full 200 steps, so evaluation can use most of the budget
   (see results).
2. **A free signal.** `train` measures progress on the training rollouts the student
   has already done. It's noisier and measured under the exploration policy, but it
   costs nothing. For every signal, a task's first observation only sets its baseline
   and earns no reward. An untrained student already scores well on easy tasks, so
   measuring against 0 would give them a large, fake first reward.
3. **Teachers are compared on a fixed protocol, not on their own signal.** Every
   `eval_every` units, *all* tasks are evaluated with `n_eval` episodes from a
   separate random stream, which is fresh for each budget-grid point, so every teacher
   sees the same evaluation noise at the same point. This doesn't touch training randomness and isn't charged.
   Teachers are ranked on **target-task** score (and mean over tasks). The thesis plots
   accumulated the signal-evaluation reward of whatever task the teacher chose, which
   rewards choosing easy tasks.
4. **Many seeds and paired statistics.** For a given seed every teacher starts from the
   same student initialisation and random streams. Results are given as
   * target AUC (mean score over the budget), final score, and budget to reach a
     threshold, each with a 95% bootstrap CI;
   * paired difference to `uniform` with a bootstrap CI, a Wilcoxon signed-rank test,
     and Holm correction across teachers.
5. **The right baselines.** `fixed` (no curriculum) and `uniform` (curriculum without
   a teacher) are always included. A teacher that can't beat uniform sampling at equal
   cost isn't adding anything.
6. **A synthetic student for calibration.** Teachers can be checked in seconds on known
   dynamics, including unlearnable distractor tasks that a teacher following raw noise
   would chase, before committing GPU time to a real student.

## Results

Full tables, figures, configs and commit hashes are in `docs/results/`. Raw
`runs.jsonl` files are regenerated by the commands in Quick start. ΔAUC is the paired
difference in target-task AUC against `uniform`, with 95% bootstrap CIs, and p is the
Holm-adjusted Wilcoxon p-value. `(train)` and `(self)` name the signal.

### Gridworld key-door hallway (20 seeds, budget 60k env steps)

| teacher | target AUC | ΔAUC vs uniform | Holm p |
|---|---|---|---|
| manual (train) | 0.743 [0.725, 0.758] | **+0.151** [0.112, 0.190] | 2e-5 |
| tscl-online (train) | 0.650 [0.617, 0.685] | +0.059 [0.017, 0.098] | 0.07 |
| alp (train) | 0.613 [0.580, 0.647] | +0.021 [−0.022, 0.064] | 0.78 |
| uniform | 0.592 [0.558, 0.625] | – | – |
| exp3s (train) | 0.589 [0.549, 0.627] | −0.003 [−0.034, 0.031] | 0.78 |
| exp3 (train) | 0.536 [0.470, 0.594] | −0.056 [−0.113, −0.003] | 0.46 |
| manual (self) | 0.347 [0.300, 0.392] | −0.245 | 2e-5 |
| alp / exp3 / tscl-sampling (self) | ≤ 0.06 | ≤ −0.53 | 2e-5 |
| exp3 (target), exp3 (mean) | ≈ 0 | −0.59 | 2e-5 |
| target-only | 0.000 | −0.59 | 2e-5 |

### Synthetic prerequisite chain with 4 distractor tasks (30 seeds)

| teacher | target AUC | ΔAUC vs uniform | Holm p |
|---|---|---|---|
| alp (self) | 0.751 [0.738, 0.765] | **+0.300** [0.284, 0.318] | 2e-8 |
| tscl-sampling (train) | 0.748 [0.734, 0.762] | +0.297 [0.281, 0.313] | 2e-8 |
| alp (train) | 0.746 [0.728, 0.763] | +0.295 [0.275, 0.316] | 2e-8 |
| tscl-online (train) | 0.628 [0.606, 0.650] | +0.177 | 2e-8 |
| exp3s (train) | 0.564 [0.553, 0.577] | +0.113 | 2e-8 |
| uniform | 0.451 [0.444, 0.458] | – | – |
| exp3 (train) | 0.301 [0.242, 0.358] | −0.150 | 3e-5 |
| manual (train) | 0.131 [0.087, 0.180] | −0.320 | 2e-8 |
| exp3 (target) / exp3 (mean) | 0.119 / 0.000 | −0.33 / −0.45 | 2e-8 |

### What this says about the thesis' methodology

1. **The cost of measuring progress decides most comparisons.** With every evaluation
   charged, each teacher that buys a fresh evaluation after every training episode
   (`self`, `target`, `mean`) loses to uniform sampling on the gridworld, by a wide
   margin. The thesis' target- and mean-gain signals are the worst of all, because
   unsuccessful evaluation episodes run to the 200-step limit. The thesis code didn't
   charge these episodes, so this cost was invisible.
2. **Free progress signals fix most of it.** Moved to the `train` signal, the same
   teachers recover to around uniform or better. On the synthetic chain, ALP is about
   as good on the free signal as on the paid one.
3. **EXP3 is a poor teacher here.** It beats uniform on neither domain. On the
   synthetic chain it chases the distractor tasks, whose normalised noise looks like
   progress. EXP3.S, Thompson-style sampling and ALP all do better, because they
   track recent rather than cumulative evidence.
4. **No teacher wins everywhere.** On the short gridworld curriculum, a hand-ordered
   curriculum beats every automatic teacher. On the forgetting-prone synthetic chain,
   the same manual curriculum collapses, because it never revisits prerequisites. ALP
   (free signal) is the only teacher that is never significantly worse than uniform on
   either domain, so it is the default I'd recommend.
5. **Baselines matter.** Target-only training never solves either target task in
   budget, so the tasks do need a curriculum. Uniform sampling over the task set is
   the bar a teacher has to clear, and most of the thesis' teacher/signal combinations
   don't clear it once costs are counted.

The addition domain is implemented and tested, and a 1-seed, 3·10⁷-example run
confirms the pipeline on GPU: curricula learn the 1–3-digit tasks while target-only
learns nothing. The full `configs/addition.yaml` (10 seeds) needs several GPU-hours
and has not been run yet.

## Tests

`pytest` covers:

* gridworld dynamics: walls, door/key semantics, no reward farming, slip probabilities
  matching the model, BFS distances, task validity;
* Q-learning converging to value iteration on a small slippery corridor, and an optimal
  policy scoring 1.0 after normalisation;
* every teacher producing valid distributions;
* EXP3 finding the best arm and not overflowing under extreme rewards;
* EXP3.S tracking a switching arm better than EXP3;
* the manual curriculum advancing and mixing;
* regression tests for the TSCL credit-assignment bug;
* ALP detecting both progress and forgetting;
* bit-for-bit reproducibility;
* budget charging per signal, and protocol evaluation not perturbing training;
* first observations setting a baseline rather than earning a reward, metrics ignoring
  points past the budget, shared protocol noise across teachers, and the Holm family;
* a pipeline sanity check: on a prerequisite chain, target-only training learns nothing
  and ALP beats uniform;
* the statistics helpers;
* addition-data correctness and a small LSTM learning one-digit addition;
* the CLI end to end.
