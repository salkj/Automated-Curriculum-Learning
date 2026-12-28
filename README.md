# Automated Curriculum Learning

A *teacher* decides which task a learning *student* practises next, using the
student's learning progress. This repository has bandit and learning-progress teachers,
three students, and a seeded experiment runner that compares teachers at equal cost
with proper statistics.

It started as the code for my MSc thesis (Computational Statistics and Machine
Learning, UCL, 2018). The original notebooks, HTML exports and TSCL scripts are in the
git history at `c7efdd6`. This version replaces them with a tested package, fixes bugs
that affected the thesis results, and changes the evaluation methodology (both
described below). A revised edition of the thesis, with an audit of the 2018 code and
the new experiments below, is in
[salkj/msc_ucl_thesis](https://github.com/salkj/msc_ucl_thesis)
(`Salkey-MSc-thesis-revised-2026.pdf`; the submitted 2018 PDF is kept unchanged).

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
| `lockkey` | tabular Q-learning, or a DQN on the 3x3 view (`student.kind: dqn`) | the thesis' lock-and-key goals (key, two distractors, door-enclosed goal), target "key then door" | environment steps |
| `thesis_grids` | tabular Q-learning on the position, or a DQN on the 3x3 view | the thesis' long hallway (7 goals, column or cell goals) and spiral (10 goals) | environment steps |
| `pattern` | PyTorch LSTM next-symbol predictor | the thesis' Dirichlet pattern task: 10 identical time slices (`slices`) or 5 sequence lengths (`lengths`) | training sequences |

`lockkey` and `thesis_grids` take `env.rules: thesis` (the 2018 rewards: shaping paid every
step, walls -1, the 2018 distance computation and key mechanics) or `fixed` (goal value
at the goal only). The deep students (`acl/nets.py`, a NumPy MLP trained with RMSProp)
follow the 2018 networks; `obs_scale`, `reward_scale` and `target_sync` (a target network)
are off by default, as in 2018.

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
| `reinforce` | gradient-bandit REINFORCE with a baseline |
| `contextual` | one copy of a base teacher per context (e.g. "student holds the key"), or a fixed teacher per context (`bases`, the lock-and-key oracle) |
| `dqn` | the thesis' "Hyper DQN" / "Neural-Sarsa" teacher (`alg: dqn` or `alg: sarsa`): Q-learning over tasks, state = the last 5 rewards of every task |

A teacher spec may include `pretrain: {student: ..., budget: ...}` (one-shot teaching): the
teacher first learns with a different student, on its own streams and uncounted budget,
and is then frozen.

**Learning-progress signals** (the `signal:` key on any teacher):

| signal | progress measured on | extra cost |
|---|---|---|
| `train` | the training episodes or batches just run (**new**) | none |
| `self` | a fresh evaluation of the task just trained | `n_signal_eval` episodes |
| `target` | a fresh evaluation of the target task | `n_signal_eval` episodes |
| `mean` | fresh evaluations of every task | `n_tasks × n_signal_eval` |

## Defects in the 2018 code

An audit in December 2026 traced every thesis figure to the code that produced it, by
matching images against the outputs saved in the old notebooks and HTML exports in all
50 pre-2026 commits (106 of 158 byte-identical, the other 52 pixel-identical after
re-stacking). The thesis was revised to match: see the revised thesis in
[salkj/msc_ucl_thesis](https://github.com/salkj/msc_ucl_thesis), chapter "Revisiting the
Experiments (2026)", which has the full table. In short:

**In the code that produced the thesis figures** (`Experiments_Reward_Shaping/`, an older
long-hallway version, a spiral HTML export, the Dirichlet notebooks and
`TSCL_Salkey/addition`):

1. **Long hallway: the student never learned from reaching a goal.** The episode
   returned before the update for the goal transition. The shaping distances came from a
   depth-first search, not shortest paths; on the start side of every goal they *grow*
   towards the goal.
2. **Positive shaping `R e^{-d}` paid on every step makes hovering next to a goal worth
   more than reaching it**, and with the key held the door's +5 per entry beats the goal
   even without shaping. Negative shaping makes bumping into a wall optimal.
   `acl.domains.lockkey` reproduces this exactly (`LockKey.optimal_reaches_goal`).
3. **Cumulative-reward plots measured task choice.** Rewards came from the evaluation
   episode on the task the teacher chose, and goal values ranged from 1 to 100.
4. **The teacher reward was |slope| of the last 5 raw returns**, not a before/after gain.
   It scales with the goal value and is positive without learning. EXP3 got it unscaled
   with unnormalised weights and overflowed (NaN) in 5 of the 6 tabular lock-and-key runs.
5. **Lock-and-key "MPG" always evaluated the key task** (it sampled from a one-element
   list). The key persisted across episodes until the door goal; neither the student nor
   the teacher observed it; evaluation episodes picked it up and used it up.
6. **Decimal arithmetic** (`TSCL_Salkey/addition`, which *did* produce that thesis
   section): the MPG reward, a mean slope over all nine tasks, barely depends on the task
   trained, so the teachers' choices stayed near uniform; the "manual curriculum"
   baseline was uniform sampling (a real manual-curriculum run was logged, not plotted,
   and beat every plotted run); uniform's curves were smoothed over 10 points and the
   teachers' over 50; one run per method, of different lengths.
7. **Dirichlet task:** the ten tasks are time slices of one distribution, and the
   "validation accuracy" compared predictions with the inputs on training data.
8. **Tabular double Q-learning** replayed buffer B into `Q_A`.
9. **1 to 5 repetitions** where the thesis says 10; no seeding; uncharged evaluations.
10. **Deep lock and key and spiral:** the student's ε decayed under the learned teachers
    but not under Random, whose student was a separate implementation with a different
    replay count; replay buffers were cleared after every teacher step.

**Only in the other legacy code** (`Experiments_No_Reward_Shaping/`, and paths of the
TSCL script the thesis didn't use):

- The key paid +10 on every visit and the door +5 on every entry; the inventory was
  cleared only when an episode's reward was exactly 100.
- The "prediction gain" was the score after training minus that task's running average
  (the *before* evaluation was commented out), so `PG` and `SPG` were the same code.
- The TSCL script crashes on its defaults (deleted teacher classes, a default policy not
  among its choices, `UCB.reset` using an undefined name) and its window teacher never
  updates `chosen_action`. None of this affected the thesis runs: they used
  `--teacher window --policy exp3|reinforce` with the hard-coded MPG signal, under which
  `chosen_action` is unused.

This package fixes all of the above. The reward normaliser also no longer re-sorts the
whole history every step, and EXP3 / EXP3.S keep log-weights and rescale rewards.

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

### Revisiting the thesis experiments (`configs/thesis_revisit/`)

`LockKey` reproduces the thesis' lock-and-key map, goals, goal values (key 10,
distractors 1, door goal 100), discount, 234-step episodes and key mechanics. The
target is the thesis' objective: key task, then door task, from the start without the
key (score = product of the two scores).

All lock-and-key numbers below (30 seeds) come from commit `add2c7f` with a clean tree.

* **Thesis reward rules.** Value iteration shows that the optimal policy under the
  thesis' positive shaping `R·e^{-d}` hovers next to each goal instead of reaching
  it; negative shaping makes bumping a wall optimal; without shaping the `+5` door
  reward makes walking along the door cells better than the door goal. Trained for
  10⁶ steps, no teacher (oracle included) produced a student that reaches the key,
  the door goal or the target under either shaping (final scores 0.00). Without
  shaping the door goal and target are never reached and the key only in a few seeds
  (final key score 0.13 for the thesis' EXP3, 0.03 uniform, 0.00 oracle).
  Letting the student observe the key (`lockkey_thesis_rewards_none_key_observed.yaml`)
  raises the final key score to 0.96 (oracle) / 0.56 (uniform) / 0.46 (EXP3), but
  the target is never reached and the door goal almost never (final door score ≤ 0.01
  on average; above zero in 4 of 30 seeds under uniform and under EXP3, none under
  the oracle): the unobserved key was the main obstacle for the key task, and the `+5`
  door reward (which makes finishing the door task suboptimal) the likely one for the
  door task.
* **Why the thesis' teachers liked the key task.** Under the thesis rules, raw-reward
  EXP3 puts 70% of its choices on the key task and raw REINFORCE 82%, while the
  student never learns to reach any goal. With all goal values equal this falls to 55–58% (still
  about twice uniform, so goal values are only part of it); with rescaled rewards
  EXP3 stays near uniform (29–30%). Not evidence of learning progress.
* **Fixed rules, one Q-table for all goals** (`lockkey_teachers.yaml`, 15 teachers,
  budget 10⁶ steps):

  | teacher | target AUC | ΔAUC vs uniform | Holm p |
  |---|---|---|---|
  | oracle (key if no key, else door) | 0.970 [0.965, 0.973] | **+0.945** | 2e-5 |
  | ctx alp (train) | 0.110 [0.059, 0.168] | +0.085 [0.034, 0.143] | 0.16 |
  | manual key→door (self) | 0.059 [0.042, 0.077] | **+0.034** [0.014, 0.054] | 0.04 |
  | exp3, ctx tscl-sampling, tscl-sampling (self) | 0.029–0.033 | ≤ +0.008 | 1 |
  | uniform | 0.025 [0.013, 0.039] | – | – |
  | other learned teachers (incl. exp3 as in thesis, 0.017) | 0.010–0.020 | −0.014 to −0.005 | ≥ 0.57 |
  | target-only (door) | 0.007 | −0.018 | 1 |

  Sequencing matters enormously, but no learned teacher finds it: none differs from
  uniform after Holm correction. The contextual ALP teacher (one copy per "holds the
  key") is the closest and the only one that picks the door task much more often
  with the key than without (42% vs 3% of its choices, pooled over seeds). The hand-written key→door curriculum is significantly better than uniform but
  far below the oracle.
* **Task in the state** (`lockkey_task_in_state.yaml`): when the student observes
  which task it is on, uniform sampling (0.941) comes close to the oracle (0.970;
  +0.029, Holm p = 0.01) and none of the six learned teachers run there differs from
  uniform (ΔAUC between −0.015 and +0.012, all Holm p ≥ 0.25). The curriculum mattered mainly because the
  four goals shared, and overwrote, one value table.
* **Decimal arithmetic** (`addition.yaml`, 6 seeds, 5·10⁷ examples, run from
  `b3534a7`; the later fix changes behaviour only for contextual teachers and the
  lock-and-key student): no teacher gets beyond 5
  digits, so teachers are compared on mean accuracy over the nine tasks. ALP (AUC
  0.148) and the manual "combined" curriculum (0.123) beat uniform (0.057) in all 6
  seeds, the thesis' EXP3 (0.046, near-uniform choices) loses in all 6; with 6 pairs
  the smallest Holm-corrected p is 0.094, so none is significant.

The remaining thesis experiments were rerun with the code of commit `8ac79a7` (configs
`hallway_*`, `spiral_*`, `lockkey_deep_*`, `oneshot_hallway_fixed`, `pattern_*`; 10 to 30
seeds). Most runs were made from the working tree just before that commit; three
configurations (one seed each, 29 runs) were re-run from a clean checkout and matched to
the last digit. `lockkey_deep_thesis` and `spiral_tabular_fixed` were run on `8ac79a7`
with uncommitted edits to their two config files only (shorter budgets, fewer seeds and
teachers), committed in the next commit. That commit's other changes are documentation,
the summary script, and a cap in the pattern sampler that matters only if rounding leaves
the cumulative probability below a uniform draw (expected far less than once in all the
pattern runs). AUCs are over the budget, with every signal evaluation charged;
`scripts/thesis_revisit_summary.py` also compares at equal *training* budget.

* **The 2018 reward rules again leave little to teach.** Value iteration shows that the
  2018 shaping makes hovering optimal in the deep long hallway and the spiral, but not
  in the tabular long hallway, where the depth-first distances (which *grow* towards
  each goal on the start side) leave almost no shaping on the approach. Even there, no
  teacher produced a tabular student that reliably reaches the farthest goal (REINFORCE
  ends with it in 2 of 30 seeds, uniform in none; not significant); REINFORCE as in 2018
  concentrated on the nearest goals and raised the mean score over goals
  (REINFORCE +0.154 mean-over-goals AUC, Holm p = 0.001). No deep student under 2018
  rules learnt any goal reliably.
* **Long hallway, fixed rules.** Tabular, one Q-table: no teacher reaches the far goal
  significantly more often than uniform (target-only and the manual curriculum end with
  it reached in 2 of 30 seeds, uniform in none); ALP and TSCL online raise the mean over goals (+0.114, +0.099, Holm
  p ≤ 3.1e-6) by staying on the two nearest. With the task in the state, uniform is best
  on the mean over goals. Deep student: through a 3x3 window the corridor looks the
  same everywhere, so one policy ("go right") serves every goal; uniform is best (target
  AUC 0.835), every teacher is lower (eight of ten learned teachers significantly), and
  at equal training budget (the first 37% of the budget) no learned teacher differs
  significantly. Signal teachers spend about half their budget evaluating, but that is
  not the whole deficit: ALP, whose signal is free, is also lower.
* **Spiral.** No teacher produced a student (deep, 3x3 view) that reaches the innermost
  goal under either rules. Under fixed rules TSCL online raises the mean over goals a
  little (+0.029, Holm p = 0.012), by staying on the three nearest goals. A tabular
  student (not a 2018 experiment) reached the innermost goal only under the manual
  near-to-far curriculum, in 3 of 10 seeds; ALP, TSCL online and the 2018 EXP3 stay on
  the nearest goals and lower the mean over goals (−0.041 to −0.056, Holm p ≤ 0.041).
* **Deep lock and key.** The 2018 3x3-view DQN student learns no task in 10⁶ steps
  under fixed rules, even with the oracle: most of the open room looks identical
  through the window. Under 2018 rules (2·10⁵ steps, the four 2018 teachers) no student
  reaches the door goal in any evaluation either.
* **One-shot teaching** (deep long hallway): a Hyper-DQN teacher pretrained with one
  student and frozen teaches a different student (one more hidden layer) *worse* than
  uniform (−0.20 to −0.26 target AUC, Holm p ≤ 4.1e-4), and no better than a Hyper-DQN
  teacher learning online with it. Every teacher is below uniform in that domain, so it
  cannot show positive transfer.
* **Pattern recognition.** The ten 2018 tasks are identical: every teacher whose signal
  is free trains exactly the same network. With tasks of different block lengths
  (2–32), training only on the target is best (target AUC 0.898 vs 0.578 uniform); the
  2018 teachers beat uniform only by drifting towards the target. (The budget counts
  sequences, and a target sequence is the longest; that is not separated from the order.)

**What the 2026 reruns could not get to work.** These are failures of the revised
approach itself (corrected code, fixed reward rules as well as the 2018 ones, the fair
protocol, larger budgets than 2018 where its budget is known), **not just of the 2018 code**. In several
experiments no student learnt the target under any teacher, uniform sampling included,
so they say nothing either way about curricula: the tabular long hallway and the spiral (no student reliably reaches the
farthest goal), the deep long hallway under 2018 rules, deep lock and key (nothing learnt
under either rules), and decimal arithmetic beyond 5 digits. In others there was nothing
to find: the deep hallway student under fixed rules uses one policy for every goal, the
2018 pattern tasks are identical, and the one-shot domain has no teacher above uniform.
Tabular lock and key is the only experiment where the target is learnable and the order
matters (the oracle reaches 1.00); no learned teacher found that order.

`python scripts/thesis_revisit_tables.py RESULTS_DIR` prints choice shares, final
per-task scores and choice probabilities given the key state; `scripts/thesis_revisit_figures.py` draws the curves and AUC bars used
in the revised thesis.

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
6. **Whether a curriculum can help depends on the student.** In the lock-and-key
   domain the right sequence is worth a lot to a student whose tasks interfere, and
   little once they don't. A teacher should be judged against both uniform sampling
   and, where one exists, a known good sequence: here the learned teachers come
   nowhere near the oracle.

The addition domain is implemented and tested. The thesis-style run
(`configs/thesis_revisit/addition.yaml`, 6 seeds) is summarised above; the full
`configs/addition.yaml` (10 seeds, all teachers) needs several GPU-hours and has not
been run yet.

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
* the long-hallway and spiral maps, goals and horizons of the 2018 code, the ported
  depth-first distances, and which 2018 reward rules make the optimal policy reach
  its goals;
* the NumPy MLP's gradient against finite differences and its RMSProp step, the DQN
  (learning a two-state chain, target-network syncing), the 2018 3x3 views, the
  Hyper-DQN teacher learning to pick a rewarding task, and one-shot teaching (frozen
  teacher, reproducible, pretraining not charged);
* the pattern task's block structure and its Bayes-optimal cross-entropy;
* the CLI end to end.
