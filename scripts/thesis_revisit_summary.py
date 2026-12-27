"""Summary tables for the thesis-revisit reruns (long hallway, spiral, deep lock and key,
one-shot, pattern recognition).

Usage: python scripts/thesis_revisit_summary.py RESULTS_DIR [EXPERIMENT ...]

For each experiment directory prints, per teacher: target AUC and mean-over-tasks AUC
(mean and 95% bootstrap CI over seeds), the paired difference of each to uniform sampling
with Wilcoxon p (Holm-corrected across teachers), the mean final score of every task and
the share of choices on every task. A second table repeats the AUC comparison against
*training* budget (signal evaluations not counted) up to the smallest training budget any
run reached, which separates what a teacher chose from what its signal cost. Writes the
same as ``summary_tables.md`` and LaTeX rows as ``summary_rows.tex`` in the experiment
directory.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from acl.analysis import bootstrap_ci, holm, load_runs, run_metrics


def paired(a: dict, b: dict) -> tuple[list[float], float]:
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds])
    ci = bootstrap_ci(d)
    p = 1.0 if np.all(d == 0) else float(wilcoxon(d).pvalue)
    return [ci[0], ci[1], ci[2]], p


def by_training_budget(runs: list[dict]) -> tuple[list[dict], float]:
    """The runs with the x axis replaced by training budget, and the common cap."""
    out = []
    for r in runs:
        curve = [{**c, "budget": c["train_budget"]} for c in r["curve"]]
        out.append({**r, "curve": curve})
    cap = min(r["curve"][-1]["budget"] for r in out)
    return out, float(cap)


def summarise(d: Path, baseline: str = "uniform", train_x: bool = False) -> str:
    meta = json.loads((d / "meta.json").read_text())
    budget = float(meta["config"]["budget"])
    thr = float(meta["config"].get("threshold", 0.8))
    runs = load_runs(d / "runs.jsonl")
    if train_x:
        runs, budget = by_training_budget(runs)
    by = defaultdict(list)
    for r in runs:
        by[r["teacher"]].append(r)

    def last(r):
        """The final log; for the training-budget table, the last log within the cap.

        A run's final log can lie a few steps past the nominal budget (an episode is not cut),
        so the budget table takes it as is rather than filtering by the budget.
        """
        if not train_x:
            return r["curve"][-1]
        ok = [c for c in r["curve"] if c["budget"] <= budget]
        return ok[-1] if ok else r["curve"][0]

    rows = {}
    for t, rs in by.items():
        tgt = {r["seed"]: run_metrics(r, budget, thr, "target")["auc"] for r in rs}
        mean = {r["seed"]: run_metrics(r, budget, thr, "mean")["auc"] for r in rs}
        final = np.mean([last(r)["scores"] for r in rs], axis=0)
        counts = np.sum([last(r)["counts"] for r in rs], axis=0).astype(float)
        rows[t] = {
            "n": len(rs),
            "tgt": tgt,
            "mean": mean,
            "final": final,
            "share": counts / max(counts.sum(), 1.0),
            "tgt_final": float(np.mean([last(r)["target"] for r in rs])),
        }
    others = [t for t in rows if t != baseline]
    for key in ("tgt", "mean"):
        res = [paired(rows[t][key], rows[baseline][key]) for t in others]
        ph = holm([p for _, p in res])
        for t, (ci, p), q in zip(others, res, ph, strict=True):
            rows[t][key + "_diff"], rows[t][key + "_p"], rows[t][key + "_holm"] = ci, p, q
    order = sorted(
        rows, key=lambda t: (-np.mean(list(rows[t]["tgt"].values())), -np.mean(list(rows[t]["mean"].values())))
    )

    def ci(x):
        m, lo, hi = bootstrap_ci(list(x.values()))
        return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"

    def diff(t, key):
        if t == baseline:
            return "--", "--"
        m, lo, hi = rows[t][key + "_diff"]
        return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", f"{rows[t][key + '_holm']:.2g}"

    x = "training budget" if train_x else "budget"
    out = [f"## {d.name} ({x} {budget:g}, target = task {runs[0]['target_index']})", ""]
    cols = ["teacher", "seeds", "target AUC", "target final", "dAUC target (Holm p)", "mean AUC"]
    cols += ["dAUC mean (Holm p)", "final by task", "choice share"]
    out.append("| " + " | ".join(cols) + " |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    tex = []
    for t in order:
        r = rows[t]
        dt, pt = diff(t, "tgt")
        dm, pm = diff(t, "mean")
        fin = " ".join(f"{x:.2f}" for x in r["final"])
        sh = " ".join(f"{x:.2f}" for x in r["share"])
        cells = [t, r["n"], ci(r["tgt"]), f"{r['tgt_final']:.2f}", f"{dt} ({pt})", ci(r["mean"])]
        cells += [f"{dm} ({pm})", fin, sh]
        out.append("| " + " | ".join(str(c) for c in cells) + " |")
        tex.append(f"{t} & {ci(r['tgt'])} & {r['tgt_final']:.2f} & {ci(r['mean'])} & {dm} & {pm} \\\\")
    return "\n".join(out) + "\n", "\n".join(tex) + "\n"


def main(root, only=None):
    root = Path(root)
    for d in sorted(p for p in root.iterdir() if (p / "runs.jsonl").exists() and (p / "meta.json").exists()):
        if only and d.name not in only:
            continue
        md, tex = summarise(d)
        md2, tex2 = summarise(d, train_x=True)
        (d / "summary_tables.md").write_text(md + "\n" + md2)
        (d / "summary_rows.tex").write_text(tex + "\n% by training budget\n" + tex2)
        print(md + "\n" + md2)


def thesis_label(t: str) -> str:
    """Configuration label -> the wording used in the thesis."""
    rep = [
        (" as in thesis (raw, window 5)", " as in 2018"),
        (" (as in thesis)", " (as in 2018)"),
        ("epsilon 0", "$\\epsilon = 0$"),
        (", as in thesis", " as in 2018"),
        (" as in thesis", " as in 2018"),
        ("(raw, window 5)", "(raw, window 5)"),
        ("hyper-dqn", "Hyper-DQN"),
        ("neural-sarsa", "Neural-Sarsa"),
        ("tscl-online", "TSCL online"),
        ("tscl-sampling", "TSCL sampling"),
        ("exp3", "EXP3"),
        ("reinforce", "REINFORCE"),
        ("alp ", "ALP "),
        ("(self)", "(SPG)"),
        ("(self, normalized)", "(SPG, rescaled)"),
        ("(target, raw, window 5)", "(TPG, raw, window 5)"),
        ("(target)", "(TPG)"),
        ("near->far", "near$\\to$far"),
        ("short->long", "short$\\to$long"),
        ("+20%", "+20\\%"),
        ("gamma", "$\\gamma$"),
    ]
    for a, b in rep:
        t = t.replace(a, b)
    return t


def latex_table(d: Path, key: str = "mean", baseline: str = "uniform") -> str:
    """A complete LaTeX tabular for one experiment: AUCs by budget, the paired difference
    on ``key`` (``tgt`` or ``mean``) by budget and by training budget, and the share of the
    budget spent training."""
    meta = json.loads((d / "meta.json").read_text())
    budget = float(meta["config"]["budget"])
    thr = float(meta["config"].get("threshold", 0.8))
    runs = load_runs(d / "runs.jsonl")
    truns, cap = by_training_budget(runs)
    stats = {}
    for name, rs, b in (("all", runs, budget), ("train", truns, cap)):
        by = defaultdict(list)
        for r in rs:
            by[r["teacher"]].append(r)
        stats[name] = {
            t: {k: {r["seed"]: run_metrics(r, b, thr, k)["auc"] for r in v} for k in ("target", "mean")}
            for t, v in by.items()
        }
    k = "target" if key == "tgt" else "mean"
    teachers = list(stats["all"])
    others = [t for t in teachers if t != baseline]
    res = {}
    for name in ("all", "train"):
        rr = [paired(stats[name][t][k], stats[name][baseline][k]) for t in others]
        ph = holm([p for _, p in rr])
        res[name] = {t: (ci, q) for t, (ci, _), q in zip(others, rr, ph, strict=True)}
    share = defaultdict(list)
    for r in runs:
        share[r["teacher"]].append(r["curve"][-1]["train_budget"] / r["curve"][-1]["budget"])
    order = sorted(teachers, key=lambda t: -np.mean(list(stats["all"][t][k].values())))

    def ci(x):
        m, lo, hi = bootstrap_ci(list(x.values()))
        return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"

    def dd(name, t):
        if t == baseline:
            return "--", "--"
        (m, lo, hi), q = res[name][t]
        qs = f"{q:.2g}" if q >= 1e-3 else f"{q:.1e}"
        return f"${m:+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$]", qs

    what = "target" if key == "tgt" else "mean"
    lines = [
        "\\begin{tabular}{|l|c|c|c|c|c|c|c|}",
        "\\hline",
        f"\\textbf{{Teacher}} & \\textbf{{Target AUC}} & \\textbf{{Mean AUC}} & \\textbf{{$\\Delta$ {what} AUC}} & "
        f"\\textbf{{Holm $p$}} & \\textbf{{$\\Delta$ at equal training}} & \\textbf{{Holm $p$}} & "
        "\\textbf{Training} \\\\",
        "\\hline",
    ]
    for t in order:
        a, pa = dd("all", t)
        b, pb = dd("train", t)
        lines.append(
            f"{thesis_label(t)} & {ci(stats['all'][t]['target'])} & {ci(stats['all'][t]['mean'])} & {a} & {pa} & "
            f"{b} & {pb} & {np.mean(share[t]):.2f} \\\\"
        )
    lines += ["\\hline", "\\end{tabular}", f"% equal-training cap: {cap:.0f} of {budget:.0f}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--latex":
        # python scripts/thesis_revisit_summary.py RESULTS_DIR --latex EXPERIMENT tgt|mean
        print(latex_table(Path(sys.argv[1]) / sys.argv[3], sys.argv[4]))
    else:
        main(sys.argv[1], sys.argv[2:] or None)
