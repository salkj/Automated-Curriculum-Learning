"""Summaries over seeds, with uncertainty, and paired tests against a baseline teacher.

Per run, on the **target task** under the evaluation protocol:

* ``auc``   - mean score over the budget (area under the learning curve / budget):
  rewards learning fast, not just finishing well;
* ``final`` - score at the end of the budget;
* ``budget_to_threshold`` - budget spent until the score first reaches ``threshold``
  (``inf`` if never; reported as a median, and as the fraction of seeds that got there).

Per teacher: mean and percentile-bootstrap 95% CI over seeds. Versus the baseline:
mean paired difference (same seed), its bootstrap CI, a Wilcoxon signed-rank p-value,
and Holm-adjusted p-values across all teachers compared.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def load_runs(path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_metrics(run: dict, budget: float, threshold: float, key: str = "target") -> dict:
    b = np.array([c["budget"] for c in run["curve"]])
    y = np.array([c[key] for c in run["curve"]])
    grid = np.linspace(0.0, budget, 201)
    # score is piecewise constant between evaluations (last observation carried forward);
    # the last log may overshoot the budget by one step, so nothing past it is used
    idx = np.clip(np.searchsorted(b, grid, side="right") - 1, 0, len(y) - 1)
    yg = y[idx]
    hit = np.flatnonzero((y >= threshold) & (b <= budget))
    return {
        "auc": float(yg.mean()),
        "final": float(yg[-1]),
        "budget_to_threshold": float(b[hit[0]]) if hit.size else float("inf"),
    }


def bootstrap_ci(x, n_boot: int = 10000, level: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if x.size == 1:
        return float(x[0]), float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, x.size), replace=True).mean(1)
    lo, hi = np.percentile(means, [50 * (1 - level), 50 * (1 + level)])
    return float(x.mean()), float(lo), float(hi)


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def summarise(
    runs: list[dict], budget: float, threshold: float = 0.8, baseline: str = "uniform", primary: str = "target"
) -> dict:
    """``primary`` ("target" or "mean") is the AUC used for the paired tests."""
    if primary not in ("target", "mean"):
        raise ValueError(f"primary must be 'target' or 'mean', not {primary!r}")
    by_teacher: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in runs:
        by_teacher[r["teacher"]][r["seed"]] = {
            "target": run_metrics(r, budget, threshold, "target"),
            "mean": run_metrics(r, budget, threshold, "mean"),
        }
    out: dict = {"threshold": threshold, "baseline": baseline, "primary": primary, "teachers": {}}
    for t, seeds in by_teacher.items():
        auc = [m["target"]["auc"] for m in seeds.values()]
        fin = [m["target"]["final"] for m in seeds.values()]
        mauc = [m["mean"]["auc"] for m in seeds.values()]
        btt = np.array([m["target"]["budget_to_threshold"] for m in seeds.values()])
        out["teachers"][t] = {
            "n_seeds": len(seeds),
            "target_auc": bootstrap_ci(auc),
            "target_final": bootstrap_ci(fin),
            "mean_auc": bootstrap_ci(mauc),
            "reached_threshold": float(np.isfinite(btt).mean()),
            "median_budget_to_threshold": float(np.median(btt)),
        }
    if baseline in by_teacher:
        base = by_teacher[baseline]
        comps, pvals = {}, []
        for t, seeds in by_teacher.items():
            if t == baseline:
                continue
            common = sorted(set(seeds) & set(base))
            if not common:
                continue
            d = np.array([seeds[s][primary]["auc"] - base[s][primary]["auc"] for s in common])
            if not np.any(d != 0):
                p = 1.0  # no evidence of a difference, but still a comparison in the family
            elif len(d) < 6:
                # the exact two-sided signed-rank p cannot go below 2/2^n >= 0.0625 for n <= 5
                p = float("nan")
            else:
                p = float(stats.wilcoxon(d).pvalue)
            comps[t] = {"n_pairs": len(common), "auc_diff": bootstrap_ci(d), "p": p}
            pvals.append((t, p))
        finite = [(t, p) for t, p in pvals if np.isfinite(p)]
        if len(finite) == len(pvals):
            for (t, _), padj in zip(finite, holm([p for _, p in finite]), strict=True):
                comps[t]["p_holm"] = padj
        else:
            out["note"] = "fewer than 6 paired seeds: Wilcoxon cannot reach p < 0.05; use the bootstrap CIs"
        out["vs_baseline"] = comps
    return out


def to_markdown(summary: dict) -> str:
    f = lambda c: f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]"  # noqa: E731
    lines = [
        f"Target-task metrics, mean [95% bootstrap CI] over seeds; threshold = {summary['threshold']}.",
        "",
        "| teacher | seeds | target AUC | target final | mean-over-tasks AUC | reached thr. | median budget to thr. |",
        "|---|---|---|---|---|---|---|",
    ]
    rows = sorted(summary["teachers"].items(), key=lambda kv: -kv[1]["target_auc"][0])
    for t, m in rows:
        lines.append(
            f"| {t} | {m['n_seeds']} | {f(m['target_auc'])} | {f(m['target_final'])} | {f(m['mean_auc'])} "
            f"| {m['reached_threshold']:.0%} | {m['median_budget_to_threshold']:.3g} |"
        )
    if summary.get("note"):
        lines += ["", f"**Note:** {summary['note']}."]
    if summary.get("vs_baseline"):
        lines += [
            "",
            f"Paired difference in {summary.get('primary', 'target')} AUC vs `{summary['baseline']}` (same seeds):",
            "",
            "| teacher | pairs | ΔAUC | Wilcoxon p | Holm p |",
            "|---|---|---|---|---|",
        ]
        for t, c in sorted(summary["vs_baseline"].items(), key=lambda kv: -kv[1]["auc_diff"][0]):
            lines.append(
                f"| {t} | {c['n_pairs']} | {f(c['auc_diff'])} | {c['p']:.3g} | {c.get('p_holm', float('nan')):.3g} |"
            )
    return "\n".join(lines)


def plot(runs: list[dict], budget: float, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_teacher = defaultdict(list)
    for r in runs:
        by_teacher[r["teacher"]].append(r)
    grid = np.linspace(0, budget, 201)
    paths = []
    for key in ("target", "mean"):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for t, rs in sorted(by_teacher.items()):
            ys = []
            for r in rs:
                b = np.array([c["budget"] for c in r["curve"]])
                y = np.array([c[key] for c in r["curve"]])
                ys.append(y[np.clip(np.searchsorted(b, grid, side="right") - 1, 0, len(y) - 1)])
            ys = np.array(ys)
            mu = ys.mean(0)
            ax.plot(grid, mu, label=f"{t} (n={len(rs)})")
            if len(rs) > 1:
                se = ys.std(0, ddof=1) / np.sqrt(len(rs))
                ax.fill_between(grid, mu - 1.96 * se, mu + 1.96 * se, alpha=0.15)
        ax.set_xlabel("budget (training + signal evaluation)")
        ax.set_ylabel("target-task score" if key == "target" else "mean score over tasks")
        ax.legend(fontsize=7)
        fig.tight_layout()
        p = out / f"{key}_score.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)

    # task-selection heatmaps (the thesis' main qualitative figure), averaged over seeds
    n = len(by_teacher)
    fig, axes = plt.subplots(n, 1, figsize=(7.5, 1.6 * n + 0.5), squeeze=False)
    for ax, (t, rs) in zip(axes[:, 0], sorted(by_teacher.items()), strict=True):
        mats = []
        for r in rs:
            b = np.array([c["budget"] for c in r["curve"]])
            cnt = np.array([c["counts"] for c in r["curve"]], dtype=float)
            frac = np.diff(cnt, axis=0, prepend=cnt[:1])
            frac /= np.maximum(frac.sum(1, keepdims=True), 1)
            mats.append(frac[np.clip(np.searchsorted(b, grid, side="right") - 1, 0, len(b) - 1)].T)
        ax.imshow(np.mean(mats, 0), aspect="auto", origin="lower", extent=(0, budget, -0.5, rs[0]["n_tasks"] - 0.5))
        ax.set_ylabel("task")
        ax.set_title(t, fontsize=8)
    axes[-1, 0].set_xlabel("budget")
    fig.tight_layout()
    p = out / "task_selection.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)
    return paths
