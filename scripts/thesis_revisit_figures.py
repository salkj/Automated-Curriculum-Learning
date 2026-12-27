"""Figures for the thesis' revisit chapter.

Usage: python scripts/thesis_revisit_figures.py RESULTS_DIR OUT_DIR

For each experiment directory: mean score curve (the config's primary metric) per teacher with a 95% bootstrap
band over seeds (on a common budget grid, last observation carried forward), and a
horizontal bar chart of that metric's AUC with 95% CIs.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from acl.analysis import bootstrap_ci, run_metrics  # noqa: E402

# experiments whose figures show the mean over tasks (the target is rarely reached)
MEAN_KEY = {"hallway_tabular_thesis", "hallway_tabular_fixed", "spiral_tabular_fixed", "spiral_deep_fixed"}
STEPS = ("lockkey", "hallway", "spiral", "oneshot")

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#7f7f7f", "#17becf", "#bcbd22"]


def curves(runs, budget, key="target", n=101):
    grid = np.linspace(0, budget, n)
    ys = []
    for r in runs:
        b = np.array([c["budget"] for c in r["curve"]])
        y = np.array([c[key] for c in r["curve"]])
        idx = np.clip(np.searchsorted(b, grid, side="right") - 1, 0, len(y) - 1)
        ys.append(y[idx])
    return grid, np.array(ys)


def band(ys, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ys), size=(n_boot, len(ys)))
    means = ys[idx].mean(1)
    return ys.mean(0), np.percentile(means, 2.5, axis=0), np.percentile(means, 97.5, axis=0)


def main(root, out, only=None):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for d in sorted(p for p in root.iterdir() if (p / "runs.jsonl").exists()):
        if only and d.name not in only:
            continue
        cfg = json.loads((d / "meta.json").read_text())["config"]
        budget = float(cfg["budget"])
        runs = defaultdict(list)
        for line in (d / "runs.jsonl").open():
            r = json.loads(line)
            runs[r["teacher"]].append(r)
        teachers = list(runs)
        key = "mean" if d.name in MEAN_KEY else cfg.get("primary", "target")
        aucs = {t: [run_metrics(r, budget, 0.8, key=key)["auc"] for r in runs[t]] for t in teachers}
        stats = {t: bootstrap_ci(np.array(v)) for t, v in aucs.items()}
        # curves: the (at most) 10 teachers with the highest AUC, always including uniform, in config order
        top = set(sorted(teachers, key=lambda t: -stats[t][0])[:10])
        if "uniform" in runs and "uniform" not in top:
            top.remove(min(top, key=lambda t: stats[t][0]))
            top.add("uniform")
        fig, ax = plt.subplots(figsize=(9.5, 4.5))
        for i, t in enumerate(t for t in teachers if t in top):
            g, ys = curves(runs[t], budget, key=key)
            m, lo, hi = band(ys)
            ax.plot(g, m, color=PALETTE[i % 10], label=t, lw=1.6)
            ax.fill_between(g, lo, hi, color=PALETTE[i % 10], alpha=0.15, lw=0)
        if any(k in d.name for k in STEPS):
            ax.set_xlabel("budget (environment steps)")
        elif d.name.startswith("pattern"):
            ax.set_xlabel("budget (training sequences)")
        else:
            ax.set_xlabel("budget (training examples)")
        ax.set_ylabel("target score" if key == "target" else "mean score over tasks")
        ax.set_ylim(-0.52 if d.name.startswith("pattern") else -0.02, 1.02)
        ax.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / f"{d.name}_curves.png", dpi=160)
        plt.close(fig)
        # AUC bars
        order = sorted(teachers, key=lambda t: stats[t][0])
        fig, ax = plt.subplots(figsize=(7.5, 0.35 * len(order) + 1.0))
        y = np.arange(len(order))
        m = np.array([stats[t][0] for t in order])
        lo = np.array([stats[t][1] for t in order])
        hi = np.array([stats[t][2] for t in order])
        ax.barh(y, m, xerr=[m - lo, hi - m], color="#4a7ab8", ecolor="#333333", capsize=2, height=0.6)
        ax.set_yticks(y, order, fontsize=8)
        ax.set_xlabel(f"{'target' if key == 'target' else 'mean-over-tasks'} AUC (mean, 95% bootstrap CI)")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / f"{d.name}_auc.png", dpi=160)
        plt.close(fig)
        print("wrote", d.name)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], set(sys.argv[3:]) or None)
