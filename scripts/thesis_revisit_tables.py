"""Summary numbers for the thesis' revisit chapter, from runs.jsonl files.

Usage: python scripts/thesis_revisit_tables.py RESULTS_DIR

Prints, per experiment and teacher (mean [95% bootstrap CI] over seeds):
* share of teacher choices per task (key, distractors, door),
* final protocol scores per task and for the key-then-door sequence,
* for contextual runs, P(key task | no key) and P(door task | key) as per-seed means, and
  P(door task | no key) and P(door task | key) pooled over all choices of all seeds.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from acl.analysis import bootstrap_ci


def fmt(x, nd=2):
    m, lo, hi = bootstrap_ci(np.asarray(x, dtype=float))
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def load(d: Path):
    runs = defaultdict(list)
    for line in (d / "runs.jsonl").open():
        r = json.loads(line)
        runs[r["teacher"]].append(r)
    return runs


def main(root):
    root = Path(root)
    for d in sorted(p for p in root.iterdir() if (p / "runs.jsonl").exists() and p.name.startswith("lockkey")):
        print(f"\n## {d.name}")
        budget = float(json.loads((d / "meta.json").read_text())["config"]["budget"])
        for teacher, rs in load(d).items():
            # the last evaluation within the budget (the final log may overshoot it by one
            # episode), as for "final" in acl.analysis
            last = [[c for c in r["curve"] if c["budget"] <= budget][-1] for r in rs]
            counts = np.array([c["counts"] for c in last], dtype=float)
            share = counts / counts.sum(1, keepdims=True)
            scores = np.array([c["scores"] for c in last])
            line = (
                f"- {teacher} (n={len(rs)}): share key {fmt(share[:, 0])},"
                f" distractors {fmt(share[:, 1] + share[:, 2])},"
                f" door {fmt(share[:, 3])} | final key {fmt(scores[:, 0])}, door {fmt(scores[:, 3])},"
                f" sequence {fmt(scores[:, 4])}"
            )
            if "ctx_counts" in last[0]:
                pk, pd = [], []
                for c in last:
                    cc = {k: np.array(v, dtype=float) for k, v in c["ctx_counts"].items()}
                    if "0" in cc and cc["0"].sum():
                        pk.append(cc["0"][0] / cc["0"].sum())
                    if "1" in cc and cc["1"].sum():
                        pd.append(cc["1"][3] / cc["1"].sum())
                if pk and pd:
                    line += (
                        f" | per-seed means: P(key|no key) {fmt(pk)} (n={len(pk)}), P(door|key) {fmt(pd)} (n={len(pd)})"
                    )
                # pooled over all choices of all seeds (seeds never in a context drop out of
                # the per-seed means above, so the two can differ a lot)
                c0 = sum((np.array(c["ctx_counts"].get("0", [0] * 4), dtype=float) for c in last), np.zeros(4))
                c1 = sum((np.array(c["ctx_counts"].get("1", [0] * 4), dtype=float) for c in last), np.zeros(4))
                pooled = [f"P(door|no key) {c0[3] / c0.sum():.2f}"] if c0.sum() else []
                pooled += [f"P(door|key) {c1[3] / c1.sum():.2f}"] if c1.sum() else []
                line += " | pooled: " + ", ".join(pooled)
            print(line)


if __name__ == "__main__":
    main(sys.argv[1])
