"""Run every (teacher, seed) in a YAML config, in parallel, and write a report."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import analysis
from .runner import run


def _jobs(cfg: dict) -> list[dict]:
    common = {
        "domain": cfg["domain"],
        "budget": float(cfg["budget"]),
        "eval_every": float(cfg.get("eval_every", float(cfg["budget"]) / 50)),
        "n_eval": int(cfg.get("n_eval", 20)),
        "n_signal_eval": int(cfg.get("n_signal_eval", 5)),
        "target": int(cfg.get("target", -1)),
        "signal_window": int(cfg.get("signal_window", 2)),
    }
    return [{**common, "teacher_spec": t, "seed": int(s)} for t in cfg["teachers"] for s in cfg.get("seeds", [0])]


def _run(job: dict) -> dict:
    return run(**job)


def environment_info() -> dict:
    def git(*a):
        try:
            return subprocess.check_output(["git", *a], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def _pool(workers: int, **kw) -> ProcessPoolExecutor:
    """Process pool whose workers each use one BLAS thread.

    Workers are *spawned* (fresh interpreters) after the thread limits are put in the
    environment; setting them inside an already-forked worker is too late, and N workers
    x M BLAS threads oversubscribes the machine badly.
    """
    import multiprocessing as mp

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), **kw)


def run_config(cfg: dict, out_dir, workers: int = 1) -> Path:
    out = Path(out_dir) / cfg.get("name", "experiment")
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps({"config": cfg, "env": environment_info()}, indent=2))
    jobs = _jobs(cfg)
    path = out / "runs.jsonl"
    with path.open("w") as fh:
        if workers > 1:
            ex = _pool(workers)
            results = ex.map(_run, jobs)
        else:
            results = map(_run, jobs)
        for i, r in enumerate(results, 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            last = r["curve"][-1]
            print(
                f"[{i}/{len(jobs)}] {r['teacher']:<34} seed={r['seed']:<3} "
                f"target={last['target']:.3f} mean={last['mean']:.3f}",
                flush=True,
            )
        if workers > 1:
            ex.shutdown()
    report(out, cfg)
    return out


def report(run_dir, cfg: dict | None = None) -> Path:
    run_dir = Path(run_dir)
    if cfg is None:
        cfg = json.loads((run_dir / "meta.json").read_text())["config"]
    runs = analysis.load_runs(run_dir / "runs.jsonl")
    budget = float(cfg["budget"])
    summary = analysis.summarise(
        runs,
        budget,
        threshold=float(cfg.get("threshold", 0.8)),
        baseline=cfg.get("baseline", "uniform"),
        primary=cfg.get("primary", "target"),
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    figs = analysis.plot(runs, budget, run_dir)
    md = run_dir / "report.md"
    md.write_text(
        f"# {run_dir.name}\n\n{analysis.to_markdown(summary)}\n\n"
        + "\n".join(f"![{p.stem}]({p.name})" for p in figs)
        + "\n"
    )
    return md
