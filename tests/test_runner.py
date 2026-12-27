import json

import numpy as np
import pytest
import yaml

from acl import analysis
from acl.__main__ import main
from acl.domains.synthetic import SyntheticStudent
from acl.runner import Signal, run

SYN = {"kind": "synthetic", "student": {"n_tasks": 4, "lr": 0.1}}


def _run(teacher, seed=0, budget=20000, **kw):
    return run(SYN, teacher, seed, budget=budget, eval_every=2000, **kw)


def test_run_is_reproducible():
    a, b = _run({"kind": "exp3"}), _run({"kind": "exp3"})
    strip = lambda r: [{k: v for k, v in c.items() if k != "time"} for c in r["curve"]]  # noqa: E731
    assert strip(a) == strip(b)
    assert strip(_run({"kind": "exp3"}, seed=1)) != strip(a)


def test_budget_charges_signal_evaluation():
    """Signal evaluations count; the protocol evaluation does not."""
    none = _run({"kind": "uniform"}, n_signal_eval=50)
    mean = _run({"kind": "uniform", "signal": "mean"}, n_signal_eval=50)
    c_none, c_mean = none["curve"][-1], mean["curve"][-1]
    assert c_none["train_budget"] == pytest.approx(c_none["budget"])  # uniform needs no signal
    assert c_mean["train_budget"] < 0.5 * c_mean["budget"]  # 4 tasks x 50 evals = 200 per 100-unit step
    assert mean["curve"][-1]["step"] < none["curve"][-1]["step"]


def test_protocol_evaluation_does_not_perturb_training():
    a = run(SYN, {"kind": "uniform"}, 0, budget=20000, eval_every=500, n_eval=50)
    b = run(SYN, {"kind": "uniform"}, 0, budget=20000, eval_every=5000, n_eval=5)
    assert a["curve"][-1]["counts"] == b["curve"][-1]["counts"]


def test_signal_kinds():
    st = SyntheticStudent(np.random.default_rng(0), n_tasks=3)
    st.skill[:] = [0.5, 0.0, 1.0]
    sig = Signal("target", st, 3, 2, 100, np.random.default_rng(0))
    r, score, cost = sig(0)
    assert r == 0.0 and score is None and cost == 100  # first look only sets the baseline
    st.skill[2] = 0.5
    assert sig(1)[0] == pytest.approx(-0.5, abs=0.15)  # binomial noise, n=100
    sig = Signal("mean", st, 3, 2, 2000, np.random.default_rng(0))
    sig(2)
    st.skill[:] = [1.0, 0.3, 1.0]
    r, score, cost = sig(2)
    assert score == 1.0 and cost == 6000 and r == pytest.approx((0.5 + 0.3 + 0.5) / 3, abs=0.03)
    with pytest.raises(ValueError):
        Signal("vibes", st, 3, 2, 1, np.random.default_rng(0))


def test_curriculum_beats_target_only_on_a_prerequisite_chain():
    """Sanity check of the whole pipeline: on a chain where task k needs task k-1, training
    only on the target learns nothing, and a learning-progress teacher beats uniform."""
    dom = {"kind": "synthetic", "student": {"n_tasks": 5, "lr": 0.08, "forgetting": 0.0}}
    res = {}
    for spec in ({"kind": "fixed"}, {"kind": "uniform"}, {"kind": "alp"}):
        runs = [run(dom, spec, s, budget=60000, eval_every=3000, n_signal_eval=10) for s in range(5)]
        res[spec["kind"]] = np.mean([analysis.run_metrics(r, 60000, 0.8)["auc"] for r in runs])
    assert res["fixed"] < 0.01
    assert res["alp"] > res["uniform"]


def test_run_metrics_and_stats():
    r = {"curve": [{"budget": 0, "target": 0.0, "mean": 0.0}, {"budget": 50, "target": 1.0, "mean": 0.5}]}
    m = analysis.run_metrics(r, 100, threshold=0.9)
    assert m["final"] == 1.0 and m["budget_to_threshold"] == 50
    assert m["auc"] == pytest.approx(0.5, abs=0.01)
    assert analysis.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    mu, lo, hi = analysis.bootstrap_ci([1.0, 2.0, 3.0, 4.0])
    assert lo < mu < hi and mu == 2.5


def test_cli_end_to_end(tmp_path):
    cfg = {
        "name": "t",
        "domain": SYN,
        "budget": 5000,
        "seeds": [0, 1, 2, 3, 4],
        "teachers": [{"kind": "uniform"}, {"kind": "alp"}, {"kind": "exp3", "signal": "target"}],
    }
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    assert main(["run", str(p), "--out", str(tmp_path), "--workers", "2"]) == 0
    s = json.loads((tmp_path / "t" / "summary.json").read_text())
    assert set(s["teachers"]) == {"uniform", "alp", "exp3(signal=target)"}
    assert "alp" in s["vs_baseline"]
    assert (tmp_path / "t" / "task_selection.png").exists()


def test_train_signal_is_free_and_uses_training_score():
    st = SyntheticStudent(np.random.default_rng(0), n_tasks=2)
    sig = Signal("train", st, 2, 1, 100, np.random.default_rng(0))
    st.train(0)
    st.last_train_score = 0.7
    r, score, cost = sig(0)
    assert (r, score, cost) == (0.0, 0.7, 0)
    st.last_train_score = 0.9
    assert sig(0)[0] == pytest.approx(0.2)
    run_ = _run({"kind": "alp"}, n_signal_eval=50)  # alp defaults to the free signal
    assert run_["signal"] == "train"
    assert run_["curve"][-1]["train_budget"] == run_["curve"][-1]["budget"]


def test_first_observation_is_a_baseline_not_a_reward():
    """Regression (review): progress was measured against 0, so the first visit to an
    already-easy task earned a large fake reward."""
    st = SyntheticStudent(np.random.default_rng(0), n_tasks=2)
    st.skill[:] = [0.9, 0.0]
    sig = Signal("self", st, 2, 1, 1000, np.random.default_rng(0))
    assert sig(0)[0] == 0.0
    st.skill[0] = 1.0
    assert sig(0)[0] == pytest.approx(0.1, abs=0.03)


def test_metrics_ignore_points_past_the_budget():
    r = {"curve": [{"budget": 0, "target": 0.0, "mean": 0.0}, {"budget": 110, "target": 1.0, "mean": 1.0}]}
    m = analysis.run_metrics(r, 100, threshold=0.9)
    assert m["final"] == 0.0 and m["budget_to_threshold"] == float("inf")


def test_protocol_noise_is_shared_across_teachers():
    """Same seed, same grid point -> same evaluation stream, whatever the teacher did."""
    from acl.runner import _child_rng

    ss = np.random.SeedSequence(5).spawn(4)[3]
    assert _child_rng(ss, 3, 1).random() == _child_rng(ss, 3, 1).random()
    assert _child_rng(ss, 3, 1).random() != _child_rng(ss, 4, 1).random()


def test_holm_family_keeps_no_difference_comparisons():
    def runs(teacher, aucs):
        return [
            {"teacher": teacher, "seed": s, "curve": [{"budget": 0, "target": a, "mean": a}]}
            for s, a in enumerate(aucs)
        ]

    rs = runs("uniform", [0.1] * 8) + runs("same", [0.1] * 8) + runs("better", [0.5 + 0.01 * i for i in range(8)])
    s = analysis.summarise(rs, budget=10)
    assert s["vs_baseline"]["same"]["p"] == 1.0
    assert s["vs_baseline"]["better"]["p_holm"] == pytest.approx(min(1.0, 2 * s["vs_baseline"]["better"]["p"]))
    few = analysis.summarise(runs("uniform", [0.1] * 4) + runs("better", [0.5, 0.6, 0.7, 0.8]), budget=10)
    assert "note" in few


def test_summarise_primary_metric_selects_the_tested_auc():
    def fake(teacher, seed, t, m):
        return {"teacher": teacher, "seed": seed, "curve": [{"budget": 0.0, "target": t, "mean": m}]}

    runs = [fake("uniform", s, 0.0, 0.5) for s in range(6)] + [
        fake("x", s, 0.0, 0.5 + 0.01 * (s + 1)) for s in range(6)
    ]
    tgt = analysis.summarise(runs, 1.0)
    mean = analysis.summarise(runs, 1.0, primary="mean")
    assert tgt["vs_baseline"]["x"]["p"] == 1.0  # no target difference
    assert mean["vs_baseline"]["x"]["auc_diff"][0] > 0 and mean["vs_baseline"]["x"]["p"] < 0.05
    with pytest.raises(ValueError):
        analysis.summarise(runs, 1.0, primary="vibes")
