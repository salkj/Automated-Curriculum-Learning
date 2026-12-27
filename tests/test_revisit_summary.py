import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "thesis_revisit_summary", Path(__file__).parents[1] / "scripts" / "thesis_revisit_summary.py"
)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def _run(seed, train):
    curve = [
        {"budget": b, "train_budget": tb, "target": y, "mean": y, "scores": [y], "counts": [n]}
        for b, tb, y, n in zip([0, 50, 100], train, [0.0, 0.5, 1.0], [0, 1, 2], strict=True)
    ]
    return {"teacher": "t", "seed": seed, "curve": curve}


def test_training_budget_axis_and_common_cap():
    runs = [_run(0, [0, 50, 100]), _run(1, [0, 20, 40])]
    out, cap = summary.by_training_budget(runs)
    assert cap == 40.0
    assert [c["budget"] for c in out[1]["curve"]] == [0, 20, 40]
    assert [c["budget"] for c in runs[1]["curve"]] == [0, 50, 100]  # input untouched


def test_paired_difference_all_ties_gives_p_one():
    ci, p = summary.paired({0: 0.5, 1: 0.2}, {0: 0.5, 1: 0.2})
    assert p == 1.0 and ci[0] == 0.0
