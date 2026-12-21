"""Candidate selection: exact expected success per selector, patch voting and verifier metrics."""
import importlib.util
import itertools
import json
from pathlib import Path
import random

import pytest

from coding_agent_rl.selection import (Candidate, auc, ece, evaluate, expected_success, finished_first,
                                       finished_nonempty, finished_top_score, majority, normalize_patch, patch_key,
                                       top_score, uniform)

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def c(finished=False, resolved=False, key=None, score=None):
    return Candidate(finished=finished, resolved=resolved, patch_key=key, score=score)


DIFF = """diff --git a/pkg/mod.py b/pkg/mod.py
index 1111111..2222222 100644
--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -10,7 +10,7 @@ def f(x):
-    return x + 1
+    return x - 1
"""


def test_patches_that_differ_only_in_formatting_or_comments_share_a_key():
    reformatted = DIFF.replace("+    return x - 1", "+    return  x-1\n+    # fixed the sign\n+") \
                      .replace("@@ -10,7 +10,7 @@", "@@ -12,7 +12,9 @@")
    assert patch_key(DIFF) == patch_key(reformatted) != ""
    assert patch_key(DIFF.replace("x - 1", "x - 2")) != patch_key(DIFF)
    assert patch_key(DIFF.replace("pkg/mod.py", "pkg/other.py")) != patch_key(DIFF)
    comment_only = DIFF.replace("-    return x + 1\n+    return x - 1", "+    # a note\n+")
    assert patch_key(comment_only) == "" and normalize_patch("") == "" and patch_key("") == ""


def test_selectors_return_exact_tie_broken_probabilities():
    pool = [c(True, True, "a", 0.9), c(True, False, "b", 0.9), c(False, True, "a", 0.2), c(False, False, "", 0.95)]
    assert uniform(pool) == [0.25] * 4
    assert finished_first(pool) == [0.5, 0.5, 0.0, 0.0]
    assert finished_nonempty(pool) == [0.5, 0.5, 0.0, 0.0]
    assert majority(pool) == [0.5, 0.0, 0.5, 0.0]
    assert top_score(pool) == [0.0, 0.0, 0.0, 1.0]
    assert finished_top_score(pool) == [0.5, 0.5, 0.0, 0.0]
    assert expected_success(pool, majority) == 1.0 and expected_success(pool, uniform) == 0.5
    tied = [c(key="a"), c(key="b"), c(key="b"), c(key="a"), c(key="c")]
    assert majority(tied) == [0.25, 0.25, 0.25, 0.25, 0.0]
    nothing = [c(key=""), c(key="")]
    assert majority(nothing) == finished_nonempty(nothing) == [0.5, 0.5]
    assert finished_first([c(), c()]) == [0.5, 0.5]


def test_selectors_refuse_missing_inputs_instead_of_guessing():
    with pytest.raises(ValueError, match="patch keys"):
        majority([c(key="a"), c()])
    with pytest.raises(ValueError, match="verifier score"):
        top_score([c(score=0.3), c()])


@pytest.mark.parametrize("pool", ["round5_eval", "round7_eval", "round8_eval", "round9_eval", "round10_eval",
                                  "round4_relabel_sft"])
def test_finished_first_reproduces_the_frozen_finish_analysis(pool):
    path = ROOT / "docs/data/selection" / f"{pool}.jsonl"
    frozen = load("select_by_finish").evaluate(pool, path, resamples=2000)
    tasks = load("select_candidates").load_pool(path, "eval")
    report = evaluate(tasks, ["finished_first"], resamples=2000)
    mine = report["selectors"]["finished_first"]
    assert report["uniform"] == pytest.approx(frozen["pass@1"])
    assert mine["expected_success"] == pytest.approx(frozen["selector"])
    assert mine["delta"] == pytest.approx(frozen["delta"])
    assert mine["ci95"] == pytest.approx(frozen["ci95"])


def test_auc_matches_pairwise_counting_and_ece_measures_calibration():
    rng = random.Random(7)
    scores = [round(rng.random(), 1) for _ in range(60)]
    labels = [rng.random() < s for s in scores]
    pairs = [(p, n) for p, n in itertools.product(range(60), range(60)) if labels[p] and not labels[n]]
    brute = sum(1.0 if scores[p] > scores[n] else 0.5 if scores[p] == scores[n] else 0.0 for p, n in pairs) / len(pairs)
    assert auc(scores, labels) == pytest.approx(brute)
    assert auc([0.1, 0.9], [False, True]) == 1.0 and auc([0.9, 0.1], [False, True]) == 0.0
    assert auc([0.5, 0.5], [False, True]) == 0.5
    assert ece([0.0, 0.0, 1.0, 1.0], [False, False, True, True]) == 0.0
    assert ece([0.9] * 10, [True] * 5 + [False] * 5) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        auc([0.2, 0.3], [True, True])
    with pytest.raises(ValueError):
        ece([1.2], [True])


def test_cli_reports_selectors_and_verifier_metrics(tmp_path, capsys):
    rows = [{"task_id": t, "sample": s, "split": "eval", "status": "finished" if s == 0 else "stuck",
             "resolved": (t == "t1" and s == 0) or (t == "t2" and s == 1), "patch_key": f"{t}{s % 2}"}
            for t in ("t1", "t2") for s in range(3)]
    rows.append({"task_id": "t3", "sample": 0, "split": "eval", "status": "finished", "resolved": None})
    ledger = tmp_path / "attempts.jsonl"
    ledger.write_text("".join(json.dumps(r) + "\n" for r in rows))
    scores = tmp_path / "scores.jsonl"
    scores.write_text("".join(json.dumps({"pool": "p", "task_id": r["task_id"], "sample": r["sample"],
                                          "score": 0.8 if r["resolved"] else 0.1}) + "\n" for r in rows[:6]))
    cli = load("select_candidates")
    assert cli.main([f"p={ledger}", "--selector", "finished_first", "--selector", "top_score",
                     "--scores", str(scores), "--resamples", "200"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["tasks"] == 2 and report["pass@k"] == 1.0 and report["uniform"] == pytest.approx(1 / 3)
    assert report["selectors"]["finished_first"]["expected_success"] == 0.5
    assert report["selectors"]["top_score"]["expected_success"] == 1.0
    assert report["verifier"] == {"auc": 1.0, "ece": pytest.approx((2 * 0.2 + 4 * 0.1) / 6)}
