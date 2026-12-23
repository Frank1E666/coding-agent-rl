"""Partial repairs and mutants are valid, distinct programs taken from the right place."""
import ast
import json
from pathlib import Path
import sys

import pytest

from coding_agent_rl.reward_strength import mutants, partial_repairs, touched_scopes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

ORIGINAL = '''\
"""Module."""
LIMIT = 10


def clamp(x, low, high):
    """Keep x inside."""
    if x < low:
        return low
    if x > high:
        return high
    return x


def untouched(a, b):
    return a + b
'''


def bug(*changes):
    text = ORIGINAL
    for old, new in changes:
        assert text.count(old) == 1
        text = text.replace(old, new)
    return text


def labels(variants):
    return [v.label for v in variants]


def test_a_single_change_has_no_partial_repair():
    assert partial_repairs(ORIGINAL, bug(("x < low", "x > low"))) == []


def test_every_proper_subset_of_the_changes():
    buggy = bug(("x < low", "x > low"), ("x > high", "x == high"), ("return x\n", "return None\n"))
    variants = partial_repairs(ORIGINAL, buggy)
    assert sorted(labels(variants)) == ["repairs [1, 2] of 3", "repairs [1, 3] of 3", "repairs [1] of 3",
                                        "repairs [2, 3] of 3", "repairs [2] of 3", "repairs [3] of 3"]
    first = next(v for v in variants if v.label == "repairs [1] of 3").source
    assert "x < low" in first and "x == high" in first and "return None" in first


def test_a_change_that_is_only_a_comment_or_docstring_is_not_a_partial_repair():
    buggy = bug(("x < low", "x > low"), ('"""Keep x inside."""', '"""Clamp."""'))
    assert partial_repairs(ORIGINAL, buggy) == []


def test_many_changes_use_only_single_and_leave_one_out_repairs():
    original = "".join(f"a{i} = {i}\nk{i} = 0\n" for i in range(7))
    buggy = "".join(f"a{i} = {i + 100}\nk{i} = 0\n" for i in range(7))
    assert len(partial_repairs(original, buggy)) == 14


def test_scope_is_the_innermost_function_or_the_class():
    source = ORIGINAL + "\n\nclass Box(dict):\n    size = 1\n\n    def get(self, k):\n        return self[k]\n"
    assert [s.name for s in touched_scopes(source, source.replace("x < low", "x > low"))] == ["clamp"]
    assert [s.name for s in touched_scopes(source, source.replace("Box(dict)", "Box"))] == ["Box"]
    assert [s.name for s in touched_scopes(source, source.replace("self[k]", "None"))] == ["get"]


def test_mutants_stay_in_scope_and_parse():
    variants = mutants(ORIGINAL, bug(("x < low", "x > low")))
    assert variants and all("return a + b" in v.source for v in variants)
    for v in variants:
        ast.parse(v.source)
        assert ast.dump(ast.parse(v.source)) != ast.dump(ast.parse(ORIGINAL))
    kinds = {v.label.split(": ")[1] for v in variants}
    assert kinds == {"comparison", "negate condition", "return None"}
    assert len({v.source for v in variants}) == len(variants)


@pytest.mark.parametrize("line, kind, expected", [
    ("return a and not b", "and/or", "return (a or not b)"),
    ("return a and not b", "drop not", "return a and (b)"),
    ("return a[1:] + 'é'", "arithmetic", "return (a[1:] - 'é')"),
    ("return a[1:] + 'é'", "constant", "return a[2:] + 'é'"),
    ("return 1 if a else 2", "negate condition", "return 1 if (not (a)) else 2"),
    ("raise ValueError(a)", "drop raise", "pass"),
    ("a.clear()", "drop statement", "pass"),
    ("a = True", "constant", "a = False"),
])
def test_operators(line, kind, expected):
    original, buggy = f"def f(a, b):\n    {line}\n", f"def f(a, b):\n    {line}  # x\n"
    assert f"def f(a, b):\n    {expected}\n" in {v.source for v in mutants(original, buggy) if v.label.endswith(kind)}


def test_the_limit_is_a_seeded_sample():
    body = "".join(f"    x = x + {i}\n" for i in range(30))
    original = f"def f(x):\n{body}    return x\n"
    buggy = original.replace("return x", "return 0")
    assert labels(mutants(original, buggy, limit=10)) == labels(mutants(original, buggy, limit=10))
    assert len(mutants(original, buggy, limit=10)) == 10 < len(mutants(original, buggy, limit=1000))


def test_the_published_score_follows_from_the_published_audit():
    import audit_reward_strength as audit
    data = ROOT / "docs/data/reward_strength"
    audits = {row["id"]: row for row in map(json.loads, (data / "held_out.jsonl").read_text().splitlines())}
    report = audit.score(audits, json.loads((data / "weak_fixes.json").read_text()))
    text = (ROOT / "docs/ANALYSIS_REWARD_STRENGTH.md").read_text(encoding="utf-8")
    assert (report["tasks"], report["weak_tasks"]) == (30, 17)
    assert f"**{report['auc']:.2f}**" in text and f"[{report['ci95'][0]:.2f}, {report['ci95'][1]:.2f}]" in text
    assert report["partial_repair"] == {"flagged": 3, "strong_tasks": 12, "both": 3}
    assert {k: report["filter"][k] for k in ("dropped_tasks", "weak_repairs_avoided", "good_repairs_lost")} == {
        "dropped_tasks": 13, "weak_repairs_avoided": 95, "good_repairs_lost": 115}
