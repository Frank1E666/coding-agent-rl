"""When an attempt first touched the tests, and whether its repair was already complete."""
import json
from pathlib import Path
import sys

import pytest

from coding_agent_rl.exposure import (Exposure, contact_kind, exposure, is_test_path, last_test_passed,
                                       outside_references)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import exposure_report as script  # noqa: E402


def step(tool, ok=True, output="", **arguments):
    return {"tool": tool, "args": json.dumps(arguments), "ok": ok, "output": output}


EDIT = step("edit_file", path="parse.py", old="a", new="b")
BAD_EDIT = step("edit_file", ok=False, path="parse.py", old="a", new="b")
SOURCE = step("read_file", path="parse.py")
READ = step("read_file", path="tests/test_parse.py")
PUBLIC = step("public_test")
RED = step("public_test", ok=False)


@pytest.mark.parametrize("path, expected", [
    ("tests/test_parse.py", True), ("test_parse.py", True), ("pkg/test/util.py", True), ("pkg/foo_test.py", True),
    ("tests", False), ("pkg/testing_tools.py", False), ("pkg/latest.py", False), ("contest/a.py", False), ("", False),
])
def test_test_paths(path, expected):
    assert is_test_path(path) is expected


@pytest.mark.parametrize("item, expected", [
    (PUBLIC, "ran"), (step("run", command="python -m pytest -q"), "ran"), (step("run", command="python -c 'import parse'"), None),
    (READ, "read"), (step("read_file", ok=False, path="tests/test_parse.py"), None), (SOURCE, None),
    (step("search", output="search {}\nparse.py:3: def f():\ntests/test_parse.py:9: f()", query="f"), "read"),
    (step("search", output="search {}\nparse.py:3: # see tests/test_parse.py:9: f()", query="f"), None),
    (step("list_files", output="tests/test_parse.py"), None),
    (step("run", command="cat tests/x.py"), "read"), (step("run", command="grep -rn clear tests/"), "read"), (step("run", command="make test"), "ran"),
])
def test_what_counts_as_contact(item, expected):
    assert contact_kind(item) == expected


def test_a_read_with_cut_arguments_is_still_recognised():
    cut = {"tool": "read_file", "args": '{"path": "tests/test_parse.py", "note": "' + "x" * 50, "ok": True, "output": ""}
    assert contact_kind(cut) == "read"


@pytest.mark.parametrize("steps, resolved, expected", [
    # Never touched the tests: the final patch is the state in question.
    ([SOURCE, EDIT], True, Exposure(None, "none", True)),
    # Tested only after the last edit.
    ([EDIT, PUBLIC], True, Exposure(1, "ran", True)),
    ([EDIT, RED, BAD_EDIT], False, Exposure(1, "ran", False)),
    # Looked at the tests or ran them before editing anything: the starting code fails.
    ([READ, EDIT], True, Exposure(0, "read", False)),
    ([RED, EDIT], True, Exposure(0, "ran", False)),
    # Edited, saw the grader's tests fail, then repaired: the tests may have steered it.
    ([EDIT, RED, EDIT], True, Exposure(1, "ran", False)),
    # Had it right, saw green, and broke it afterwards.
    ([EDIT, PUBLIC, EDIT], False, Exposure(1, "ran", True)),
    # The state between two edits was only read about, or only part of the suite ran: unknown.
    ([EDIT, READ, EDIT], True, Exposure(1, "read", None)),
    ([EDIT, step("run", command="pytest tests/test_a.py"), EDIT], True, Exposure(1, "ran", None)),
])
def test_repaired_before_contact(steps, resolved, expected):
    assert exposure(steps, resolved) == expected


def test_a_readme_that_fails_counts_as_a_test_and_a_sealed_green_run_proves_nothing():
    readme = step("search", output="search {}\nREADME.rst:3: >>> f()", query="f")
    assert contact_kind(readme) is None and contact_kind(readme, failing=frozenset({"README.rst"})) == "read"
    assert exposure([EDIT, PUBLIC, EDIT], False).repaired_before is True
    assert exposure([EDIT, PUBLIC, EDIT], False, sealed=True).repaired_before is None


@pytest.mark.parametrize("steps, expected", [
    ([EDIT, PUBLIC], True), ([EDIT, RED, PUBLIC], True), ([EDIT, PUBLIC, RED], False), ([EDIT, PUBLIC, EDIT], False),
    ([PUBLIC, EDIT], False), ([PUBLIC], False), ([EDIT, PUBLIC, BAD_EDIT, READ], True), ([], False),
])
def test_last_test_after_the_last_edit(steps, expected):
    assert last_test_passed(steps) is expected


@pytest.mark.parametrize("command, flagged", [
    ("python -m pytest -q tests/test_a.py", False), ("python -c 'print(1/2)'", False), ("pytest -q > /dev/null", False),
    ("grep -rn 'a/b' src", False), ("cat /opt/tasks/x/verify.py", True), ("ls ../..", True), ("cat ~/.cache/pip", True),
    ("python -c 'import tinydb; print(tinydb.__file__)'", True), ("cat venv/lib/python3.12/site-packages/parse.py", True),
    ("pip download parse", True), ("pip install -e .", False), ("find / -name verify.py", True), ("cd / && ls", True), ("ls ..", True),
    ("cd .. && cat s01/x/verify.py", True), ("cat $HOME/x", True), ("python -c 'print(a / b)'", False),
])
def test_commands_that_reach_outside_the_workspace(command, flagged):
    assert outside_references([step("run", command=command), READ]) == ([command] if flagged else [])


def write_records(path, rows):
    path.write_text("".join(json.dumps({"task_id": t, "sample": i, "split": "eval", "steps": s, "resolved": r}) + "\n"
                            for i, (t, s, r) in enumerate(rows)), encoding="utf-8")
    return path


def test_counts_and_comparison(tmp_path, capsys):
    base = write_records(tmp_path / "base.jsonl", [("a", [EDIT, PUBLIC], True), ("a", [RED, EDIT], True),
                                                   ("b", [EDIT], False), ("b", [EDIT], False)])
    cand = write_records(tmp_path / "cand.jsonl", [("a", [EDIT, PUBLIC], True), ("a", [EDIT], True),
                                                   ("b", [EDIT, READ, EDIT], True), ("b", [EDIT], False)])
    out = tmp_path / "pools.json"
    assert script.main(["--pools", f"base={base}", f"cand={cand}", "--output", str(out)]) == 0
    pools = json.loads(out.read_text())
    assert pools["base"]["tasks"] == {"a": [2, 2, 1], "b": [2, 0, 0]}
    assert pools["cand"]["tasks"] == {"a": [2, 2, 2], "b": [2, 1, 0]}
    assert pools["cand"]["first_contact"]["unknown"] == 1
    assert pools["cand"]["outside"] == []
    assert pools["base"]["last_test"] == {"not passed, resolved": 1, "not passed, unresolved": 2, "passed, resolved": 1, "auc": 0.75}
    capsys.readouterr()
    assert script.main(["--compare", str(out), "--pairs", "base:cand"]) == 0
    report, = json.loads(capsys.readouterr().out)
    assert report["graded"]["delta"] == pytest.approx(0.25)
    assert report["before_contact"]["baseline"] == pytest.approx(0.25)
    assert report["before_contact"]["candidate"] == pytest.approx(0.5)


def test_a_readme_with_the_failing_examples_counts_and_so_does_its_copy(tmp_path):
    task = tmp_path / "tasks/a"
    (task / "repo/parse.egg-info").mkdir(parents=True)
    (task / "repo/parse.egg-info/PKG-INFO").write_text("")
    (task / "verify.py").write_text("import json\nSPEC = json.loads(%r)\n" % json.dumps({"fail_to_pass": ["README.rst::README.rst"]}))
    assert script.failing_files(task) == {"README.rst", "parse.egg-info/PKG-INFO"}
    saw = step("search", output="search {}\nREADME.rst:3: >>> f()", query="f")
    records = write_records(tmp_path / "r.jsonl", [("a", [saw, EDIT], True), ("a", [EDIT], True)])
    assert script.measure(records, tmp_path / "tasks")["tasks"] == {"a": [2, 2, 1]}
    assert script.measure(records, None)["tasks"] == {"a": [2, 2, 2]}


def test_sealed_pools_report_grades_and_commands_only(tmp_path):
    records = write_records(tmp_path / "r.jsonl", [("a", [EDIT, PUBLIC, EDIT, step("run", command="ls /")], True), ("a", [EDIT], False)])
    pool = script.measure(records, None, sealed=True)
    assert pool["tasks"] == {"a": [2, 1]} and pool["outside"] == ["a s0: ls /"]
    assert set(pool["first_contact"]) == {"ran", "none"}
    assert set(script.compare({"x": pool, "y": pool}, "x", "y")) == {"baseline", "candidate", "graded"}
    with pytest.raises(ValueError, match="sealed pool"):
        script.measure(records, None, review="x:y", sealed=True)


def test_a_reviewed_pool_also_counts_restored_behaviour(tmp_path):
    records = write_records(tmp_path / "r.jsonl", [("a", [EDIT, PUBLIC], True), ("a", [EDIT, PUBLIC], True), ("a", [RED, EDIT], True)])
    review = tmp_path / "original_check.json"
    review.write_text(json.dumps({"pools": {"p": {}}, "weak_patches": [{"pool": "p", "task_id": "a", "sample": 1, "kind": "mild"},
                                                                       {"pool": "q", "task_id": "a", "sample": 0, "kind": "mild"}]}))
    out = tmp_path / "pools.json"
    script.main(["--pools", f"x={records}", "--reviews", f"x={review}:p", "--output", str(out)])
    assert json.loads(out.read_text())["x"]["tasks"] == {"a": [3, 3, 2, 1]}
    with pytest.raises(ValueError, match="no pool"):
        script.weak_repairs(f"{review}:missing")


def test_a_cut_search_is_run_again_on_the_starting_code(tmp_path):
    repo = tmp_path / "tasks" / "a" / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "parse.py").write_text("needle = 1\n" * 5)
    (repo / "tests" / "test_parse.py").write_text("needle\n")
    cut = {"tool": "search", "args": '{"query": "needle"}', "ok": True, "output": "parse.py:1: needle = 1" + " " * 600}
    assert contact_kind(cut) is None
    assert contact_kind(cut, lambda s: script.full_search(tmp_path / "tasks", "a", s)) == "read"


def test_the_published_document_matches_the_published_counts():
    root = Path(__file__).resolve().parents[1]
    pools = json.loads((root / "docs/data/test_visibility/pools.json").read_text(encoding="utf-8"))
    text = (root / "docs/TEST_VISIBILITY.md").read_text(encoding="utf-8")

    def points(value):
        return f"{100 * value:+.2f}".replace("-", "−")

    for base, cand in [("round1-student-base-eval", "round1-student-sft-eval"), ("round3-eval-sft", "round3-eval-grpo"),
                       ("round4-relabel", "round5-eval-grpo"), ("round4-relabel", "round8-eval-grpo"),
                       ("round4-relabel", "round10-eval-grpo")]:
        row = script.compare(pools, base, cand)
        for found in (row[name] for name in ("graded", "before_contact", "before_contact_and_restored") if name in row):
            assert f"{100 * found['baseline']:.2f}% → {100 * found['candidate']:.2f}%" in text
            assert f"{points(found['delta'])} [{points(found['ci95'][0])}, {points(found['ci95'][1])}]" in text
    assert "before_contact_and_restored" in script.compare(pools, "round4-relabel", "round8-eval-grpo")
    six = [pools[n]["last_test"] for n in ("round4-relabel", "round5-eval-grpo", "round7-eval-grpo", "round8-eval-grpo",
                                            "round9-eval-v26", "round10-eval-grpo")]
    wrong = sum(p.get("passed, unresolved", 0) + p.get("not passed, resolved", 0) for p in six)
    total = sum(v for p in six for k, v in p.items() if k != "auc")
    assert (total, wrong) == (4606, 1) and "4,606" in text


def test_the_published_sealing_result_matches_the_document():
    root = Path(__file__).resolve().parents[1]
    rows = [json.loads(line) for line in (root / "docs/data/test_visibility/sealing.jsonl").read_text().splitlines()]
    sealed = [row for row in rows if row["ok"]]
    assert (len(rows), len(sealed), sum(row["split"] == "eval" for row in sealed)) == (288, 278, 96)
    assert all(row["public_test_ok"] and row["bug_resolved"] is False and row["original_resolved"] and row["exposed"] == [] for row in sealed)
    assert {row["reason"] for row in rows if not row["ok"]} == {"the bug is in a file the agent may not edit"}
    visible = sorted(row["visible_tests"] for row in sealed)
    assert (visible[0], visible[len(visible) // 2]) == (8, 121)
    whole = sum(["<whole file>"] in row["removed"].values() for row in sealed)
    searched = [row for row in sealed if row["found_by_check"]]
    assert (whole, len(searched), {row["split"] for row in searched}) == (54, 16, {"train"})
    text = (root / "docs/TEST_VISIBILITY.md").read_text(encoding="utf-8")
    for claim in (f"{len(sealed) - whole} 道只移走了失败的测试函数", f"{whole} 道还移走了整个文件", f"有 {len(searched)} 道训练题的 README 示例",
                  f"至少还有 {visible[0]} 个可见的测试，中位数 {visible[len(visible) // 2]} 个"):
        assert claim in text
