"""Attempt records for verifiers: the same from a pool's runs/ and from its packed archive."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


extract_attempts, pack_rollouts = load("extract_attempts"), load("pack_rollouts")
PATCH = "--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"


def make_pool(path, moved_from="/opt/coding-agent/work/round9/eval"):
    rows = []
    for i, (task, resolved, status) in enumerate([("t1", True, "finished"), ("t1", False, "max_steps"),
                                                  ("t2", None, "finished")]):
        run = path / "runs" / f"s0{i}" / f"{task}__run{i}"
        (run / "workspace").mkdir(parents=True)
        events = [{"step": 1, "action": {"tool": "read_file", "path": "m.py"}, "output": "1: x = 1" * 200, "ok": True},
                  {"step": 2, "action": {"tool": "finish"}, "output": "", "ok": True}]
        # Bytes, so Windows does not turn the newlines into CRLF.
        (run / "trajectory.jsonl").write_bytes("".join(json.dumps(e) + "\n" for e in events).encode())
        (run / "patch.diff").write_bytes((PATCH if i == 0 else "").encode())
        (run / "result.json").write_bytes(b"{}")
        rows.append({"task_id": task, "sample": i, "split": "eval", "resolved": resolved, "status": status,
                     "result_path": f"{moved_from}/runs/s0{i}/{task}__run{i}/result.json"})
    (path / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_records_are_identical_from_runs_and_from_the_packed_archive(tmp_path):
    pool = make_pool(tmp_path / "eval")
    issues = {"t1": "fix x", "t2": "other"}
    plain, ledger = extract_attempts.extract("r9", pool, issues, max_output=50)
    pack_rollouts.pack(pool)
    assert not (pool / "runs").exists() and (pool / "runs.tar.gz").exists()
    packed, packed_ledger = extract_attempts.extract("r9", pool, issues, max_output=50)
    assert plain == packed and ledger == packed_ledger
    assert [(r["task_id"], r["sample"], r["resolved"], r["status"]) for r in plain] == \
        [("t1", 0, True, "finished"), ("t1", 1, False, "max_steps")]
    first = plain[0]
    assert first["issue"] == "fix x" and first["patch"] == PATCH and first["patch_key"] != ""
    assert first["steps"][0] == {"tool": "read_file", "args": '{"path": "m.py"}', "ok": True, "output": ("1: x = 1" * 200)[:50]}
    assert first["steps"][1]["tool"] == "finish"
    assert plain[1]["patch_key"] == "" and ledger[1]["patch_key"] == ""


def test_cli_writes_records_and_ledgers_and_refuses_a_missing_trajectory(tmp_path, capsys):
    pool = make_pool(tmp_path / "eval")
    manifest = tmp_path / "tasks.jsonl"
    manifest.write_text(json.dumps({"id": "t1", "issue": "fix x"}) + "\n" + json.dumps({"id": "t2", "issue": "y"}) + "\n")
    out, ledgers = tmp_path / "records.jsonl", tmp_path / "ledgers"
    assert extract_attempts.main(["--pool", f"r9={pool}", "--manifest", str(manifest), "--output", str(out),
                                  "--ledgers", str(ledgers)]) == 0
    assert json.loads(capsys.readouterr().out) == {"pool": "r9", "attempts": 2, "resolved": 1, "empty_patches": 1}
    assert len(out.read_text().splitlines()) == 2
    assert [json.loads(line)["patch_key"] != "" for line in (ledgers / "r9.jsonl").read_text().splitlines()] == [True, False]
    (pool / "runs" / "s01" / "t1__run1" / "trajectory.jsonl").unlink()
    with pytest.raises(ValueError, match="no trajectory"):
        extract_attempts.extract("r9", pool, {"t1": "", "t2": ""})


def test_a_trajectory_cut_off_mid_write_is_kept_and_marked():
    steps = extract_attempts.compact_steps(json.dumps({"action": {"tool": "run", "command": "ls"}, "ok": True,
                                                       "output": "a"}) + "\n" + '{"action": {"tool": "re', 20)
    assert steps == [{"tool": "run", "args": '{"command": "ls"}', "ok": True, "output": "a"},
                     {"tool": "unreadable", "args": "", "ok": False, "output": '{"action": {"tool": "re'[:20]}]
