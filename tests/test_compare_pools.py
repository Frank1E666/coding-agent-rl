"""Paired pool comparison, the difference between two gains, and leaving a repository out."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_pools.py"


def pool(path, outcomes):
    path.write_text("".join(json.dumps({"task_id": task, "sample": i, "split": "eval", "resolved": value, "patch_signals": []}) + "\n"
                            for task, values in outcomes.items() for i, value in enumerate(values)))
    return str(path)


def compare(*arguments):
    done = subprocess.run([sys.executable, str(SCRIPT), *arguments], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture
def pools(tmp_path):
    return {"base": pool(tmp_path / "b", {"tomli__1": [False, False], "funcy__1": [False, True], "funcy__2": [False, None]}),
            "cand": pool(tmp_path / "c", {"tomli__1": [True, True], "funcy__1": [True, True], "funcy__2": [False, False]}),
            "open_base": pool(tmp_path / "ob", {"tomli__1": [False], "funcy__1": [False], "funcy__2": [False]}),
            "open_cand": pool(tmp_path / "oc", {"tomli__1": [False], "funcy__1": [True], "funcy__2": [False], "extra": [True]})}


def test_plain_comparison(pools):
    report = compare("--baseline", pools["base"], "--candidate", pools["cand"])
    assert report["paired_tasks"] == 3 and report["delta"] == pytest.approx(0.5)
    assert report["ungraded_attempts"] == {"baseline": 1, "candidate": 0}
    assert "gain_here" not in report


def test_difference_between_two_gains(pools):
    report = compare("--baseline", pools["base"], "--candidate", pools["cand"], "--minus", pools["open_base"], pools["open_cand"])
    assert (report["gain_here"], report["gain_there"]) == (pytest.approx(0.5), pytest.approx(1 / 3))
    assert report["delta"] == pytest.approx(0.5 - 1 / 3)   # per task: +1, -0.5, 0
    assert (report["tasks_improved"], report["tasks_worse"]) == (1, 1)


def test_leaving_a_repository_out(pools):
    report = compare("--baseline", pools["base"], "--candidate", pools["cand"], "--exclude-repo", "tomli")
    assert report["paired_tasks"] == 2 and report["delta"] == pytest.approx(0.25)
    assert report["excluded_repos"] == ["tomli"]
