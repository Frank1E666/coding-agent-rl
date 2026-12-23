"""A sealed task shows no failing test, and the grader still decides with all of them."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_swesmith_local as build  # noqa: E402
import seal_tasks  # noqa: E402

pytestmark = pytest.mark.skipif(os.name == "nt", reason="task environments are POSIX virtualenvs")

GOOD = "def clamp(x, low, high):\n    return max(low, min(x, high))\n"
BUG = "def clamp(x, low, high):\n    return min(x, high)\n"
TESTS = """from shape import clamp

LOW_CASES = [(-5, 0)]


def test_inside():
    assert clamp(3, 0, 9) == 3


def test_above():
    assert clamp(99, 0, 9) == 9


def test_below():
    for value, expected in LOW_CASES:
        assert clamp(value, 0, 9) == expected
"""


def make_task(root, tests=TESTS, f2p=("test_shape.py::test_below",), p2p=("test_shape.py::test_inside", "test_shape.py::test_above")):
    """A v1 task as build_swesmith_local.py leaves it, using this interpreter as its environment."""
    plugin = root / "plugin"
    plugin.mkdir(parents=True)
    shutil.copyfile(ROOT / "src/coding_agent_rl/pytest_outcomes.py", plugin / f"{build.PLUGIN_MODULE}.py")
    task = root / "tasks" / "demo.shape"
    (task / "repo").mkdir(parents=True)
    (task / "repo" / "shape.py").write_text(BUG)
    (task / "repo" / "test_shape.py").write_text(tests)
    spec = {"python": sys.executable, "plugin_dir": str(plugin), "plugin": build.PLUGIN_MODULE, "import_name": "shape",
            "files": ["test_shape.py"], "fail_to_pass": list(f2p), "pass_to_pass": list(p2p), "timeout": 60}
    (task / "verify.py").write_text(build.VERIFIER.format(instance_id="demo.shape", spec=json.dumps(spec)))
    row = {"id": "demo.shape", "issue": "clamp ignores the lower bound", "split": "eval", "kind": "local",
           "repo": "tasks/demo.shape/repo", "verifier": "tasks/demo.shape/verify.py",
           "test_command": ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short", "test_shape.py"],
           "metadata": {"source_repo": "demo", "editable": ["shape.py"], "grading_scope": "editable_only",
                        "exec_env": {"PATH": str(Path(sys.executable).parent), "PYTHONPATH": "{workspace}"}}}
    (root / "eval.jsonl").write_text(json.dumps(row) + "\n")
    (root / "train.jsonl").write_text("")
    before, after = root / "a", root / "b"
    for folder, text in ((before, GOOD), (after, BUG)):
        folder.mkdir()
        (folder / "shape.py").write_text(text)
    patch = subprocess.run(["git", "diff", "--no-index", "--no-prefix", "a/shape.py", "b/shape.py"], cwd=root,
                           capture_output=True, text=True).stdout.replace("--- a/", "--- a/").replace("diff --git a/", "diff --git a/")
    (root / "instances.jsonl").write_text(json.dumps({"instance_id": "demo.shape", "patch": patch}) + "\n")
    return row


def test_seals_a_task_and_checks_it_through_the_harness(tmp_path, capsys):
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    make_task(v1)
    assert seal_tasks.main(["--tasks", str(v1), "--instances", str(v1 / "instances.jsonl"), "--output", str(v2)]) == 0
    report = json.loads((v2 / "sealing.jsonl").read_text())
    assert report["ok"] and report["rule"] == "failing tests"
    assert (report["public_test_ok"], report["bug_resolved"], report["original_resolved"]) == (True, False, True)
    assert report["visible_tests"] == 2
    seen = (v2 / "tasks/demo.shape/repo/test_shape.py").read_text()
    assert "test_below" not in seen and "LOW_CASES" not in seen and "test_above" in seen
    # Nothing under the output names the hidden test, the private verifier included in the search.
    spec = seal_tasks.read_spec(v2 / "tasks/demo.shape/verify.py")
    assert spec["fail_to_pass"] == ["test_shape.py::test_below"]
    assert Path(spec["plugin_dir"]) == v2 / "plugin" and (v2 / "plugin" / f"{build.PLUGIN_MODULE}.py").is_file()
    assert "def test_below" not in (v2 / "tasks/demo.shape/verify.py").read_text()
    row = json.loads((v2 / "eval.jsonl").read_text())
    assert row["metadata"]["sealed"] == {"files": 1, "whole_files": 0}
    assert '"sealed": 1' in capsys.readouterr().out


def test_a_task_with_only_failing_tests_tells_the_agent_so(tmp_path):
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    make_task(v1, tests="from shape import clamp\n\ndef test_below():\n    assert clamp(-5, 0, 9) == 0\n", p2p=())
    seal_tasks.main(["--tasks", str(v1), "--instances", str(v1 / "instances.jsonl"), "--output", str(v2)])
    row = json.loads((v2 / "eval.jsonl").read_text())
    assert row["test_command"][:2] == ["python", "-c"] and "Write your own check" in row["test_command"][2]


def test_an_unlocatable_test_seals_its_file(tmp_path):
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    tests = ("from shape import clamp\n\nclass Base:\n    def test_below(self):\n        assert clamp(-5, 0, 9) == 0\n\n"
             "class TestA(Base):\n    def test_inside(self):\n        assert clamp(3, 0, 9) == 3\n")
    make_task(v1, tests=tests, f2p=("test_shape.py::TestA::test_below",), p2p=("test_shape.py::TestA::test_inside",))
    seal_tasks.main(["--tasks", str(v1), "--instances", str(v1 / "instances.jsonl"), "--output", str(v2)])
    assert not (v2 / "tasks/demo.shape/repo/test_shape.py").exists()
    assert json.loads((v2 / "sealing.jsonl").read_text())["whole_files"] == 1


def test_a_task_the_grader_cannot_confirm_is_rejected(tmp_path):
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    make_task(v1, p2p=("test_shape.py::test_inside", "test_shape.py::test_missing"))
    seal_tasks.main(["--tasks", str(v1), "--instances", str(v1 / "instances.jsonl"), "--output", str(v2)])
    assert (v2 / "eval.jsonl").read_text() == ""
    assert not json.loads((v2 / "sealing.jsonl").read_text())["original_resolved"]


def test_strip_installed_removes_the_local_package_and_keeps_the_rest(tmp_path):
    site = tmp_path / "venv/lib/python3.12/site-packages"
    for name, text in {"shape/__init__.py": "secret", "shape/__pycache__/__init__.cpython-312.pyc": "secret",
                       "single.py": "secret", "__pycache__/single.cpython-312.pyc": "secret", "other/__init__.py": "",
                       "shape-1.dist-info/METADATA": "Name: shape", "other-1.dist-info/RECORD": "other/__init__.py,,\n",
                       "shape-1.dist-info/direct_url.json": '{"url": "file:///src/shape", "dir_info": {}}',
                       "shape-1.dist-info/RECORD": "../../../bin/shape,,\nshape-1.dist-info/METADATA,,\n"
                                                   "shape/__init__.py,,\nsingle.py,,\n"}.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    assert seal_tasks.strip_installed(tmp_path / "venv") == ["shape/__init__.py", "single.py"]
    assert not (site / "shape").exists() and not (site / "single.py").exists()
    assert not list(site.rglob("*.pyc"))
    assert (site / "other/__init__.py").exists() and (site / "shape-1.dist-info/METADATA").exists()


def test_a_bug_in_a_protected_file_is_rejected(tmp_path):
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    row = make_task(v1)
    row["metadata"]["editable"] = ["other.py"]
    (v1 / "eval.jsonl").write_text(json.dumps(row) + "\n")
    seal_tasks.main(["--tasks", str(v1), "--instances", str(v1 / "instances.jsonl"), "--output", str(v2)])
    assert (v2 / "eval.jsonl").read_text() == ""
    assert "may not edit" in json.loads((v2 / "sealing.jsonl").read_text())["reason"]
