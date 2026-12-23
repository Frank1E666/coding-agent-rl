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
    assert report["removed"] == {"test_shape.py": ["test_below", "LOW_CASES"]} and report["found_by_check"] == []
    assert '"sealed": 1' in capsys.readouterr().out


def test_other_copies_of_the_failing_test_are_found_and_removed(tmp_path):
    """What the reviewer of 2026-12-23 found by hand: copies in package metadata, backups, documents and other tests."""
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    make_task(v1)
    repo = v1 / "tasks/demo.shape/repo"
    example = "Usage\n-----\n\n>>> from shape import clamp\n>>> clamp(3, 0, 9)\n3\n"
    (repo / "guide.rst").write_text(example + ">>> clamp(-5, 0, 9)\n0\n")
    (repo / "README.rst").write_text(example)
    (repo / "shape.egg-info").mkdir()
    (repo / "shape.egg-info/PKG-INFO").write_text(example + ">>> clamp(-5, 0, 9)\n0\n")
    (repo / "test_shape.py.orig").write_text(TESTS)
    (repo / "test_more.py").write_text("from shape import clamp\n\ndef test_floor():\n    assert clamp(-1, 0, 9) == 0\n\n"
                                       "def test_ceiling():\n    assert clamp(10, 0, 9) == 9\n")
    seal_tasks.main(["--tasks", str(v1), "--instances", str(v1 / "instances.jsonl"), "--output", str(v2)])
    report = json.loads((v2 / "sealing.jsonl").read_text())
    assert report["ok"] and report["found_by_check"] == ["guide.rst", "test_more.py::test_floor"]
    seen = v2 / "tasks/demo.shape/repo"
    assert sorted(path.name for path in seen.iterdir()) == ["README.rst", "shape.py", "test_more.py", "test_shape.py"]
    assert "test_ceiling" in (seen / "test_more.py").read_text() and "test_floor" not in (seen / "test_more.py").read_text()
    restored = seal_tasks.read_spec(v2 / "tasks/demo.shape/verify.py")["sealed"]
    assert set(restored) == {"guide.rst", "shape.egg-info/PKG-INFO", "test_more.py", "test_shape.py", "test_shape.py.orig"}


def test_the_files_of_a_data_driven_test_go_with_it(tmp_path):
    source, output = tmp_path / "v1", tmp_path / "v2"
    row = make_task(source, f2p=("tests/test_data.py::test_valid",), p2p=())
    data = source / row["repo"] / "tests/data/valid"
    data.mkdir(parents=True)
    (data / "a.toml").write_text("a = 1\n")
    (data / "a.json").write_text('{"a": 1}')
    (data.parents[1] / "test_data.py").write_text("def test_valid():\n    pass\n\ndef test_invalid():\n    pass\n")
    row["metadata"]["source_repo"] = "hukkin__tomli.443a0c1b"
    _, removed = seal_tasks.seal(row, source, output, whole_files=False, exposed=set())
    assert removed == {"tests/data/": ["<2 files>"], "tests/test_data.py": ["<whole file>"]}
    assert not (output / "tasks/demo.shape/repo/tests").exists()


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
    assert json.loads((v2 / "sealing.jsonl").read_text())["removed"] == {"test_shape.py": ["<whole file>"]}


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
                       "pip/_vendor/tomli/_parser.py": "a copy of tomli", "pip-26.dist-info/RECORD": "",
                       "shape-1.dist-info/direct_url.json": '{"url": "file:///src/shape", "dir_info": {}}',
                       "shape-1.dist-info/RECORD": "../../../bin/shape,,\nshape-1.dist-info/METADATA,,\n"
                                                   "shape/__init__.py,,\nsingle.py,,\n"}.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    assert seal_tasks.strip_installed(tmp_path / "venv") == ["shape/__init__.py", "single.py"]
    assert not (site / "shape").exists() and not (site / "single.py").exists()
    assert not list(site.rglob("*.pyc")) and not list(site.glob("pip*"))
    assert (site / "other/__init__.py").exists() and (site / "shape-1.dist-info/METADATA").exists()


def test_a_bug_in_a_protected_file_is_rejected(tmp_path):
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    row = make_task(v1)
    row["metadata"]["editable"] = ["other.py"]
    (v1 / "eval.jsonl").write_text(json.dumps(row) + "\n")
    seal_tasks.main(["--tasks", str(v1), "--instances", str(v1 / "instances.jsonl"), "--output", str(v2)])
    assert (v2 / "eval.jsonl").read_text() == ""
    assert "may not edit" in json.loads((v2 / "sealing.jsonl").read_text())["reason"]
