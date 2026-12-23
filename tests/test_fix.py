"""`fix` on an ordinary repository, against a stub model endpoint on loopback."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

import pytest

from coding_agent_rl.cli import main
from coding_agent_rl.fix import source_files

SOURCE = "def total(prices):\n    return sum(prices[1:])\n"


@pytest.fixture
def endpoint(monkeypatch):
    """Answers with the next scripted action; records what it was asked."""
    monkeypatch.setenv("LLM_API_KEY", "dummy")
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append(request)
            action = self.server.actions.pop(0) if self.server.actions else {"tool": "finish"}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"model": "stub", "choices": [{"message": {"content": json.dumps(action)}}],
                                         "usage": {"prompt_tokens": 50, "completion_tokens": 5}}).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.actions, server.requests = [], []
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "shop"
    (root / "tests").mkdir(parents=True)
    (root / "shop.py").write_text(SOURCE, newline="\n")
    (root / "tests" / "test_shop.py").write_text(
        "import sys; sys.path.insert(0, '.')\nfrom shop import total\n\ndef test_total():\n    assert total([1, 2]) == 3\n")
    (root / ".gitignore").write_text(".venv/\n")
    (root / ".venv").mkdir()
    (root / ".venv" / "big.py").write_text("secret = 1\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    return root


def run_fix(endpoint, repo, tmp_path, *extra):
    return main(["fix", "--repo", str(repo), "--issue", "total() drops the first price", "--model", "stub",
                 "--base-url", f"http://127.0.0.1:{endpoint.server_port}/v1", "--allow-local-execution",
                 "--patch", str(tmp_path / "fix.patch"), "--output", str(tmp_path / "runs"), *extra])


def test_writes_a_patch_and_leaves_the_repository_alone(endpoint, repo, tmp_path, capsys):
    endpoint.actions = [{"tool": "read_file", "path": "shop.py"},
                        {"tool": "edit_file", "path": "shop.py", "old": "prices[1:]", "new": "prices"},
                        {"tool": "public_test"}, {"tool": "finish"}]
    code = run_fix(endpoint, repo, tmp_path, "--test", f'"{sys.executable}" -m pytest -q -p no:cacheprovider'
                   if sys.platform != "win32" else "python -m pytest -q -p no:cacheprovider")
    out = capsys.readouterr().out
    assert code == 0, out
    assert "ok   public_test" in out and "finished after 4 steps" in out
    assert (repo / "shop.py").read_text() == SOURCE
    subprocess.run(["git", "apply", str(tmp_path / "fix.patch")], cwd=repo, check=True)
    assert "sum(prices)" in (repo / "shop.py").read_text()
    assert "total() drops the first price" in json.dumps(endpoint.requests[0]["messages"])


def test_no_change_is_reported_as_a_failure(endpoint, repo, tmp_path, capsys):
    endpoint.actions = [{"tool": "edit_file", "path": "tests/test_shop.py", "old": "== 3", "new": "== 2"}, {"tool": "finish"}]
    assert run_fix(endpoint, repo, tmp_path) == 1
    out = capsys.readouterr().out
    assert "fail edit_file" in out and "only permits source edits" in out and "No change was made." in out
    assert not (tmp_path / "fix.patch").exists()


def test_commands_import_the_copy_not_an_installed_original(endpoint, repo, tmp_path):
    """A project installed in place (pip install -e) would otherwise be tested without the agent's changes."""
    (repo / "src").mkdir()
    (repo / "src" / "stock.py").write_text("LEVEL = 1\n")
    endpoint.actions = [{"tool": "run", "command": 'python -c "import shop, stock; print(shop.__file__, stock.__file__)"'}, {"tool": "finish"}]
    run_fix(endpoint, repo, tmp_path)
    result = json.loads(next((tmp_path / "runs").rglob("result.json")).read_text(encoding="utf-8"))
    first = json.loads((Path(result["result_path"]).parent / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first["ok"], first["output"]
    assert first["output"].count("workspace") == 2


FIXED = [{"tool": "edit_file", "path": "shop.py", "old": "prices[1:]", "new": "prices"}, {"tool": "public_test"}, {"tool": "finish"}]
PYTHON = "python" if sys.platform == "win32" else sys.executable


@pytest.mark.parametrize("artifact", [".coverage", "coverage.xml", "htmlcov/index.html", "cache.db"])
def test_what_the_test_command_writes_is_not_part_of_the_patch(endpoint, repo, tmp_path, capsys, artifact):
    """`coverage run -m pytest` leaves a database. It once made the export fail and the repair was lost."""
    endpoint.actions = list(FIXED)
    (repo / "write.py").write_text(f"import pathlib\np = pathlib.Path({artifact!r})\np.parent.mkdir(exist_ok=True)\n"
                                   f"p.write_bytes({b'<text/>' if artifact.endswith(('.xml', '.html')) else bytes([0, 255])!r})\n")
    assert run_fix(endpoint, repo, tmp_path, "--test", f"{Path(PYTHON).as_posix()} write.py") == 0
    assert f"Left out 1 generated file(s): {artifact}" in capsys.readouterr().out
    patch = (tmp_path / "fix.patch").read_text()
    assert "sum(prices)" in patch and artifact not in patch


def test_windows_line_endings_survive(endpoint, repo, tmp_path):
    (repo / "shop.py").write_bytes(SOURCE.replace("\n", "\r\n").encode())
    endpoint.actions = [{"tool": "replace_lines", "path": "shop.py", "start_line": 2, "end_line": 2, "new": "    return sum(prices)"},
                        {"tool": "finish"}]
    assert run_fix(endpoint, repo, tmp_path) == 0
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", str(tmp_path / "fix.patch")], cwd=repo, check=True)
    assert (repo / "shop.py").read_bytes() == b"def total(prices):\r\n    return sum(prices)\r\n"


@pytest.mark.skipif(sys.platform == "win32", reason="no executable bit")
def test_a_script_of_the_project_can_be_the_test_command(endpoint, repo, tmp_path, capsys):
    (repo / "check.sh").write_text("#!/bin/sh\nexit 0\n")
    (repo / "check.sh").chmod(0o755)
    endpoint.actions = list(FIXED)
    assert run_fix(endpoint, repo, tmp_path, "--test", "./check.sh") == 0
    assert "ok   public_test" in capsys.readouterr().out


def test_started_inside_the_repository_nothing_is_written_there(endpoint, repo, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(repo / "tests")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "scratch"))
    (tmp_path / "scratch").mkdir()
    before = {path: path.read_bytes() for path in repo.rglob("*") if path.is_file()}
    endpoint.actions = list(FIXED)
    assert main(["fix", "--repo", "..", "--issue", "x", "--model", "stub", "--allow-local-execution",
                 "--base-url", f"http://127.0.0.1:{endpoint.server_port}/v1"]) == 0
    assert {path: path.read_bytes() for path in repo.rglob("*") if path.is_file()} == before
    patch = tmp_path / "scratch/coding-agent-rl/shop/fix.patch"
    assert patch.is_file() and str(patch) in capsys.readouterr().out


def test_records_kept_inside_the_repository_are_not_copied_back(endpoint, repo):
    for _ in range(2):
        endpoint.actions = list(FIXED)
        assert main(["fix", "--repo", str(repo), "--issue", "x", "--model", "stub", "--allow-local-execution",
                     "--base-url", f"http://127.0.0.1:{endpoint.server_port}/v1", "--output", str(repo / "runs"), "--patch", str(repo / "a.patch")]) == 0
    assert "runs/" not in (repo / "a.patch").read_text()
    assert not list((repo / "runs").glob("*/workspace/runs")) and not list((repo / "runs").glob("*/workspace/a.patch"))


def test_the_harness_patch_is_used_when_the_copy_lost_its_git_data(endpoint, repo, tmp_path):
    command = f'{Path(PYTHON).as_posix()} -c "import shutil; shutil.rmtree(\'.git\', ignore_errors=True)"'
    endpoint.actions = [FIXED[0], {"tool": "run", "command": command}, {"tool": "finish"}]
    if run_fix(endpoint, repo, tmp_path) == 0:   # on Windows some of .git can be locked, and git may still work
        assert "sum(prices)" in (tmp_path / "fix.patch").read_text()


def test_the_copy_follows_git_and_adds_generated_modules(repo):
    (repo / ".gitignore").write_text(".venv/\n_version.py\nsecrets.txt\nbuild/\n")
    for name in ("_version.py", "secrets.txt", "build/shop.py", "tests/_version.py"):
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text("")
    assert source_files(repo) == [".gitignore", "_version.py", "shop.py", "tests/_version.py", "tests/test_shop.py"]


def test_a_missing_repository_is_an_error(tmp_path, capsys):
    assert main(["fix", "--repo", str(tmp_path / "nowhere"), "--issue", "x"]) == 2
    assert "not a directory" in capsys.readouterr().err
