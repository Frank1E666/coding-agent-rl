"""`fix` on an ordinary repository, against a stub model endpoint on loopback."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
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


def test_the_copy_follows_git(repo):
    assert source_files(repo) == [".gitignore", "shop.py", "tests/test_shop.py"]


def test_a_missing_repository_is_an_error(tmp_path, capsys):
    assert main(["fix", "--repo", str(tmp_path / "nowhere"), "--issue", "x"]) == 2
    assert "not a directory" in capsys.readouterr().err
