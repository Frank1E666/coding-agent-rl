"""The bubblewrap environment: what a command can reach, and that grading is unchanged by it."""
from dataclasses import replace
import http.server
import os
from pathlib import Path
import sys
import threading
import time

import pytest

from coding_agent_rl.environment import EnvironmentError, create_environment
from coding_agent_rl.runner import run_task
from coding_agent_rl.schema import RunConfig
from coding_agent_rl.tasks import load_tasks

if sys.platform != "linux":
    pytest.skip("bubblewrap is Linux-only", allow_module_level=True)

from coding_agent_rl import sandbox

MANIFEST = Path(__file__).parents[1] / "tasks/local.jsonl"


@pytest.fixture
def ready():
    try:
        sandbox.bubblewrap_version()
    except EnvironmentError as exc:
        if os.environ.get("REQUIRE_BUBBLEWRAP"):   # set in CI, so these tests cannot vanish silently
            raise
        pytest.skip(str(exc))


@pytest.fixture
def env(ready, tmp_path):
    task = load_tasks(MANIFEST, "dev")[0]
    config = RunConfig(provider="openai-compatible", environment="bubblewrap", timeout_seconds=30)
    return create_environment(task, config, tmp_path / "run")


def shell(env, command: str) -> dict:
    return env.execute({"tool": "run", "command": command})


def test_commands_change_the_workspace_copy_and_nothing_else(env):
    result = shell(env, "pwd && echo x > made.txt && ! touch /usr/made 2>/dev/null; touch /etc/made /tmp/made")
    assert result["ok"], result["output"]
    assert result["output"].splitlines()[0] == "/workspace"
    assert (env.workspace / "made.txt").read_text() == "x\n"
    assert not any(Path(name).exists() for name in ("/usr/made", "/etc/made", "/tmp/made"))
    # Only /tmp outlives a command, as in a container: agents put reproduction scripts there.
    assert "No such file" in shell(env, "ls /etc/made")["output"]
    assert "made" in shell(env, "ls /tmp")["output"].split()   # next to mount points, if an interpreter lives under /tmp
    scratch = env.scratch
    env.close()
    assert not scratch.exists()


def test_files_outside_the_workspace_do_not_exist_for_a_command(env, tmp_path):
    secret = tmp_path / "credentials"
    secret.write_text("token")
    for path in (secret, Path(env.task.verifier), Path.home() / ".ssh", env.workspace):
        assert "No such file" in shell(env, f"ls -d {path}")["output"], path
    assert shell(env, "echo $HOME")["output"].strip() == "/tmp"


def test_environment_variables_of_the_harness_stay_outside(env, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "not-for-the-agent")
    assert "not-for-the-agent" not in shell(env, "env; cat /proc/*/environ 2>/dev/null | tr '\\0' '\\n'")["output"]


def test_only_loopback_inside_the_sandbox_is_reachable(env):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        connect = "import socket; socket.create_connection(('127.0.0.1', {}), 2)"
        outside = shell(env, f'python3 -c "{connect.format(server.server_port)}"')
        assert not outside["ok"] and "refused" in outside["output"]
    finally:
        server.shutdown()
    inside = ("import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(); "
              "socket.create_connection(s.getsockname(), 2); print('reached')")
    assert "reached" in shell(env, f'python3 -c "{inside}"')["output"]


def test_a_timeout_ends_every_process_of_the_command(env):
    env.config = replace(env.config, timeout_seconds=1)
    marker = f"4242.{os.getpid()}"
    assert shell(env, f"sleep {marker} & sleep {marker}")["timed_out"]
    time.sleep(0.3)
    running = [path for path in Path("/proc").glob("[0-9]*/cmdline") if marker.encode() in _read(path)]
    assert not running


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError:
        return b""


def test_the_grader_runs_in_the_sandbox_too(env, tmp_path):
    """Graded code is the model's code. Importing it must not touch the host."""
    target = tmp_path / "escaped"
    source = env.workspace / env.task.metadata["editable"][0]
    source.write_text(f"import pathlib\ntry:\n    pathlib.Path({str(target)!r}).write_text('x')\nexcept OSError:\n    pass\n"
                      + source.read_text())
    grade = env.grade()
    assert grade["resolved"] is False and grade["test_results"]["tests_executed"], grade["output"]
    assert not target.exists()


@pytest.mark.parametrize("index", range(2))
def test_scripted_repairs_get_the_same_verdict_as_locally(ready, tmp_path, index):
    task = load_tasks(MANIFEST, "dev")[index]
    results = {kind: run_task(task, RunConfig(environment=kind), tmp_path / kind) for kind in ("local", "bubblewrap")}
    verdicts = {kind: (r["resolved"], r["status"], r["evaluation"]["test_results"]) for kind, r in results.items()}
    assert verdicts["bubblewrap"] == verdicts["local"]
    assert results["bubblewrap"]["resolved"] is True
    assert results["bubblewrap"]["environment_provenance"]["network"] == "none"
    assert Path(results["bubblewrap"]["patch_path"]).read_text() == Path(results["local"]["patch_path"]).read_text()


def test_a_model_may_use_the_sandbox_without_the_local_execution_flag(ready, tmp_path):
    task = load_tasks(MANIFEST, "dev")[0]
    config = RunConfig(provider="openai-compatible", environment="local")
    with pytest.raises(EnvironmentError, match="not sandboxed"):
        create_environment(task, config, tmp_path / "local")
    create_environment(task, replace(config, environment="bubblewrap"), tmp_path / "sandboxed")


def test_missing_bubblewrap_is_reported_before_anything_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
    sandbox.bubblewrap_version.cache_clear()
    try:
        with pytest.raises(EnvironmentError, match="needs Linux and the bwrap program"):
            create_environment(load_tasks(MANIFEST, "dev")[0], RunConfig(environment="bubblewrap"), tmp_path / "run")
        assert not (tmp_path / "run").exists()
    finally:
        sandbox.bubblewrap_version.cache_clear()


def test_readable_roots_bring_the_interpreter_but_never_the_home_directory(tmp_path, monkeypatch):
    base, home = tmp_path / "python/bin", tmp_path / "home"
    venv = tmp_path / "project/.venv"
    for directory in (base, home / "bin", venv / "bin", tmp_path / "tools"):
        directory.mkdir(parents=True)
    (base / "python3").write_text("")
    (venv / "bin/python").symlink_to(base / "python3")
    (venv / "pyvenv.cfg").write_text(f"home = {base}\nversion = 3.12\n")
    (home / "bin/python").write_text("")   # its installation would be the home directory itself
    monkeypatch.setattr(Path, "home", lambda: home)
    roots = sandbox.readable_roots(os.pathsep.join(map(str, (venv / "bin", home / "bin", tmp_path / "tools", "/usr/bin", "relative", "/missing"))))
    assert set(roots) == {str(tmp_path / "python"), str(venv), str(venv / "bin"), str(home / "bin"), str(tmp_path / "tools")}
    assert roots == sorted(roots, key=lambda root: (len(root), root))
