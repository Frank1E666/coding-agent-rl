"""The GPU drivers close what shows a solution while agents run, and always give the permissions back."""
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

import pytest

AUTODL = Path(__file__).resolve().parents[1] / "scripts" / "autodl"
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")


OPEN = {"swesmith-sealed", "venvs", "interp", "python", "tokenizers", "work", "work/round14", "work/home", "coding-agent-rl",
        "coding-agent-rl/src"}
CLOSED = {"swesmith", "swesmith-src", "incoming", "work/round8", "work/smoke", "coding-agent-rl/docs", "coding-agent-rl/tasks",
          "coding-agent-rl.round13_verifier",
          # Found on the host on 2026-12-23. A list of what to close had missed them.
          "budget-agent.round5", "check-2d5debd", "hidden_eval", "swesmith.base-python-1825"}


@pytest.fixture
def host(tmp_path):
    """A host directory tree, with stand-ins for the two commands that need root."""
    agent = tmp_path / "agent"
    for name in (*OPEN, *CLOSED):
        (agent / name).mkdir(parents=True, exist_ok=True)
        (agent / name).chmod(0o755)
    (agent / "work/round8").chmod(0o775)
    (tmp_path / "archive").mkdir()
    (agent / "work/round5").symlink_to(tmp_path / "archive")
    commands = tmp_path / "bin"
    commands.mkdir()
    for name, body in {"chown": "exit 0", "setpriv": '[ -n "$READABLE" ] && exit 0; exit 1'}.items():
        (commands / name).write_text(f"#!/bin/sh\n{body}\n")
        (commands / name).chmod(0o755)
    return agent


def bash(host, script, **env):
    return subprocess.run([shutil.which("bash"), "-c", f'set -euo pipefail\nAGENT={host} CODE={host}/coding-agent-rl\n. {AUTODL}/hide_answers.sh\n{script}'],
                          capture_output=True, text=True, timeout=30,
                          env={"PATH": f"{host.parent / 'bin'}:{os.environ['PATH']}", "READABLE": "", **env})


def modes(host):
    return {path.relative_to(host).as_posix(): stat.S_IMODE(path.stat().st_mode)
            for path in sorted(host.rglob("*")) if path.is_dir() and not path.is_symlink()}


HIDE = 'mapfile -t ANSWERS < <(answer_dirs round14); hide_answers "${ANSWERS[@]}"'


def test_closes_every_answer_and_restores_each_mode(host):
    before = modes(host)
    result = bash(host, f"{HIDE}; stat -c '%a %n' {host}/* {host}/work/* {host}/coding-agent-rl/*; restore_answers")
    assert result.returncode == 0, result.stderr
    during = {line.split()[1].removeprefix(f"{host}/"): line.split()[0] for line in result.stdout.splitlines()}
    assert {name for name, mode in during.items() if mode == "700"} == CLOSED
    assert {name for name, mode in during.items() if mode == "755"} >= OPEN
    assert modes(host) == before and before["work/round8"] == 0o775
    assert not (host / "closed_dirs.txt").exists()


def test_a_killed_run_is_repaired_by_the_next_one(host):
    before = modes(host)
    assert bash(host, f"{HIDE}; kill -9 $$").returncode == -9
    assert modes(host) != before
    # The next driver restores before it records anything, so it cannot record the closed modes as original.
    assert bash(host, f"restore_answers; {HIDE}; restore_answers").returncode == 0
    assert modes(host) == before


def test_a_directory_that_stays_readable_stops_the_run(host):
    result = bash(host, HIDE, READABLE="1")
    assert result.returncode != 0 and "still readable for the rollout user" in result.stderr


@pytest.mark.parametrize("driver", ["round14_sealed.sh", "round15_sealed_grpo.sh"])
def test_the_sealed_drivers_restore_before_hiding_and_before_the_checks(driver):
    text = (AUTODL / driver).read_text(encoding="utf-8")
    first_hide, last_pool = text.index("hide_answers \"${ANSWERS[@]}\""), text.rindex("run_pool.sh")
    assert text.index("restore_answers   #") < first_hide < last_pool
    assert last_pool < text.index("restore_answers", last_pool) < text.index("regrade_hidden.py")
    trap = next(line for line in text.splitlines() if line.startswith("trap "))
    assert trap.index("restore_answers") < trap.index("stop_vllm")   # permissions come back even if vLLM hangs
