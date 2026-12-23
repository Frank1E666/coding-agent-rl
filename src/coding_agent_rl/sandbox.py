"""Isolation without a Docker daemon: agent commands and the grader start inside bubblewrap.

A command sees a read-only system, the interpreters on its PATH, one writable copy of the repository,
mounted at the task's `workdir`, and a /tmp that lasts as long as the attempt. It has its own process and
network namespaces (loopback works, nothing else does) and no home directory, so it can reach neither
credentials nor the graders, the other tasks or another attempt. The grader gets a new, empty /tmp.
File tools run in the harness process, which confines them to the workspace itself. The kernel is
shared: this is a boundary for a model's mistakes and shortcuts, not for a kernel exploit.
"""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from .environment import EnvironmentError, LocalEnvironment, _process, _safe_env
from .schema import RunConfig, Task

SYSTEM_LINKS = ("/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")
# Enough of /etc for the dynamic loader, user lookups and local time. Nothing here is a credential.
SYSTEM_FILES = ("/etc/alternatives", "/etc/group", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d",
                "/etc/localtime", "/etc/nsswitch.conf", "/etc/passwd")


def _system_arguments() -> list[str]:
    arguments = ["--ro-bind", "/usr", "/usr"]
    for name in SYSTEM_LINKS:
        path = Path(name)
        if path.is_symlink():
            arguments += ["--symlink", os.readlink(path), name]
        elif path.is_dir():
            arguments += ["--ro-bind", name, name]
    for name in SYSTEM_FILES:
        arguments += ["--ro-bind-try", name, name]
    return arguments


def _python_prefixes(directory: Path) -> list[Path]:
    """The installations behind a Python in `directory`: its virtual environment and the base interpreter."""
    python = next((directory / name for name in ("python", "python3") if (directory / name).exists()), None)
    if python is None:
        return []
    prefixes = [python.resolve().parent.parent]
    configuration = directory.parent / "pyvenv.cfg"
    if configuration.is_file():
        prefixes.append(directory.parent)
        for line in configuration.read_text(encoding="utf-8", errors="replace").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "home":
                prefixes.append(Path(value.strip()).parent)
    return prefixes


def readable_roots(search_path: str) -> list[str]:
    """Host directories outside /usr that programs on `search_path` need, shortest first.

    Each entry itself, plus the whole installation when it holds a Python. Never the home directory
    or a parent of it, whatever is on PATH.
    """
    roots: set[Path] = set()
    for entry in search_path.split(os.pathsep):
        directory = Path(entry)
        if entry and directory.is_absolute() and directory.is_dir():
            roots.update([directory, *_python_prefixes(directory)])
    system = [Path("/usr"), *(Path(name) for name in SYSTEM_LINKS)]
    home = Path.home().resolve()
    return sorted((str(root) for root in roots
                   if not home.is_relative_to(root.resolve()) and not any(root.is_relative_to(known) for known in system)),
                  key=lambda root: (len(root), root))


def sandbox_command(command: str | list[str], *, writable: Path, workdir: str, env: dict[str, str],
                    read_only: list[str], scratch: Path | None = None, shell: bool = False) -> list[str]:
    """The bubblewrap command line that runs `command` with `writable` at `workdir` and `scratch` at /tmp."""
    arguments = ["bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--cap-drop", "ALL", "--clearenv",
                 *_system_arguments(), "--proc", "/proc", "--dev", "/dev",
                 *(["--bind", str(scratch), "/tmp"] if scratch else ["--tmpfs", "/tmp"])]
    for path in read_only:
        arguments += ["--ro-bind", path, path]
    arguments += ["--bind", str(writable), workdir, "--chdir", workdir]
    for key, value in {"HOME": "/tmp", **env}.items():
        arguments += ["--setenv", key, value]
    if isinstance(command, str):
        if not shell:
            raise ValueError("a string command needs shell=True")
        command = [shutil.which("bash") or "/bin/sh", "-c", command]
    return [*arguments, "--", *command]


@lru_cache(maxsize=1)
def bubblewrap_version() -> str:
    """Raise with the reason when this machine cannot start a sandbox; otherwise return the version."""
    if sys.platform != "linux" or shutil.which("bwrap") is None:
        raise EnvironmentError("environment=bubblewrap needs Linux and the bwrap program (package: bubblewrap)")
    probe = subprocess.run(sandbox_command(["true"], writable=Path("/usr/share"), workdir="/workspace", env={"PATH": "/usr/bin:/bin"},
                                           read_only=[]), capture_output=True, text=True, timeout=30)
    if probe.returncode:
        raise EnvironmentError("bwrap cannot create a sandbox here; unprivileged user namespaces may be disabled: "
                               + probe.stderr.strip()[:300])
    return subprocess.run(["bwrap", "--version"], capture_output=True, text=True, timeout=30).stdout.strip()


class BubblewrapEnvironment(LocalEnvironment):
    """A local attempt whose commands, tests and grader all run in a sandbox."""

    def __init__(self, task: Task, config: RunConfig, run_dir: Path):
        version = bubblewrap_version()
        super().__init__(task, config, run_dir)
        self.workdir = task.workdir
        self.scratch = Path(tempfile.mkdtemp(prefix="scratch-", dir=self.run_dir))
        self.provenance = {"kind": "bubblewrap", "version": version, "network": "none", "workdir": self.workdir}

    def _launch(self, command: str | list[str], cwd: Path, timeout: int, *, shell: bool = False,
                env: dict[str, str] | None = None) -> dict[str, Any]:
        read_only = readable_roots(self._command_env()["PATH"])
        scratch: Path | None = self.scratch
        if env is None:  # the grader: the harness's own interpreter and the files its verifier names
            env, scratch = _safe_env(), None
            read_only += [path for path in (*readable_roots(str(Path(sys.executable).parent)),
                                            *self.task.metadata.get("grader_paths", [])) if path not in read_only]
        return _process(sandbox_command(command, writable=cwd, workdir=self.workdir, env=env, read_only=read_only,
                                        scratch=scratch, shell=shell), cwd, timeout)

    def close(self) -> None:
        shutil.rmtree(self.scratch, ignore_errors=True)
