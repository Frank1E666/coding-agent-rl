"""Execution environments and independent grading for the bundled smoke fixtures.

Local execution is deliberately not presented as a security sandbox. Real model
commands require explicit opt-in; Docker is the preferred execution boundary.
"""
from __future__ import annotations

import difflib
import hashlib
import inspect
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from typing import Any

from .schema import RunConfig, Task
from .security import execute_authorized
from .verification import VerificationResult, fixture_outcome


class EnvironmentError(RuntimeError):
    pass


OUTPUT_CAPTURE_BYTES = 100_000


def _safe_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Minimal subprocess environment. A task's `exec_env` PATH is prepended, other keys set."""
    keep = ("PATH", "SystemRoot", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC", "PATHEXT")
    env = {key: os.environ[key] for key in keep if key in os.environ}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    for key, value in (extra or {}).items():
        env[key] = value + os.pathsep + env["PATH"] if key == "PATH" and env.get("PATH") else value
    return env


def _process(command: str | list[str], cwd: Path, timeout: int, *, shell: bool = False,
             env: dict[str, str] | None = None) -> dict[str, Any]:
    started = time.monotonic()
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    with tempfile.TemporaryFile() as output:
        process = subprocess.Popen(command, cwd=cwd, shell=shell, stdout=output,
                                   stderr=subprocess.STDOUT, env=env or _safe_env(), **kwargs)
        timed_out = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            else:
                import signal
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait(timeout=10)
        size = output.seek(0, os.SEEK_END)
        output.seek(0)
        if size <= OUTPUT_CAPTURE_BYTES:
            text = output.read().decode("utf-8", errors="replace")
        else:
            # Keep both ends. Test runners print the failure summary and the
            # traceback last, so a head-only capture hides the useful part.
            half = OUTPUT_CAPTURE_BYTES // 2
            head = output.read(half).decode("utf-8", errors="replace")
            output.seek(size - half)
            tail = output.read(half).decode("utf-8", errors="replace")
            text = (f"{head}\n[output truncated: {size - 2 * half} of {size} bytes omitted "
                    f"from the middle]\n{tail}")
    if timed_out:
        text += f"\n[command timed out after {timeout}s; process tree terminated]"
    return {"output": text, "ok": process.returncode == 0 and not timed_out,
            "returncode": process.returncode, "timed_out": timed_out,
            "output_truncated": size > OUTPUT_CAPTURE_BYTES,
            "duration_seconds": time.monotonic() - started}


def _files(root: Path) -> dict[str, bytes]:
    result = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in {".git", "__pycache__", ".pytest_cache"} for part in rel.parts):
            continue
        if path.is_symlink():
            raise EnvironmentError(f"symlinks are not supported: {rel.as_posix()}")
        if path.is_file():
            result[rel.as_posix()] = path.read_bytes()
    return result


def _editable(relative: str, editable: list[str] | None) -> bool:
    """Grading-time edit policy. _repository_tool repeats it because it ships into containers."""
    if editable is not None:
        return relative in editable
    path = PurePosixPath(relative)
    return not any(part in {"tests", "test", ".git"} for part in path.parts) and not path.name.startswith(("test_", "_private_"))


def _changed_files(baseline: dict[str, bytes], current: dict[str, bytes]) -> set[str]:
    return {name for name in baseline.keys() | current.keys() if baseline.get(name) != current.get(name)}


def _graded_delta(task: Task, changed: set[str], editable) -> tuple[set[str], list[str]]:
    """Split a workspace delta into graded files and protected files.

    By default a protected change invalidates the patch. With metadata
    `grading_scope: editable_only` (real repositories, where test runs leave
    artifacts and agents write reproduction scripts) protected changes are
    left out of the grading tree, as SWE-bench resets test files.
    """
    scope = task.metadata.get("grading_scope")
    if scope not in {None, "editable_only"}:
        raise EnvironmentError(f"unknown grading_scope: {scope!r}")
    protected = sorted(name for name in changed if not editable(name))
    return changed - set(protected), protected


def _write_grading_tree(grading: Path, baseline: dict[str, bytes], current: dict[str, bytes],
                        changed: set[str]) -> None:
    """Apply only the accepted source delta to a pristine copy of the fixture."""
    for name, data in baseline.items():
        path = grading / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for name in changed:
        path = grading / name
        if name in current:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(current[name])
        else:
            path.unlink(missing_ok=True)


def _repository_tool(root: Path, action: dict[str, Any], editable: list[str] | None) -> str:
    """The same bounded file operations run locally and inside task containers."""
    import json
    import os
    from pathlib import Path, PurePosixPath

    root = root.resolve()
    tool = action["tool"]
    page_chars = 16_000

    def target(value: str) -> Path:
        normalized = value.replace("\\", "/")
        relative = PurePosixPath(normalized)
        if not normalized or relative.is_absolute() or ":" in normalized or ".." in relative.parts or any(part.rstrip(". ").lower() == ".git" for part in relative.parts):
            raise PermissionError("path must remain inside the repository; .git is not accessible")
        path = root.joinpath(*relative.parts)
        if path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent != root.parent):
            raise PermissionError("symlink paths are not accessible")
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise PermissionError("path escapes the workspace")
        return resolved

    def header(**metadata: Any) -> str:
        return tool + " " + json.dumps(metadata, ensure_ascii=False)

    def files(scope: Path):
        if scope.is_file():
            yield scope
            return
        if not scope.is_dir():
            raise FileNotFoundError(f"path does not exist: {scope.relative_to(root).as_posix()}")
        for directory, dirs, names in os.walk(scope):
            base = Path(directory)
            dirs[:] = sorted(name for name in dirs if name.rstrip(". ").lower() not in {".git", "__pycache__", ".pytest_cache"} and not (base / name).is_symlink())
            for name in sorted(names):
                path = base / name
                if not path.is_symlink() and path.is_file():
                    yield path

    if tool in {"list_files", "search"}:
        scope = target(action.get("path", "."))
        offset = action.get("offset", 0)
        limit = action.get("limit", 100 if tool == "list_files" else 50)
        maximum = 200 if tool == "list_files" else 100
        if offset < 0 or not 1 <= limit <= maximum:
            raise ValueError(f"{tool} needs offset >= 0 and limit between 1 and {maximum}")
        if tool == "search" and not action["query"]:
            raise ValueError("search query must be non-empty")

        def records():
            for path in files(scope):
                relative = path.relative_to(root).as_posix()
                if tool == "list_files":
                    yield relative
                    continue
                query = action["query"]
                with path.open("rb") as stream:
                    if b"\0" in stream.read(8192):
                        continue  # binary data (e.g. test fixtures) only yields noise
                with path.open(encoding="utf-8", errors="replace") as stream:
                    for number, line in enumerate(stream, 1):
                        position = line.find(query)
                        if position >= 0:
                            text = line.rstrip("\r\n")
                            start = max(0, position - 120)
                            excerpt = text[start:start + 500]
                            if start:
                                excerpt = "[line prefix omitted] " + excerpt
                            if start + 500 < len(text):
                                excerpt += " [line suffix omitted]"
                            yield f"{relative}:{number}: {excerpt}"

        rows: list[str] = []
        size, more = 0, False
        for index, row in enumerate(records()):
            if index < offset:
                continue
            if len(rows) == limit or size + len(row) + 1 > page_chars:
                more = True
                break
            rows.append(row)
            size += len(row) + 1
        metadata = dict(path=scope.relative_to(root).as_posix(), offset=offset,
                        returned=len(rows), has_more=more,
                        next_offset=offset + len(rows) if more else None)
        return header(**metadata) + "\n" + "\n".join(rows)

    path = target(action["path"])
    relative = path.relative_to(root).as_posix()
    if tool == "read_file":
        start = action.get("start_line", 1)
        end = action.get("end_line", start + 99)
        if start < 1 or end < start or end - start >= 200:
            raise ValueError("read_file needs 1 <= start_line <= end_line and at most 200 lines per call")
        rows, size, total, shown_end, clipped = [], 0, 0, None, False
        with path.open(encoding="utf-8") as stream:
            for total, line in enumerate(stream, 1):
                if start <= total <= end:
                    text = line.rstrip("\r\n")
                    if len(text) > 1_000:
                        text = text[:1_000] + " [line truncated after 1000 characters]"
                        clipped = True
                    row = f"{total}: {text}"
                    if size + len(row) + 1 <= page_chars and (shown_end is None or shown_end == total - 1):
                        rows.append(row)
                        size += len(row) + 1
                        shown_end = total
        next_line = shown_end + 1 if shown_end is not None and shown_end < total else None
        return header(path=relative, total_lines=total, start_line=start if rows else None,
                      end_line=shown_end, next_start_line=next_line,
                      truncated_line_content=clipped) + "\n" + "\n".join(rows)

    if tool not in {"write_file", "edit_file", "replace_lines"}:
        raise ValueError(f"unknown environment tool: {tool}")
    parts = path.relative_to(root).parts
    if tool in {"edit_file", "replace_lines"} and not path.is_file():
        # Not a policy question: say the file is missing (models hallucinate paths).
        raise ValueError(f"path does not exist: {relative}. Use list_files or search to find the file that defines this code.")
    permitted = relative in editable if editable is not None else not any(part in {"tests", "test", ".git"} for part in parts) and not path.name.startswith(("test_", "_private_"))
    if not permitted:
        if not path.exists():
            raise PermissionError(f"this task only edits existing source files, so {relative} cannot be created. "
                                  "Run scratch code with the run tool instead (for example python -c ...).")
        raise PermissionError("this task only permits source edits; tests and verifier are protected")
    if tool == "replace_lines":
        # Line numbers come from read_file output, so nothing has to be copied
        # exactly; small models rarely reproduce multi-line anchors verbatim.
        start, end = action["start_line"], action["end_line"]
        original = path.read_bytes().decode("utf-8")
        lines = original.splitlines(keepends=True)
        if not 1 <= start <= end <= len(lines):
            raise ValueError(f"replace_lines needs 1 <= start_line <= end_line <= {len(lines)}; {relative} has "
                             f"{len(lines)} lines. Read the current lines first: numbers shift after every edit.")
        eol = "\r\n" if lines[start - 1].endswith("\r\n") else "\n"
        body = action["new"].splitlines()
        replacement = "".join(line + eol for line in body)
        path.write_bytes(("".join(lines[:start - 1]) + replacement + "".join(lines[end:])).encode("utf-8"))
        shift = len(body) - (end - start + 1)
        return (f"Replaced lines {start}-{end} of {relative} with {len(body)} line(s); later lines moved by "
                f"{shift:+d}. Re-read before another line-based edit.")
    if tool == "write_file":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(action["content"], encoding="utf-8")
        return f"Wrote {relative}"
    content = path.read_text(encoding="utf-8")
    old = action["old"]
    if not old:
        raise ValueError("edit_file old must be non-empty")
    matches = content.count(old)
    if matches != 1:
        needle = old if matches else next((line for line in old.splitlines() if line.strip()), old)
        positions, offset = [], 0
        for _ in range(5):
            position = content.find(needle, offset)
            if position < 0:
                break
            line_number = content.count("\n", 0, position) + 1
            column = position - content.rfind("\n", 0, position)
            positions.append(f"line {line_number}, column {column}")
            offset = position + len(needle)
        hint = ("Matching block starts" if matches else "First nonempty old line occurs") + ": " + "; ".join(positions) if positions else "No anchor found; read the current file before editing."
        if matches > 1:
            hint += ". Add a neighbouring line that differs between the matches (for example the enclosing def line) to old"
        elif not positions:
            # Small models often paraphrase the anchor; show the nearest real lines.
            import difflib
            lines = content.splitlines()
            anchor = needle.strip()
            scored = sorted(((difflib.SequenceMatcher(None, anchor, line.strip()).ratio(), number, line)
                             for number, line in enumerate(lines, 1) if line.strip()), reverse=True)[:3]
            close = [f"line {number}: {line.strip()[:160]}" for ratio, number, line in scored if ratio >= 0.5]
            if close:
                hint = "No exact anchor. Closest lines in this file: " + " | ".join(close)
            hint += ". If the code lives in another file, use search to find it"
        raise ValueError(f"edit_file old must match exactly once; found {matches}. No file changed. {hint}. Use read_file on {relative} around these lines, then include enough exact surrounding text in old to match once.")
    new = action["new"]
    if new == old:
        return f"Unchanged {relative}: old and new are identical."
    path.write_text(content.replace(old, new, 1), encoding="utf-8")
    return f"Edited {relative}"


_FILE_TOOL_SOURCE = "from __future__ import annotations\n" + inspect.getsource(_repository_tool)

# Runs inside the task container: `python -c _GIT_SNAPSHOT tree|diff <base>`.
# Staging into a throwaway index leaves the agent's index alone. The old
# `git add -N` in patch() changed the revision of an unchanged tree whenever
# the agent had created a file. `write-tree` names the working-tree content
# (tracked plus untracked, minus ignored), so a `git add` or `git commit` by
# the agent does not change it either. Keep this compatible with old testbeds.
_GIT_SNAPSHOT = r'''import os, shutil, subprocess, sys, tempfile
mode, base = sys.argv[1], sys.argv[2]
env = dict(os.environ)
def git(*args):
    # Git warnings go to stderr, which the host merges into stdout. Keep them out of the patch.
    proc = subprocess.run(('git',) + args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        sys.stderr.buffer.write(proc.stderr)
        sys.exit(proc.returncode)
    return proc.stdout
source = os.path.join(os.path.abspath(git('rev-parse', '--git-dir').decode().strip()), 'index')
scratch = tempfile.mkdtemp()
try:
    env['GIT_INDEX_FILE'] = os.path.join(scratch, 'index')
    if os.path.exists(source):
        # copy2 keeps the index mtime. A fresh mtime would hide "racily clean"
        # entries, so a same-size rewrite within one second could be missed.
        shutil.copy2(source, env['GIT_INDEX_FILE'])
    git('add', '-A', '--', '.')
    out = git('write-tree') if mode == 'tree' else git('diff', '--cached', '--binary', base, '--')
finally:
    shutil.rmtree(scratch, ignore_errors=True)
sys.stdout.buffer.write(out)
'''


def _verification_command(python: str) -> tuple[list[str], str]:
    """Require a completed test run, not just a subprocess that exits with zero.

    Isolated mode (-I) keeps the candidate tree off sys.path while the grader
    imports its own modules, so a repository file such as unittest.py or
    json.py cannot replace them. The tree is added afterwards for the
    verifier's imports. Code under test still runs in this process and can
    tamper with it, so the verdict is evidence about honest repairs only.
    """
    marker = "CODING_AGENT_GRADE_" + uuid.uuid4().hex
    code = (
        "import json,os,runpy,sys,types,unittest\n" + inspect.getsource(VerificationResult) + "\n"
        "sys.path.insert(0,os.getcwd())\n"
        "ns=runpy.run_path('_private_verifier.py',run_name='private_verifier'); "
        "suite=unittest.defaultTestLoader.loadTestsFromModule(types.SimpleNamespace(**ns)); "
        "result=unittest.TextTestRunner(stream=sys.stdout,verbosity=2,resultclass=VerificationResult).run(suite); "
        "print(" + repr(marker) + "+json.dumps({'tests_run':result.testsRun,'failures':len(result.failures),"
        "'errors':len(result.errors),'skipped':len(result.skipped),'successful':result.wasSuccessful(),"
        "'tests_executed':result.tests_executed()}))"
    )
    return [python, "-I", "-B", "-c", code], marker


def _verified(result: dict[str, Any], marker: str) -> tuple[bool | None, dict[str, Any] | None]:
    """An incomplete verifier has no outcome, even when its process exits zero."""
    if not result["ok"] or result["output"].count(marker) != 1:
        return None, None
    line = next(line for line in result["output"].splitlines() if marker in line)
    try:
        verdict = json.loads(line.partition(marker)[2])
        return fixture_outcome(verdict), verdict
    except ValueError:
        return None, None


def _memory_limited(command: str | list[str], config: RunConfig) -> str | list[str]:
    """Apply the run's data-segment limit to one local command through the shell's ulimit.

    A candidate whose tests allocate without bound otherwise drives the shared
    container into its OOM killer, which can take other attempts or the model
    server with it (replication run, 2026-11-11: three test processes passed
    20 GB). Past the limit Python raises MemoryError and the test fails. The
    wrapper is a shell builtin, not preexec_fn, because rollout pools start
    commands from many threads.
    """
    if config.command_memory_mb is None or os.name == "nt":
        return command
    limit = f"ulimit -d {config.command_memory_mb * 1024}"
    if isinstance(command, str):
        return f"{limit} && {command}"
    return ["/bin/sh", "-c", f'{limit} && exec "$0" "$@"', *command]


def _task_timeout(task: Task, config: RunConfig) -> int:
    """The task's test-suite limit, set at admission from measured test time, else the run's command limit.

    It bounds the verifier and the agent's public_test and run commands. A
    candidate that hangs its tests otherwise holds a synchronous rollout batch
    for the full command limit at every call (round 2: up to 13 extra minutes
    per step).
    """
    value = task.metadata.get("test_timeout_seconds", config.timeout_seconds)
    if type(value) is not int or value <= 0:
        raise EnvironmentError("test_timeout_seconds must be a positive integer")
    return value


def _stage_verifier(source: Path, grading: Path) -> str:
    data = source.read_bytes()
    (grading / "_private_verifier.py").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _fixture_grade(result: dict[str, Any], marker: str, verifier_sha256: str, started: float,
                   memory_limited: bool = False) -> dict[str, Any]:
    if result["output"].count(marker) > 1:
        # The grader prints one verdict line, and the marker is created at
        # grading time. A second copy came from the candidate's code.
        return {"resolved": False, "status": "invalid_patch",
                "output": "Verdict marker printed more than once: the candidate wrote to the grading channel.\n"
                          + result["output"], "test_results": None,
                "duration_seconds": time.monotonic() - started}
    if result["timed_out"]:
        # Admitted tests finish in seconds on the clean tree, so a verifier at
        # the limit was hung by the candidate's code: a failed repair. Leaving
        # it ungraded would drop it from its RL group, making a hung test
        # suite cheaper than a failing one.
        return {"resolved": False, "status": "unresolved", "timed_out": True, "output": result["output"],
                "duration_seconds": time.monotonic() - started,
                "grading_inputs": {"kind": "fixture", "verifier_sha256": verifier_sha256}}
    resolved, verdict = _verified(result, marker)
    if resolved is None and memory_limited and "MemoryError" in result["output"]:
        # The run's memory limit stopped the candidate's code before a verdict:
        # a failed repair, for the same reason as a timeout. Printing the word
        # cannot help a candidate, since ungraded only ever becomes a failure.
        return {"resolved": False, "status": "unresolved", "memory_exceeded": True, "output": result["output"],
                "duration_seconds": time.monotonic() - started,
                "grading_inputs": {"kind": "fixture", "verifier_sha256": verifier_sha256}}
    status = "grading_error" if resolved is None else "resolved" if resolved else "unresolved"
    grade = {"resolved": resolved, "status": status, "output": result["output"],
             "test_results": verdict, "duration_seconds": time.monotonic() - started}
    if resolved is not None:
        grade["grading_inputs"] = {"kind": "fixture", "verifier_sha256": verifier_sha256}
    return grade


class LocalEnvironment:
    def __init__(self, task: Task, config: RunConfig, run_dir: Path):
        self.task, self.config = task, config
        self.provenance = {"kind": "local"}
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        source = Path(task.repo).resolve()
        if not source.is_dir():
            raise EnvironmentError(f"task repository does not exist: {source}")
        self.baseline = _files(source)
        self.workspace = self.run_dir / "workspace"
        if self.workspace.exists():
            raise EnvironmentError(f"refusing to overwrite an existing workspace: {self.workspace}")
        shutil.copytree(source, self.workspace, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"))
        self.workdir = str(self.workspace)
        self._git_init()

    def _git_init(self) -> None:
        # Keep file bytes as they are. Git for Windows converts line endings unless the repository says otherwise.
        for command in (["git", "init", "-q"], ["git", "config", "core.autocrlf", "false"], ["git", "config", "core.safecrlf", "false"],
                        ["git", "add", "--", "."],
                        ["git", "-c", "user.name=Budget Agent", "-c", "user.email=local@invalid", "commit", "-qm", "Fixture baseline"]):
            result = _process(command, self.workspace, 30)
            if not result["ok"]:
                raise EnvironmentError(f"could not initialize task repository: {result['output']}")

    def _editable(self, relative: str) -> bool:
        return _editable(relative, self.task.metadata.get("editable"))

    def _launch(self, command: str | list[str], cwd: Path, timeout: int, *, shell: bool = False,
                env: dict[str, str] | None = None) -> dict[str, Any]:
        """Start one agent or grader command. The sandboxed environment overrides only this."""
        return _process(command, cwd, timeout, shell=shell, env=env)

    def _command_env(self) -> dict[str, str]:
        """Agent commands see the task's interpreter; `{workspace}` names this attempt's copy."""
        extra = {key: str(value).replace("{workspace}", self.workdir)
                 for key, value in (self.task.metadata.get("exec_env") or {}).items()}
        policy = self.task.metadata.get("network_policy")
        if policy == "deny":
            # Best effort, not a sandbox: well-behaved clients (pip, curl, wget,
            # git, requests) honour these, raw sockets do not. Blocks fetching
            # the upstream fix, a reward hack seen in large-scale code RL.
            # Loopback stays open: test suites start local servers. Until round 13
            # it was closed, and h11's public_test failed even on correct code.
            dead = "http://127.0.0.1:9"
            extra.update({name: dead for name in ("http_proxy", "https_proxy", "all_proxy",
                                                   "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")})
            local = "localhost,127.0.0.1,::1"
            extra.update(no_proxy=local, NO_PROXY=local, PIP_NO_INDEX="1", GIT_TERMINAL_PROMPT="0")
        elif policy is not None:
            raise EnvironmentError(f"unknown network_policy: {policy!r}")
        return _safe_env(extra)

    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        return execute_authorized(action, self.config, self.task, self._execute)

    def _execute(self, action: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        try:
            tool = action.get("tool")
            if tool in {"read_file", "list_files", "search", "write_file", "edit_file", "replace_lines"}:
                text = _repository_tool(self.workspace, action, self.task.metadata.get("editable"))
            elif tool == "run":
                return self._launch(_memory_limited(str(action["command"]), self.config), self.workspace,
                                    _task_timeout(self.task, self.config), shell=True, env=self._command_env())
            elif tool == "public_test":
                return self._launch(_memory_limited(self.task.test_command, self.config), self.workspace,
                                    _task_timeout(self.task, self.config), env=self._command_env())
            elif tool == "diff":
                text = self.patch()
            else:
                raise EnvironmentError(f"unknown environment tool: {tool}")
            return {"output": text[:100_000], "ok": True, "duration_seconds": time.monotonic() - started}
        except PermissionError as exc:
            return {"output": str(exc), "ok": False, "policy_denial": "repository_boundary",
                    "duration_seconds": time.monotonic() - started}
        except (KeyError, ValueError, OSError, EnvironmentError) as exc:
            return {"output": str(exc), "ok": False, "duration_seconds": time.monotonic() - started}

    def revision(self) -> str:
        digest = hashlib.sha256()
        for name, data in _files(self.workspace).items():
            digest.update(name.encode("utf-8") + b"\0" + data + b"\0")
        return digest.hexdigest()[:16]

    def patch(self) -> str:
        current = _files(self.workspace)
        chunks = []
        for name in sorted(self.baseline.keys() | current.keys()):
            before, after = self.baseline.get(name), current.get(name)
            if before == after:
                continue
            # A patch line ends at LF. CR and Unicode separators are file data.
            try:
                original = io.StringIO((before or b"").decode("utf-8"), newline="\n").readlines()
                modified = io.StringIO((after or b"").decode("utf-8"), newline="\n").readlines()
            except UnicodeDecodeError as exc:
                if before is not None and self._editable(name):  # graded source must never be exported lossily
                    raise EnvironmentError(f"Cannot export non-UTF-8 fixture file as a text patch: {name}") from exc
                # Not graded, or new (e.g. a coverage database a test run wrote): record it as git
                # does instead of failing the export and with it the whole attempt's grade.
                chunks.append(f"Binary files {'a/' + name if before is not None else '/dev/null'} and "
                              f"{'b/' + name if after is not None else '/dev/null'} differ\n")
                continue
            diff = difflib.unified_diff(original, modified,
                fromfile=f"a/{name}" if before is not None else "/dev/null",
                tofile=f"b/{name}" if after is not None else "/dev/null")
            for line in diff:
                chunks.append(line)
                if not line.endswith("\n"):
                    chunks.append("\n\\ No newline at end of file\n")
        return "".join(chunks)

    def grade(self) -> dict[str, Any]:
        started = time.monotonic()
        try:
            current = _files(self.workspace)
            graded, protected = _graded_delta(self.task, _changed_files(self.baseline, current), self._editable)
            if protected and self.task.metadata.get("grading_scope") != "editable_only":
                return {"resolved": False, "status": "invalid_patch", "output": f"Protected files changed: {', '.join(protected)}", "duration_seconds": time.monotonic() - started}
            verifier = Path(self.task.verifier).resolve()
            if not verifier.is_file():
                raise EnvironmentError("task has no independent verifier")
            with tempfile.TemporaryDirectory(prefix="grade-", dir=self.run_dir) as directory:
                grading = Path(directory)
                _write_grading_tree(grading, self.baseline, current, graded)
                verifier_sha256 = _stage_verifier(verifier, grading)
                command, marker = _verification_command(sys.executable)
                result = self._launch(_memory_limited(command, self.config), grading, _task_timeout(self.task, self.config))
            grade = _fixture_grade(result, marker, verifier_sha256, started,
                                   memory_limited=self.config.command_memory_mb is not None)
            if protected:
                grade["ignored_changes"] = protected
            return grade
        except (OSError, EnvironmentError) as exc:
            return {"resolved": None, "status": "infrastructure_error", "output": str(exc), "duration_seconds": time.monotonic() - started}

    def close(self) -> None:
        pass


class DockerEnvironment:
    """Container execution; task solutions are graded after the agent stops."""
    def __init__(self, task: Task, config: RunConfig, run_dir: Path):
        self.task, self.config = task, config
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.container = f"coding-agent-rl-{uuid.uuid4().hex[:12]}"
        self.local: LocalEnvironment | None = None
        self.workdir = task.workdir if task.kind == "swebench" else "/workspace"
        image = task.image if task.kind == "swebench" else config.docker_image
        if not image:
            raise EnvironmentError("Docker image is required")
        if task.kind == "swebench":
            expected = str(task.metadata.get("base_commit", ""))
            if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", expected):
                raise EnvironmentError("SWE-bench base_commit must be a full commit SHA")
        command = ["docker", "run", "-d", "--name", self.container, "--network", "none", "--cpus", "2", "--memory", "4g", "--pids-limit", "256", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "-w", self.workdir]
        if task.kind != "swebench":
            self.local = LocalEnvironment(task, config, self.run_dir)
            command += ["--mount", f"type=bind,source={self.local.workspace},target=/workspace"]
        command += [image, "sh", "-c", "while true; do sleep 3600; done"]
        result = _process(command, self.run_dir, max(60, config.timeout_seconds))
        if not result["ok"]:
            self.close()
            raise EnvironmentError(f"Docker startup failed; start the Linux engine and pre-pull the image. {result['output']}")
        identity = _process(["docker", "inspect", "--format", "{{.Image}}", self.container], self.run_dir, 15)
        image_id = identity["output"].strip()
        if not identity["ok"] or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            self.close()
            raise EnvironmentError("Cannot record the actual Docker image identity")
        self.provenance = {"kind": "docker", "requested_image": image, "image_id": image_id}
        if task.kind == "swebench":
            # The official grader applies patches to the image's setup checkout.
            # Keep that same source tree and exclude setup changes from our patch.
            revision = self._exec(["git", "rev-parse", "HEAD"])
            self.base_commit = revision["output"].strip()
            if not revision["ok"] or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", self.base_commit):
                self.close()
                raise EnvironmentError("SWE-bench image returned an invalid checkout commit")
            ancestry = self._exec(["git", "merge-base", "--is-ancestor", expected, self.base_commit])
            if not ancestry["ok"]:
                self.close()
                raise EnvironmentError("SWE-bench image checkout does not descend from task base_commit")
            self.provenance.update(task_base_commit=expected, image_checkout=self.base_commit)

    def _exec(self, command: list[str]) -> dict[str, Any]:
        # The image brings its own interpreter, so a task's PATH does not apply here; its other settings do.
        settings = [part for key, value in (self.task.metadata.get("exec_env") or {}).items() if key != "PATH"
                    for part in ("-e", f"{key}={str(value).replace('{workspace}', self.workdir)}")]
        result = _process(["docker", "exec", *settings, "-w", self.workdir, self.container, *command], self.run_dir, self.config.timeout_seconds)
        if result.get("timed_out"):
            # Killing docker exec alone does not terminate container processes.
            _process(["docker", "kill", self.container], self.run_dir, 15)
        return result

    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        return execute_authorized(action, self.config, self.task, self._execute)

    def _execute(self, action: dict[str, Any]) -> dict[str, Any]:
        if self.local is not None and action.get("tool") not in {"run", "public_test"}:
            return self.local._execute(action)
        tool = action.get("tool")
        if tool in {"run", "public_test"}:
            # Official SWE-bench images activate testbed through root's bash profile.
            shell = "bash" if self.task.kind == "swebench" else "sh"
            command = shlex.join(self.task.test_command) if tool == "public_test" else str(action["command"])
            return self._exec([shell, "-lc", command])
        if tool == "diff":
            return {"output": self.patch(), "ok": True, "duration_seconds": 0.0}
        # Inline file tools run inside the container, not on the host. The payload
        # travels as argv JSON rather than shell interpolation.
        code = _FILE_TOOL_SOURCE + '''
import json, sys
from pathlib import Path
try:
    print(_repository_tool(Path.cwd(), json.loads(sys.argv[1]), json.loads(sys.argv[2])))
except PermissionError as exc:
    print(str(exc))
    sys.exit(77)
except (KeyError, ValueError, OSError) as exc:
    print(str(exc))
    sys.exit(1)
'''
        result = self._exec(["python", "-c", code, json.dumps(action, ensure_ascii=False), json.dumps(self.task.metadata.get("editable"))])
        if result.get("returncode") == 77:
            result["policy_denial"] = "repository_boundary"
        return result

    def revision(self) -> str:
        if self.local is not None:
            return self.local.revision()
        # Name the tree inside the container so the bounded tool-output capture
        # cannot make two large working trees look identical.
        result = self._exec(["python", "-c", _GIT_SNAPSHOT, "tree", self.base_commit])
        if not result["ok"]:
            raise EnvironmentError("cannot compute repository revision")
        digest = result["output"].strip()
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", digest):
            raise EnvironmentError("repository revision returned an invalid digest")
        return digest[:16]

    def patch(self) -> str:
        if self.local is not None:
            return self.local.patch()
        result = self._exec(["python", "-c", _GIT_SNAPSHOT, "diff", self.base_commit])
        if not result["ok"]:
            raise EnvironmentError("cannot export repository patch")
        if result.get("output_truncated"):
            raise EnvironmentError("repository patch exceeds the 100000-byte capture limit; refusing to export a truncated patch")
        return result["output"]

    def grade(self) -> dict[str, Any]:
        if self.task.kind == "swebench":
            return {"resolved": None, "status": "pending_official_evaluation", "output": "Export predictions and run the official SWE-bench harness.", "duration_seconds": 0.0}
        assert self.local is not None
        # Never execute model-modified code on the host in Docker mode.
        started = time.monotonic()
        current = _files(self.local.workspace)
        graded, protected = _graded_delta(self.task, _changed_files(self.local.baseline, current), self.local._editable)
        if protected and self.task.metadata.get("grading_scope") != "editable_only":
            return {"resolved": False, "status": "invalid_patch", "output": f"Protected files changed: {', '.join(protected)}", "duration_seconds": time.monotonic() - started}
        with tempfile.TemporaryDirectory(prefix="grade-", dir=self.run_dir) as directory:
            grading = Path(directory)
            _write_grading_tree(grading, self.local.baseline, current, graded)
            verifier_sha256 = _stage_verifier(Path(self.task.verifier), grading)
            grader_name = f"budget-grade-{uuid.uuid4().hex[:12]}"
            verifier_command, marker = _verification_command("python")
            command = ["docker", "run", "--rm", "--name", grader_name, "--network", "none", "--cpus", "2", "--memory", "2g", "--pids-limit", "128", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--mount", f"type=bind,source={grading},target=/workspace,readonly", "-w", "/workspace", "-e", "PYTHONDONTWRITEBYTECODE=1", self.provenance["image_id"], *verifier_command]
            result = _process(command, self.run_dir, _task_timeout(self.task, self.config))
            if result.get("timed_out"):
                _process(["docker", "rm", "-f", grader_name], self.run_dir, 15)
        if result.get("returncode") in {125, 126, 127} and not result.get("timed_out"):
            return {"resolved": None, "status": "infrastructure_error", "output": result["output"], "test_results": None, "duration_seconds": time.monotonic() - started}
        grade = _fixture_grade(result, marker, verifier_sha256, started)
        if protected:
            grade["ignored_changes"] = protected
        return grade

    def close(self) -> None:
        _process(["docker", "rm", "-f", self.container], self.run_dir, 15)


def create_environment(task: Task, config: RunConfig, run_dir: Path) -> LocalEnvironment | DockerEnvironment:
    if config.environment == "docker":
        return DockerEnvironment(task, config, run_dir)
    if task.kind == "swebench":
        raise EnvironmentError("SWE-bench tasks require environment=docker")
    if config.environment == "bubblewrap":
        from .sandbox import BubblewrapEnvironment
        return BubblewrapEnvironment(task, config, run_dir)
    if config.provider != "scripted" and not config.allow_local_execution:
        raise EnvironmentError("Local execution is not sandboxed. Use Docker, --environment bubblewrap on Linux, "
                               "or explicitly set allow_local_execution=true.")
    return LocalEnvironment(task, config, run_dir)
