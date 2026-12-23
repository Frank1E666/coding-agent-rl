"""`coding-agent-rl fix`: run the agent on an ordinary repository and hand back a patch."""
from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

from .runner import run_task
from .schema import Event, RunConfig, Task

# A repair needs more room than the evaluation smoke defaults. Flags and --config still win. The default
# tokenizer counts UTF-8 bytes, three to four per token, so this context is about 25,000 to 30,000 tokens.
DEFAULTS = {"strategy": "recent", "repeat_policy": "stop", "context_tokens": 100_000, "total_tokens": 2_000_000,
            "max_output_tokens": 4096, "max_steps": 40, "timeout_seconds": 300, "api_max_retries": 5}
SKIP = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
        ".hypothesis", "htmlcov"}
ARTIFACTS = (".pyc", "coverage.xml", ".coverage", "junit.xml")   # written by test runs, in case .gitignore does not list them


def source_files(repo: Path) -> list[str]:
    """Tracked and new files git would show, plus generated modules next to them that git ignores (a
    `_version.py`, for one: the package cannot be imported without it). Without git, everything outside
    caches and environments."""
    def listed(*options: str) -> list[str] | None:
        result = subprocess.run(["git", "ls-files", "-z", "--exclude-standard", *options], cwd=repo, capture_output=True)
        return result.stdout.decode("utf-8", "surrogateescape").split("\0") if result.returncode == 0 else None

    names = listed("--cached", "--others")
    if names is None:
        names = [path.relative_to(repo).as_posix() for path in repo.rglob("*")
                 if not SKIP & set(path.relative_to(repo).parts)]
    else:
        packages = {name.rpartition("/")[0] for name in names if name.endswith(".py")}
        names += [name for name in listed("--others", "--ignored", "--directory") or []   # whole ignored folders end with /
                  if name.endswith(".py") and name.rpartition("/")[0] in packages]
    return sorted({name for name in names if name and (repo / name).is_file() and not (repo / name).is_symlink()})


def workspace_patch(workspace: Path) -> tuple[bytes, list[str]]:
    """What changed since the copy was made, as git shows it, and the new binary files left out of it.

    Going through git keeps line endings, honours the project's own ignore rules, and is what
    `git apply` reads. The file tools only write text, so a new binary file comes from a test run.
    """
    def git(*arguments: str) -> bytes:
        return subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false", *arguments],
                              cwd=workspace, check=True, capture_output=True).stdout

    base = git("rev-list", "--max-parents=0", "HEAD").decode().split()[0]
    git("add", "-A")
    added = git("diff", "--cached", "--numstat", "-z", "--no-renames", "--diff-filter=A", base).decode("utf-8", "surrogateescape")
    rows = [row.split("\t", 2) for row in added.split("\0") if row]   # "-" instead of a line count marks a binary file
    artifacts = sorted(name for lines, _, name in rows if lines == "-" or SKIP & set(name.split("/")) or name.endswith(ARTIFACTS))
    return git("diff", "--cached", "--binary", base, "--", ".", *(f":(exclude,literal){name}" for name in artifacts)), artifacts


def show(event: Event) -> None:
    action = {key: value for key, value in event.action.items() if key != "tool"}
    first = next((line for line in event.output.splitlines() if line.strip()), "")
    detail = json.dumps(action, ensure_ascii=False) if action else ""
    print(f"{event.step:>3} {'ok  ' if event.ok else 'fail'} {event.action['tool']:<13} {detail[:90]}")
    if not event.ok:
        print(f"         {first[:110]}")


def fix_repository(args: Namespace, load_config: Callable[[Namespace], RunConfig]) -> int:
    repo = args.repo.resolve()
    if not repo.is_dir():
        raise ValueError(f"not a directory: {repo}")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")   # a patch can hold characters the terminal cannot show
    name = re.sub(r"[^A-Za-z0-9_.-]", "-", repo.name).lstrip(".-_") or "repository"
    # Nothing is written into the repository by default, wherever the command is started.
    inside = Path.cwd().resolve().is_relative_to(repo)
    args.output = args.output or (Path(tempfile.gettempdir()) / "coding-agent-rl" / name if inside else Path("runs/fix"))
    args.patch = args.patch or (args.output / "fix.patch" if inside else Path("fix.patch"))
    issue = Path(args.issue[1:]).read_text(encoding="utf-8") if args.issue.startswith("@") else args.issue
    if args.config is None:
        for name, value in DEFAULTS.items():
            if getattr(args, name) is None:
                setattr(args, name, value)
        if args.allow_local_execution and args.environment is None:
            args.environment = "local"
    config = load_config(args)
    output = args.output.resolve()
    names = [name for name in source_files(repo) if not (repo / name).is_relative_to(output) and repo / name != args.patch.resolve()]
    if not names:
        raise ValueError(f"no source files found in {repo}")
    with tempfile.TemporaryDirectory(prefix="coding-agent-fix-") as scratch:
        copy = Path(scratch) / "repo"
        for file in names:
            (copy / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(repo / file, copy / file)   # with its mode: the test command can be a script of the project
        task = Task(id=name, issue=issue, split="dev",
                    repo=str(copy), test_command=shlex.split(args.test) or
                    ["python", "-c", "print('No test command was given. Use the run tool to check your change.')"],
                    # An editable install points at the original repository; the tests must import the copy.
                    metadata={"exec_env": {"PYTHONPATH": os.pathsep.join(["{workspace}/src", "{workspace}"])}})
        print(f"{len(names)} files copied from {repo}; model {config.model or config.provider}")
        result = run_task(task, config, args.output, on_event=show)
    try:
        patch, artifacts = workspace_patch(Path(result["patch_path"]).parent / "workspace")
    except (subprocess.SubprocessError, OSError, IndexError):   # the agent damaged the copy's git data, or never got a copy
        patch, artifacts = Path(result["patch_path"]).read_bytes(), []
    print(f"\n{result['status']} after {result['steps']} steps, {result['total_tokens']} tokens"
          + (f": {result['error']}" if result["error"] else ""))
    if artifacts:
        print(f"Left out {len(artifacts)} generated file(s): {', '.join(artifacts[:5])}")
    if not patch:
        print("No change was made.")
        return 1
    args.patch.parent.mkdir(parents=True, exist_ok=True)
    args.patch.write_bytes(patch)
    print(f"{patch.decode('utf-8', 'replace')}\nWrote {args.patch}. Review it, then apply it with: git -C {shlex.quote(str(repo))} apply {shlex.quote(str(args.patch.resolve()))}")
    return 0
