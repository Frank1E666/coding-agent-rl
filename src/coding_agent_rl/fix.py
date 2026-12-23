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
import tempfile

from .runner import run_task
from .schema import Event, RunConfig, Task

# A repair needs more room than the evaluation smoke defaults. Flags and --config still win. The default
# tokenizer counts UTF-8 bytes, three to four per token, so this context is about 25,000 to 30,000 tokens.
DEFAULTS = {"strategy": "recent", "repeat_policy": "stop", "context_tokens": 100_000, "total_tokens": 2_000_000,
            "max_output_tokens": 4096, "max_steps": 40, "timeout_seconds": 300, "api_max_retries": 5}
SKIP = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox"}


def source_files(repo: Path) -> list[str]:
    """Tracked and new files git would show; without git, everything outside caches and environments."""
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=repo,
                            capture_output=True)
    if listed.returncode == 0:
        names = [name for name in listed.stdout.decode("utf-8", "surrogateescape").split("\0") if name]
    else:
        names = [path.relative_to(repo).as_posix() for path in repo.rglob("*")
                 if not SKIP & set(path.relative_to(repo).parts)]
    return sorted({name for name in names if (repo / name).is_file() and not (repo / name).is_symlink()})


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
    issue = Path(args.issue[1:]).read_text(encoding="utf-8") if args.issue.startswith("@") else args.issue
    if args.config is None:
        for name, value in DEFAULTS.items():
            if getattr(args, name) is None:
                setattr(args, name, value)
        if args.allow_local_execution and args.environment is None:
            args.environment = "local"
    config = load_config(args)
    names = source_files(repo)
    if not names:
        raise ValueError(f"no source files found in {repo}")
    with tempfile.TemporaryDirectory(prefix="coding-agent-fix-") as scratch:
        copy = Path(scratch) / "repo"
        for name in names:
            (copy / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repo / name, copy / name)
        task = Task(id=re.sub(r"[^A-Za-z0-9_.-]", "-", repo.name).lstrip(".-_") or "repository", issue=issue, split="dev",
                    repo=str(copy), test_command=shlex.split(args.test) or
                    ["python", "-c", "print('No test command was given. Use the run tool to check your change.')"],
                    # An editable install points at the original repository; the tests must import the copy.
                    metadata={"exec_env": {"PYTHONPATH": os.pathsep.join(["{workspace}/src", "{workspace}"])}})
        print(f"{len(names)} files copied from {repo}; model {config.model or config.provider}")
        result = run_task(task, config, args.output, on_event=show)
    patch = Path(result["patch_path"]).read_text(encoding="utf-8")
    print(f"\n{result['status']} after {result['steps']} steps, {result['total_tokens']} tokens"
          + (f": {result['error']}" if result["error"] else ""))
    if not patch:
        print("No change was made.")
        return 1
    args.patch.write_text(patch, encoding="utf-8", newline="\n")
    print(f"{patch}\nWrote {args.patch}. Review it, then apply it with: git -C {shlex.quote(str(repo))} apply {shlex.quote(str(args.patch.resolve()))}")
    return 0
