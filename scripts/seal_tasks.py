"""Take the answers out of the agent's reach: failing tests and installed copies of the original code.

    python scripts/seal_tasks.py --tasks TASKS_V1 --instances instances.jsonl --output TASKS_V2 [--venvs VENVS]

TASKS_V1 is the output of build_swesmith_local.py. There the agent's workspace still holds the
tests that fail because of the bug, and public_test runs the grader's own files. This script writes
the same tasks again with
  1. the failing test functions removed from the repository the agent sees (coding_agent_rl.sealing),
  2. public_test limited to the test files that still have something to run,
  3. a verifier that carries the original test files and restores them in the grading tree,
and, with --venvs, deletes the package under test from each task environment: the build installs the
clean code there for its metadata, so the unmodified source was one `cat` away.

Every task is then checked through the harness itself. On the unrepaired code public_test must pass
(nothing visible reveals the bug) and the grader must fail; with the original source restored the
grader must pass. A task that fails a check is sealed again with whole test files removed, as
SWE-smith does, and rejected if that does not help.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import concurrent.futures
import json
from pathlib import Path
import re
import shutil
import tempfile

from build_swesmith_local import VERIFIER, run
from coding_agent_rl.environment import LocalEnvironment, _files
from coding_agent_rl.schema import RunConfig, Task
from coding_agent_rl.sealing import SealedFile, by_file, pack, seal_files

NO_TESTS = ("print('No existing test covers this task. Write your own check of the reported behaviour and run it "
            "with the run tool.')")


def read_spec(verifier: Path) -> dict:
    """The JSON the builder embedded in a private verifier."""
    for node in ast.parse(verifier.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "SPEC":
            assert isinstance(node.value, ast.Call)
            return json.loads(ast.literal_eval(node.value.args[0]))
    raise ValueError(f"{verifier}: no SPEC")


def strip_installed(venv: Path) -> list[str]:
    """Delete the files of the package that was installed from a local clone; keep its metadata."""
    removed = []
    for metadata in sorted(venv.glob("lib/python*/site-packages/*.dist-info")):
        origin = metadata / "direct_url.json"
        if not origin.is_file() or not json.loads(origin.read_text())["url"].startswith("file://"):
            continue
        site = metadata.parent
        for line in (metadata / "RECORD").read_text().splitlines():
            name = line.split(",")[0]
            path = site / name
            if ".." in Path(name).parts or name.startswith(metadata.name) or not path.is_file():
                continue
            path.unlink()
            removed.append(name)
            for cached in (path.parent / "__pycache__").glob(f"{path.stem}.*.pyc"):
                cached.unlink()   # bytecode decompiles to the original code
        folders = {parent for name in removed for parent in (site / name).parents if site in parent.parents}
        for folder in sorted(folders | {folder / "__pycache__" for folder in folders}, key=lambda f: -len(f.parts)):
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
    return removed


def visible_files(spec: dict, sealed: dict[str, SealedFile], editable: list[str]) -> list[str]:
    """Admitted test files that still hold a passing test, without source files whose doctests expose the bug."""
    failing = by_file(spec["fail_to_pass"])
    passing = by_file(spec["pass_to_pass"])
    kept = []
    for name in spec["files"]:
        if name in sealed and sealed[name].text is None or name in failing and name in editable:
            continue
        if passing.get(name, set()) - failing.get(name, set()):
            kept.append(name)
    return kept


def seal(row: dict, source: Path, output: Path, whole_files: bool) -> dict:
    """Write the sealed task directory; return its manifest row."""
    spec = read_spec(source / row["verifier"])
    files = _files(source / row["repo"])
    editable = row["metadata"]["editable"]
    sealed = seal_files(files, spec["fail_to_pass"], protected=editable, collected=spec["files"])
    if whole_files:
        sealed = {name: SealedFile(None, ["<whole file>"]) for name in sealed}
    target = output / "tasks" / row["id"]
    if target.exists():
        shutil.rmtree(target)
    for name, data in files.items():
        text = sealed[name].text if name in sealed else None
        if name in sealed and text is None:
            continue
        path = target / "repo" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if text is None else text.encode("utf-8"))
    spec["sealed"] = pack({name: files[name] for name in sealed})
    spec["plugin_dir"] = str((output / "plugin").resolve())   # the unsealed tasks may be unreadable for the agent's user
    (target / "verify.py").write_text(VERIFIER.format(instance_id=row["id"], spec=json.dumps(spec)), encoding="utf-8")
    visible = visible_files(spec, sealed, editable)
    options = [part for part in row["test_command"] if part not in spec["files"]]
    metadata = {**row["metadata"], "suite": "swesmith-local-v2-sealed", "grader_paths": [spec["plugin_dir"]],
                "sealed": {"files": len(sealed), "whole_files": sum(s.text is None for s in sealed.values())}}
    return {**row, "test_command": [*options, *visible] if visible else ["python", "-c", NO_TESTS], "metadata": metadata}


def check(row: dict, output: Path, patch: str) -> dict:
    """Run public_test and the grader through the harness on the unrepaired and the original source."""
    task = Task(**{**row, "repo": str(output / row["repo"]), "verifier": str(output / row["verifier"])})
    config = RunConfig(provider="scripted", environment="local", timeout_seconds=300)
    with tempfile.TemporaryDirectory(prefix="seal-") as scratch:
        env = LocalEnvironment(task, config, Path(scratch) / "run")
        public = env.execute({"tool": "public_test"})
        broken = env.grade()
        diff = Path(scratch) / "bug.patch"
        diff.write_text(patch, encoding="utf-8")
        reverted = run(["git", "apply", "-R", "--whitespace=nowarn", str(diff)], cwd=env.workspace, check=False)
        repaired = env.grade()
    counted = re.search(r"(\d+) passed", public["output"])
    return {"id": row["id"], "public_test_ok": public["ok"], "visible_tests": int(counted.group(1)) if counted else 0,
            "bug_resolved": broken["resolved"], "original_resolved": repaired["resolved"],
            "ok": bool(public["ok"] and broken["resolved"] is False and reverted.returncode == 0 and repaired["resolved"]),
            **({} if public["ok"] else {"tail": public["output"][-800:]})}


def process(row: dict, source: Path, output: Path, patch: str) -> tuple[dict | None, dict]:
    changed = [line[len("+++ b/"):] for line in patch.splitlines() if line.startswith("+++ b/")]
    if not set(changed) <= set(row["metadata"]["editable"]):   # e.g. gpxpy tasks whose bug sits in test.py
        return None, {"id": row["id"], "ok": False, "reason": "the bug is in a file the agent may not edit", "files": changed,
                      "split": row["split"], "repo": row["metadata"]["source_repo"]}
    failures = []
    for whole_files in (False, True):
        sealed = seal(row, source, output, whole_files)
        for _ in range(2):   # a second look: suites with timing tests can fail once on a loaded machine
            report = {**check(sealed, output, patch), "rule": "whole files" if whole_files else "failing tests",
                      "split": row["split"], "repo": row["metadata"]["source_repo"], **sealed["metadata"]["sealed"]}
            if report["ok"]:
                return sealed, report
            failures.append(report.pop("tail", ""))
    return None, {**report, "reason": "a check failed", "tails": failures}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, required=True, help="output directory of build_swesmith_local.py")
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--venvs", type=Path, help="task environments to strip of the package under test")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.venvs:
        for venv in sorted(path for path in args.venvs.iterdir() if (path / "bin").is_dir()):
            print(json.dumps({"venv": venv.name, "removed_files": len(strip_installed(venv))}), flush=True)
    patches = {row["instance_id"]: row["patch"] for row in map(json.loads, args.instances.read_text().splitlines())}
    manifests = {split: args.tasks / f"{split}.jsonl" for split in ("train", "eval")}
    rows = [json.loads(line) for path in manifests.values() for line in path.read_text().splitlines()]
    shutil.copytree(args.tasks / "plugin", args.output / "plugin", dirs_exist_ok=True)
    kept, reports = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(process, row, args.tasks, args.output, patches[row["id"]]) for row in rows]
        for job in concurrent.futures.as_completed(jobs):
            sealed, report = job.result()
            reports.append(report)
            print(json.dumps(report), flush=True)
            if sealed:
                kept.append(sealed)
    for split in manifests:
        (args.output / f"{split}.jsonl").write_text("".join(
            json.dumps(row) + "\n" for row in sorted(kept, key=lambda r: r["id"]) if row["split"] == split))
    (args.output / "sealing.jsonl").write_text("".join(
        json.dumps(report) + "\n" for report in sorted(reports, key=lambda r: r["id"])))
    print(json.dumps({"tasks": len(rows), "sealed": len(kept), "rules": dict(Counter(r["rule"] for r in reports if r["ok"])),
                      "without_visible_tests": sum(r["ok"] and r["visible_tests"] == 0 for r in reports),
                      "rejected": {r["id"]: r["reason"] for r in sorted(reports, key=lambda r: r["id"]) if not r["ok"]}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
