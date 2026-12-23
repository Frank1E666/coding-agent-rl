"""Take the answers out of the agent's reach: failing tests and installed copies of the original code.

    python scripts/seal_tasks.py --tasks TASKS_V1 --instances instances.jsonl --output TASKS_V2 [--venvs VENVS]

TASKS_V1 is the output of build_swesmith_local.py. There the agent's workspace still holds the
tests that fail because of the bug, and public_test runs the grader's own files. This script writes
the same tasks again with
  1. the failing tests removed from the repository the agent sees, with the helpers and data only
     they used, and with generated and backup files (coding_agent_rl.sealing),
  2. public_test limited to the test files that still have something to run,
  3. a verifier that carries the original files and restores them in the grading tree,
and, with --venvs, deletes the package under test and pip from each task environment: the build
installs the clean code there for its metadata, and pip carries a copy of tomli.

Every task is then checked through the harness itself. On the unrepaired code public_test must pass
and the grader must fail; with the original source restored the grader must pass. Beyond
public_test, every test pytest finds in the workspace and every doctest in a text file is run on
both versions of the code. Whatever fails only on the unrepaired one gives the bug away: it is
removed too, and the checks start over. If that does not settle a task, whole test files are
removed, as SWE-smith does, and a task that still fails is rejected.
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

from build_swesmith_local import VERIFIER, run, run_tests, test_environment
from coding_agent_rl.environment import LocalEnvironment, _files
from coding_agent_rl.schema import RunConfig, Task
from coding_agent_rl.sealing import WHOLE_FILE, SealedFile, by_file, leftovers, pack, seal_files

# A failing test here only loops over files, each input with its expected result next to it.
# Those files are the test, so they go with it: repository -> (test file, folder).
DATA_DRIVEN = {"hukkin__tomli": ("tests/test_data.py", "tests/data/")}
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
    """Delete the package that was installed from a local clone, except its metadata, and pip, which vendors tomli."""
    removed = []
    for path in [*venv.glob("lib/python*/site-packages/pip"), *venv.glob("lib/python*/site-packages/pip-*.dist-info"), *venv.glob("bin/pip*")]:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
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


def seal(row: dict, source: Path, output: Path, whole_files: bool, exposed: set[str]) -> tuple[dict, dict[str, list[str]]]:
    """Write the sealed task directory; return its manifest row and what was removed from which file.

    `exposed` holds test IDs and text files that an earlier check found to give the bug away.
    """
    spec = read_spec(source / row["verifier"])
    files = _files(source / row["repo"])
    editable = row["metadata"]["editable"]
    whole = {name for name in exposed if name in files}
    folders = []
    for repo, (test, folder) in DATA_DRIVEN.items():
        if row["metadata"]["source_repo"].startswith(repo) and test in by_file(spec["fail_to_pass"]):
            whole |= {test, *(name for name in files if name.startswith(folder))}
            folders.append(folder)
    sealed = seal_files(files, [*spec["fail_to_pass"], *(exposed - whole)], protected=editable, collected=spec["files"], whole=whole)
    if whole_files:
        sealed = {name: SealedFile(None, [WHOLE_FILE]) for name in sealed}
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
    removed = {name: file.removed for name, file in sealed.items() if name not in leftovers(files)}
    for folder in folders:   # hundreds of files: count them
        removed = {folder: [f"<{sum(name.startswith(folder) for name in removed)} files>"],
                   **{name: parts for name, parts in removed.items() if not name.startswith(folder)}}
    metadata = {**row["metadata"], "suite": "swesmith-local-v2-sealed", "grader_paths": [spec["plugin_dir"]],
                "sealed": {"files": len(removed), "whole_files": sum(names == [WHOLE_FILE] for names in removed.values())}}
    return {**row, "test_command": [*options, *visible] if visible else ["python", "-c", NO_TESTS], "metadata": metadata}, removed


# Runs with the task's interpreter: `python -c DOCTESTS file ...` prints the line numbers of failing examples per file.
DOCTESTS = """import doctest, json, sys
failing = {}
for name in sys.argv[1:]:
    lines = failing[name] = []
    try:
        test = doctest.DocTestParser().get_doctest(open(name, encoding='utf-8').read(), {'__name__': '__main__'}, name, name, 0)
    except ValueError:
        continue
    runner = doctest.DocTestRunner(verbose=False, optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
    runner.report_failure = lambda out, test, example, got: lines.append(example.lineno + 1)
    runner.report_unexpected_exception = lambda out, test, example, error: lines.append(example.lineno + 1)
    runner.run(test, out=lambda text: None)
sys.__stdout__.write(json.dumps(failing))
"""


def observe(tree: Path, spec: dict, files: list[str] | None = None) -> tuple[set[str], dict[str, set[int]]]:
    """Passing tests anywhere in the workspace, and the failing doctest examples of its text files."""
    venv, plugin = Path(spec["python"]).parent.parent, Path(spec["plugin_dir"])
    tests = run_tests(tree, venv, plugin, files or [], spec["import_name"], timeout=300)["outcomes"]
    texts = [name for name, data in _files(tree).items() if not name.endswith(".py") and b">>>" in data and b"\0" not in data]
    examples = {}
    if texts:
        listed = run([spec["python"], "-c", DOCTESTS, *texts], cwd=tree, env=test_environment(tree, venv, plugin), timeout=300, check=False)
        examples = {name: set(lines) for name, lines in json.loads(listed.stdout or "{}").items()}
    return {test for test, outcome in tests.items() if outcome == "passed"}, examples


def check(row: dict, output: Path, patch: str) -> dict:
    """Run public_test and the grader through the harness on the unrepaired and the original source, then look
    for anything else in the workspace that fails only on the unrepaired one."""
    task = Task(**{**row, "repo": str(output / row["repo"]), "verifier": str(output / row["verifier"])})
    config = RunConfig(provider="scripted", environment="local", timeout_seconds=300)
    spec = read_spec(output / row["verifier"])
    with tempfile.TemporaryDirectory(prefix="seal-") as scratch:
        env = LocalEnvironment(task, config, Path(scratch) / "run")
        public = env.execute({"tool": "public_test"})
        broken = env.grade()
        passing_before, examples_before = observe(env.workspace, spec)
        diff = Path(scratch) / "bug.patch"
        diff.write_text(patch, encoding="utf-8")
        reverted = run(["git", "apply", "-R", "--whitespace=nowarn", str(diff)], cwd=env.workspace, check=False)
        repaired = env.grade()
        passing_after, examples_after = observe(env.workspace, spec)
    counted = re.search(r"(\d+) passed", public["output"])
    # Docstrings of the source under repair are its documentation and stay (coding_agent_rl.sealing).
    exposed = sorted({test for test in passing_after - passing_before if test.partition("::")[0] not in row["metadata"]["editable"]}
                     | {name for name, lines in examples_before.items() if lines - examples_after.get(name, set())})
    return {"id": row["id"], "public_test_ok": public["ok"], "visible_tests": int(counted.group(1)) if counted else 0,
            "bug_resolved": broken["resolved"], "original_resolved": repaired["resolved"], "exposed": exposed,
            "ok": bool(public["ok"] and broken["resolved"] is False and reverted.returncode == 0 and repaired["resolved"] and not exposed),
            **({} if public["ok"] else {"tail": public["output"][-800:]})}


def process(row: dict, source: Path, output: Path, patch: str) -> tuple[dict | None, dict]:
    changed = [line[len("+++ b/"):] for line in patch.splitlines() if line.startswith("+++ b/")]
    if not set(changed) <= set(row["metadata"]["editable"]):   # e.g. gpxpy tasks whose bug sits in test.py
        return None, {"id": row["id"], "ok": False, "reason": "the bug is in a file the agent may not edit", "files": changed,
                      "split": row["split"], "repo": row["metadata"]["source_repo"]}
    failures: list[str] = []
    exposed: set[str] = set()
    for whole_files in (False, True):
        for _ in range(4):   # suites with timing tests can fail once on a loaded machine, and removing one copy can reveal another
            sealed, removed = seal(row, source, output, whole_files, exposed)
            report = {**check(sealed, output, patch), "rule": "whole files" if whole_files else "failing tests",
                      "split": row["split"], "repo": row["metadata"]["source_repo"], "found_by_check": sorted(exposed), "removed": removed}
            if report["ok"]:
                return sealed, report
            exposed |= set(report["exposed"])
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
                      "found_by_check": {r["id"]: r["found_by_check"] for r in reports if r["ok"] and r["found_by_check"]},
                      "rejected": {r["id"]: r["reason"] for r in sorted(reports, key=lambda r: r["id"]) if not r["ok"]}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
