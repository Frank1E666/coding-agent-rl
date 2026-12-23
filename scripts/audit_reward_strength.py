"""Score every task's tests before training: which wrong programs would they reward?

    python scripts/audit_reward_strength.py run --tasks TASKS_V1 --originals CLONES --manifest eval.jsonl \\
        --output docs/data/reward_strength/eval.jsonl [--only TASK_ID ...]
    python scripts/audit_reward_strength.py score --audit docs/data/reward_strength/eval.jsonl \\
        --labels docs/data/reward_strength/weak_fixes.json

`run` builds the partial repairs and mutants of coding_agent_rl.reward_strength for each task and runs
the task's admitted tests on them. It uses the unsealed tasks, whose repositories hold all tests, and
executes only the project's own code with small edits, never a model's. `score` compares the result
with the weak repairs found by hand in rounds 1 to 10, under the rule frozen in
docs/ANALYSIS_REWARD_STRENGTH.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import tempfile
import time

from build_swesmith_local import test_environment
from coding_agent_rl.reward_strength import mutants, partial_repairs
from coding_agent_rl.selection import auc
from seal_tasks import read_spec


def survives(tree: Path, spec: dict, limit: float) -> bool:
    """True when every admitted test passes, i.e. the task's reward would be 1."""
    with tempfile.TemporaryDirectory() as scratch:
        outcomes = Path(scratch) / "outcomes.json"
        env = test_environment(tree, Path(spec["python"]).parent.parent, Path(spec["plugin_dir"]), outcomes)
        command = [spec["python"], "-m", "pytest", "-x", "-p", spec["plugin"], "-p", "no:cacheprovider", "-q", "--tb=no",
                   "--color=no", *spec["files"]]
        process = subprocess.Popen(command, cwd=tree, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   start_new_session=True)
        try:
            process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, 9)
            process.wait()
            return False
        if not outcomes.exists():
            return False
        observed = json.loads(outcomes.read_text())["outcomes"]
    return all(observed.get(test) == "passed" for test in spec["fail_to_pass"] + spec["pass_to_pass"])


def audit(row: dict, tasks: Path, originals: Path) -> dict:
    spec = read_spec(tasks / row["verifier"])
    source = tasks / row["repo"]
    clean = originals / row["id"].rsplit(".", 1)[0]
    changed = [name for name in row["metadata"]["editable"]
               if (clean / name).is_file() and (clean / name).read_bytes() != (source / name).read_bytes()]
    if len(changed) != 1:
        raise ValueError(f"{row['id']}: expected one changed source file, found {changed}")
    name = changed[0]
    original, buggy = (path.read_bytes().decode("utf-8") for path in (clean / name, source / name))
    report: dict = {"id": row["id"], "split": row["split"], "file": name}
    with tempfile.TemporaryDirectory(prefix="audit-") as scratch:
        tree = Path(scratch) / "repo"
        shutil.copytree(source, tree)

        def accepted(text: str, limit: float) -> bool:
            (tree / name).write_bytes(text.encode("utf-8"))
            return survives(tree, spec, limit)

        started = time.monotonic()
        if not accepted(original, 120):
            raise ValueError(f"{row['id']}: the original source does not pass")
        limit = max(10.0, 6 * (time.monotonic() - started))
        for kind, variants in (("partial", partial_repairs(original, buggy)), ("mutants", mutants(original, buggy))):
            survivors = [v.label for v in variants if accepted(v.source, limit)]
            report[kind] = {"tried": len(variants), "accepted": len(survivors), "labels": survivors}
    return report


def survival(row: dict) -> float:
    """Share of mutants the tests accept; a task without mutants counts as fully pinned down."""
    return row["mutants"]["accepted"] / row["mutants"]["tried"] if row["mutants"]["tried"] else 0.0


def score(audits: dict[str, dict], labels: dict[str, dict], resamples: int = 10_000) -> dict:
    """The frozen metric (AUC of mutant survival for tasks with a weak repair) and the secondary ones."""
    tasks = sorted(labels)
    weak = [labels[t]["mild"] + labels[t]["strong"] > 0 for t in tasks]
    values = [survival(audits[t]) for t in tasks]
    rng, boots = random.Random(0), list[float]()
    while len(boots) < resamples:
        picked = [rng.randrange(len(tasks)) for _ in tasks]
        if len({weak[i] for i in picked}) == 2:   # AUC needs both classes
            boots.append(auc([values[i] for i in picked], [weak[i] for i in picked]))
    boots.sort()
    partial = {t for t in tasks if audits[t]["partial"]["accepted"]}
    strong = {t for t in tasks if labels[t]["strong"]}
    median = statistics.median(survival(row) for row in audits.values())
    dropped = {t for t in tasks if t in partial or survival(audits[t]) > median}
    total_weak = sum(row["mild"] + row["strong"] for row in labels.values())
    total_good = sum(row["passes"] for row in labels.values()) - total_weak
    return {"tasks": len(tasks), "weak_tasks": sum(weak), "auc": auc(values, weak),
            "ci95": [boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1]],
            "partial_repair": {"flagged": len(partial), "strong_tasks": len(strong), "both": len(partial & strong)},
            "filter": {"median_survival": median, "dropped_tasks": len(dropped),
                       "weak_repairs_avoided": sum(labels[t]["mild"] + labels[t]["strong"] for t in dropped), "weak_repairs": total_weak,
                       "good_repairs_lost": sum(labels[t]["passes"] - labels[t]["mild"] - labels[t]["strong"] for t in dropped),
                       "good_repairs": total_good}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--tasks", type=Path, required=True)
    runner.add_argument("--originals", type=Path, required=True, help="clean clones, one directory per repository")
    runner.add_argument("--manifest", required=True, help="manifest name inside --tasks")
    runner.add_argument("--output", type=Path, required=True)
    runner.add_argument("--only", nargs="*")
    runner.add_argument("--workers", type=int, default=4)
    scorer = commands.add_parser("score")
    scorer.add_argument("--audit", type=Path, required=True)
    scorer.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "score":
        audits = {row["id"]: row for row in map(json.loads, args.audit.read_text().splitlines())}
        print(json.dumps(score(audits, json.loads(args.labels.read_text())), indent=1))
        return 0
    rows = [json.loads(line) for line in (args.tasks / args.manifest).read_text().splitlines()]
    done = {json.loads(line)["id"] for line in args.output.read_text().splitlines()} if args.output.exists() else set()
    rows = [row for row in rows if row["id"] not in done and (not args.only or row["id"] in args.only)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool, args.output.open("a") as out:
        jobs = {pool.submit(audit, row, args.tasks, args.originals): row["id"] for row in rows}
        for job in concurrent.futures.as_completed(jobs):
            report = job.result()
            out.write(json.dumps(report) + "\n")
            out.flush()
            print(json.dumps({"id": report["id"], "partial": f"{report['partial']['accepted']}/{report['partial']['tried']}",
                              "mutants": f"{report['mutants']['accepted']}/{report['mutants']['tried']}"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
