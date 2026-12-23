"""Does the sealed grader still give recorded patches their recorded grade?

    python scripts/replay_sealed_grades.py --tasks SEALED --records POOL.jsonl [...] [--failing 300]

Sealing moves files out of the agent's copy and back in for grading, so it must not change any
grade. RECORDS come from extract_attempts.py. Every distinct passing patch of the held-out split and
a fixed random sample of the failing ones are applied to the sealed tasks and graded again. Only
changes to files the task lets the agent edit are applied: the others never counted.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import tempfile

from coding_agent_rl.environment import LocalEnvironment
from coding_agent_rl.schema import RunConfig, Task
from coding_agent_rl.tasks import load_tasks


def recorded_patches(paths: list[Path], split: str = "eval") -> dict[tuple[str, str], bool]:
    """Distinct (task, patch) pairs with their grade; patches the records cut short are left out."""
    found: dict[tuple[str, str], bool] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["split"] == split and row["patch"] and not row["patch_truncated"]:
                found[row["task_id"], row["patch"]] = bool(row["resolved"])
    return found


def regrade(task: Task, patch: str) -> bool | None:
    """The sealed grader's verdict; None when the patch does not apply or grading breaks."""
    changed = {line[len("+++ b/"):] for line in patch.splitlines() if line.startswith("+++ b/")}
    sources = sorted(changed & set(task.metadata["editable"]))
    with tempfile.TemporaryDirectory(prefix="replay-") as scratch:
        env = LocalEnvironment(task, RunConfig(provider="scripted", environment="local", timeout_seconds=60), Path(scratch) / "run")
        if sources:
            applied = subprocess.run(["git", "apply", "--whitespace=nowarn", *(f"--include={name}" for name in sources), "-"],
                                     cwd=env.workspace, input=patch.encode("utf-8"), capture_output=True)
            if applied.returncode:
                return None
        return env.grade()["resolved"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, required=True, help="output directory of seal_tasks.py")
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--failing", type=int, default=300, help="how many failing patches to sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    tasks = {task.id: task for task in load_tasks(args.tasks / "eval.jsonl", "all")}
    grades = {key: grade for key, grade in recorded_patches(args.records).items() if key[0] in tasks}
    passing = [key for key, grade in grades.items() if grade]
    failing = [key for key, grade in grades.items() if not grade]
    random.Random(args.seed).shuffle(failing)
    chosen = passing + failing[:args.failing]
    with ThreadPoolExecutor(args.workers) as pool:
        verdicts = list(pool.map(lambda key: regrade(tasks[key[0]], key[1]), chosen))
    counts = Counter((grades[key], verdict) for key, verdict in zip(chosen, verdicts, strict=True))
    changed = [{"task_id": key[0], "recorded": grades[key], "sealed": verdict}
               for key, verdict in zip(chosen, verdicts, strict=True) if verdict != grades[key]]
    print(json.dumps({"passing": {"distinct": len(passing), "still_pass": counts[True, True]},
                      "failing": {"distinct": len(failing), "sampled": min(args.failing, len(failing)), "still_fail": counts[False, False]},
                      "changed": changed}, indent=1))
    return 1 if changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
