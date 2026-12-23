"""Pass rates that count only repairs finished before the agent first touched the tests.

    python scripts/exposure_report.py --pools NAME=RECORDS.jsonl [...] --tasks SWESMITH/tasks \\
        [--reviews NAME=original_check.json:POOL ...] [--sealed] --output docs/data/test_visibility/pools.json
    python scripts/exposure_report.py --compare docs/data/test_visibility/pools.json \\
        --pairs BASELINE:CANDIDATE [...]

RECORDS come from extract_attempts.py. --tasks points at the built tasks. Their verifiers name the
files that hold a failing test, which need not look like tests: 13 tasks fail in their README. A
search whose recorded output was cut is run again on the task's starting code to see whether it
showed test files (edits only touch source files, so the test files it matches are the same).
--sealed is for pools on sealed tasks: what an agent saw there cannot show the bug, so only the
grades, the last-test signal and the commands are reported. --reviews names the manual review
of a pool's passing patches; repairs it lists as weak are then left out of a fourth count. The first
form writes per-task counts, from which the second recomputes every comparison with the bootstrap of compare_pools.py. It
also reports how well "the last test after the last edit passed" predicts the grade, and lists every
shell command that names something outside the workspace, to be read by hand.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache, partial
import json
from pathlib import Path

from coding_agent_rl.environment import _repository_tool
from coding_agent_rl.exposure import exposure, last_test_passed, outside_references
from coding_agent_rl.sealing import leftovers, split_node_id
from coding_agent_rl.selection import bootstrap
from seal_tasks import read_spec

CUT = 600   # characters extract_attempts.py keeps per observation


def full_search(tasks: Path | None, task_id: str, step: dict) -> str:
    if tasks is None or len(step["output"]) < CUT:
        return step["output"]
    try:
        action = {"tool": "search", **json.loads(step["args"])}
    except ValueError:
        return step["output"]   # cut arguments cannot be run again
    try:
        return _repository_tool(tasks / task_id / "repo", action, None)
    except (OSError, ValueError):   # the search named a file the agent created
        return step["output"]


@lru_cache(maxsize=None)
def failing_files(task: Path) -> frozenset[str]:
    """Files with one of the task's failing tests, and the generated or backup files that can repeat them."""
    repo = task / "repo"
    tests = {split_node_id(test)[0] for test in read_spec(task / "verify.py")["fail_to_pass"]}
    return frozenset(tests | leftovers(path.relative_to(repo).as_posix() for path in repo.rglob("*") if path.is_file()))


def weak_repairs(review: str) -> set[tuple[str, int]]:
    """(task, sample) of the passing patches a review found not to restore the original behaviour."""
    path, _, pool = review.rpartition(":")
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if pool not in rows["pools"]:
        raise ValueError(f"{path} has no pool {pool!r}")
    return {(row["task_id"], row["sample"]) for row in rows["weak_patches"] if row["pool"] == pool}


def measure(records: Path, tasks: Path | None, review: str | None = None, sealed: bool = False) -> dict:
    """Per task: attempts, passes, repairs complete before any test contact, and those that also restore the behaviour."""
    if sealed and review:
        raise ValueError("a sealed pool has no count of repairs before contact to review")
    weak = weak_repairs(review) if review else None
    per_task: dict[str, list[int]] = {}
    kinds: Counter[str] = Counter()
    signal: Counter[str] = Counter()
    outside: list[str] = []
    for line in records.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        failing = frozenset() if tasks is None or sealed else failing_files(tasks / row["task_id"])
        found = exposure(row["steps"], row["resolved"], partial(full_search, tasks, row["task_id"]), failing, sealed)
        counts = per_task.setdefault(row["task_id"], [0, 0] if sealed else [0, 0, 0] if weak is None else [0, 0, 0, 0])
        counts[0] += 1
        counts[1] += row["resolved"]
        if not sealed:
            counts[2] += found.repaired_before is True
        if weak is not None:
            counts[3] += found.repaired_before is True and (row["task_id"], row["sample"]) not in weak
        kinds[found.kind] += 1
        if not sealed:
            kinds["unknown"] += found.repaired_before is None
            kinds["repaired then lost"] += found.repaired_before is True and not row["resolved"]
        outside += [f"{row['task_id']} s{row['sample']}: {command}" for command in outside_references(row["steps"])]
        signal[("passed" if last_test_passed(row["steps"]) else "not passed") + (", resolved" if row["resolved"] else ", unresolved")] += 1
    return {"attempts": sum(c[0] for c in per_task.values()), "first_contact": dict(sorted(kinds.items())),
            "last_test": {**dict(sorted(signal.items())), "auc": signal_auc(signal)}, "outside": outside, "tasks": dict(sorted(per_task.items()))}


def signal_auc(signal: Counter[str]) -> float | None:
    """AUC of the yes/no signal "the last test after the last edit passed" for the grade."""
    hit, miss = signal["passed, resolved"], signal["not passed, resolved"]
    false, right = signal["passed, unresolved"], signal["not passed, unresolved"]
    if not hit + miss or not false + right:
        return None
    return 0.5 * (1 + hit / (hit + miss) - false / (false + right))


def rate(pool: dict, column: int) -> dict[str, float]:
    return {task: counts[column] / counts[0] for task, counts in pool["tasks"].items()}


def compare(pools: dict, baseline: str, candidate: str) -> dict:
    report: dict = {"baseline": baseline, "candidate": candidate}
    columns = min(len(counts) for name in (baseline, candidate) for counts in pools[name]["tasks"].values())   # sealed: 2, not reviewed: 3
    measures = [("graded", 1), ("before_contact", 2), ("before_contact_and_restored", 3)][:columns - 1]
    for name, column in measures:
        base, cand = rate(pools[baseline], column), rate(pools[candidate], column)
        tasks = sorted(base.keys() & cand.keys())
        deltas = [cand[t] - base[t] for t in tasks]
        report[name] = {"baseline": sum(base[t] for t in tasks) / len(tasks),
                        "candidate": sum(cand[t] for t in tasks) / len(tasks),
                        "delta": sum(deltas) / len(tasks), "ci95": list(bootstrap(deltas))}
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pools", nargs="+", metavar="NAME=RECORDS")
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--reviews", nargs="+", metavar="NAME=FILE:POOL", default=[])
    parser.add_argument("--sealed", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--pairs", nargs="+", metavar="BASELINE:CANDIDATE", default=[])
    args = parser.parse_args(argv)
    if bool(args.pools) == bool(args.compare):
        parser.error("give either --pools with --output, or --compare with --pairs")
    if args.pools:
        if args.output is None:
            parser.error("--pools needs --output")
        pools = {}
        reviews = dict(spec.split("=", 1) for spec in args.reviews)
        for spec in args.pools:
            name, _, path = spec.partition("=")
            pools[name] = measure(Path(path), args.tasks, reviews.get(name), args.sealed)
            print(json.dumps({"pool": name, **{k: v for k, v in pools[name].items() if k != "tasks"}}), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(pools, separators=(",", ":")) + "\n", encoding="utf-8")
        return 0
    pools = json.loads(args.compare.read_text(encoding="utf-8"))
    print(json.dumps([compare(pools, *pair.split(":")) for pair in args.pairs], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
