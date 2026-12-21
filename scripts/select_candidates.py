"""Compare ways of picking one attempt per task, offline (no model calls).

    python scripts/select_candidates.py NAME=POOL/attempts.jsonl [...] [--selector majority ...]
        [--scores SCORES.jsonl] [--split eval] [--resamples 10000] [--seed 0]

Each pool is a ledger with one row per attempt: task_id, sample, split, status and resolved
(None when ungraded; such rows are skipped, as in compare_pools.py). Rows may also carry
patch_key (see coding_agent_rl.selection.patch_key) for the patch-based selectors. Verifier
scores come from --scores, a JSONL of {pool, task_id, sample, score}. For every pool this prints
the expected success of each selector, its paired difference to a uniform pick (single-sample
pass@1, or to --baseline) with a bootstrap interval over tasks, and pass@k. With patch keys it
counts tasks without a non-empty patch and tasks where the vote ties; with scores it also prints
the verifier's AUC and ECE over the pool's attempts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from coding_agent_rl.selection import SELECTORS, Candidate, auc, ece, evaluate


def load_pool(path: Path, split: str, scores: dict[tuple[str, int], float] | None = None) -> dict[str, list[Candidate]]:
    tasks: dict[str, list[Candidate]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["split"] != split or row["resolved"] is None:
            continue
        score = None if scores is None else scores[(row["task_id"], int(row["sample"]))]
        tasks.setdefault(row["task_id"], []).append(Candidate(
            finished=row["status"] == "finished", resolved=bool(row["resolved"]),
            patch_key=row.get("patch_key"), score=score))
    return tasks


def load_scores(path: Path) -> dict[str, dict[tuple[str, int], float]]:
    by_pool: dict[str, dict[tuple[str, int], float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_pool.setdefault(row["pool"], {})[(row["task_id"], int(row["sample"]))] = float(row["score"])
    return by_pool


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pools", nargs="+", help="NAME=path/to/attempts.jsonl")
    parser.add_argument("--selector", action="append", choices=sorted(SELECTORS), dest="selectors")
    parser.add_argument("--scores", type=Path, help="JSONL of {pool, task_id, sample, score}")
    parser.add_argument("--baseline", default="uniform", choices=sorted(SELECTORS),
                        help="selector the differences are paired against (default: a uniform pick)")
    parser.add_argument("--split", default="eval")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    scores = load_scores(args.scores) if args.scores else None
    for spec in args.pools:
        name, _, path = spec.partition("=")
        tasks = load_pool(Path(path), args.split, None if scores is None else scores[name])
        report = {"pool": name, **evaluate(tasks, args.selectors or ["finished_first"], baseline=args.baseline,
                                           resamples=args.resamples, seed=args.seed)}
        if all(c.patch_key is not None for t in tasks.values() for c in t):
            votes = [sorted(Counter(c.patch_key for c in t if c.patch_key).values(), reverse=True) for t in tasks.values()]
            report["patches"] = {"tasks_without_nonempty_patch": sum(not v for v in votes),
                                 "tasks_with_tied_majority": sum(len(v) > 1 and v[0] == v[1] for v in votes),
                                 "tasks_with_repeated_patch": sum(bool(v) and v[0] > 1 for v in votes)}
        if scores is not None:
            flat = [c for t in sorted(tasks) for c in tasks[t]]
            values = [c.score for c in flat if c.score is not None]
            labels = [c.resolved for c in flat]
            report["verifier"] = {"auc": auc(values, labels), "ece": ece(values, labels)}
        print(json.dumps(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
