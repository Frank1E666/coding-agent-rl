"""Extract one compact record per graded attempt from rollout pools (no model calls).

    python scripts/extract_attempts.py --pool NAME=POOL_DIR [...] --manifest TASKS.jsonl [...]
        --output records.jsonl [--ledgers DIR] [--max-output 600] [--max-patch 20000]

A pool is a directory with attempts.jsonl and either runs/ or the runs.tar.gz that
pack_rollouts.py leaves; the archive is read as a stream, so nothing is unpacked to disk and
memory stays small. Each record holds what a verifier may read: the task's issue text (from the
manifests), the attempt's steps (tool, arguments, whether it worked, the first characters of the
observation) and its final patch. It also holds the labels a verifier must not read: resolved
and status. --ledgers writes each pool's ledger again with a patch_key column, so the
patch-voting selectors in scripts/select_candidates.py can run on it.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tarfile

from coding_agent_rl.selection import patch_key

WANTED = ("trajectory.jsonl", "patch.diff")


def run_key(path: str) -> str:
    """'.../runs/s03/<task>__run/result.json' -> 's03/<task>__run'."""
    tail = path.split("/runs/", 1)[1] if "/runs/" in path else path.split("runs/", 1)[1]
    return tail.rsplit("/", 1)[0]


def read_runs(pool: Path, max_output: int) -> dict[str, dict]:
    """run key -> {"steps": compact steps, "patch": text} from runs/ or a packed runs.tar.gz.

    Trajectories are compacted as they are read, so a pool costs a few kilobytes per attempt.
    After reading an archive its pages are dropped from the page cache: the no-GPU mode of the
    GPU host counts cache against a 2 GiB limit.
    """
    runs: dict[str, dict] = {}

    def keep(key: str, name: str, text: str) -> None:
        entry = runs.setdefault(key, {"patch": ""})
        if name == "trajectory.jsonl":
            entry["steps"] = compact_steps(text, max_output)
        else:
            entry["patch"] = text

    if (pool / "runs").is_dir():
        for name in WANTED:
            for path in sorted((pool / "runs").glob(f"*/*/{name}")):
                # Bytes, not text mode: newline translation would make runs/ and the archive disagree.
                keep(path.parent.relative_to(pool / "runs").as_posix(), name, path.read_bytes().decode("utf-8", "replace"))
        return runs
    with (pool / "runs.tar.gz").open("rb") as raw:
        with tarfile.open(fileobj=raw, mode="r|gz") as archive:
            while (member := archive.next()) is not None:
                parts = member.name.split("/")
                if member.isfile() and len(parts) == 4 and parts[0] == "runs" and parts[3] in WANTED:
                    stream = archive.extractfile(member)
                    assert stream is not None
                    keep(f"{parts[1]}/{parts[2]}", parts[3], stream.read().decode("utf-8", "replace"))
                archive.members.clear()  # type: ignore[attr-defined]  # a stream keeps every header otherwise
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(raw.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return runs


def compact_steps(trajectory: str, max_output: int) -> list[dict]:
    """One entry per step. A line that is not valid JSON (a run cut off mid-write) becomes a
    {"tool": "unreadable"} entry, so the record shows it instead of hiding it."""
    steps = []
    for line in trajectory.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            steps.append({"tool": "unreadable", "args": "", "ok": False, "output": line[:max_output]})
            continue
        action = dict(event.get("action") or {})
        tool = action.pop("tool", "invalid_action")
        arguments = json.dumps(action, ensure_ascii=False)
        steps.append({"tool": tool, "args": arguments[:300], "ok": bool(event.get("ok")),
                      "output": str(event.get("output", ""))[:max_output]})
    return steps


def extract(name: str, pool: Path, issues: dict[str, str], *, max_output: int = 600,
            max_patch: int = 20_000) -> tuple[list[dict], list[dict]]:
    """(records, ledger rows with patch_key) for the graded attempts of one pool."""
    runs = read_runs(pool, max_output)
    records, ledger = [], []
    for line in (pool / "attempts.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("resolved") is None:
            continue
        found = runs.get(run_key(row["result_path"]))
        if found is None or "steps" not in found:
            raise ValueError(f"{name}: no trajectory for {row['result_path']}")
        patch = found["patch"]
        key = patch_key(patch)
        ledger.append({**row, "patch_key": key})
        records.append({"pool": name, "task_id": row["task_id"], "sample": row["sample"], "split": row["split"],
                        "issue": issues[row["task_id"]], "steps": found["steps"],
                        "patch": patch[:max_patch], "patch_truncated": len(patch) > max_patch, "patch_key": key,
                        "resolved": bool(row["resolved"]), "status": row["status"]})
    return records, ledger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", action="append", required=True, help="NAME=POOL_DIR")
    parser.add_argument("--manifest", action="append", type=Path, required=True, help="task manifest (JSONL with id, issue)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ledgers", type=Path, help="write NAME.jsonl ledgers with patch_key here")
    parser.add_argument("--max-output", type=int, default=600, help="characters kept per observation")
    parser.add_argument("--max-patch", type=int, default=20_000)
    args = parser.parse_args(argv)
    issues = {row["id"]: row["issue"] for path in args.manifest
              for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if row}
    if args.ledgers:
        args.ledgers.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for spec in args.pool:
            name, _, directory = spec.partition("=")
            records, ledger = extract(name, Path(directory), issues, max_output=args.max_output, max_patch=args.max_patch)
            out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
            if args.ledgers:
                (args.ledgers / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ledger), encoding="utf-8")
            positives = sum(r["resolved"] for r in records)
            print(json.dumps({"pool": name, "attempts": len(records), "resolved": positives,
                              "empty_patches": sum(r["patch_key"] == "" for r in records)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
