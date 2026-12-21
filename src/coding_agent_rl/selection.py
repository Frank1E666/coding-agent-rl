"""Pick one candidate patch per task from several attempts, and score that choice offline.

A selector reads only what a deployed agent would have when it chooses: whether each attempt
called `finish`, its patch, and optionally a verifier's score. It returns the probability of
picking each candidate (ties are broken uniformly), so the expected success of a pool is exact
and needs no sampling. The resolved label is read only to score the choice.

The selectors mirror what open-source agents use:
- `uniform`: any attempt, i.e. single-sample pass@1.
- `finished_first`: the frozen rule of docs/ANALYSIS_FINISH_SELECTOR.md, uniform over attempts
  that finished, or over all of them when none did.
- `finished_nonempty`: OpenHands' AgentFinishedCritic, which also requires a non-empty patch,
  with the same fallbacks.
- `majority`: Agentless's vote over normalized patches. Patches that differ only in whitespace,
  blank lines or comment lines fall into one group; the largest non-empty group wins.
- `top_score`: the highest verifier score (SWE-Gym, R2E-Gym and SWE-RM style best-of-n).
- `finished_top_score`: the highest score among finished attempts, the finish signal first.

Verifier quality is reported the way SWE-RM argues it should be: AUC and calibration (ECE),
not only best-of-n.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import random


@dataclass(frozen=True)
class Candidate:
    finished: bool
    resolved: bool
    patch_key: str | None = None
    """Equality class of the normalized patch (see patch_key); "" for an empty patch, None if unknown."""
    score: float | None = None
    """A verifier's probability that the attempt resolved the task, if one was computed."""


Selector = Callable[[Sequence[Candidate]], list[float]]


def normalize_patch(diff: str) -> str:
    """The changed lines of a unified diff, without whitespace, blank or comment-only changes.

    File headers and hunk headers are kept (minus line numbers), so the same edit in two files
    stays two different patches.
    """
    kept = []
    for line in diff.splitlines():
        if line.startswith(("diff --git", "index ", "old mode", "new mode")):
            continue
        if line.startswith(("--- ", "+++ ")):
            kept.append(line.split("\t")[0].strip())
        elif line.startswith("@@"):
            kept.append("@@")
        elif line[:1] in "+-":
            body = "".join(line[1:].split())
            if body and not body.startswith("#"):
                kept.append(line[0] + body)
    return "\n".join(kept) if any(line[:1] in "+-" and line[:3] not in ("---", "+++") for line in kept) else ""


def patch_key(diff: str) -> str:
    """Short digest of the normalized patch; "" when nothing but formatting or comments changed."""
    normalized = normalize_patch(diff)
    return hashlib.sha256(normalized.encode()).hexdigest()[:16] if normalized else ""


def _uniform_over(candidates: Sequence[Candidate], chosen: Sequence[int]) -> list[float]:
    weights = [0.0] * len(candidates)
    for index in chosen:
        weights[index] = 1.0 / len(chosen)
    return weights


def uniform(candidates: Sequence[Candidate]) -> list[float]:
    return _uniform_over(candidates, range(len(candidates)))


def finished_first(candidates: Sequence[Candidate]) -> list[float]:
    finished = [i for i, c in enumerate(candidates) if c.finished]
    return _uniform_over(candidates, finished or range(len(candidates)))


def _nonempty(candidate: Candidate) -> bool:
    if candidate.patch_key is None:
        raise ValueError("this selector needs patch keys")
    return candidate.patch_key != ""


def finished_nonempty(candidates: Sequence[Candidate]) -> list[float]:
    for rule in (lambda c: c.finished and _nonempty(c), _nonempty):
        chosen = [i for i, c in enumerate(candidates) if rule(c)]
        if chosen:
            return _uniform_over(candidates, chosen)
    return uniform(candidates)


def majority(candidates: Sequence[Candidate]) -> list[float]:
    """Each of the most frequent non-empty patches is equally likely; within one, any attempt."""
    votes = Counter(c.patch_key for c in candidates if _nonempty(c))
    if not votes:
        return uniform(candidates)
    top = max(votes.values())
    winners = [key for key, count in votes.items() if count == top]
    weights = [0.0] * len(candidates)
    for i, c in enumerate(candidates):
        if c.patch_key in winners:
            weights[i] = 1.0 / (len(winners) * top)
    return weights


def _top_score(candidates: Sequence[Candidate], pool: Sequence[int]) -> list[float]:
    scores = [candidates[i].score for i in pool]
    if any(score is None for score in scores):
        raise ValueError("this selector needs a verifier score for every candidate")
    best = max(score for score in scores if score is not None)
    return _uniform_over(candidates, [i for i in pool if candidates[i].score == best])


def top_score(candidates: Sequence[Candidate]) -> list[float]:
    return _top_score(candidates, range(len(candidates)))


def finished_top_score(candidates: Sequence[Candidate]) -> list[float]:
    finished = [i for i, c in enumerate(candidates) if c.finished]
    return _top_score(candidates, finished or range(len(candidates)))


SELECTORS: dict[str, Selector] = {"uniform": uniform, "finished_first": finished_first,
                                  "finished_nonempty": finished_nonempty, "majority": majority,
                                  "top_score": top_score, "finished_top_score": finished_top_score}


def expected_success(candidates: Sequence[Candidate], selector: Selector) -> float:
    weights = selector(candidates)
    if abs(sum(weights) - 1.0) > 1e-9:
        raise AssertionError(f"selector weights sum to {sum(weights)}")
    return sum(w for w, c in zip(weights, candidates, strict=True) if c.resolved)


def bootstrap(deltas: list[float], resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Percentile interval of the mean over tasks, resampled as compare_pools.py does."""
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(deltas) for _ in deltas) / len(deltas) for _ in range(resamples))
    return boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1]


def evaluate(tasks: dict[str, list[Candidate]], selectors: Sequence[str], *, baseline: str = "uniform",
             resamples: int = 10_000, seed: int = 0) -> dict:
    """Mean expected success of each selector over tasks, and its paired difference to the baseline."""
    order = sorted(tasks)   # the order compare_pools.py resamples in, so seeded intervals agree
    base = [expected_success(tasks[t], SELECTORS[baseline]) for t in order]
    report: dict = {"tasks": len(order), "pass@k": sum(any(c.resolved for c in tasks[t]) for t in order) / len(order),
                    baseline: sum(base) / len(order), "selectors": {}}
    for name in selectors:
        values = [expected_success(tasks[t], SELECTORS[name]) for t in order]
        deltas = [v - b for v, b in zip(values, base, strict=True)]
        low, high = bootstrap(deltas, resamples, seed)
        report["selectors"][name] = {"expected_success": sum(values) / len(order), "delta": sum(deltas) / len(order),
                                     "ci95": [low, high]}
    return report


def auc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Probability that a random resolved attempt scores above a random unresolved one (ties count half)."""
    ranked = sorted(zip(scores, labels, strict=True))
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("AUC needs both resolved and unresolved attempts")
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        average_rank = (i + 1 + j) / 2   # ranks i+1..j share their mean
        rank_sum += average_rank * sum(label for _, label in ranked[i:j])
        i = j
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def ece(scores: Sequence[float], labels: Sequence[bool], bins: int = 10) -> float:
    """Expected calibration error over equal-width probability bins, weighted by bin size."""
    totals = [[0, 0.0, 0] for _ in range(bins)]
    for score, label in zip(scores, labels, strict=True):
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"score {score} is not a probability")
        cell = totals[min(int(score * bins), bins - 1)]
        cell[0] += 1
        cell[1] += score
        cell[2] += label
    n = len(scores)
    return sum(count / n * abs(total / count - hits / count) for count, total, hits in totals if count)
