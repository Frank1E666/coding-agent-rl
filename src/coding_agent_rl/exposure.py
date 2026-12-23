"""Did an attempt finish its repair before it first touched the tests?

Until round 13 the agent's workspace held the test files the grader runs, so a passing patch could
have been steered by them (docs/TEST_VISIBILITY.md). This module splits every attempt at its first
contact with the tests: running them, or seeing test code through read_file or search. If the
workspace at that moment already passes the grader, nothing the tests showed can explain the repair.

The label of that earlier state is known without grading anything again:
- no contact, or no successful edit after it: the state is the final patch, so its label applies;
- no successful edit before the contact: the state is the unrepaired starting code, so it fails;
- the first contact is a public_test call: that call ran the grader's own test files on the state.
Anything else is `unknown`. It is counted as not repaired, so the reported rate is a lower bound.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import PurePosixPath
import re

EDIT_TOOLS = frozenset({"edit_file", "write_file", "replace_lines"})
RUNNER = re.compile(r"\b(pytest|unittest|tox|nose|nosetests)\b")
HIT = re.compile(r"^(?P<path>[^:\n]+):\d+: ", re.MULTILINE)   # one search result line
OUTSIDE = re.compile(r"""(?:^|[\s"'=(,;|&<>:])(/(?!dev/null\b)[\w.][\w./-]*|~/?[\w./-]*|(?:\.\./)+[\w./-]*)"""
                     r"""|(site-packages|getsource|find_spec|__file__|\bpip3?\s+(?:show|download|cache)\b)""")


@dataclass(frozen=True)
class Exposure:
    contact: int | None
    """Index of the first step that ran or showed the tests; None if there was none."""
    kind: str
    """"none", "ran" or "read"."""
    repaired_before: bool | None
    """Whether the workspace before that step passes the grader; None if the record cannot tell."""


def is_test_path(path: str) -> bool:
    parts = PurePosixPath(path.replace("\\", "/")).parts
    if not parts:
        return False
    name = parts[-1]
    return (any(part in {"test", "tests", "testing"} for part in parts[:-1])
            or name.startswith("test_") or name.endswith(("_test.py", "_tests.py")) or name in {"test.py", "tests.py"})


def _arguments(step: dict) -> dict:
    """Recorded arguments; a record that was cut short yields what a regular expression can still find."""
    try:
        value = json.loads(step["args"])
        return value if isinstance(value, dict) else {}
    except ValueError:
        found = re.search(r'"path": "((?:[^"\\]|\\.)*)"', step["args"])
        return {"path": found.group(1)} if found else {}


def contact_kind(step: dict, search_output: Callable[[dict], str] | None = None) -> str | None:
    """"ran" or "read" if this step ran the tests or showed test code, else None.

    Listing file names does not count. `search_output` returns the full output of a search whose
    recorded output was cut; without it the recorded part decides.
    """
    tool = step["tool"]
    if tool == "public_test" or (tool == "run" and RUNNER.search(step["args"])):
        return "ran"
    if tool == "read_file" and step["ok"] and is_test_path(str(_arguments(step).get("path", ""))):
        return "read"
    if tool == "search" and step["ok"]:
        output = search_output(step) if search_output else step["output"]
        if any(is_test_path(hit["path"]) for hit in HIT.finditer(output)):
            return "read"
    return None


def exposure(steps: Sequence[dict], resolved: bool, search_output: Callable[[dict], str] | None = None) -> Exposure:
    contact, kind = None, "none"
    for index, step in enumerate(steps):
        found = contact_kind(step, search_output)
        if found:
            contact, kind = index, found
            break
    edits = [i for i, step in enumerate(steps) if step["tool"] in EDIT_TOOLS and step["ok"]]
    if contact is None or not any(i > contact for i in edits):
        return Exposure(contact, kind, resolved)
    if not any(i < contact for i in edits):
        return Exposure(contact, kind, False)
    if steps[contact]["tool"] == "public_test":
        return Exposure(contact, kind, bool(steps[contact]["ok"]))
    return Exposure(contact, kind, None)


def last_test_passed(steps: Sequence[dict]) -> bool:
    """Whether the last test run after the last successful edit passed: a verifier that needs no training."""
    edits = [i for i, step in enumerate(steps) if step["tool"] in EDIT_TOOLS and step["ok"]]
    runs = [step for step in steps[edits[-1] + 1:] if contact_kind(step) == "ran"] if edits else []
    return bool(runs) and bool(runs[-1]["ok"])


def outside_references(steps: Sequence[dict]) -> list[str]:
    """Shell commands that name something outside the workspace, for review by hand.

    File tools are confined to the workspace; `run` is not. A task's verifier and other attempts'
    workspaces belong to the same user on the GPU host, so permissions alone cannot rule this out.
    """
    return [str(_arguments(step).get("command") or step["args"]) for step in steps
            if step["tool"] == "run" and OUTSIDE.search(str(_arguments(step).get("command") or step["args"]))]
