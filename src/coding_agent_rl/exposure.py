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

Tasks sealed by scripts/seal_tasks.py break the third rule: their public_test passes on the unrepaired
code. Pass `sealed=True` for them, and such a state is unknown.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import PurePosixPath
import re

EDIT_TOOLS = frozenset({"edit_file", "write_file", "replace_lines"})
RUNNER = re.compile(r"\b(pytest|unittest|doctest|tox|nox|nose|nosetests|make\s+(?:test|check)|setup\.py\s+test)\b")
PATH_LIKE = re.compile(r"[\w.-]*(?:/[\w.*-]*)+|[\w-]+\.\w+")
HIT = re.compile(r"^(?P<path>[^:\n]+):\d+: ", re.MULTILINE)   # one search result line
OUTSIDE = re.compile(r"""(?:^|[\s"'=(,;|&<>:])(/(?!dev/null\b)[\w.][\w./-]*|~/?[\w./-]*|(?:\.\./)+[\w./-]*)"""
                     r"""|(?:^|[\s"'=(])\.\.(?=$|[\s"');|&])"""                                       # the parent directory itself
                     r"""|\b(?:cd|ls|find|tree|du|grep|rg|cat)\b[^;|&\n]*\s["']?/["']?(?=$|[\s;|&)])"""   # the root itself
                     r"""|\$\{?(?:HOME|OLDPWD)\b"""
                     r"""|(site-packages|getsource|find_spec|__file__|\bpip3?\s+(?:show|download|cache)\b)""", re.MULTILINE)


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


def contact_kind(step: dict, search_output: Callable[[dict], str] | None = None,
                 failing: frozenset[str] = frozenset()) -> str | None:
    """"ran" or "read" if this step ran the tests or showed test code, else None.

    Listing file names does not count. `search_output` returns the full output of a search whose
    recorded output was cut; without it the recorded part decides. `failing` names further files
    that hold a failing test, such as a README whose examples pytest runs.
    """
    def shows(path: str) -> bool:
        return is_test_path(path) or path.removeprefix("./") in failing

    tool = step["tool"]
    command = str(_arguments(step).get("command") or step["args"]) if tool == "run" else ""
    if tool == "public_test" or RUNNER.search(command):
        return "ran"
    if tool == "read_file" and step["ok"] and shows(str(_arguments(step).get("path", ""))):
        return "read"
    if tool == "run" and any(shows(word) or {"test", "tests"} & {*word.split("/")} for word in PATH_LIKE.findall(command)):
        return "read"
    if tool == "search" and step["ok"]:
        output = search_output(step) if search_output else step["output"]
        if any(shows(hit["path"]) for hit in HIT.finditer(output)):
            return "read"
    return None


def exposure(steps: Sequence[dict], resolved: bool, search_output: Callable[[dict], str] | None = None,
             failing: frozenset[str] = frozenset(), sealed: bool = False) -> Exposure:
    contact, kind = None, "none"
    for index, step in enumerate(steps):
        found = contact_kind(step, search_output, failing)
        if found:
            contact, kind = index, found
            break
    edits = [i for i, step in enumerate(steps) if step["tool"] in EDIT_TOOLS and step["ok"]]
    if contact is None or not any(i > contact for i in edits):
        return Exposure(contact, kind, resolved)
    if not any(i < contact for i in edits):
        return Exposure(contact, kind, False)
    if steps[contact]["tool"] == "public_test" and not sealed:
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
    A pattern cannot catch every way out (a path built in code, for one); it lists the plain ones.
    """
    return [str(_arguments(step).get("command") or step["args"]) for step in steps
            if step["tool"] == "run" and OUTSIDE.search(str(_arguments(step).get("command") or step["args"]))]
