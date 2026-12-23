"""Keep the tests that expose a task's bug out of the agent's workspace.

SWE-bench agents never see the failing tests: the pull request that fixes the bug adds them. In a
synthetic task they already exist in the repository, so they have to be taken out. SWE-smith deletes
every test file that holds one. For small repositories with a single test file that also deletes all
regression tests, so this module removes only the failing test functions, and falls back to the
whole file when a test cannot be located in it. The private verifier carries the original files and
restores them in the grading tree (scripts/seal_tasks.py).
"""
from __future__ import annotations

import ast
import base64
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import PurePosixPath
import zlib

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass
class SealedFile:
    text: str | None
    """What the agent sees; None when the whole file is taken out."""
    removed: list[str] = field(default_factory=list)
    """Qualified names of the removed tests and of module data only they used."""


def split_node_id(node_id: str) -> tuple[str, tuple[str, ...]]:
    """'tests/test_a.py::TestX::test_y[a::b]' -> ('tests/test_a.py', ('TestX', 'test_y'))."""
    path, _, rest = node_id.partition("::")
    return path, tuple(rest.partition("[")[0].split("::")) if rest else ()


def by_file(node_ids: Iterable[str]) -> dict[str, set[tuple[str, ...]]]:
    files: dict[str, set[tuple[str, ...]]] = {}
    for node_id in node_ids:
        path, name = split_node_id(node_id)
        files.setdefault(path, set()).add(name)
    return files


def _functions(body: list[ast.stmt], prefix: tuple[str, ...] = ()) -> Iterable[tuple[tuple[str, ...], FunctionNode, list[ast.stmt]]]:
    """Every function pytest could collect, with its qualified name and the block that holds it."""
    for node in body:
        if isinstance(node, FunctionNode):
            yield (*prefix, node.name), node, body
        elif isinstance(node, ast.ClassDef):
            yield from _functions(node.body, (*prefix, node.name))
        else:   # definitions guarded by if, try or with
            for name in ("body", "orelse", "finalbody"):
                block = getattr(node, name, None)
                if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
                    yield from _functions(block, prefix)
            for handler in getattr(node, "handlers", []):
                yield from _functions(handler.body, prefix)


def _names(node: ast.AST, skip: set[int]) -> set[str]:
    """Names read anywhere under this node, leaving out the skipped subtrees."""
    found, stack = set(), [node]
    while stack:
        current = stack.pop()
        if id(current) in skip:
            continue
        if isinstance(current, ast.Name) and isinstance(current.ctx, ast.Load):
            found.add(current.id)
        stack.extend(ast.iter_child_nodes(current))
    return found


def _span(node: ast.stmt, lines: list[str]) -> tuple[int, int]:
    """0-based line range of a statement with its decorators and the comment block right above it."""
    decorators = getattr(node, "decorator_list", [])
    start = min([node.lineno, *(d.lineno for d in decorators)]) - 1
    while start > 0 and lines[start - 1].lstrip().startswith("#"):
        start -= 1
    assert node.end_lineno is not None
    return start, node.end_lineno


def strip_tests(source: str, targets: set[tuple[str, ...]]) -> SealedFile:
    """Remove the named tests, plus module-level data that nothing else in the file uses.

    A parametrized test takes its cases from such data, and the cases state the expected behaviour.
    If any target cannot be found (inherited or generated tests, doctests) the whole file is sealed.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return SealedFile(None, ["<whole file>"])
    found = [(name, node, body) for name, node, body in _functions(tree.body) if name in targets]
    if {name for name, _, _ in found} != targets:
        return SealedFile(None, ["<whole file>"])
    gone = {id(node) for _, node, _ in found}
    removed = sorted({"::".join(name) for name, _, _ in found})
    doomed: list[ast.stmt] = [node for _, node, _ in found]

    growing = True
    while growing:   # data used only by removed data goes too
        growing = False
        dead = set().union(*(_names(node, set()) for node in doomed)) - _names(tree, {id(node) for node in doomed})
        for node in tree.body:
            holders = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
            names = {t.id for t in holders if isinstance(t, ast.Name)}
            if names and len(names) == len(holders) and names <= dead and not any(node is other for other in doomed):
                doomed.append(node)
                removed.extend(sorted(names))
                growing = True

    lines = source.splitlines(keepends=True)
    drop: set[int] = set()
    for node in doomed:
        drop.update(range(*_span(node, lines)))
    fill: dict[int, str] = {}
    for _, _node, body in found:
        if all(id(statement) in gone for statement in body):   # keep an emptied class or branch valid
            first = body[0]
            fill[_span(first, lines)[0]] = " " * first.col_offset + "pass\n"
    kept = [fill.get(i, "" if i in drop else line) for i, line in enumerate(lines)]
    text = "".join(kept)
    ast.parse(text)
    return SealedFile(text, removed)


def defined_tests(source: str) -> set[tuple[str, ...]]:
    try:
        return {name for name, _, _ in _functions(ast.parse(source).body)}
    except SyntaxError:
        return set()


def seal_files(files: dict[str, bytes], node_ids: Iterable[str], protected: Iterable[str] = (),
               collected: Iterable[str] = ()) -> dict[str, SealedFile]:
    """The agent's version of every file that holds one of these tests.

    A doctest can live in the source file under repair. Those files (`protected`) stay: their
    docstrings are documentation, and the visible test command does not run them.

    A test file can import its tests from a helper module (funcy's test_decorators.py does), so a
    test of the same name is also removed from Python files outside `protected` and `collected`,
    the files the task runs directly.
    """
    wanted = by_file(node_ids)
    names = set().union(*wanted.values()) if wanted else set()
    skip = {*protected, *collected, *wanted}
    for path, data in files.items():
        if path not in skip and path.endswith(".py") and (copies := defined_tests(data.decode("utf-8", "replace")) & names):
            wanted[path] = copies
    sealed = {}
    for path, targets in sorted(wanted.items()):
        if path in protected or path not in files:
            continue
        if PurePosixPath(path).suffix != ".py":
            sealed[path] = SealedFile(None, ["<whole file>"])
            continue
        sealed[path] = strip_tests(files[path].decode("utf-8"), targets)
    return sealed


def pack(files: dict[str, bytes]) -> dict[str, str]:
    """Original test files for the verifier. Compressed, so a search of the disk for a test name finds nothing."""
    return {path: base64.b85encode(zlib.compress(data, 9)).decode("ascii") for path, data in sorted(files.items())}


def unpack(packed: dict[str, str]) -> dict[str, bytes]:
    return {path: zlib.decompress(base64.b85decode(text)) for path, text in packed.items()}
