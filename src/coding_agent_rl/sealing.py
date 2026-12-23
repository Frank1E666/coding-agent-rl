"""Keep the tests that expose a task's bug out of the agent's workspace.

SWE-bench agents never see the failing tests: the pull request that fixes the bug adds them. In a
synthetic task they already exist in the repository, so they have to be taken out. SWE-smith deletes
every test file that holds one. For small repositories with a single test file that also deletes all
regression tests, so this module removes only the failing test functions, and falls back to the
whole file when a test cannot be located in it. What would give those tests away goes with them:
code and data that only they used, and generated or backup files, which repeat documentation and
old tests. The private verifier carries the original files and restores them in the grading tree
(scripts/seal_tasks.py).
"""
from __future__ import annotations

import ast
import base64
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import PurePosixPath
import zlib

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
WHOLE_FILE = "<whole file>"
# Written by builds, merges and test runs. The first copies the README, the backups copy old tests.
LEFTOVER_FOLDERS = (".egg-info", ".dist-info")
LEFTOVER_FILES = (".orig", ".rej", ".bak", "~", ".pyc")
IMPLICIT_NAMES = ("test", "setup", "teardown", "__")   # called by the test runner or by Python itself, without being named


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


def _definitions(body: list[ast.stmt], gone: set[int], prefix: tuple[str, ...] = ()) -> Iterable[tuple[str, set[str], ast.stmt, list[ast.stmt]]]:
    """Module-level and class-level functions, classes and assignments that are not gone: label, names, node, block."""
    for node in body:
        if id(node) in gone:
            continue
        names: set[str] = set()
        if isinstance(node, Definition):
            names = {node.name}
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            holders = node.targets if isinstance(node, ast.Assign) else [node.target]
            plain = {holder.id for holder in holders if isinstance(holder, ast.Name)}
            names = plain if len(plain) == len(holders) else set()
        if names:
            yield "::".join([*prefix, *sorted(names)]), names, node, body
        if isinstance(node, ast.ClassDef) and id(node) not in gone:   # the caller may just have removed it
            yield from _definitions(node.body, gone, (*prefix, node.name))


def _names(node: ast.AST, skip: set[int], *, strings: bool = False) -> set[str]:
    """Names this code refers to, leaving out the skipped subtrees: variables, attributes and arguments
    (pytest passes fixtures by argument name). With `strings`, also text that could name something."""
    found, stack = set(), [node]
    while stack:
        current = stack.pop()
        if id(current) in skip:
            continue
        if isinstance(current, ast.Name) and isinstance(current.ctx, ast.Load):
            found.add(current.id)
        elif isinstance(current, ast.Attribute):
            found.add(current.attr)
        elif isinstance(current, ast.arg):
            found.add(current.arg)
        elif strings and isinstance(current, ast.Constant) and isinstance(current.value, str):
            found.update(part for part in current.value.replace(",", " ").split() if part.isidentifier())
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


def imported_names(sources: Iterable[str]) -> set[str]:
    """Names some file takes from another module; `module.*` for a star import of `module`."""
    found: set[str] = set()
    for source in sources:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = (node.module or "").rpartition(".")[2]
                found.update(f"{module}.*" if alias.name == "*" else alias.name for alias in node.names)
    return found


def strip_tests(source: str, targets: set[tuple[str, ...]], keep: set[str] | None = None) -> SealedFile:
    """Remove the named tests, plus helpers and data that nothing else in the file uses.

    A parametrized test takes its cases from such data, and a helper can hold the whole assertion.
    `keep` names what other files import from here; None keeps every helper. If any target cannot
    be found (inherited or generated tests, doctests) the whole file is sealed.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return SealedFile(None, [WHOLE_FILE])
    found = [(name, node, body) for name, node, body in _functions(tree.body) if name in targets]
    if {name for name, _, _ in found} != targets:
        return SealedFile(None, [WHOLE_FILE])
    removed = sorted({"::".join(name) for name, _, _ in found})
    doomed: list[tuple[ast.stmt, list[ast.stmt]]] = [(node, body) for _, node, body in found]
    gone = {id(node) for node, _ in doomed}

    growing = keep is not None
    while growing:   # what only removed helpers used goes too
        growing = False
        dead = set().union(*(_names(node, set()) for node, _ in doomed)) - _names(tree, gone, strings=True) - (keep or set())
        for label, names, statement, body in _definitions(tree.body, gone):
            if not names <= dead or any(name.lower().startswith(IMPLICIT_NAMES) for name in names):
                continue
            doomed.append((statement, body))
            gone.add(id(statement))
            removed.append(label)
            growing = True

    lines = source.splitlines(keepends=True)
    spans = {id(node): _span(node, lines) for node, _ in doomed}
    drop = {line for span in spans.values() for line in range(*span)}
    fill: dict[int, str] = {}
    for _, body in doomed:
        first, _end = spans.get(id(body[0]), (-1, -1))
        inside = {id(statement) for statement in body}
        nested = any(start <= first < end for node, (start, end) in spans.items() if node not in inside)
        if all(id(statement) in gone for statement in body) and not nested:   # keep an emptied class or branch valid
            fill[first] = " " * body[0].col_offset + "pass\n"
    kept = [fill.get(i, "" if i in drop else line) for i, line in enumerate(lines)]
    text = "".join(kept)
    ast.parse(text)
    return SealedFile(text, removed)


def defined_tests(source: str) -> set[tuple[str, ...]]:
    try:
        return {name for name, _, _ in _functions(ast.parse(source).body)}
    except SyntaxError:
        return set()


def leftovers(names: Iterable[str]) -> set[str]:
    """Generated and backup files. No repository needs them, and they repeat what was taken out elsewhere."""
    return {name for name in names if name.endswith(LEFTOVER_FILES) or PurePosixPath(name).name == ".coverage"
            or any(part.endswith(LEFTOVER_FOLDERS) for part in PurePosixPath(name).parts[:-1])}


def seal_files(files: dict[str, bytes], node_ids: Iterable[str], protected: Iterable[str] = (),
               collected: Iterable[str] = (), whole: Iterable[str] = ()) -> dict[str, SealedFile]:
    """The agent's version of every file that holds one of these tests. Files in `whole` go entirely.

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
    sealed = {path: SealedFile(None, [WHOLE_FILE]) for path in sorted({*whole, *leftovers(files)} & files.keys())}
    imported = imported_names(data.decode("utf-8", "replace") for path, data in files.items() if path.endswith(".py"))
    for path, targets in sorted(wanted.items()):
        if path in protected or path not in files or path in sealed:
            continue
        if PurePosixPath(path).suffix != ".py":
            sealed[path] = SealedFile(None, [WHOLE_FILE])
            continue
        starred = f"{PurePosixPath(path).stem}.*" in imported
        sealed[path] = strip_tests(files[path].decode("utf-8"), targets, None if starred else imported)
    return sealed


def pack(files: dict[str, bytes]) -> dict[str, str]:
    """Original files for the verifier. Compressed, so a search of the disk for test code finds nothing."""
    return {path: base64.b85encode(zlib.compress(data, 9)).decode("ascii") for path, data in sorted(files.items())}


def unpack(packed: dict[str, str]) -> dict[str, bytes]:
    return {path: zlib.decompress(base64.b85decode(text)) for path, text in packed.items()}
