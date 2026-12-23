"""How much of a function's behaviour do a task's tests pin down? No model needed.

A binary test reward pays for whatever the tests do not check. Two sets of wrong programs measure
that before any training: repairs that fix only part of the injected bug, and small mutations of
the original function. A task whose tests accept them will also reward such patches
(docs/ANALYSIS_REWARD_STRENGTH.md).
"""
from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations
import random

SWAPS: dict[type, type] = {ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE,
                           ast.GtE: ast.Gt, ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.In: ast.NotIn, ast.NotIn: ast.In,
                           ast.And: ast.Or, ast.Or: ast.And, ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div,
                           ast.Div: ast.Mult}
FULL_SUBSETS = 5   # up to this many changed blocks, every partial repair is tried


@dataclass(frozen=True)
class Variant:
    label: str
    source: str


def _tree(source: str) -> str | None:
    """The program without comments, formatting and docstrings; None if it does not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and ast.get_docstring(node, clean=False):
            node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree)


def changed_blocks(original: str, buggy: str) -> Sequence[tuple[str, int, int, int, int]]:
    """difflib opcodes from the buggy to the original lines, unchanged runs included."""
    return SequenceMatcher(None, buggy.splitlines(keepends=True), original.splitlines(keepends=True), autojunk=False).get_opcodes()


def partial_repairs(original: str, buggy: str) -> list[Variant]:
    """Programs with some but not all of the bug's changes undone."""
    old, new = buggy.splitlines(keepends=True), original.splitlines(keepends=True)
    codes = changed_blocks(original, buggy)
    units = [i for i, code in enumerate(codes) if code[0] != "equal"]
    if len(units) < 2:
        return []
    sizes = range(1, len(units)) if len(units) <= FULL_SUBSETS else (1, len(units) - 1)
    complete, broken = _tree(original), _tree(buggy)
    variants, seen = [], {complete, broken, None}
    for size in sizes:
        for chosen in combinations(units, size):
            text = "".join("".join(new[c[3]:c[4]] if c[0] == "equal" or i in chosen else old[c[1]:c[2]])
                           for i, c in enumerate(codes))
            shape = _tree(text)
            if shape not in seen:
                seen.add(shape)
                variants.append(Variant(f"repairs {[units.index(i) + 1 for i in chosen]} of {len(units)}", text))
    return variants


def touched_scopes(original: str, buggy: str) -> list[ast.stmt]:
    """Innermost functions (else classes) of the original that the bug's changes fall into."""
    lines: set[int] = set()
    for tag, _, _, start, end in changed_blocks(original, buggy):
        if tag != "equal":
            lines.update(range(start + 1, end + 1) if end > start else (start, start + 1))
    scopes = [node for node in ast.walk(ast.parse(original))
              if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)]

    def first(node: ast.stmt) -> int:
        return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])

    found: dict[int, ast.stmt] = {}
    for line in sorted(lines):
        around = [node for node in scopes if first(node) <= line <= (node.end_lineno or node.lineno)]
        functions = [node for node in around if not isinstance(node, ast.ClassDef)]
        for node in sorted(functions or around, key=lambda n: (n.end_lineno or 0) - n.lineno)[:1]:
            found[id(node)] = node
    return list(found.values())


def _replacements(node: ast.AST) -> Iterator[tuple[ast.AST, str, str]]:
    """(node to replace, new text, operator name) for every mutation of this one node."""
    def swapped(kind: str, **fields) -> tuple[ast.AST, str, str]:
        clone = ast.parse(ast.unparse(node), mode="eval").body
        for name, value in fields.items():
            setattr(clone, name, value)
        return node, f"({ast.unparse(clone)})", kind

    if isinstance(node, ast.Compare):
        for i, op in enumerate(node.ops):
            yield swapped("comparison", ops=[*node.ops[:i], SWAPS[type(op)](), *node.ops[i + 1:]])
    elif isinstance(node, ast.BoolOp):
        yield swapped("and/or", op=SWAPS[type(node.op)]())
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        yield node, f"({ast.unparse(node.operand)})", "drop not"
    elif isinstance(node, ast.BinOp) and type(node.op) in SWAPS:
        yield swapped("arithmetic", op=SWAPS[type(node.op)]())
    elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
        yield node, str(not node.value), "constant"
    elif isinstance(node, ast.Constant) and type(node.value) is int:
        yield node, str(node.value + 1), "constant"
    elif isinstance(node, ast.If | ast.While | ast.IfExp):
        yield node.test, f"(not ({ast.unparse(node.test)}))", "negate condition"
    elif isinstance(node, ast.Return) and node.value is not None and not (isinstance(node.value, ast.Constant) and node.value.value is None):
        yield node.value, "None", "return None"
    elif isinstance(node, ast.Raise):
        yield node, "pass", "drop raise"
    elif isinstance(node, ast.Assign | ast.AugAssign | ast.Delete) or isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        yield node, "pass", "drop statement"
    elif isinstance(node, ast.Break | ast.Continue):
        yield node, "continue" if isinstance(node, ast.Break) else "break", "break/continue"


def _replace(source: str, node: ast.AST, text: str) -> str:
    """Splice text over the node's span. ast columns count UTF-8 bytes."""
    lines = source.encode("utf-8").splitlines(keepends=True)
    first, last = node.lineno - 1, node.end_lineno - 1   # type: ignore[attr-defined]
    head, tail = lines[first][:node.col_offset], lines[last][node.end_col_offset:]   # type: ignore[attr-defined]
    return b"".join([*lines[:first], head + text.encode("utf-8") + tail, *lines[last + 1:]]).decode("utf-8")


def mutants(original: str, buggy: str, limit: int = 40, seed: int = 0) -> list[Variant]:
    """First-order mutants of the functions the bug touched, at most `limit` drawn at random."""
    variants, seen = [], {_tree(original), None}
    for scope in touched_scopes(original, buggy):
        for node in ast.walk(scope):
            for target, text, kind in _replacements(node):
                mutated = _replace(original, target, text)
                shape = _tree(mutated)
                if shape not in seen:
                    seen.add(shape)
                    variants.append(Variant(f"line {target.lineno}: {kind}", mutated))   # type: ignore[attr-defined]
    if len(variants) > limit:
        variants = random.Random(seed).sample(variants, limit)
    return variants
