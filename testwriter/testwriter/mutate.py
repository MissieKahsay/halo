"""First-order mutants of a reference implementation: one small syntactic change each, the classic operators of
mutation testing. Which of them are real bugs, and how hard each is to catch, is decided later by running them."""

from __future__ import annotations

import ast
import copy

_CMP_SWAPS = {
    ast.Lt: [ast.LtE, ast.Gt],
    ast.LtE: [ast.Lt, ast.GtE],
    ast.Gt: [ast.GtE, ast.Lt],
    ast.GtE: [ast.Gt, ast.LtE],
    ast.Eq: [ast.NotEq],
    ast.NotEq: [ast.Eq],
    ast.In: [ast.NotIn],
    ast.NotIn: [ast.In],
}
_BIN_SWAPS = {
    ast.Add: [ast.Sub],
    ast.Sub: [ast.Add],
    ast.Mult: [ast.FloorDiv],
    ast.FloorDiv: [ast.Mult],
    ast.Mod: [ast.FloorDiv],
}
_CALL_SWAPS = {
    "min": "max",
    "max": "min",
    "lstrip": "rstrip",
    "rstrip": "lstrip",
    "bisect_left": "bisect_right",
    "bisect_right": "bisect_left",
    "any": "all",
    "all": "any",
    "lower": "upper",
}


def _sites(tree: ast.AST) -> list[tuple[int, str]]:
    """Enumerate (node index, kind) for every mutable site, by a stable walk order."""
    sites = []
    for i, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.Compare):
            for j, op in enumerate(node.ops):
                for k, _ in enumerate(_CMP_SWAPS.get(type(op), [])):
                    sites.append((i, f"cmp:{j}:{k}"))
        elif isinstance(node, ast.BinOp) and type(node.op) in _BIN_SWAPS:
            sites.append((i, "bin"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            if abs(node.value) <= 100:
                sites += [(i, "const:+1"), (i, "const:-1")]
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            sites.append((i, "bool"))
        elif isinstance(node, ast.BoolOp):
            sites.append((i, "boolop"))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            sites.append((i, "not"))
        elif isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
            if name in _CALL_SWAPS:
                sites.append((i, "call"))
        elif isinstance(node, ast.If):
            sites.append((i, "if:negate"))
    return sites


def _apply(tree: ast.AST, index: int, kind: str) -> bool:
    for i, node in enumerate(ast.walk(tree)):
        if i != index:
            continue
        if kind.startswith("cmp:"):
            _, j, k = kind.split(":")
            node.ops[int(j)] = _CMP_SWAPS[type(node.ops[int(j)])][int(k)]()
        elif kind == "bin":
            node.op = _BIN_SWAPS[type(node.op)][0]()
        elif kind.startswith("const:"):
            node.value = node.value + (1 if kind.endswith("+1") else -1)
        elif kind == "bool":
            node.value = not node.value
        elif kind == "boolop":
            node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        elif kind == "not":
            return "drop-not"  # handled by the transformer below
        elif kind == "call":
            if isinstance(node.func, ast.Attribute):
                node.func.attr = _CALL_SWAPS[node.func.attr]
            else:
                node.func.id = _CALL_SWAPS[node.func.id]
        elif kind == "if:negate":
            node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
        return True
    return False


class _DropNot(ast.NodeTransformer):
    def __init__(self, target: int, order: dict[int, int]):
        self.target, self.order = target, order

    def visit_UnaryOp(self, node):  # noqa: N802
        self.generic_visit(node)
        if self.order.get(id(node)) == self.target:
            return node.operand
        return node


def mutants(source: str, limit: int = 200) -> list[tuple[str, str]]:
    """Return [(name, source)] for distinct first-order mutants that still compile."""
    base = ast.parse(source)
    out, seen = [], {ast.unparse(base)}
    for index, kind in _sites(base)[:limit]:
        tree = copy.deepcopy(base)
        result = _apply(tree, index, kind)
        if result == "drop-not":
            order = {id(n): i for i, n in enumerate(ast.walk(tree))}
            tree = _DropNot(index, order).visit(tree)
        elif not result:
            continue
        ast.fix_missing_locations(tree)
        try:
            text = ast.unparse(tree)
            compile(text, "<mutant>", "exec")
        except (SyntaxError, ValueError, TypeError):
            continue
        if text in seen:
            continue
        seen.add(text)
        out.append((f"ast:{kind}@{index}", text + "\n"))
    return out
