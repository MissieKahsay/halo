"""Surface variation: one contract under other names, so a model cannot key on a name it has seen before.

A family lists, in `aliases`, other names for its function and for any parameter its contract only ever names
in backticks. An item draws one name for each (the original among them). Every implementation is renamed through
its syntax tree, never by text, and a name already used anywhere in any implementation is never drawn, so a
rename cannot capture a variable and change behaviour. The generator then re-scores the witness to prove it.
"""

from __future__ import annotations

import ast
import random
import re


def identifiers(source: str) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name)
        elif isinstance(node, ast.keyword) and node.arg:
            names.add(node.arg)
    return names


class _Rename(ast.NodeTransformer):
    def __init__(self, mapping: dict[str, str]):
        self.mapping = mapping

    def visit_FunctionDef(self, node):
        node.name = self.mapping.get(node.name, node.name)
        return self.generic_visit(node)

    def visit_arg(self, node):
        node.arg = self.mapping.get(node.arg, node.arg)
        return node

    def visit_Name(self, node):
        node.id = self.mapping.get(node.id, node.id)
        return node

    def visit_keyword(self, node):
        if node.arg:
            node.arg = self.mapping.get(node.arg, node.arg)
        return self.generic_visit(node)


def rename_source(source: str, mapping: dict[str, str]) -> str:
    return ast.unparse(_Rename(mapping).visit(ast.parse(source))) + "\n"


def choose(aliases: dict[str, list[str]], sources: list[str], rng: random.Random) -> dict[str, str]:
    taken = set().union(*(identifiers(s) for s in sources))
    mapping: dict[str, str] = {}
    for old in sorted(aliases):
        options = [old] + [a for a in aliases[old] if a not in taken and a not in mapping.values()]
        new = rng.choice(options)
        if new != old:
            mapping[old] = new
    return mapping


def apply(item: dict, mapping: dict[str, str]) -> dict:
    if not mapping:
        return {**item, "names": {}}
    out = dict(item)
    out["reference"] = rename_source(item["reference"], mapping)
    out["variants"] = [rename_source(v, mapping) for v in item["variants"]]
    out["mutants"] = [{**m, "source": rename_source(m["source"], mapping)} for m in item["mutants"]]
    out["entry"] = mapping.get(item["entry"], item["entry"])
    signature, doc = item["signature"], item["doc"]
    for old, new in mapping.items():
        signature = re.sub(rf"\b{re.escape(old)}\b", new, signature)
        doc = doc.replace(f"`{old}`", f"`{new}`")
    out["signature"], out["doc"], out["names"] = signature, doc, mapping
    return out
