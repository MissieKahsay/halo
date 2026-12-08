"""Every family builds clean items, and a renamed item names nothing by its old name."""

from __future__ import annotations

import random
import re

from testwriter import surface
from testwriter.families import FAMILIES, HELDOUT
from testwriter.generate import build_item


def test_every_family_builds_and_renames_cleanly():
    renamed = 0
    for fam in FAMILIES.values():
        for seed in range(6):
            it = build_item(fam, 500 + seed)
            assert len(it["mutants"]) >= 3, (it["id"], len(it["mutants"]))
            for old, new in it["names"].items():
                renamed += 1
                assert not re.search(rf"\b{re.escape(old)}\b", it["signature"]), it["id"]
                assert f"`{old}`" not in it["doc"], it["id"]
                for source in [it["reference"], *it["variants"], *(m["source"] for m in it["mutants"])]:
                    assert old not in surface.identifiers(source), (it["id"], old)
    assert renamed > 0


def test_docs_name_parameters_only_in_backticks_when_aliased():
    for fam in FAMILIES.values():
        p = fam.sample_params(random.Random(3))
        doc = fam.doc(p)
        # The doc never names the function as code (a word like "chunk" in prose is fine): a rename would miss it.
        assert f"`{fam.entry}`" not in doc and f"{fam.entry}(" not in doc, fam.name
        for old in fam.aliases:
            if old != fam.entry:
                bare = re.sub(r"`[^`]*`", "", doc)
                assert not re.search(rf"\b{re.escape(old)}\b", bare), (fam.name, old)


def test_rename_never_captures_a_name():
    src = "def f(xs, n):\n    total = 0\n    for x in xs:\n        total += x * n\n    return total\n"
    mapping = surface.choose({"f": ["total", "g"], "n": ["x", "total", "m"]}, [src], random.Random(0))
    assert "total" not in mapping.values() and "x" not in mapping.values()


def test_heldout_is_disjoint_and_nonempty():
    assert HELDOUT and set(FAMILIES) >= HELDOUT and set(FAMILIES) - HELDOUT
