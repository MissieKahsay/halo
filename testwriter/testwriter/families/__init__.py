"""Every family, by name. A family's split decides where its items may go: "train" families make training data,
"heldout" families make evaluation items only, so no evaluation item shares a contract with a training item."""

from __future__ import annotations

import inspect

from ..core import Contracted, Family
from . import formatting, lists, numbers, ordering, parsing, text

MODULES = (lists, text, numbers, parsing, ordering, formatting)


def _families(module) -> list[Family]:
    return [
        cls()
        for _, cls in sorted(inspect.getmembers(module, inspect.isclass))
        if issubclass(cls, Family) and cls is not Family and cls.__module__ == module.__name__
    ]


FAMILIES = {f.name: f for module in MODULES for f in _families(module)}
# Items built from open-source packages (infra/pkg_items.py) name their split in their family, so a dev or test item
# can never pass for a training item.
CODE = {"code-train": "train", "code-dev": "heldout", "code-test": "heldout"}
# What a scorer looks an item's family up in: the families above, and the items built from functions written elsewhere.
BY_NAME = {**FAMILIES, Contracted.name: Contracted(), **{name: Contracted() for name in CODE}}

# Fixed before any model was trained, and never changed. The first three were chosen with the first ten families;
# the rest are two per later module, drawn by
# sorted(random.Random(f"heldout-{module}").sample(sorted(names), 2)), never by looking at a model's scores.
HELDOUT = {
    # with the first ten families (lists, text)
    "bucket",
    "compare_versions",
    "page_bounds",
    # numbers
    "mixed_fraction",
    "week_number",
    # parsing
    "parse_clock",
    "parse_ranges",
    # ordering
    "dedupe_by",
    "longest_run",
    # formatting
    "mask_digits",
    "title_case",
}


def split_of(name: str) -> str:
    if name == Contracted.name:
        return "external"
    if name in CODE:
        return CODE[name]
    return "heldout" if name in HELDOUT else "train"
