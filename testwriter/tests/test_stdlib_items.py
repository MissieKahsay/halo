"""infra/stdlib_items.py: the closure keeps what a function reads and nothing it shadows, calls draw every required
parameter, and the tables cover every function attempted."""

from __future__ import annotations

import ast
import importlib.util
import random
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "stdlib_items", Path(__file__).resolve().parents[1] / "infra" / "stdlib_items.py"
)
si = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(si)

MODULE = """
import re
from os import path as _p
_WS = re.compile(r"\\s+")
LIMIT = 3
UNUSED = 9


def _helper(x):
    return _WS.sub(" ", x)[:LIMIT]


def indent(s):
    return s


def target(text, n=LIMIT):
    \"\"\"Collapse whitespace.\"\"\"
    for indent in range(n):
        text = _helper(text)
    return text


def other():
    return UNUSED
"""


def _defs(source: str) -> list[str]:
    return [n.name for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]


def test_the_closure_keeps_what_the_function_reads_and_the_imports():
    out = si.closure(MODULE, "target")
    assert _defs(out) == ["_helper", "target"]
    assert "_WS = " in out and "LIMIT = 3" in out and "import re" in out and "from os import path" in out
    assert "UNUSED" not in out


def test_a_local_name_does_not_pull_in_the_module_function_it_shadows():
    assert "def indent" not in si.closure(MODULE, "target")


def test_the_closure_runs_like_the_module():
    ns: dict = {}
    exec(si.closure(MODULE, "target"), ns)
    assert ns["target"]("a  b\tc") == "a b"


def test_a_name_bound_nowhere_is_not_self_contained():
    with pytest.raises(si.external.Excluded, match="not self-contained"):
        si.closure("def f(x):\n    return MISSING + x\n", "f")


def test_a_call_holds_every_required_parameter_and_a_prefix_of_the_optional_ones():
    fn = ast.parse("def wrap(text, width=70, **kwargs): pass").body[0]
    rng = random.Random(0)
    lengths = {len(si.draw("textwrap.wrap", rng, fn)) for _ in range(200)}
    assert lengths == {1, 2}


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="the attempted functions are Python 3.12's")
def test_every_function_attempted_has_its_pools():
    names = si.attempted()
    assert names and set(names) == set(si.PARAMS)
    assert not set(names) & set(si.LEFT_OUT)
    assert {p for pools in si.PARAMS.values() for p in pools} <= set(si.POOLS)


def test_a_call_that_leaves_out_an_optional_parameter_is_a_probe():
    prompt = "import re\n\n\ndef f(x: int, y: re.Pattern = re.I, *rest, z=0, **kw) -> int:\n    return x + 1\n"
    row = {"task_id": "m.f", "entry_point": "f", "prompt": prompt, "canonical_solution": "", "contract": "",
           "base_input": [[k] for k in range(25)], "plus_input": []}  # fmt: skip
    assert si._Recorded(row).inputs(random.Random(0), {}, 240) == [[k] for k in range(25)]
    with pytest.raises(si.external.Excluded, match="too few probes"):
        si.external.Problem(row).inputs(random.Random(0), {}, 240)


def test_a_closure_that_can_print_is_found():
    assert si._prints("import sys\n\n\ndef f(x):\n    if x:\n        print(x)\n    sys.stdout.write('y')\n") == [
        "print",
        "sys.stdout.write",
    ]
    assert si._prints(si.closure(MODULE, "target")) == []
