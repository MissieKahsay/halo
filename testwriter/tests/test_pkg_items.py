"""The real-code builder's closure across a package's modules, its probe sources, and its overlap rule."""

import importlib.util
import sys
from pathlib import Path

import pytest

TW = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pkg_items", TW / "infra/pkg_items.py")
P = importlib.util.module_from_spec(spec)
sys.modules["pkg_items"] = P
spec.loader.exec_module(P)


@pytest.fixture
def unit(tmp_path):
    pkg = tmp_path / "toy"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "_regex.py").write_text("import re\nWORD = re.compile(r'\\w+')\n__all__ = ['WORD']\n")
    (pkg / "helpers.py").write_text("def _twice(n):\n    return 2 * n\n")
    (pkg / "api.py").write_text(
        "from ._regex import *\nfrom .helpers import _twice as twice\nimport json\n\n\n"
        "def count(text):\n    '''Count words.\n\n    >>> count('a b')\n    2\n    '''\n"
        "    return len(WORD.findall(text))\n\n\n"
        "def double(n):\n    '''Double n.'''\n    return twice(n)\n"
    )
    (pkg / "other.py").write_text("import yaml\n\n\ndef load(s):\n    '''Load.'''\n    return yaml.safe_load(s)\n")
    tests = tmp_path / "src" / "toy-1.0" / "tests"
    tests.mkdir(parents=True)
    (tests / "test_api.py").write_text("def test():\n    assert count('x y z') == 3\n    api.double(4)\n")
    return {"kind": "pip", "tops": ["toy"], "base": tmp_path, "dist": "toy"}


def test_a_star_import_from_the_package_is_followed(unit):
    src, read = P.closure(unit, "toy.api", "count")
    ns = {}
    exec(src, ns)
    assert ns["count"]("one two three") == 3 and set(read) == {"toy.api", "toy._regex"}


def test_an_imported_helper_is_copied_in_under_its_alias(unit):
    src, _ = P.closure(unit, "toy.api", "double")
    ns = {}
    exec(src, ns)
    assert ns["double"](4) == 8 and "import json" not in src


def test_another_package_excludes_the_function(unit):
    with pytest.raises(P.external.Excluded) as exc:
        P.closure(unit, "toy.other", "load")
    assert exc.value.args[0] == "reads another package"


def test_probe_seeds_come_from_doctests_and_test_files(unit, monkeypatch):
    monkeypatch.setattr(P, "SRC", unit["base"] / "src")
    assert P.example_calls("Count words.\n\n>>> count('a b')\n2\n", "count") == [["a b"]]
    found = P.test_calls(unit)
    assert found["count"] == [["x y z"]] and found["double"] == [[4]]


def test_every_test_file_layout_is_read():
    for rel in (
        "tests/a.py",
        "test/a.py",
        "pkg/testing/a.py",
        "test_a.py",
        "a_test.py",
        "a_tests.py",
        "tests.py",
        "pkg/test.py",
    ):
        assert P._is_test(Path(rel)), rel
    for rel in ("pkg/a.py", "pkg/contest.py", "typetests/usage.py", "setup.py"):
        assert not P._is_test(Path(rel)), rel


def test_a_function_named_like_a_tested_stdlib_function_or_calling_one_overlaps():
    tested = {"html.escape", "urllib.parse.quote", "textwrap.wrap"}
    assert P.overlap("def escape(s):\n    return s\n", "escape", tested)
    assert P.overlap("from urllib.parse import quote\n\ndef f(s):\n    return quote(s)\n", "f", tested)
    assert P.overlap("import textwrap\n\ndef f(s):\n    return textwrap.wrap(s)\n", "f", tested)
    assert P.overlap("def f(s):\n    return s.upper()\n", "f", tested) is None


def test_the_split_is_by_sha256_order_one_in_five_each():
    split = P.split_of([f"u{k}" for k in range(10)])
    assert sorted(split.values()).count("dev") == 2 and sorted(split.values()).count("test") == 2
