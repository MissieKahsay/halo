"""Items from code people run every day: CPython 3.12's standard library, under rules fixed before any was built.

    python3.12 infra/stdlib_items.py --out runs/sets/external-stdlib.jsonl --report runs/sets/external-stdlib.json

One item per public, documented, top-level function of the fourteen modules in MODULES, less those in LEFT_OUT, made
by testwriter.external's Problem and generate.build_item, unchanged, from a HumanEval+-shaped row: the prompt is the
function with every top-level statement of its module it uses (closure), the contract is empty, and the probe calls
drawn from POOLS, as PARAMS names them, are base_input. The model reads the signature and the docstring. Before the
build, calls on which the reference raises AssertionError are dropped, since the scorer reads that as outside a
contract, and so are those whose answer no JSON case can state, as Problem.inputs drops them. A function is left out,
with its reason, under external's rules; when no closure can be made; when its reference differs from the real
function on a kept call; or when the reference or a kept mutant takes between 0.05 s and 3 s on one (NEAR). Run under
Python 3.12, the eval image's, whose standard library it reads.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import copy
import hashlib
import heapq
import importlib
import json
import os
import platform
import random
import symtable
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from testwriter import external, sandbox  # noqa: E402
from testwriter.generate import FamilyBug, NoMutant, build_item  # noqa: E402

SEED0 = 5_000_000
N_CALLS = 400
NEAR = (0.05, 3.0)
MODULES = (
    "textwrap", "shlex", "string", "posixpath", "genericpath", "fnmatch", "calendar", "bisect", "heapq", "html",
    "difflib", "urllib.parse", "email.utils", "statistics",
)  # fmt: skip
LEFT_OUT = {
    **{f"posixpath.{n}": "reads the file system, the environment or the current directory" for n in (
        "exists", "lexists", "isdir", "isfile", "islink", "ismount", "getsize", "getmtime", "getatime", "getctime",
        "samefile", "sameopenfile", "samestat", "expanduser", "expandvars", "abspath", "realpath", "relpath")},
    **{f"genericpath.{n}": "reads the file system" for n in (
        "exists", "isdir", "isfile", "islink", "getsize", "getmtime", "getatime", "getctime", "samefile",
        "sameopenfile", "samestat")},
    **{f"email.utils.{n}": "reads the clock or the host" for n in ("formatdate", "localtime", "make_msgid")},
    **{f"calendar.{n}": "prints or sets module state" for n in ("prmonth", "prcal", "setfirstweekday")},
    "difflib.diff_bytes": "takes only bytes and a callable",
    "urllib.parse.quote_from_bytes": "takes only bytes",
    "email.utils.format_datetime": "takes only a datetime",
}  # fmt: skip


# Typed pools: each draws one argument. Fixed before any item was built; nothing here was chosen after a model ran.
def _pick(*xs):
    return lambda rng: rng.choice(xs)


_WORDS = ("the", "a", "quick", "brown", "fox", "jumps", "over", "lazy", "dog.", "Hello,", "world!", "well-known",
          "e.g.", "x", "supercalifragilistic", "don't", "ÉCOLE", "naïve", "42", "3.14", "(note)", "end.", "UPPER",
          "mixedCase", "tab")  # fmt: skip
_GAPS = (" ", " ", " ", "  ", "\t", "\n", " \n ", "\n\n")
_SHELL = ("ls", "-la", "'a b'", '"c d"', "e\\ f", "#x", "a#b", "'it'\\''s'", '"q\\"r"', "$HOME", ";", "|", "&&",
          "''", '""', "\\\\", "'open", '"open', "x=1", "*.txt", "a\tb", "ünï")  # fmt: skip
_SEGS = ("", "a", "b", "c.txt", "..", ".", "dir", ".hidden", "x.tar.gz", "a b", "name.", "d", "ü.py")
_NAMES = ("a.txt", "A.TXT", "b.py", ".hidden", "dir/file.c", "data[1].csv", "x", "", "a*b", "[ab]", "readme",
          "a.TXT", "file.tar.gz", "?", "a/b/c.txt", "notes.md", "abc")  # fmt: skip
_PATTERNS = ("*", "*.txt", "?.py", "[ab]*", "[!a]*", "*.[ch]", "a*b", "[a-c]?", "**", "", "[", "[]", "[!]", "\\*",
             "*[0-9]*", "*.TXT", "x?y", "[]]", "[!]]", "*/*", "a[", "[a-]", "*.*", "data[[]1].csv")  # fmt: skip
_YEARS = (1, 4, 100, 400, 1600, 1700, 1800, 1899, 1900, 1904, 1970, 1999, 2000, 2004, 2023, 2024, 2100, 2400, 9999,
          0, -4, 10000)  # fmt: skip
_HTML = ("&", "<", ">", '"', "'", "&amp;", "&lt;", "&#39;", "&#x27;", "&nbsp;", "&copy", "&bogus;", "&#0;",
         "&#x110000;", "&#128512;", "a", "b c", "<b>", "&ampx", "&#65", "&#x41;", "&AMP;", "&eacute;", "&#x80;",
         "&notit;", "&#;")  # fmt: skip
_SCHEMES = ("", "http", "https", "ftp", "mailto", "file", "HTTP", "svn+ssh")
_NETLOCS = ("", "example.com", "user:pw@host:8080", "[::1]:80", "Host.COM", "a.b.c:0", "xn--bcher-kva.ch")
_UPATHS = ("", "/", "/a/b", "/a/../b", "/p;params", "relative/path", "/%7Euser", "/a b", "/a/b/", "/ü")
_QUERIES = ("", "?q=1", "?a=1&b=2", "?x", "?a=1;b=2", "?k=v%3D1", "?", "?a=%20b+c")
_FRAGS = ("", "#frag", "#", "#a?b")
_ODD_URLS = ("//host/path", "path?only", "?q", "#f", "http:/x", "http://", "mailto:a@b.c", "x:y", "HTTP://H/P",
             "  http://a/b ", "http://a/b#c#d", "javascript:alert(1)", "http://[::1", "file:///etc/hosts")  # fmt: skip
_REL = ("", "g", "./g", "g/", "/g", "//g", "?y", "g?y", "#s", "g#s", "..", "../g", "../..", "../../g", ";x", "http:g",
        "https://other/x", "g;x?y#s", ".", "../../../g", "/./g", "g/./h", "g/../h")  # fmt: skip
_QS = ("a=1&b=2", "a=1&a=2", "a=&b", "a=%20b+c", "=x", "&&", "a=1;b=2", "", "x", "a=1&b=2&c=3", "k=v%3D1", "a==b",
       "%zz=1", "a=%E2%82%AC", "a+b=c+d", "a=1&&b=2")  # fmt: skip
_QUOTED = ("a%20b", "%7Euser", "%zz", "%e2%82%ac", "a+b", "%", "%4", "100%", "%41%42", "%C3%A9t%C3%A9", "%ff",
           "plain", "", "a%2Fb", "%20%20")  # fmt: skip
_RAW = ("a b", "/path/to x", "?&=", "é", "€", "~user", "", "a+b", "100%", "<tag>", "a/b?c=d", "'\"", "tab\there")
_ADDRS = ("John Doe <john@example.com>", "john@example.com", '"Doe, John" <jd@x.org>', "<a@b>", "a@b (Comment)",
          "bad <<x@y>>", "", "Name <>", "x@y, z@w", '"quoted@at" <q@x>', "Ünï <u@x.de>", "a@b@c", "group: a@b, c@d;",
          "=?utf-8?q?J=C3=B6rg?= <j@x>")  # fmt: skip
_RFC2231 = ("us-ascii'en-us'This%20is", "''abc", "utf-8''%E2%82%AC", "plain", "a'b", "a'b'c'd", "'en'x", "")
_SIMILAR = ("apple", "appel", "ape", "peach", "puppy", "apply", "ample", "maple", "pineapple", "app", "", "APPLE")
_LINES = ("", "\n", "  #  \n", "# comment\n", "code\n", "   \n", "#", " x # y", "\t\n", "a\n", "b\n", "c\n")


def _text(rng, words=12):
    n = rng.randint(0, words)
    s = "".join(rng.choice(_WORDS) + rng.choice(_GAPS) for _ in range(n)).rstrip(" ") if n else ""
    return rng.choice(("", " ", "  ", "\n")) + s if rng.random() < 0.2 else s


def _block(rng):
    lines = []
    for _ in range(rng.randint(0, 5)):
        kind = rng.random()
        if kind < 0.15:
            lines.append(rng.choice(("", "   ", "\t")))
        else:
            lines.append(rng.choice(("", " ", "  ", "    ", "\t", "  \t")) + _text(rng, 4).replace("\n", " "))
    return "\n".join(lines) + ("\n" if rng.random() < 0.5 else "")


def _path(rng):
    segs = [rng.choice(_SEGS) for _ in range(rng.randint(0, 4))]
    lead = rng.choice(("", "", "/", "//", "///"))
    return lead + rng.choice(("/", "/", "//")).join(segs) + rng.choice(("", "", "/"))


def _sorted_ints(rng):
    return sorted(rng.randint(-5, 15) for _ in range(rng.randint(0, 10)))


def _ints(rng):
    return [rng.randint(-5, 20) for _ in range(rng.randint(0, 9))]


def _heap(rng):
    h = _ints(rng)
    heapq.heapify(h)
    return h


def _url(rng):
    if rng.random() < 0.2:
        return rng.choice(_ODD_URLS)
    scheme, netloc = rng.choice(_SCHEMES), rng.choice(_NETLOCS)
    head = (scheme + ":" if scheme else "") + ("//" + netloc if netloc or rng.random() < 0.3 else "")
    return head + rng.choice(_UPATHS) + rng.choice(_QUERIES) + rng.choice(_FRAGS)


def _query_obj(rng):
    keys = ("a", "b", "q", "x y", "é", "k&v")
    vals = ("1", "", "a b", "€", "x=y", "/")
    if rng.random() < 0.5:
        return {rng.choice(keys): rng.choice(vals) for _ in range(rng.randint(0, 3))}
    return [[rng.choice(keys), rng.choice(vals)] for _ in range(rng.randint(0, 3))]


POOLS = {
    "text": _text,
    "block": _block,
    "prefix": _pick("", "> ", "  ", "#", "\t", "--"),
    "width": lambda rng: rng.choice((1, 2, 3, 5, 6, 8, 10, 12, 15, 20, 30, 40, 70)) if rng.random() < 0.95 else 0,
    "bool": _pick(True, False),
    "shell": lambda rng: " ".join(rng.choice(_SHELL) for _ in range(rng.randint(0, 5))),
    "shell_word": lambda rng: rng.choice(_SHELL + ("", "plain", "a b", "@x", "x%y", "-n")),
    "argv": lambda rng: [rng.choice(_SHELL + ("", "plain")) for _ in range(rng.randint(0, 4))],
    "sep": _pick(None, " ", ",", "-", "ab", "  ", ""),
    "path": _path,
    "paths": lambda rng: [_path(rng) for _ in range(rng.randint(0, 4))],
    "prefixed": lambda rng: [
        rng.choice(("inter", "interest", "internal", "in", "", "Inter", "x", "interstellar"))
        + rng.choice(("", "s", "ing"))
        for _ in range(rng.randint(0, 4))
    ],
    "filename": _pick(*_NAMES),
    "filenames": lambda rng: [rng.choice(_NAMES) for _ in range(rng.randint(0, 5))],
    "pattern": lambda rng: rng.choice(_PATTERNS)
    if rng.random() < 0.7
    else rng.choice(_PATTERNS) + rng.choice(_PATTERNS),
    "year": lambda rng: rng.choice(_YEARS) if rng.random() < 0.5 else rng.randint(1, 9999),
    "month": lambda rng: rng.randint(1, 12) if rng.random() < 0.85 else rng.choice((0, 13, -1)),
    "day": lambda rng: rng.randint(1, 31) if rng.random() < 0.9 else rng.choice((0, 32)),
    "timetuple": lambda rng: [
        rng.randint(1960, 2040),
        rng.randint(1, 12),
        rng.randint(1, 28),
        rng.randint(0, 23),
        rng.randint(0, 59),
        rng.randint(0, 60),
    ]
    + [0] * rng.choice((0, 0, 3)),
    "sorted_ints": _sorted_ints,
    "int": lambda rng: rng.randint(-6, 16),
    "lo": lambda rng: rng.randint(0, 6) if rng.random() < 0.9 else -1,
    "hi": lambda rng: None if rng.random() < 0.4 else rng.randint(0, 12),
    "ints": _ints,
    "heap": _heap,
    "n": lambda rng: rng.randint(-1, 7),
    "html_text": lambda rng: "".join(rng.choice(_HTML) for _ in range(rng.randint(0, 6))),
    "word": _pick(*_SIMILAR),
    "words_like": lambda rng: [rng.choice(_SIMILAR) for _ in range(rng.randint(0, 6))],
    "cutoff": _pick(0.0, 0.3, 0.5, 0.6, 0.8, 1.0, -0.1, 1.1),
    "line": _pick(*_LINES),
    "char": _pick(" ", "\t", "a", "\n", "#", "", "ab"),
    "ws": _pick(" \t", "", " ", "\n", "ab"),
    "lines": lambda rng: [rng.choice(_LINES[8:] + ("d\n", "a", "x\n")) for _ in range(rng.randint(0, 5))],
    "delta": lambda rng: [
        rng.choice(("  a\n", "- b\n", "+ c\n", "? ^\n", "  d\n", "+ e\n", "- f\n")) for _ in range(rng.randint(0, 6))
    ],
    "which": _pick(1, 2, 0, 3),
    "url": _url,
    "rel_url": _pick(*_REL),
    "scheme": _pick(*_SCHEMES),
    "parts6": lambda rng: [
        rng.choice(_SCHEMES),
        rng.choice(_NETLOCS),
        rng.choice(_UPATHS),
        rng.choice(("", "p")),
        rng.choice(("", "q=1", "a=1&b")),
        rng.choice(("", "f")),
    ],
    "parts5": lambda rng: [
        rng.choice(_SCHEMES),
        rng.choice(_NETLOCS),
        rng.choice(_UPATHS),
        rng.choice(("", "q=1", "a=1&b")),
        rng.choice(("", "f")),
    ],
    "query": lambda rng: rng.choice(_QS) if rng.random() < 0.7 else rng.choice(_QS) + "&" + rng.choice(_QS),
    "quoted": lambda rng: "".join(rng.choice(_QUOTED) for _ in range(rng.randint(1, 3))),
    "encoding": _pick("utf-8", "latin-1", "ascii"),
    "errors": _pick("strict", "replace", "ignore"),
    "raw_text": lambda rng: "".join(rng.choice(_RAW) for _ in range(rng.randint(1, 3))),
    "safe": _pick("", "/", ":/?", "=&", "~", "é"),
    "query_obj": _query_obj,
    "addr": lambda rng: rng.choice(_ADDRS),
    "addrs": lambda rng: [rng.choice(_ADDRS) for _ in range(rng.randint(0, 3))],
    "addr_pair": lambda rng: [
        rng.choice(("", "John Doe", "Doe, John", 'A "B" C', "Jörg", "a\\b")),
        rng.choice(("john@example.com", "", "a@b", "bad")),
    ],
    "quoted_str": _pick('"abc"', "<abc>", "abc", '"a\\"b"', '"', "", "<>", '"a\\\\b"', "'x'"),
    "rfc2231": _pick(*_RFC2231),
    "text_short": lambda rng: rng.choice(("abc", "a b", "€", "", "This is", "ü", "100%")),
    "charset": _pick(None, "utf-8", "iso-8859-1", "us-ascii"),
    "language": _pick(None, "en", "en-us"),
    "params": lambda rng: [["text/plain", ""]]
    + [
        [
            rng.choice(("charset", "name", "title*", "a*0", "a*1")),
            rng.choice(('"utf-8"', "x", "''abc", "us-ascii'en'a%20b", '"q"')),
        ]
        for _ in range(rng.randint(0, 3))
    ],
    "data": lambda rng: [rng.randint(-3, 12) for _ in range(rng.randint(0, 8))],
}

# The pool of each positional parameter, in order. Calls pass the required ones and a prefix of random length of the
# optional ones; *args, keyword-only and positional-only parameters are never drawn (Problem's validity call names only
# the positional ones), nor a parameter that takes a callable.
PARAMS = {
    "textwrap.wrap": ["text", "width"], "textwrap.fill": ["text", "width"], "textwrap.shorten": ["text", "width"],
    "textwrap.dedent": ["block"], "textwrap.indent": ["block", "prefix"],
    "shlex.split": ["shell", "bool", "bool"], "shlex.join": ["argv"], "shlex.quote": ["shell_word"],
    "string.capwords": ["text", "sep"],
    **{f"posixpath.{n}": ["path"] for n in (
        "normcase", "isabs", "join", "split", "splitdrive", "splitroot", "basename", "dirname", "isjunction")},
    "posixpath.commonpath": ["paths"], "genericpath.commonprefix": ["prefixed"],
    "fnmatch.fnmatch": ["filename", "pattern"], "fnmatch.fnmatchcase": ["filename", "pattern"],
    "fnmatch.filter": ["filenames", "pattern"], "fnmatch.translate": ["pattern"],
    "calendar.isleap": ["year"], "calendar.leapdays": ["year", "year"], "calendar.weekday": ["year", "month", "day"],
    "calendar.monthrange": ["year", "month"], "calendar.timegm": ["timetuple"],
    **{f"bisect.{n}": ["sorted_ints", "int", "lo", "hi"] for n in (
        "bisect_left", "bisect_right", "insort_left", "insort_right")},
    "heapq.heappush": ["heap", "int"], "heapq.heappop": ["heap"], "heapq.heapreplace": ["heap", "int"],
    "heapq.heappushpop": ["heap", "int"], "heapq.heapify": ["ints"], "heapq.merge": [],
    "heapq.nsmallest": ["n", "ints"], "heapq.nlargest": ["n", "ints"],
    "html.escape": ["html_text", "bool"], "html.unescape": ["html_text"],
    "difflib.get_close_matches": ["word", "words_like", "n", "cutoff"], "difflib.IS_LINE_JUNK": ["line"],
    "difflib.IS_CHARACTER_JUNK": ["char", "ws"], "difflib.unified_diff": ["lines", "lines"],
    "difflib.context_diff": ["lines", "lines"], "difflib.ndiff": ["lines", "lines"],
    "difflib.restore": ["delta", "which"],
    "urllib.parse.urlparse": ["url", "scheme", "bool"], "urllib.parse.urlsplit": ["url", "scheme", "bool"],
    "urllib.parse.urlunparse": ["parts6"], "urllib.parse.urlunsplit": ["parts5"],
    "urllib.parse.urljoin": ["url", "rel_url", "bool"], "urllib.parse.urldefrag": ["url"],
    "urllib.parse.unquote_to_bytes": ["quoted"], "urllib.parse.unquote": ["quoted", "encoding", "errors"],
    "urllib.parse.unquote_plus": ["quoted", "encoding", "errors"],
    "urllib.parse.parse_qs": ["query", "bool", "bool"], "urllib.parse.parse_qsl": ["query", "bool", "bool"],
    "urllib.parse.quote": ["raw_text", "safe"], "urllib.parse.quote_plus": ["raw_text", "safe"],
    "urllib.parse.urlencode": ["query_obj", "bool", "safe"],
    "email.utils.formataddr": ["addr_pair", "charset"], "email.utils.getaddresses": ["addrs"],
    "email.utils.parseaddr": ["addr"], "email.utils.unquote": ["quoted_str"],
    "email.utils.decode_rfc2231": ["rfc2231"], "email.utils.encode_rfc2231": ["text_short", "charset", "language"],
    "email.utils.decode_params": ["params"],
    **{f"statistics.{n}": ["data"] for n in (
        "mean", "fmean", "geometric_mean", "harmonic_mean", "median", "median_low", "median_high", "median_grouped",
        "mode", "multimode", "quantiles", "variance", "pvariance", "stdev", "pstdev")},
    **{f"statistics.{n}": [] for n in ("covariance", "correlation", "linear_regression")},
}  # fmt: skip

# The sandbox reads its answers from the child's standard output, so a call that prints corrupts them: a sandbox run that
# returns no JSON is the sandbox failing, and a function whose closure can print is left out before any call, since a
# mutant could print on an input no probe tried and break its scoring.
_SANDBOX_FAILS = (sandbox.SandboxError, json.JSONDecodeError)

REAL = "import {module} as _m\n\n\ndef {name}(*args):\n    return _m.{name}(*args)\n"


def _module_file(module: str) -> Path:
    return Path(importlib.import_module(module).__file__)


def candidates() -> list[str]:
    """Every public, documented function each module defines at top level with def, in __all__ where there is one."""
    names = []
    for module in MODULES:
        public = getattr(importlib.import_module(module), "__all__", None)
        for node in ast.parse(_module_file(module).read_text()).body:
            if (
                isinstance(node, ast.FunctionDef)
                and not node.name.startswith("_")
                and (public is None or node.name in public)
                and ast.get_docstring(node)
            ):
                names.append(f"{module}.{node.name}")
    return sorted(names)


def attempted() -> list[str]:
    return [q for q in candidates() if q not in LEFT_OUT]


def _binds(stmt: ast.stmt) -> set[str]:
    """The module-level names a top-level statement binds."""
    if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return {stmt.name}
    out = set()
    for n in ast.walk(stmt):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, ast.FunctionDef | ast.ClassDef):
            out.add(n.name)
        elif isinstance(n, ast.alias) and n.name != "*":
            out.add((n.asname or n.name).split(".")[0])
    return out


def _reads(stmt: ast.stmt) -> set[str]:
    """The module-level names a top-level statement reads, at module level or in any scope it opens."""
    top = symtable.symtable(ast.unparse(stmt), "<stmt>", "exec")
    used = {s.get_name() for s in top.get_symbols() if s.is_referenced()}
    stack = list(top.get_children())
    while stack:
        table = stack.pop()
        used |= {s.get_name() for s in table.get_symbols() if s.is_referenced() and s.is_global()}
        stack.extend(table.get_children())
    return used


def closure(source: str, name: str) -> str:
    """The function `name` with every top-level statement of its module it reads, transitively, and the module's
    import statements, in the module's order. Excluded when a name it reads is bound nowhere it can see."""
    body = ast.parse(source).body
    binds = [_binds(s) for s in body]
    imports = {i for i, s in enumerate(body) if isinstance(s, ast.Import | ast.ImportFrom)}
    star = any(isinstance(s, ast.ImportFrom) and any(a.name == "*" for a in s.names) for s in body)
    target = next(i for i, s in enumerate(body) if isinstance(s, ast.FunctionDef) and s.name == name)
    keep, todo, read = set(), [target], set()
    while todo:
        i = todo.pop()
        if i in keep:
            continue
        keep.add(i)
        names = _reads(body[i])
        read |= names
        todo += [j for j, b in enumerate(binds) if j not in keep and j not in imports and names & b]
    known = set().union(*binds) | set(dir(builtins)) | {"__name__", "__file__", "__doc__", "__spec__"}
    missing = sorted(read - known)
    if missing and not star:
        raise external.Excluded("not self-contained", f"reads {', '.join(missing)}, bound nowhere in the module")
    return ast.unparse(ast.Module(body=[body[i] for i in sorted(keep | imports)], type_ignores=[])) + "\n"


def draw(qual: str, rng: random.Random, fn: ast.FunctionDef) -> list:
    """One call: every required positional parameter, then a prefix of random length of the optional ones."""
    pools = PARAMS[qual]
    required = len(fn.args.args) - len(fn.args.defaults)
    if len(pools) < required:
        raise ValueError(f"{qual}: PARAMS names {len(pools)} pools for {required} required parameters")
    return [POOLS[p](rng) for p in pools[: rng.randint(required, len(pools))]]


class _Recorded(external.Problem):
    """external.Problem, keeping the probe calls it returns for the timing pass, and with an input check that binds a
    call to the function's whole signature. external.Problem's check takes the positional parameters alone, with no
    defaults, which fits HumanEval+ (every call gives every argument) but would read a call that leaves out an
    optional parameter as invalid. The check's defaults are None, so it needs no name of the module."""

    def __init__(self, row: dict):
        super().__init__(row)
        args = copy.deepcopy(external._entry(ast.parse(row["prompt"]), self.entry).args)
        args.defaults = [ast.Constant(None) for _ in args.defaults]
        args.kw_defaults = [None if d is None else ast.Constant(None) for d in args.kw_defaults]
        for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if a is not None:
                a.annotation = None
        self._checker = self._with_contract(f"def {self.entry}({ast.unparse(args)}):\n    return None\n")

    def inputs(self, rng, p, n):
        self.kept = super().inputs(rng, p, n)
        return self.kept


def _prints(source: str) -> list[str]:
    """The calls in a module that write to standard output: print, or anything reached through sys.stdout."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            func = ast.unparse(node.func)
            if func == "print" or "stdout" in func:
                found.add(func)
    return sorted(found)


def _near(entry: str, sources: list[str], calls: list) -> str | None:
    """Which source, if any, takes between NEAR[0] and NEAR[1] seconds on some call. A call that times out under NEAR[0]
    is tried twice more under it, so a moment of load on the host is not a slow call; one still slow goes to NEAR[1]."""
    fast = sandbox.run(entry, sources, calls, per_call_s=NEAR[0])
    for k, out in enumerate(fast):
        slow = [c for c, r in zip(calls, out, strict=True) if "timeout" in r]
        for _ in range(2):
            if slow:
                again = sandbox.run(entry, [sources[k]], slow, per_call_s=NEAR[0])[0]
                slow = [c for c, r in zip(slow, again, strict=True) if "timeout" in r]
        for start in range(0, len(slow), 10):
            again = sandbox.run(entry, [sources[k]], slow[start : start + 10], per_call_s=NEAR[1])[0]
            for c, r in zip(slow[start : start + 10], again, strict=True):
                if "timeout" not in r:
                    who = "the reference" if k == 0 else f"mutant {k - 1}"
                    return f"{who} took between {NEAR[0]} s and {NEAR[1]} s on {json.dumps(c)[:200]}"
    return None


def build(qual: str, seed: int) -> dict:
    """The item for one function, or Excluded with the rule that leaves it out."""
    module, name = qual.rsplit(".", 1)
    source = _module_file(module).read_text()
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    prompt = closure(source, name)
    if _prints(prompt):
        raise external.Excluded("writes to standard output", f"its closure calls {', '.join(_prints(prompt))}")
    rng = random.Random(seed)
    calls, seen = [], set()
    for _ in range(N_CALLS):
        call = draw(qual, rng, fn)
        key = json.dumps(call)
        if key not in seen and external.plain(call):
            seen.add(key)
            calls.append(call)
    row = {"task_id": qual, "entry_point": name, "prompt": prompt, "canonical_solution": "", "contract": "",
           "base_input": calls, "plus_input": []}  # fmt: skip
    problem = external.Problem(row)
    ref = problem.reference({})
    try:
        outs = sandbox.run(name, [ref, REAL.format(module=module, name=name)], calls)
        kinds = sandbox.run(external.KIND, [ref + external._KIND_SOURCE.format(kind=external.KIND, entry=name)], calls)
    except _SANDBOX_FAILS as exc:
        raise external.Excluded("sandbox fails", str(exc)[-300:]) from exc
    if any("error" in r for r in outs[0][:1]):
        raise external.Excluded("not self-contained", f"the closure does not load: {outs[0][0]['error'][:200]}")
    kept = []
    for call, mine, real, kind in zip(calls, outs[0], outs[1], kinds[0], strict=True):
        if mine.get("raise") == "AssertionError" or not ("raise" in kind or external._stated(kind)):
            continue
        if json.dumps(mine, sort_keys=True) != json.dumps(real, sort_keys=True):
            raise external.Excluded(
                "differs from the real function",
                f"{json.dumps(call)[:150]}: the closure gives {json.dumps(mine)[:100]}, the real {json.dumps(real)[:100]}",
            )
        kept.append(call)
    recorded = _Recorded(row | {"base_input": kept})
    try:
        item = build_item(recorded, seed, rename=False)
    except NoMutant as exc:
        raise external.Excluded("no mutant", str(exc)) from exc
    except FamilyBug as exc:
        raise external.Excluded("witness or reference fails", str(exc)) from exc
    except _SANDBOX_FAILS as exc:
        raise external.Excluded("sandbox fails", str(exc)[-300:]) from exc
    try:
        slow = _near(name, [item["reference"]] + [m["source"] for m in item["mutants"]], recorded.kept)
    except _SANDBOX_FAILS as exc:
        raise external.Excluded("sandbox fails", str(exc)[-300:]) from exc
    if slow:
        raise external.Excluded("near the time limit", slow)
    rel = _module_file(module).relative_to(_module_file("os").parent)
    return item | {"id": f"stdlib-{qual}", "source": f"CPython {platform.python_version()} Lib/{rel}: {name}"}


def _attempt(job: tuple[str, int]) -> dict:
    try:
        return build(*job)
    except external.Excluded as exc:
        return {"excluded": list(exc.args)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="the items, JSONL")
    ap.add_argument("--report", required=True, help="every function attempted, its item or exclusion, and the host")
    args = ap.parse_args(argv)
    if sys.version_info[:2] != (3, 12):
        sys.exit(f"run under Python 3.12, the eval image's; this is {platform.python_version()}")
    names = attempted()
    missing = [q for q in names if q not in PARAMS]
    if missing:
        sys.exit(f"no PARAMS row for {missing}")
    jobs = [(q, SEED0 + k) for k, q in enumerate(names)]
    load_start = os.getloadavg()
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as ex:
        built = list(ex.map(_attempt, jobs))
    items = [it for it in built if "id" in it]
    with open(args.out, "w") as f:
        f.writelines(json.dumps(it) + "\n" for it in items)
    reasons: dict[str, int] = {}
    for it in built:
        if "excluded" in it:
            reasons[it["excluded"][0]] = reasons.get(it["excluded"][0], 0) + 1
    report = {
        "python": platform.python_version(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpus": os.cpu_count(),
            "load_start": [round(x, 2) for x in load_start],
            "load_end": [round(x, 2) for x in os.getloadavg()],
        },
        "modules": {m: hashlib.sha256(_module_file(m).read_bytes()).hexdigest() for m in MODULES},
        "left_out_by_name": LEFT_OUT,
        "attempted": len(names),
        "items": len(items),
        "excluded": reasons,
        "functions": [
            {"name": q, "seed": s} | ({"item": it["id"]} if "id" in it else {"excluded": it["excluded"]})
            for (q, s), it in zip(jobs, built, strict=True)
        ],
        "items_sha256": hashlib.sha256(Path(args.out).read_bytes()).hexdigest(),
    }
    Path(args.report).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in ("python", "attempted", "items", "excluded", "items_sha256")}, indent=1))
    for f in report["functions"]:
        if "excluded" in f:
            print(f"{f['name']}: {f['excluded'][0]}: {f['excluded'][1]}", file=sys.stderr)


if __name__ == "__main__":
    main()
