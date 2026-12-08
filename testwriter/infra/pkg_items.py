"""Items from open-source Python packages, by the rules below, fixed before any item was built.

    python3.12 infra/pkg_items.py --out-dir runs/sets/pkg --report runs/sets/pkg/report.json [--units NAME ...]

The packages sit in runs/pkgs/site (`uv pip install --target`, the versions the report records) and TheAlgorithms/
Python in runs/pkgs/TheAlgorithms-Python (a clone at ALGOS_COMMIT), one unit. Each is installed from
infra/pkg_requirements.txt, with hashes. Units are split before any item is built: in sha256(name) order, positions
0, 5, 10, … are dev, 1, 6, 11, … test, the rest train. A unit keeps at most CAP items, drawn with
random.Random("cap-" + unit) from those built. A train item whose closure calls one of the standard-library test
set's functions, or whose function shares a name with one, is dropped and counted.

One item per public, documented, module-level function, by infra/stdlib_items.py's rules: the model reads the
signature and the docstring; the reference is the function with every statement it uses, from its own module and,
through the package's own imports, from the package's other modules; mutants and witness by generate.build_item.
A function is left out, with its reason, when its closure reads another package, when the closure differs from the
real function on a kept call, or under stdlib_items' and external's rules. Probe calls: every call of the function
with literal arguments in its docstring's examples, then perturbations of those calls drawn with random.Random(seed).
"""

from __future__ import annotations

import argparse
import ast
import builtins
import copy
import doctest
import email
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import stdlib_items as S  # noqa: E402

from testwriter import external, sandbox  # noqa: E402
from testwriter.generate import FamilyBug, NoMutant, build_item  # noqa: E402

SEED0 = 6_000_000
N_CALLS = 400
TW = Path(__file__).resolve().parents[1]
SITE = TW / "runs/pkgs/site"
SRC = TW / "runs/pkgs/src"  # each distribution's sdist, unpacked; read for its test files, never run
ALGOS = TW / "runs/pkgs/TheAlgorithms-Python"
ALGOS_COMMIT = "30507bbe41397065728167fb09aa820f9fce8dc7"
STDLIB_ITEMS = TW / "runs/sets/external-stdlib.jsonl"
CAP = 40
# Distribution -> import package, as registered; pyhumps is dropped (DROPPED).
PACKAGES = {
    "inflection": "inflection", "boltons": "boltons", "more-itertools": "more_itertools", "toolz": "toolz",
    "pydash": "pydash", "python-string-utils": "string_utils", "stringcase": "stringcase", "titlecase": "titlecase",
    "jsonpointer": "jsonpointer", "jsonpatch": "jsonpatch", "jmespath": "jmespath", "glom": "glom", "dpath": "dpath",
    "werkzeug": "werkzeug", "django": "django", "requests": "requests", "packaging": "packaging", "semver": "semver",
    "natsort": "natsort", "wcwidth": "wcwidth", "markupsafe": "markupsafe", "humanize": "humanize",
    "sqlparse": "sqlparse", "ftfy": "ftfy", "click": "click", "tomli": "tomli", "pathvalidate": "pathvalidate",
    "word2number": "word2number",
}  # fmt: skip
DROPPED = {"pyhumps": "its METADATA licence is The Unlicense, not one the registration lists (a classifier says MIT)"}
LICENCES = ("MIT", "BSD", "Apache", "PSF", "ISC")
SKIP_PARTS = {"tests", "test", "testing", "migrations", "templates", "__pycache__", "scripts", "docs"}
MAX_ARG_CHARS = 2_000


class Excluded(external.Excluded):
    pass


# ---------------------------------------------------------------- units and their split


def units() -> dict[str, dict]:
    """Every unit: a distribution, or TheAlgorithms/Python, whose top-level folders are its packages."""
    out = {name: {"kind": "pip", "tops": [top], "base": SITE, "dist": name} for name, top in PACKAGES.items()}
    folders = [
        d.name
        for d in sorted(ALGOS.iterdir())
        if d.is_dir() and d.name.isidentifier() and not d.name.startswith("_") and d.name not in SKIP_PARTS
    ]
    out["TheAlgorithms/Python"] = {"kind": "algos", "tops": folders, "base": ALGOS}
    return out


def split_of(names: list[str]) -> dict[str, str]:
    order = sorted(names, key=lambda n: hashlib.sha256(n.encode()).hexdigest())
    return {n: ("dev", "test", "train", "train", "train")[i % 5] for i, n in enumerate(order)}


# ---------------------------------------------------------------- modules


def module_file(base: Path, mod: str) -> Path | None:
    p = base / Path(*mod.split("."))
    if (p / "__init__.py").is_file():
        return p / "__init__.py"
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    return None


def is_package(base: Path, mod: str) -> bool:
    f = module_file(base, mod)
    return f is not None and f.name == "__init__.py"


def resolve(base: Path, mod: str, node: ast.ImportFrom) -> str:
    if not node.level:
        return node.module or ""
    parts = mod.split(".")
    pkg = parts if is_package(base, mod) else parts[:-1]
    pkg = pkg[: len(pkg) - (node.level - 1)] if node.level > 1 else pkg
    return ".".join(pkg + ([node.module] if node.module else []))


def modules_of(unit: dict) -> list[str]:
    files = []
    for top in unit["tops"]:
        root = unit["base"] / top
        files += [root.with_suffix(".py")] if root.with_suffix(".py").is_file() else sorted(root.rglob("*.py"))
    out = []
    for f in files:
        rel = f.relative_to(unit["base"]).with_suffix("")
        parts = list(rel.parts)
        if SKIP_PARTS & set(parts) or parts[-1].startswith("test") or parts[-1] in ("__main__", "conftest", "setup"):
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if all(p.isidentifier() for p in parts):
            out.append(".".join(parts))
    return out


def _static_all(body: list[ast.stmt]) -> set[str] | None:
    for s in body:
        if isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in s.targets):
            try:
                return set(ast.literal_eval(s.value))
            except ValueError:
                return None
    return None


def candidates(unit: dict) -> list[tuple[str, str]]:
    warnings.simplefilter("ignore", SyntaxWarning)  # third-party sources with old escapes
    out = []
    for mod in modules_of(unit):
        try:
            body = ast.parse(module_file(unit["base"], mod).read_text()).body
        except (SyntaxError, UnicodeDecodeError, ValueError):
            continue
        public = _static_all(body)
        for node in body:
            if (
                isinstance(node, ast.FunctionDef)
                and not node.name.startswith("_")
                and (public is None or node.name in public)
                and ast.get_docstring(node)
            ):
                out.append((mod, node.name))
    return out


# ---------------------------------------------------------------- closure across the package's own modules


def _local(tops: list[str], target: str) -> bool:
    return target.split(".")[0] in tops


def _star_names(base: Path, target: str) -> set[str]:
    """The names `from target import *` binds: its __all__, else its public top-level names."""
    body = ast.parse(module_file(base, target).read_text()).body
    public = _static_all(body)
    names = set().union(*[S._binds(x) for x in body]) if body else set()
    return public if public is not None else {n for n in names if not n.startswith("_")}


def closure(unit: dict, mod: str, name: str) -> tuple[str, list[str]]:
    """The function with every statement it reads, transitively, from its module and from the package modules it
    imports names from. Excluded when it reads another package, a whole module of its own package, or a name bound
    nowhere it can see, or when two modules bind one name differently. Returns the source and the modules read."""
    base, top = unit["base"], unit["tops"]
    std = set(sys.stdlib_module_names)
    needs: dict[str, set[str]] = {mod: {name}}
    done: dict[str, tuple] = {}
    deps: dict[str, set[str]] = {}
    alias_lines: dict[str, list[str]] = {}
    futures: set[str] = set()
    changed = True
    while changed:
        changed = False
        for m in list(needs):
            if m in done and done[m][0] == frozenset(needs[m]):
                continue
            f = module_file(base, m)
            if f is None:
                raise Excluded("reads another package", f"{m} is not a module of {top}")
            body = ast.parse(f.read_text()).body
            binds = [S._binds(s) for s in body]
            imports = {i for i, s in enumerate(body) if isinstance(s, ast.Import | ast.ImportFrom)}
            defs = [i for i, b in enumerate(binds) if i not in imports and b & needs[m]]
            imported = {n for i in imports for n in binds[i]}
            if not defs and not (needs[m] & imported):
                raise Excluded("not self-contained", f"{', '.join(sorted(needs[m]))} bound nowhere in {m}")
            keep, todo, read = set(), list(defs), set(needs[m] & imported)
            while todo:
                i = todo.pop()
                if i in keep:
                    continue
                keep.add(i)
                names = S._reads(body[i])
                read |= names
                todo += [j for j, b in enumerate(binds) if j not in keep and j not in imports and names & b]
            kept_imports, deps[m], alias_lines[m] = [], set(), []
            known = set().union(*binds) | set(dir(builtins)) | {"__name__", "__file__", "__doc__", "__spec__"}
            missing, star_std = read - known, False
            for i in sorted(imports):
                s = body[i]
                if not (isinstance(s, ast.ImportFrom) and any(a.name == "*" for a in s.names)):
                    continue
                target = resolve(base, m, s)
                if not s.level and target.split(".")[0] in std:
                    star_std = True
                    kept_imports.append(i)
                    continue
                if not _local(top, target) or module_file(base, target) is None:
                    raise Excluded("reads another package", f"{m} imports * from {target}")
                found = missing & _star_names(base, target)
                if found:
                    deps[m].add(target)
                    for n in found - needs.setdefault(target, set()):
                        needs[target].add(n)
                        changed = True
                    missing -= found
            if missing and not star_std:
                raise Excluded("not self-contained", f"{m} reads {', '.join(sorted(missing))}, bound nowhere in it")
            for i in sorted(imports):
                s = body[i]
                if not (binds[i] & read):
                    continue
                if isinstance(s, ast.ImportFrom) and s.module == "__future__":
                    futures.add(ast.unparse(s))
                    continue
                if isinstance(s, ast.Import):
                    for a in s.names:
                        root = a.name.split(".")[0]
                        if root in std:
                            continue
                        if (a.asname or root) in read:
                            what = "a module of its own package" if _local(top, a.name) else "another package"
                            raise Excluded("reads another package" if what == "another package" else
                                           "reads a whole module", f"{m} imports {a.name}")  # fmt: skip
                    kept_imports.append(i)
                    continue
                target = resolve(base, m, s)
                if not s.level and target.split(".")[0] in std:
                    kept_imports.append(i)
                    continue
                if not _local(top, target):
                    raise Excluded("reads another package", f"{m} imports from {target}")
                for a in s.names:
                    bound = a.asname or a.name
                    if a.name == "*" or bound not in read:
                        continue
                    if module_file(base, f"{target}.{a.name}") is not None:
                        raise Excluded("reads a whole module", f"{m} imports the module {target}.{a.name}")
                    deps[m].add(target)
                    if a.name not in needs.setdefault(target, set()):
                        needs[target].add(a.name)
                        changed = True
                    if bound != a.name:
                        alias_lines[m].append(f"{bound} = {a.name}")
            done[m] = (frozenset(needs[m]), body, sorted(keep | set(kept_imports)))
            changed = changed or len(done) < len(needs)
    order, state = [], {}

    def visit(m: str) -> None:
        if state.get(m) == 1:
            raise Excluded("not self-contained", f"its modules import each other in a cycle through {m}")
        if state.get(m) == 2:
            return
        state[m] = 1
        for d in sorted(deps.get(m, ())):
            visit(d)
        state[m] = 2
        order.append(m)

    visit(mod)
    blocks, bound_by = [], {}
    for m in order:
        _, body, idx = done[m]
        stmts = [body[i] for i in idx]
        for s in stmts:
            if isinstance(s, ast.Import | ast.ImportFrom):
                continue
            text = ast.unparse(s)
            for n in S._binds(s):
                if bound_by.setdefault(n, text) != text:
                    raise Excluded("name clash in closure", f"{n} is bound differently in two of the modules it reads")
        blocks.append(ast.unparse(ast.Module(body=stmts, type_ignores=[])))
        blocks.extend(alias_lines[m])
    return "\n".join(sorted(futures) + blocks) + "\n", order


# ---------------------------------------------------------------- overlap with the standard-library test set


def stdlib_test_functions() -> set[str]:
    """module.name of every function in the standard-library test set."""
    out = set()
    for line in STDLIB_ITEMS.read_text().splitlines():
        it = json.loads(line)
        out.add(it["id"].removeprefix("stdlib-"))
    return out


def overlap(source: str, entry: str, tested: set[str]) -> str | None:
    """Why a closure overlaps the standard-library test set, or None: it calls one of its functions (through an import
    of its module or of the function), or its own function has the name of one."""
    short = {q.rsplit(".", 1)[1] for q in tested}
    if entry in short:
        return f"its name, {entry}, is a tested standard-library function's"
    tree = ast.parse(source)
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for a in node.names:
                names[a.asname or a.name] = f"{node.module}.{a.name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            dotted = ast.unparse(node.func)
            head, _, rest = dotted.partition(".")
            full = names.get(head, head) + ("." + rest if rest else "")
            full = full.replace("os.path.", "posixpath.")
            if full in tested:
                return f"it calls {full}"
    return None


# ---------------------------------------------------------------- probe calls


def _literal(node: ast.expr):
    value = ast.literal_eval(node)

    def norm(v):
        if isinstance(v, tuple | list):
            return [norm(x) for x in v]
        if isinstance(v, dict):
            return {k: norm(x) for k, x in v.items()}
        return v

    return norm(value)


def example_calls(doc: str, name: str) -> list[list]:
    """Every call of `name` with literal positional arguments and no keywords in the docstring's examples."""
    out = []
    try:
        examples = doctest.DocTestParser().get_examples(doc)
    except ValueError:
        return out
    for ex in examples:
        try:
            tree = ast.parse(ex.source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or node.keywords:
                continue
            f = node.func
            if not ((isinstance(f, ast.Name) and f.id == name) or (isinstance(f, ast.Attribute) and f.attr == name)):
                continue
            if any(isinstance(a, ast.Starred) for a in node.args):
                continue
            try:
                call = [_literal(a) for a in node.args]
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                continue
            if external.plain(call):
                out.append(call)
    return out


def _is_test(rel: Path) -> bool:
    """A test file: under a test, tests or testing folder, or named test_*, *_test, *_tests, test or tests."""
    return (
        bool({"test", "tests", "testing"} & set(rel.parts[:-1]))
        or rel.name.startswith("test_")
        or rel.name.endswith(("_test.py", "_tests.py"))
        or rel.name in ("test.py", "tests.py")
    )


def test_files(unit: dict) -> list[Path]:
    if unit["kind"] == "algos":
        roots = [ALGOS]
    else:
        norm = unit["dist"].replace("-", "_").lower()
        roots = [d for d in SRC.iterdir() if d.name.replace("-", "_").lower().startswith(norm + "_")]
    return sorted(f for r in roots for f in r.rglob("*.py") if _is_test(f.relative_to(r)))


def test_calls(unit: dict) -> dict[str, list[list]]:
    """Every call with literal positional arguments and no keywords in the unit's test files, by callee name."""
    out: dict[str, list[list]] = {}
    for f in test_files(unit):
        try:
            tree = ast.parse(f.read_text())
        except (SyntaxError, UnicodeDecodeError, ValueError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or node.keywords or not node.args:
                continue
            fn = node.func
            callee = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
            if callee is None or any(isinstance(a, ast.Starred) for a in node.args):
                continue
            try:
                call = [_literal(a) for a in node.args]
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                continue
            if external.plain(call):
                out.setdefault(callee, []).append(call)
    return out


_CHARS = " _-./,:;!?0aZé\t"


def _perturb(v, rng: random.Random, depth: int = 0):
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return rng.choice(
            [0, 1, -1, v + 1, v - 1, -v, v * 2, v // 2, rng.randint(-100, 100), 10 ** rng.randint(2, 12)]
        )
    if isinstance(v, str):
        if not v:
            return rng.choice(["a", " ", "A b", "0", "é", "a_b-c"])
        i = rng.randrange(len(v))
        c = rng.choice(v + _CHARS)
        return rng.choice([
            "", v.upper(), v.lower(), v.title(), v.swapcase(), v[::-1], v[1:], v[:-1], v * 2, v + " ", " " + v,
            v[:i] + c + v[i:], v[:i] + v[i + 1 :], v[:i] + c + v[i + 1 :], v.replace(" ", "_"), v.replace("_", " "),
        ])  # fmt: skip
    if isinstance(v, list):
        if not v:
            return rng.choice([[0], [""], [1, 2], ["a", "b"]])
        w = list(v)
        pick = rng.randrange(8)
        if pick == 0:
            return []
        if pick == 1:
            return w[::-1]
        if pick == 2:
            return w[1:]
        if pick == 3:
            return w + w[:1]
        if pick == 4:
            rng.shuffle(w)
            return w
        if pick == 5 and depth < 3:
            j = rng.randrange(len(w))
            w[j] = _perturb(w[j], rng, depth + 1)
            return w
        if pick == 6:
            try:
                return sorted(w)
            except TypeError:
                return w[:-1]
        return w[:-1]
    if isinstance(v, dict):
        if not v:
            return {"a": 1}
        w = dict(v)
        k = rng.choice(sorted(w))
        pick = rng.randrange(3)
        if pick == 0:
            del w[k]
        elif pick == 1 and depth < 3:
            w[k] = _perturb(w[k], rng, depth + 1)
        else:
            w[k + "_x"] = copy.deepcopy(w[k])
        return w
    return v


def probe_calls(seeds: list[list], rng: random.Random, n: int = N_CALLS) -> list[list]:
    calls, seen = [], set()

    def add(c):
        key = json.dumps(c, sort_keys=True)
        if key not in seen and external.plain(c) and len(key) <= MAX_ARG_CHARS:
            seen.add(key)
            calls.append(c)

    unique = list({json.dumps(c, sort_keys=True): c for c in seeds}.values())
    for c in rng.sample(unique, n) if len(unique) > n else unique:
        add(c)
    if not seeds:
        return calls
    for _ in range(n * 10):
        if len(calls) >= n:
            break
        c = copy.deepcopy(rng.choice(seeds if rng.random() < 0.5 else calls))
        if not c:
            continue
        for _ in range(rng.choice([1, 1, 1, 2])):
            j = rng.randrange(len(c))
            c[j] = _perturb(c[j], rng)
        add(c)
    return calls


# ---------------------------------------------------------------- one item


def _real(unit: dict, mod: str, name: str) -> str:
    return (
        f"import sys\nsys.path.insert(0, {str(unit['base'])!r})\nimport {mod} as _m\n\n\n"
        f"def {name}(*args):\n    return _m.{name}(*args)\n"
    )


def build(job: tuple) -> dict:
    uname, unit, split, mod, name, seed, from_tests = job
    source = module_file(unit["base"], mod).read_text()
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    rng = random.Random(seed)
    calls = probe_calls(example_calls(ast.get_docstring(fn) or "", name) + from_tests, rng)
    if len(calls) < external.MIN_PROBE:
        raise Excluded("too few probes", f"{len(calls)} probe calls from its examples and tests, fewer than 20")
    prompt, read = closure(unit, mod, name)
    if split == "train":
        why = overlap(prompt, name, stdlib_test_functions())
        if why:
            raise Excluded("overlaps the standard-library test set", why)
    if S._prints(prompt):
        raise Excluded("writes to standard output", f"its closure calls {', '.join(S._prints(prompt))}")
    row = {"task_id": f"{mod}.{name}", "entry_point": name, "prompt": prompt, "canonical_solution": "",
           "contract": "", "base_input": calls, "plus_input": []}  # fmt: skip
    try:
        problem = external.Problem(row)
    except (SyntaxError, StopIteration) as exc:
        raise Excluded("not self-contained", f"the closure does not parse: {exc}") from exc
    ref = problem.reference({})
    try:
        outs = sandbox.run(name, [ref, _real(unit, mod, name)], calls)
        kinds = sandbox.run(external.KIND, [ref + external._KIND_SOURCE.format(kind=external.KIND, entry=name)], calls)
    except S._SANDBOX_FAILS as exc:
        raise Excluded("sandbox fails", str(exc)[-300:]) from exc
    if any("error" in r for r in outs[0][:1]):
        raise Excluded("not self-contained", f"the closure does not load: {outs[0][0]['error'][:200]}")
    if any("error" in r for r in outs[1][:1]):
        raise Excluded("sandbox fails", f"the real function does not load: {outs[1][0]['error'][:200]}")
    kept = []
    for call, mine, real, kind in zip(calls, outs[0], outs[1], kinds[0], strict=True):
        if mine.get("raise") == "AssertionError" or not ("raise" in kind or external._stated(kind)):
            continue
        if json.dumps(mine, sort_keys=True) != json.dumps(real, sort_keys=True):
            raise Excluded(
                "differs from the real function",
                f"{json.dumps(call)[:150]}: the closure gives {json.dumps(mine)[:100]}, the real {json.dumps(real)[:100]}",
            )
        kept.append(call)
    recorded = S._Recorded(row | {"base_input": kept})
    try:
        item = build_item(recorded, seed, rename=False)
    except NoMutant as exc:
        raise Excluded("no mutant", str(exc)) from exc
    except FamilyBug as exc:
        raise Excluded("witness or reference fails", str(exc)) from exc
    except S._SANDBOX_FAILS as exc:
        raise Excluded("sandbox fails", str(exc)[-300:]) from exc
    try:
        slow = S._near(name, [item["reference"]] + [m["source"] for m in item["mutants"]], recorded.kept)
    except S._SANDBOX_FAILS as exc:
        raise Excluded("sandbox fails", str(exc)[-300:]) from exc
    if slow:
        raise Excluded("near the time limit", slow)
    rel = module_file(unit["base"], mod).relative_to(unit["base"])
    where = f"TheAlgorithms/Python {ALGOS_COMMIT[:12]}" if unit["kind"] == "algos" else f"{uname} {_version(uname)}"
    files = {str(module_file(unit["base"], m).relative_to(unit["base"])): hashlib.sha256(
        module_file(unit["base"], m).read_bytes()).hexdigest() for m in read}  # fmt: skip
    return item | {"id": f"code-{uname}:{mod}.{name}", "family": f"code-{split}", "split": split,
                   "unit": uname, "source": f"{where} {rel}: {name}", "inlined": files}  # fmt: skip


def build_capped(jobs: list[tuple], workers: int) -> list[dict]:
    """Each unit's functions in the order random.Random("cap-" + unit) shuffles them, built until CAP have built: the
    first CAP items in that order are a uniform draw of CAP from all the unit would build, and the rest need not be
    built. Functions after the CAP-th item are recorded as not built, or, if a worker already built them, as over the
    cap."""
    order: dict[str, list[int]] = {}
    for k, j in enumerate(jobs):
        order.setdefault(j[0], []).append(k)
    for u, ks in order.items():
        random.Random(f"cap-{u}").shuffle(ks)
    done: dict[int, dict] = {}
    nxt = {u: 0 for u in order}
    running: dict = {}

    def first_cap_reached(u: str) -> bool:
        built = 0
        for k in order[u]:
            if k not in done:
                return False
            built += "id" in done[k]
            if built >= CAP:
                return True
        return False

    def wanted(u: str) -> bool:
        pending = sum(1 for k in running.values() if jobs[k][0] == u)
        built = sum("id" in done[k] for k in order[u] if k in done)
        return nxt[u] < len(order[u]) and not first_cap_reached(u) and built + pending < CAP

    with ProcessPoolExecutor(workers) as ex:
        while True:
            progress = True
            while len(running) < 2 * workers and progress:
                progress = False
                for u in sorted(order):
                    if len(running) < 2 * workers and wanted(u):
                        k = order[u][nxt[u]]
                        nxt[u] += 1
                        running[ex.submit(_attempt, jobs[k])] = k
                        progress = True
            if not running:
                break
            finished, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for fut in finished:
                done[running.pop(fut)] = fut.result()
    out = []
    for k, j in enumerate(jobs):
        out.append(done.get(k, {"excluded": ["not built", f"{j[0]} reached its cap of {CAP} first"]}))
    for u, ks in order.items():
        built = 0
        for k in ks:
            if k in done and "id" in done[k]:
                built += 1
                if built > CAP:
                    out[k] = {
                        "excluded": ["over the unit's cap", f"{u}'s first {CAP} items came earlier in its order"]
                    }
    return out


def _attempt(job: tuple) -> dict:
    try:
        return build(job)
    except external.Excluded as exc:
        return {"excluded": list(exc.args)}
    except Exception as exc:  # a defect of this builder on one function: recorded, never silent
        return {"excluded": ["builder error", f"{type(exc).__name__}: {str(exc)[:200]}"]}


# ---------------------------------------------------------------- provenance


def _meta(dist: str) -> email.message.Message | None:
    norm = dist.replace("-", "_").lower()
    for d in SITE.glob("*.dist-info"):
        if d.name.lower().startswith(norm + "-"):
            return email.message_from_string((d / "METADATA").read_text())
    return None


def _version(dist: str) -> str:
    m = _meta(dist)
    return m["Version"] if m else "?"


def _licence(dist: str) -> str:
    m = _meta(dist)
    if m is None:
        return "?"
    lic = m.get("License-Expression") or m.get("License") or ""
    cls = [c.split("::")[-1].strip() for c in m.get_all("Classifier") or [] if c.startswith("License")]
    return "; ".join(x for x in [lic.strip(), *cls] if x)


def _algos_commit() -> str:
    return subprocess.run(
        ["git", "-C", str(ALGOS), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--units", nargs="*", help="build only these units (a pilot); the split is still over all")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args(argv)
    if sys.version_info[:2] != (3, 12):
        sys.exit(f"run under Python 3.12, the eval image's; this is {platform.python_version()}")
    if _algos_commit() != ALGOS_COMMIT:
        sys.exit(f"{ALGOS} is at {_algos_commit()}, not ALGOS_COMMIT {ALGOS_COMMIT}")
    all_units = units()
    split = split_of(list(all_units))
    for dist in PACKAGES:
        lic = _licence(dist)
        if not any(x in lic for x in LICENCES):
            sys.exit(f"{dist}: licence {lic!r} is not one the registration lists; add it to DROPPED with its reason")
    chosen = args.units or list(all_units)
    jobs, k = [], 0
    for uname in sorted(all_units):
        found = test_calls(all_units[uname]) if uname in chosen else {}
        for mod, name in candidates(all_units[uname]):
            if uname in chosen:
                jobs.append((uname, all_units[uname], split[uname], mod, name, SEED0 + k, found.get(name, [])))
            k += 1
    load_start = os.getloadavg()
    built = build_capped(jobs, args.workers)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shas = {}
    for part in ("train", "dev", "test"):
        path = out / f"code-{part}.jsonl"
        with open(path, "w") as f:
            f.writelines(json.dumps(it) + "\n" for it in built if it.get("split") == part)
        shas[part] = hashlib.sha256(path.read_bytes()).hexdigest()
    reasons: dict[str, int] = {}
    for it in built:
        if "excluded" in it:
            reasons[it["excluded"][0]] = reasons.get(it["excluded"][0], 0) + 1
    per_unit = {}
    for job, it in zip(jobs, built, strict=True):
        u = per_unit.setdefault(job[0], {"split": job[2], "attempted": 0, "items": 0})
        u["attempted"] += it.get("excluded", [""])[0] != "not built"
        u["items"] += "id" in it
    report = {
        "python": platform.python_version(),
        "host": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "load_start": [round(x, 2) for x in load_start],
            "load_end": [round(x, 2) for x in os.getloadavg()],
        },  # fmt: skip
        "packages": {d: {"version": _version(d), "licence": _licence(d)} for d in PACKAGES},
        "dropped": DROPPED,
        "algorithms_commit": _algos_commit(),
        "split": split,
        "units": per_unit,
        "attempted": len(jobs),
        "items": {p: sum(it.get("split") == p for it in built) for p in ("train", "dev", "test")},
        "excluded": reasons,
        "functions": [
            {"unit": j[0], "name": f"{j[3]}.{j[4]}", "seed": j[5]}
            | ({"item": it["id"]} if "id" in it else {"excluded": it["excluded"]})
            for j, it in zip(jobs, built, strict=True)
        ],
        "items_sha256": shas,
    }
    Path(args.report).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in ("python", "attempted", "items", "excluded", "items_sha256")}, indent=1))


if __name__ == "__main__":
    main()
