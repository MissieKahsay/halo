"""Real bugs from CPython's history, for the standard-library items, and how many of them the replies already scored
catch, by the rules below, fixed before any reply was scored against them. Run under Python 3.12, the items' own.

    python3.12 -I infra/cpython_bugs.py mine --repo <cpython clone> --out runs/sets/cpython-bugs.jsonl
    python3.12 -I infra/cpython_bugs.py score --bugs runs/sets/cpython-bugs.jsonl

mine: for each item, the commits in v3.0..v3.12.13 that touch its module's file (git's default history
simplification, no merge commits; --full-history would pull in 2.x commits through Mercurial's dummy merges) and
whose full message matches COMMIT. A commit changes the function when the function's top-level def, in ast.unparse
form, differs between the commit's parent and the commit; the def at the parent is the old body. Identical old
bodies count once, the oldest commit kept; a body identical to the 3.12.13 def is not a candidate. The old def is
put in place of the 3.12.13 def in the item's reference, the rest of the closure kept. It is dropped, with its
reason counted, when it does not run in the 3.12.13 closure: its file does not parse under 3.12, it reads a name
the closure does not bind, it calls a closure function with arguments that function no longer takes, its own
signature does not take one of the item's probe calls (the difference would be the interface, not a bug), or it
does not load. Otherwise it is a real bug when on some probe input the two answer differently or one raises (a
different exception counts), a probe on which either times out not counting. The probe inputs are regenerated with
stdlib_items.build itself, stopped where build_item draws them, and checked against the item's witness and n_probe.
Defs are compared and kept in the form the reference holds them: ast.unparse, docstring removed.

score: each reply against a copy of its item whose mutants are that item's real bugs; items with none are left out.
Strict, as score.py: the share of the bugs caught if every case is correct, else 0.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import copy
import hashlib
import importlib
import inspect
import json
import random
import re
import statistics
import subprocess
import symtable
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "infra"))

import stdlib_items as si  # noqa: E402

from testwriter import evaluate, sandbox, score  # noqa: E402
from testwriter.generate import N_PROBE  # noqa: E402

RANGE = ("v3.0", "v3.12.13")
COMMIT = re.compile(r"(bpo|gh)-\d+|[Ii]ssue ?#?\d+|#\d+|\bfix(e[sd])?\b")
ISSUE = re.compile(r"(bpo|gh)-\d+|[Ii]ssue ?#?\d+|#\d+")
BASE = ROOT / "runs/reproduce/stdlib/openai_gpt-oss-20b"
TRAINED = ROOT / "runs/reproduce/stdlib/missiekahsay_gpt-oss-20b-testwriter"
ITEMS = ROOT / "runs/sets/external-stdlib.jsonl"


# --- the history ---------------------------------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False)


def commits(repo: Path, path: str) -> list[dict]:
    """The non-merge commits in RANGE that touch path, oldest first."""
    out = _git(repo, "log", "--no-merges", "--reverse", "--date=short", "--format=%H%x00%ad%x00%s%x00%B%x01",
               f"{RANGE[0]}..{RANGE[1]}", "--", path)  # fmt: skip
    if out.returncode:
        raise SystemExit(out.stderr.decode())
    rows = []
    for rec in out.stdout.decode("utf-8", "replace").split("\x01"):
        if rec.strip():
            sha, date, subject, message = rec.lstrip("\n").split("\x00", 3)
            rows.append({"sha": sha, "date": date, "subject": subject, "message": message})
    return rows


def blob(repo: Path, rev: str, path: str) -> bytes | None:
    out = _git(repo, "show", f"{rev}:{path}")
    return out.stdout if out.returncode == 0 else None


def defn(source: bytes | str | None, name: str) -> str | None:
    """The module's first top-level def of name in the form the item's reference holds it: ast.unparse, its
    docstring removed, as external.Problem does. None if there is none; SyntaxError if the module does not parse
    under this Python."""
    if source is None:
        return None
    node = next((n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if node is None:
        return None
    head = node.body[0]
    if len(node.body) > 1 and isinstance(head, ast.Expr) and isinstance(head.value, ast.Constant):
        node.body = node.body[1:] if isinstance(head.value.value, str) else node.body
    return ast.unparse(node)


def qualifies(message: str) -> bool:
    return COMMIT.search(message) is not None


def issue(message: str) -> str | None:
    """The first issue reference in the message, in text order."""
    m = ISSUE.search(message)
    return m.group(0) if m else None


# --- the substitution and the rule ---------------------------------------------------------------------------------


def substitute(reference: str, entry: str, old_def: str) -> str:
    """The reference with its top-level def of entry replaced by old_def, every other statement kept."""
    tree = ast.parse(reference)
    i = next(k for k, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef) and n.name == entry)
    tree.body[i : i + 1] = ast.parse(old_def).body
    return ast.unparse(tree) + "\n"


def _star_names(stmt: ast.stmt) -> set[str]:
    out = set()
    if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and any(a.name == "*" for a in stmt.names):
        mod = importlib.import_module(stmt.module)
        out |= set(getattr(mod, "__all__", None) or [n for n in dir(mod) if not n.startswith("_")])
    return out


def unbound(module: str, old_def: str) -> list[str]:
    """The module-level names old_def reads that the module (the substituted closure) does not bind."""
    body = ast.parse(module).body
    known = set(dir(builtins)) | {"__name__", "__file__", "__doc__", "__spec__"}
    for stmt in body:
        known |= si._binds(stmt) | _star_names(stmt)
    return sorted(si._reads(ast.parse(old_def).body[0]) - known)


def _signature(args: ast.arguments) -> inspect.Signature:
    """The signature args declare, defaults None and annotations gone, from a stub with no body."""
    args = copy.deepcopy(args)
    args.defaults = [ast.Constant(None) for _ in args.defaults]
    args.kw_defaults = [None if d is None else ast.Constant(None) for d in args.kw_defaults]
    for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
        if a is not None:
            a.annotation = None
    ns: dict = {}
    exec(f"def _stub({ast.unparse(args)}):\n    pass\n", ns)  # noqa: S102 - a signature we built, no body
    return inspect.signature(ns["_stub"])


def _takes(sig: inspect.Signature, args: list, kwargs: dict | None = None) -> bool:
    try:
        sig.bind(*args, **(kwargs or {}))
    except TypeError:
        return False
    return True


def mismatched(module: str, old_def: str) -> list[str]:
    """The calls old_def makes to a function the module (the substituted closure) defines, with arguments that
    function's signature does not take: the old body was written against a helper that has since changed."""
    defs = {n.name: _signature(n.args) for n in ast.parse(module).body if isinstance(n, ast.FunctionDef)}
    node = ast.parse(old_def).body[0]
    scope = symtable.symtable(old_def, "<old>", "exec").get_children()[0]
    local = {s.get_name() for s in scope.get_symbols() if s.is_local()}
    bad = []
    for call in ast.walk(node):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)) or call.func.id not in defs:
            continue
        if call.func.id in local or any(isinstance(a, ast.Starred) for a in call.args):
            continue
        if any(k.arg is None for k in call.keywords):
            continue
        if not _takes(defs[call.func.id], call.args, {k.arg: None for k in call.keywords}):
            bad.append(ast.unparse(call))
    return bad


def _differ(a: dict, b: dict) -> bool:
    if "timeout" in a or "timeout" in b:
        return False
    return json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True)


def judge(entry: str, reference: str, old_def: str, calls: list) -> dict:
    """{"kept": True, n_differ, example} when old_def, in place of entry's def in reference, runs and answers
    differently on some call; else {"kept": False, "reason": ...}."""
    module = substitute(reference, entry, old_def)
    try:
        compile(module, "<old>", "exec")
    except SyntaxError as exc:
        return {"kept": False, "reason": f"does not compile: {exc.msg}"}
    missing = unbound(module, old_def)
    if missing:
        return {"kept": False, "reason": "reads a name the closure does not bind: " + ", ".join(missing)}
    bad = mismatched(module, old_def)
    if bad:
        return {"kept": False, "reason": "calls a closure function with arguments it does not take: " + bad[0]}
    sig = _signature(ast.parse(old_def).body[0].args)
    untaken = [c for c in calls if not _takes(sig, c)]
    if untaken:
        return {"kept": False, "reason": f"its signature does not take a probe call: {json.dumps(untaken[0])[:100]}"}
    ref, old = sandbox.run(entry, [reference, module], calls)
    if old and "error" in old[0]:
        return {"kept": False, "reason": f"does not load: {old[0]['error']}"}
    diff = [i for i, (a, b) in enumerate(zip(ref, old, strict=True)) if _differ(a, b)]
    if not diff:
        return {"kept": False, "reason": "same on every probe"}
    i = diff[0]
    return {
        "kept": True,
        "n_differ": len(diff),
        "n_timeout": sum("timeout" in r for r in old),
        "example": {"args": calls[i], "reference": ref[i], "old": old[i]},
    }


# --- the probes ----------------------------------------------------------------------------------------------------


class _Drawn(Exception):
    def __init__(self, calls: list, reference: str):
        self.calls, self.reference = calls, reference


def _draw_only(recorded, seed: int, rename: bool = False):
    """generate.build_item's first steps, unchanged: the probe calls it draws, then stop."""
    rng = random.Random(seed)
    p = recorded.sample_params(rng)
    raise _Drawn([a for a in recorded.inputs(rng, p, N_PROBE) if recorded.valid(p, a)], recorded.reference(p))


def probes(item: dict) -> list:
    """The item's probe inputs, by stdlib_items.build itself, checked against what the item recorded."""
    qual = item["id"].removeprefix("stdlib-")
    with mock.patch.object(si, "build_item", _draw_only):
        try:
            si.build(qual, item["seed"])
        except _Drawn as drawn:
            calls, reference = drawn.calls, drawn.reference
        else:
            raise SystemExit(f"{qual}: build did not reach build_item")
    keys = {json.dumps(c) for c in calls}
    if reference != item["reference"]:
        raise SystemExit(f"{qual}: the regenerated reference is not the item's")
    if len(calls) != item["n_probe"] or any(json.dumps(w["args"]) not in keys for w in item["witness"]):
        raise SystemExit(f"{qual}: the regenerated probes do not hold the witness or n_probe")
    return calls


# --- mine ----------------------------------------------------------------------------------------------------------


def _path(item: dict) -> str:
    return item["source"].split(" ")[2].rstrip(":")  # "CPython 3.12.13 Lib/x/y.py: name"


def mine(repo: Path, items: list[dict]) -> tuple[list[dict], dict]:
    bugs: list[dict] = []
    log = {
        "commits_touching": 0,
        "qualifying_changes": 0,
        "candidates": 0,
        "dropped": {},
        "dropped_list": [],
        "items": {},
    }
    history: dict[str, list[dict]] = {}
    blobs: dict[tuple[str, str], bytes | None] = {}

    def at(rev: str, path: str) -> bytes | None:
        if (rev, path) not in blobs:
            blobs[rev, path] = blob(repo, rev, path)
        return blobs[rev, path]

    for item in items:
        entry, path = item["entry"], _path(item)
        here = Path(importlib.import_module(item["id"].removeprefix("stdlib-").rsplit(".", 1)[0]).__file__)
        if at(RANGE[1], path) != here.read_bytes():
            raise SystemExit(f"{path} at {RANGE[1]} is not this Python's {here}")
        current = defn(at(RANGE[1], path), entry)
        if substitute(item["reference"], entry, current) != item["reference"]:
            raise SystemExit(f"{item['id']}: putting the 3.12.13 def back does not give the reference")
        if path not in history:
            history[path] = commits(repo, path)
            log["commits_touching"] += len(history[path])
        seen, found = {current}, []
        for c in history[path]:
            if not qualifies(c["message"]):
                continue
            try:
                after = defn(at(c["sha"], path), entry)
                before = defn(at(c["sha"] + "^", path), entry)
            except SyntaxError:
                log["dropped"]["does not parse under 3.12"] = log["dropped"].get("does not parse under 3.12", 0) + 1
                continue
            if before is None or before == after:
                continue
            log["qualifying_changes"] += 1
            if before in seen:
                continue
            seen.add(before)
            found.append((c, before))
        calls = probes(item) if found else []
        kept = 0
        for c, before in found:
            log["candidates"] += 1
            verdict = judge(entry, item["reference"], before, calls)
            if not verdict.pop("kept"):
                reason = verdict["reason"].split(":")[0]
                log["dropped"][reason] = log["dropped"].get(reason, 0) + 1
                log["dropped_list"].append({"id": item["id"], "sha": c["sha"][:12], "reason": verdict["reason"]})
                continue
            kept += 1
            bugs.append({"id": item["id"], "sha": c["sha"], "date": c["date"], "subject": c["subject"],
                         "issue": issue(c["message"]), "source": before} | verdict)  # fmt: skip
        log["items"][item["id"]] = {"candidates": len(found), "bugs": kept}
        print(f"{item['id']}: {len(found)} candidates, {kept} bugs", file=sys.stderr)
    return bugs, log


# --- score ---------------------------------------------------------------------------------------------------------


def _rows(run: Path) -> dict:
    return {(r["id"], r["seed"]): r for r in map(json.loads, (run / "rows.jsonl").read_text().splitlines())}


def _all_correct(g: dict) -> bool:
    """Every case right, as the all-correct share counts a row: some case not ambiguous, and each such case right."""
    counted = g["n_cases"] - g["n_ambiguous"]
    return counted > 0 and g["n_correct"] == counted


def score_runs(items: list[dict], bugs: list[dict], base: Path, trained: Path) -> dict:
    """The registered measure (primary): over the replies whose every case is right, the share of an item's real bugs
    caught, averaged per item, then over items; items resampled. Strict, which also counts replies with a wrong case
    as catching nothing, is the secondary."""
    by_item: dict[str, list[dict]] = {}
    for b in bugs:
        by_item.setdefault(b["id"], []).append(b)
    runs = {"base": _rows(base), "trained": _rows(trained)}
    per_item, strict, allc = {}, {"base": {}, "trained": {}}, {"base": {}, "trained": {}}
    for item in items:
        if item["id"] not in by_item:
            continue
        mutants = [{"name": b["sha"], "source": substitute(item["reference"], item["entry"], b["source"])}
                   for b in by_item[item["id"]]]  # fmt: skip
        copy = item | {"mutants": mutants}
        row = {"bugs": len(mutants)}
        for model, rows in runs.items():
            got = {s: score.score(copy, r["content"]) for (i, s), r in sorted(rows.items()) if i == item["id"]}
            strict[model][item["id"]] = {s: g["strict"] for s, g in got.items()}
            allc[model][item["id"]] = [g["kill"] for g in got.values() if _all_correct(g)]
            row[model] = {"caught_strict": [round(g["strict"] * len(mutants)) for g in got.values()],
                          "caught_any": [round(g["kill"] * len(mutants)) for g in got.values()],
                          "all_correct_replies": len(allc[model][item["id"]])}  # fmt: skip
        per_item[item["id"]] = row
    ids = sorted(per_item)
    means = {m: [statistics.mean(strict[m][i].values()) for i in ids] for m in strict}
    deltas = [statistics.mean(strict["trained"][i][s] - strict["base"][i][s] for s in strict["base"][i]) for i in ids]
    out = {"items": len(ids), "bugs": sum(r["bugs"] for r in per_item.values()),
           "replies": sum(len(v) for v in strict["base"].values())}  # fmt: skip
    for m in ("base", "trained"):
        out[m] = {"strict": statistics.mean(means[m]), "ci95_items": list(evaluate.interval(means[m]))}
    out["delta"] = statistics.mean(deltas)
    out["delta_ci95"] = list(evaluate.interval(deltas))
    out["items_better"] = sum(evaluate._sign(d) > 0 for d in deltas)
    out["items_worse"] = sum(evaluate._sign(d) < 0 for d in deltas)
    primary = {}
    for m in ("base", "trained"):
        vals = [statistics.mean(allc[m][i]) for i in ids if allc[m][i]]
        primary[m] = {
            "items_with_an_all_correct_reply": len(vals),
            "all_correct_replies": sum(len(allc[m][i]) for i in ids),
            "caught": statistics.mean(vals) if vals else None,
            "ci95_items": list(evaluate.interval(vals)) if len(vals) > 1 else None,
        }
    both = [i for i in ids if allc["base"][i] and allc["trained"][i]]
    paired = [statistics.mean(allc["trained"][i]) - statistics.mean(allc["base"][i]) for i in both]
    primary["paired_items"] = len(both)
    primary["delta"] = statistics.mean(paired) if paired else None
    primary["delta_ci95"] = list(evaluate.interval(paired)) if len(paired) > 1 else None
    out = {"primary": primary, "secondary_strict": out, "per_item": per_item}
    return out


def _round(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, list):
        return [_round(x) for x in v]
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    return v


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine", help="write the list of real bugs")
    m.add_argument("--repo", required=True, type=Path, help="a full clone of github.com/python/cpython")
    m.add_argument("--items", default=ITEMS, type=Path)
    m.add_argument("--out", required=True, type=Path)
    s = sub.add_parser("score", help="score the replies already scored against the real bugs")
    s.add_argument("--items", default=ITEMS, type=Path)
    s.add_argument("--bugs", required=True, type=Path)
    s.add_argument("--base", default=BASE, type=Path)
    s.add_argument("--trained", default=TRAINED, type=Path)
    s.add_argument("--out", type=Path, help="also write the result here, unrounded")
    args = ap.parse_args(argv)
    if sys.version_info[:2] != (3, 12):
        sys.exit(f"run under Python 3.12, the items' own; this is {sys.version.split()[0]}")
    items = [json.loads(x) for x in args.items.read_text().splitlines() if x.strip()]
    if args.cmd == "mine":
        bugs, log = mine(args.repo, items)
        with open(args.out, "w") as f:
            f.writelines(json.dumps(b, ensure_ascii=False) + "\n" for b in bugs)
        log |= {"bugs": len(bugs), "items_with_bugs": len({b["id"] for b in bugs}),
                "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}  # fmt: skip
        print(json.dumps(log, indent=1))
    else:
        bugs = [json.loads(x) for x in args.bugs.read_text().splitlines() if x.strip()]
        result = score_runs(items, bugs, args.base, args.trained)
        result["bugs_sha256"] = hashlib.sha256(args.bugs.read_bytes()).hexdigest()
        if args.out:
            args.out.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(_round(result), indent=1))


if __name__ == "__main__":
    main()
