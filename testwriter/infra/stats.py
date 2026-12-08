"""The statistics the writeup states, recomputed from two eval runs' rows. From testwriter/:

    uv run python infra/stats.py BASE OURS [--items FILE]... [--by-module] [--subset IDS_JSON]...

BASE and OURS are run folders, each a summary.json beside its rows: rows.jsonl as `evaluate run` writes it, or as
artifacts/ holds it, rows.jsonl.gz or, for a large run, rows.1.jsonl.gz, rows.2.jsonl.gz, ... whose rows, in that
order, are rows.jsonl. Prints JSON, unrounded.

For each run: the mean strict score with its 95 % interval over items, and per family; mean kill, precision and
format_ok; the share of replies cut at max_tokens and the mean completion tokens; how many replies have every case
correct, as score.py's strict asks (a case that is not ambiguous, and each such case right), their share and their
mean kill, strict being that share times that kill; how many cases the formatted replies write (the mean, and the
share at the budget of 8) and the share of their counted cases that are wrong; how many replies say "sorry"; and the
mean share of the reasoning's characters past ASCII (null when the rows keep no reasoning, as some of artifacts/ do).
A run rescored after the fact (infra/external_inside.py) also gives its cases outside the contract.

For the two: ours minus base, paired by item, with evaluate.paired's interval (and, for the real-code items, its
interval with whole packages resampled), and the same per family; ours minus base in the share with every case
correct, with its interval; how far the case counts alone move that share, each case wrong at the base's rate on its
own. With --items, the item file both runs scored: the interval with whole prompts resampled, items grouped by their
prompt as the contamination check reads it. With --by-module (the standard-library items), strict's and the
all-correct share's intervals with whole modules resampled. Each --subset is a JSON list of item ids: each side's
strict score with its interval on those items, and ours minus base on them.

Every interval is a bootstrap of 2,000 draws with random.Random(0), so the same rows give the same numbers.
"""

import argparse
import gzip
import hashlib
import json
import random
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

from testwriter import prompt
from testwriter.contamination import normalised, specific
from testwriter.evaluate import _sign, interval, load_run, paired
from testwriter.generate import BUDGET

GOOD = ("kill", "precision", "format_ok")  # scores beside strict: higher is better


def run_stats(d: str) -> dict:
    """One eval run's numbers, unrounded, each checked against its summary.json."""
    path = Path(d)
    absent = [n for n in ("summary.json", "rows.jsonl") if not (path / n).is_file()]
    if absent:
        return {"dir": d, "missing": f"no {' and no '.join(absent)} in {d}: its numbers are left empty"}
    summary, rows = load_run(d)
    seeds = summary["seeds"]
    by_item: dict[str, list[float]] = {}
    for (item, _), r in rows.items():
        by_item.setdefault(item, []).append(r["strict"])
    item_means = [statistics.mean(v) for v in by_item.values()]
    strict = statistics.mean(summary["per_seed"][str(s)]["strict"] for s in seeds)
    if len(rows) != summary["n_items"] * len(seeds) or abs(statistics.mean(item_means) - strict) > 1e-9:
        raise SystemExit(f"numbers: {d}: rows.jsonl does not give summary.json's strict score")
    values = list(rows.values())
    scores = {
        m: statistics.mean(statistics.mean(float(r[m]) for r in values if r["seed"] == s) for s in seeds) for m in GOOD
    }
    truncated = sum(r.get("finish_reason") == "length" for r in values) / len(values)
    tokens = [r["usage"].get("completion_tokens", 0) for r in values if r.get("usage")]
    mean_tokens = statistics.mean(tokens) if tokens else 0
    if (
        any(abs(round(v, 4) - summary["mean"][m]) > 1e-9 for m, v in scores.items())
        or abs(round(truncated, 4) - summary.get("truncated_share", round(truncated, 4))) > 1e-9
        or abs(mean_tokens - summary.get("mean_completion_tokens", mean_tokens)) > 0.5
    ):
        raise SystemExit(f"numbers: {d}: rows.jsonl does not give summary.json's scores, truncated share or tokens")
    families = sorted({r["family"] for r in values})
    if any(r["strict"] != (r["kill"] if all_correct(r) else 0) for r in values):
        raise SystemExit(f"numbers: {d}: a row's strict is not its kill when every case is correct, else 0")
    right = [r["kill"] for r in values if all_correct(r)]
    every = {"replies": len(right), "of": len(values), "share": len(right) / len(values)}
    every["with_a_wrong_case"] = sum(
        bool(r["format_ok"]) and r["n_correct"] < r["n_cases"] - r["n_ambiguous"] for r in values
    )
    every["kill"] = statistics.mean(right) if right else None  # no reply with every case correct: no such kill
    formatted = [r for r in values if r["format_ok"]]
    counted = sum(r["n_cases"] - r["n_ambiguous"] for r in formatted)
    cases = {"formatted": len(formatted), "mean": None, "full": None, "wrong_per_case": None}
    if formatted:
        cases |= {"mean": statistics.mean(r["n_cases"] for r in formatted)}
        cases |= {"full": sum(r["n_cases"] == BUDGET for r in formatted) / len(formatted)}
    if counted:
        cases["wrong_per_case"] = (counted - sum(r["n_correct"] for r in formatted)) / counted
    sorry = sum("sorry" in (r.get("content") or "").lower() for r in values)  # an apology, as v2b's collapse
    kept = any("reasoning" in r for r in values)  # artifacts/ leaves it out of some runs' rows
    non_ascii = statistics.mean(_non_ascii(r.get("reasoning") or "") for r in values) if kept else None
    rescored = summary.get("rescored")
    if rescored:
        counts = {"outside_cases": sum(r["outside_cases"] for r in values)}
        counts["replies_with_outside"] = sum(1 for r in values if r["outside_cases"])
        if any(counts[k] != summary[k] for k in counts):
            raise SystemExit(f"numbers: {d}: rows.jsonl does not give summary.json's cases outside the contract")
        rescored = rescored | counts
    return {
        "model": summary["model"],
        "items_sha256": summary["items_sha256"],
        "n_items": summary["n_items"],
        "seeds": seeds,
        "elapsed_s": summary["elapsed_s"],
        "sampling": summary["sampling"],
        "strict": strict,
        "strict_ci95": list(interval(item_means)),
        "strict_by_family": {f: statistics.mean(r["strict"] for r in values if r["family"] == f) for f in families},
        **scores,
        "truncated_share": truncated,
        "mean_completion_tokens": mean_tokens,
        "all_correct": every,
        "cases": cases,
        "says_sorry": sorry,
        "non_ascii_share": non_ascii,
        **({"rescored": rescored} if rescored else {}),
    }


def _non_ascii(text: str) -> float:
    """The share of text's characters past ASCII; an empty text has none."""
    return sum(ord(c) > 127 for c in text) / len(text) if text else 0.0


def all_correct(r: dict) -> bool:
    """A reply with every case correct, as score.py's strict asks: some case not ambiguous, and each such case right."""
    counted = r["n_cases"] - r["n_ambiguous"]
    return counted > 0 and r["n_correct"] == counted


def share_deltas(base_dir: str, ours_dir: str) -> dict[str, float]:
    """Ours minus base by item in the share of replies with every case correct, over the seeds both ran."""
    (_, a), (_, b) = load_run(base_dir), load_run(ours_dir)
    by_item: dict[str, list[int]] = {}
    for k in sorted(set(a) & set(b)):
        by_item.setdefault(k[0], []).append(all_correct(b[k]) - all_correct(a[k]))
    return {i: statistics.mean(v) for i, v in by_item.items()}


def from_cases(base_dir: str, ours_dir: str, q: float) -> float:
    """How far the case counts alone move the share of formatted replies with every case correct: a reply of k
    counted cases has them all right with probability (1 - q)^k, q the base's share of wrong cases, each case on its
    own; ours's replies' counts minus the base's."""
    (_, a), (_, b) = load_run(base_dir), load_run(ours_dir)

    def right(rows: dict) -> float:
        ks = [r["n_cases"] - r["n_ambiguous"] for r in rows.values() if r["format_ok"]]
        return statistics.mean((1 - q) ** k if k > 0 else 0.0 for k in ks)

    return right(b) - right(a)


def item_deltas(base_dir: str, ours_dir: str, ids=None) -> dict[str, tuple[str, float]]:
    """Ours minus base by item, each item's family and its mean over the seeds both ran: evaluate.paired's own
    deltas, on the given items only if ids is given."""
    (_, a), (_, b) = load_run(base_dir), load_run(ours_dir)
    by_item: dict[str, list[float]] = {}
    family: dict[str, str] = {}
    for k in sorted(set(a) & set(b)):
        if ids is None or k[0] in ids:
            by_item.setdefault(k[0], []).append(b[k]["strict"] - a[k]["strict"])
            family[k[0]] = a[k]["family"]
    return {i: (family[i], statistics.mean(v)) for i, v in by_item.items()}


def grouped_interval(deltas: list[float], keys: list[str]) -> tuple[float, float]:
    """evaluate.interval with whole groups resampled in place of items: the items, in id order, grouped by their key
    (their prompt, their module); as many groups drawn as there are, with Random(0), 2,000 times; each draw's mean
    over its items."""
    groups: dict[str, list[float]] = {}
    for d, key in zip(deltas, keys, strict=True):
        groups.setdefault(key, []).append(d)
    gs = list(groups.values())
    rng = random.Random(0)
    boots = sorted(statistics.mean([x for _ in gs for x in rng.choice(gs)]) for _ in range(2000))
    return boots[50], boots[1949]


def module_of(item: str) -> str:
    """The module an item's id names: stdlib-urllib.parse.quote is urllib.parse's. An id without one is its own."""
    return item.split("-", 1)[-1].rsplit(".", 1)[0]


def item_prompts(path: str) -> tuple[str, dict[str, str]]:
    """An item file's sha256, and each item's prompt as the contamination check compares prompts: its signature and
    contract, normalised."""
    raw = Path(path).read_bytes()
    items = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    texts = {it["id"]: normalised(specific(prompt.messages(it)[1]["content"])) for it in items}
    return hashlib.sha256(raw).hexdigest(), texts


def diff_stats(
    base_dir: str, ours_dir: str, base: dict, ours: dict, prompts: dict | None = None, by_module: bool = False
) -> dict:
    """Ours minus base, two runs whose run_stats are base and ours. prompts maps an item file's sha256 to its items'
    prompts: a set on that file also gets its interval with whole prompts resampled. With by_module, strict's and the
    all-correct share's intervals with whole modules resampled."""
    p = paired(base_dir, ours_dir)
    diff = {k: p[k] for k in ("delta", "ci95", "n_items", "pairs", "items_better", "items_worse")}
    diff |= {k: p[k] for k in ("ci95_units", "n_units") if k in p}  # real-code items: whole packages resampled
    diff["items_tied"] = diff["n_items"] - diff["items_better"] - diff["items_worse"]
    d = item_deltas(base_dir, ours_dir)
    if abs(statistics.mean(v for _, v in d.values()) - diff["delta"]) > 1e-12:
        raise SystemExit(f"numbers: {base_dir} and {ours_dir}: the item deltas do not give paired's")
    diff["by_family"] = {}
    for f in sorted({f for f, _ in d.values()}):
        vs = [v for g, v in d.values() if g == f]
        diff["by_family"][f] = {"delta": statistics.mean(vs), "ci95": list(interval(vs)), "n_items": len(vs)}
    right = share_deltas(base_dir, ours_dir)
    vs = list(right.values())
    diff["all_correct"] = {"delta": statistics.mean(vs), "ci95": list(interval(vs))}
    q = base["cases"]["wrong_per_case"]
    if q is not None and ours["cases"]["formatted"]:
        diff["all_correct"]["from_cases"] = from_cases(base_dir, ours_dir, q)
    texts = (prompts or {}).get(base["items_sha256"])
    if texts:
        lo, hi = grouped_interval([v for _, v in d.values()], [texts[i] for i in d])
        diff |= {"n_prompts": len({texts[i] for i in d}), "ci95_by_prompt": [lo, hi]}
    if by_module:
        modules = [module_of(i) for i in d]
        diff["by_module"] = {
            "n_modules": len(set(modules)),
            "ci95": list(grouped_interval([v for _, v in d.values()], modules)),
            "all_correct_ci95": list(grouped_interval([right[i] for i in d], modules)),
        }
    return diff


def subset_stats(base_dir: str, ours_dir: str, ids: set[str], families, name: str, where: str = "both runs") -> dict:
    """Two runs on some of their items, name's: each side's strict score with its interval, ours minus base paired
    by item, and how many of the items come from each of families."""
    d = item_deltas(base_dir, ours_dir, ids)
    if set(d) != ids:
        raise SystemExit(f"numbers: {name}: {len(ids - set(d))} of its items are not in {where}")
    out: dict = {"n_items": len(ids)}
    for role, path in (("base", base_dir), ("ours", ours_dir)):
        _, rows = load_run(path)
        means = [statistics.mean(r["strict"] for k, r in sorted(rows.items()) if k[0] == i) for i in sorted(ids)]
        out[role] = {"strict": statistics.mean(means), "strict_ci95": list(interval(means))}
    vs = [v for _, v in d.values()]
    out["ours_minus_base"] = {
        "delta": statistics.mean(vs),
        "ci95": list(interval(vs)),
        "n_items": len(vs),
        "items_better": sum(_sign(v) > 0 for v in vs),  # paired's own rule: seeds that cancel are a tie
        "items_worse": sum(_sign(v) < 0 for v in vs),
        "items_tied": sum(_sign(v) == 0 for v in vs),
    }
    out["n_items_by_family"] = {f: sum(g == f for g, _ in d.values()) for f in families}
    return out


def packed(d: str) -> list[Path]:
    """A run folder's gzipped rows: rows.jsonl.gz, or its parts rows.1.jsonl.gz, rows.2.jsonl.gz, ... in order."""
    src = Path(d)
    if (src / "rows.jsonl.gz").is_file():
        return [src / "rows.jsonl.gz"]
    parts = [p for p in src.glob("rows.*.jsonl.gz") if p.name.split(".")[1].isdigit()]
    return sorted(parts, key=lambda p: int(p.name.split(".")[1]))


def unpacked(d: str, into: Path) -> str:
    """A run folder that holds rows.jsonl: d itself, or a copy of its summary.json and its gzipped rows unpacked."""
    src = Path(d)
    if (src / "rows.jsonl").is_file() or not packed(d):
        return d
    into.mkdir(parents=True)
    shutil.copyfile(src / "summary.json", into / "summary.json")
    with (into / "rows.jsonl").open("wb") as g:
        for part in packed(d):
            with gzip.open(part, "rb") as f:
                shutil.copyfileobj(f, g, 1 << 24)
    return str(into)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base", help="the base model's run folder")
    ap.add_argument("ours", help="the trained model's run folder, on the same items and seeds")
    ap.add_argument("--items", action="append", default=[], metavar="FILE", help="the item file both runs scored")
    ap.add_argument("--by-module", action="store_true", help="also resample whole modules (standard-library items)")
    ap.add_argument("--subset", action="append", default=[], metavar="IDS_JSON", help="a JSON list of item ids")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        b, o = unpacked(args.base, Path(tmp, "base")), unpacked(args.ours, Path(tmp, "ours"))
        base, ours = run_stats(b), run_stats(o)
        for s in (base, ours):
            if "missing" in s:
                raise SystemExit(f"stats: {s['missing']}")
        prompts = dict(item_prompts(f) for f in args.items)
        diff = diff_stats(b, o, base, ours, prompts, args.by_module)
        subsets = {
            f: subset_stats(b, o, set(json.loads(Path(f).read_text())), diff["by_family"], f) for f in args.subset
        }
    out = {"base": {"dir": args.base, **base}, "ours": {"dir": args.ours, **ours}, "ours_minus_base": diff}
    print(json.dumps(out | ({"subsets": subsets} if subsets else {}), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
