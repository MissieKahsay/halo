"""A run on the external items, rescored with the cases outside the contract set aside. Decided after the run.

    python infra/external_inside.py --items ITEMS --run runs/reproduce/external/MODEL --out runs/posthoc/inside/MODEL

The registered score counts a case whose arguments fail the contract as wrong, so one such case zeroes a reply. An
external item shows its contract as the asserts the implementations run, and both models often test those asserts,
expecting the AssertionError they raise. This rescoring takes every such case out of the reply (the reference raises
AssertionError on its arguments: the contract rejects them) and scores what is left with the same scorer. No mutant is
caught by such a case, since every mutant runs the same asserts, so only correctness changes. A reply with nothing
left scores 0. The output is a run directory like evaluate's, so the same tools read it; the registered run is not
changed. Each row keeps its reply and adds `outside_cases`, the number of cases taken out.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from testwriter import evaluate, sandbox, score  # noqa: E402

_ITEMS: dict[str, dict] = {}


def _load(path: str) -> None:
    _ITEMS.update({i["id"]: i for i in map(json.loads, Path(path).read_text().splitlines())})


def inside(item: dict, reply: str) -> tuple[dict, int]:
    """The reply's score with its cases outside the contract taken out, and how many were taken out."""
    cases = score.parse_cases(reply)
    if not cases:
        return score.score(item, reply), 0
    cases = cases[: item["budget"]]
    formed = [c for c in cases if score._well_formed(c)]
    out = sandbox.run(item["entry"], [item["reference"]], [c["args"] for c in formed])[0] if formed else []
    outside = [c for c, o in zip(formed, out, strict=True) if o.get("raise") == item_invalid(item)]
    kept = [c for c in cases if c not in outside]
    if not kept:
        return score.score(item, reply), len(outside)  # every case was outside: it scores 0 as it stands
    return score.score(item, "```json\n" + json.dumps(kept) + "\n```"), len(outside)


def item_invalid(item: dict) -> str | None:
    return score.BY_NAME[item["family"]].invalid_raise


def _row(row: dict) -> dict:
    result, n = inside(_ITEMS[row["id"]], row["content"])
    return {**row, **result, "outside_cases": n}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", required=True)
    ap.add_argument("--run", required=True, help="a run directory of evaluate's on those items")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    summary, rows = evaluate.load_run(args.run)
    if summary["items_sha256"] != evaluate._sha256(args.items):
        raise SystemExit("external_inside: the run scored another item file")
    if score.BY_NAME[next(iter(rows.values()))["family"]].invalid_raise is None:
        raise SystemExit("external_inside: these items have no contract raise to set aside")
    with ProcessPoolExecutor(6, initializer=_load, initargs=(args.items,)) as ex:
        new = list(ex.map(_row, rows.values(), chunksize=8))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
    keep = ("model", "items", "items_sha256", "n_items", "seeds", "sampling", "base_url", "elapsed_s")
    rescored = {k: summary[k] for k in keep} | evaluate._summarise(new, summary["seeds"])
    rescored["rescored"] = {"from": args.run, "rule": "cases outside the contract set aside (post hoc)"}
    rescored["outside_cases"] = sum(r["outside_cases"] for r in new)
    rescored["replies_with_outside"] = sum(1 for r in new if r["outside_cases"])
    (out / "summary.json").write_text(json.dumps(rescored, indent=2) + "\n")
    m = rescored["mean"]
    print(
        f"{summary['model']}: strict {summary['mean']['strict']:.4f} -> {m['strict']:.4f}, kill "
        f"{summary['mean']['kill']:.4f} -> {m['kill']:.4f}; {rescored['outside_cases']} cases outside the contract "
        f"in {rescored['replies_with_outside']} of {len(new)} replies"
    )


if __name__ == "__main__":
    main()
