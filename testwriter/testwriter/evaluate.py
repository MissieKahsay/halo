"""Evaluate a model on items: sample its replies from an OpenAI-compatible server, score them here, no API key.

The judged setup (Halo's vLLM image, its chat template, the test set) is infra/judged_eval.sh. Against any server
that serves the model, once per model, with the same items:

    python -m testwriter.evaluate run --items items.jsonl --model openai/gpt-oss-20b --out runs/base
    python -m testwriter.evaluate run --items items.jsonl --model trained --out runs/trained
    python -m testwriter.evaluate compare runs/base runs/trained

Each item is sampled once per seed (three by default). The headline is the mean strict score: the share of an
item's mutants a reply's suite catches, counted only when every case in it is correct.

`--reply witness` scores each item's own witness suite instead of calling a model, and `--reply empty` an empty
reply: the pipeline's ceiling (1.0) and floor (0.0), checked with no server.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import prompt, score

METRICS = ("strict", "kill", "precision", "reward", "format_ok")
# The prompt the eval samples with: "standard", the one every result so far used, unless TESTWRITER_PROMPT or
# --prompt names a prompt-only baseline (prompt.VARIANTS). --prompt is per run, so one process can run several.
PROMPT = os.environ.get("TESTWRITER_PROMPT", "standard")
if PROMPT not in prompt.VARIANTS:
    raise SystemExit(f"TESTWRITER_PROMPT={PROMPT!r}: not one of {sorted(prompt.VARIANTS)}")


def prompt_fields(variant: str) -> dict:
    """What a summary's sampling block says of the prompt: nothing for the standard one, so every earlier summary
    keeps its shape; else the variant and its template's sha256."""
    if variant == "standard":
        return {}
    return {"prompt": variant, "prompt_sha256": hashlib.sha256(prompt.VARIANTS[variant].encode()).hexdigest()}


def _chat(base_url: str, body: dict, api_key: str, timeout: float, attempts: int = 8) -> dict:
    """POST one chat completion. Rate limits (429) and server errors are retried, honouring Retry-After; any other
    client error is raised at once, since sending the same request again cannot fix it."""
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - the operator's own server
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and exc.code < 500 or attempt == attempts - 1:
                raise
            after = exc.headers.get("Retry-After") if exc.headers else None
            delay = float(after) if after and after.replace(".", "", 1).isdigit() else 2**attempt
            time.sleep(min(60.0, delay) + random.random())
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == attempts - 1:
                raise
            time.sleep(min(60.0, 2**attempt) + random.random())
    raise RuntimeError("unreachable")


def _sample(args, item: dict, seed: int) -> dict:
    if args.reply == "witness":
        return {"content": "```json\n" + json.dumps(item["witness"]) + "\n```", "usage": {}}
    if args.reply == "empty":
        return {"content": "", "usage": {}}
    body = {
        "model": args.model,
        "messages": prompt.messages(item, args.prompt),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": seed,
    }
    if args.reasoning_effort:
        body["reasoning_effort"] = args.reasoning_effort
        # Halo's vLLM image renders gpt-oss through its own harmony template, which reads the effort from here
        body["chat_template_kwargs"] = {"reasoning_effort": args.reasoning_effort}
    out = _chat(args.base_url, body, args.api_key or "EMPTY", args.timeout)
    choice = out["choices"][0]
    msg = choice.get("message") or {}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    return {
        "content": msg.get("content") or "",
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "usage": out.get("usage") or {},
    }


def _one(args, item: dict, seed: int) -> dict:
    got = _sample(args, item, seed)
    result = score.score(item, got["content"])
    return {
        "id": item["id"],
        "family": item["family"],
        **({"unit": item["unit"]} if "unit" in item else {}),
        "seed": seed,
        **result,
        "finish_reason": got.get("finish_reason"),
        "usage": got.get("usage"),
        "content": got["content"],
        "reasoning": got.get("reasoning", ""),
    }


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args) -> dict:
    items = [json.loads(line) for line in Path(args.items).read_text().splitlines() if line.strip()]
    if args.limit:
        items = items[: args.limit]
    seeds = [args.seed0 + k for k in range(args.seeds)]
    jobs = [(item, s) for s in seeds for item in items]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, started, total = [], time.time(), len(jobs)
    with ThreadPoolExecutor(args.concurrency) as pool, open(out_dir / "rows.jsonl", "w") as sink:
        for k, row in enumerate(pool.map(lambda job: _one(args, *job), jobs), 1):
            rows.append(row)
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            if k % 50 == 0 or k == total:
                print(
                    f"  {k}/{total}  strict so far {statistics.mean(r['strict'] for r in rows):.3f}",
                    file=sys.stderr,
                )
    summary = {
        "model": args.model if args.reply == "model" else f"<{args.reply}>",
        "items": args.items,
        "items_sha256": _sha256(args.items),
        "n_items": len(items),
        "seeds": seeds,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort,
            **prompt_fields(args.prompt),
        },
        "base_url": args.base_url,
        "elapsed_s": round(time.time() - started, 1),
        **_summarise(rows, seeds),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    _print(summary)
    return summary


def _summarise(rows: list[dict], seeds: list[int]) -> dict:
    per_seed = {s: {m: statistics.mean(float(r[m]) for r in rows if r["seed"] == s) for m in METRICS} for s in seeds}
    overall = {m: round(statistics.mean(per_seed[s][m] for s in seeds), 4) for m in METRICS}
    spread = {m: round(statistics.stdev(per_seed[s][m] for s in seeds), 4) if len(seeds) > 1 else 0.0 for m in METRICS}
    families = sorted({r["family"] for r in rows})
    by_family = {f: round(statistics.mean(r["strict"] for r in rows if r["family"] == f), 4) for f in families}
    truncated = sum(r.get("finish_reason") == "length" for r in rows) / len(rows)
    groups: dict[str, list[float]] = {}
    for r in rows:
        groups.setdefault(r["id"], []).append(r["reward"])
    mixed = sum(len(set(g)) > 1 for g in groups.values()) / len(groups)
    best = statistics.mean(max(g) for g in groups.values())
    tokens = [r["usage"].get("completion_tokens", 0) for r in rows if r.get("usage")]
    return {
        "mean": overall,
        "seed_stdev": spread,
        "per_seed": per_seed,
        "strict_by_family": by_family,
        "truncated_share": round(truncated, 4),
        "mixed_group_share": round(mixed, 4),
        "best_of_n_reward": round(best, 4),
        "mean_completion_tokens": round(statistics.mean(tokens), 1) if tokens else 0,
    }


def _print(summary: dict) -> None:
    m, sd = summary["mean"], summary["seed_stdev"]
    print(
        f"{summary['model']}: strict {m['strict']:.3f} ± {sd['strict']:.3f} (seed stdev)  kill {m['kill']:.3f}  "
        f"precision {m['precision']:.3f}  format {m['format_ok']:.3f}  truncated {summary['truncated_share']:.3f}"
        f"  [{summary['n_items']} items × {len(summary['seeds'])} seeds]"
    )


def load_run(d) -> tuple[dict, dict]:
    """A run's summary.json, and its rows.jsonl by (item id, seed)."""
    rows = [json.loads(x) for x in (Path(d) / "rows.jsonl").read_text().splitlines() if x.strip()]
    return json.loads((Path(d) / "summary.json").read_text()), {(r["id"], r["seed"]): r for r in rows}


def interval(values: list[float]) -> tuple[float, float]:
    """The 95 % bootstrap interval of the mean of values, one per item, resampled with a fixed seed."""
    rng = random.Random(0)
    boots = sorted(statistics.mean(rng.choice(values) for _ in values) for _ in range(2000))
    return boots[50], boots[1949]


def unit_interval(by_unit: dict[str, list[float]]) -> tuple[float, float]:
    """The 95 % bootstrap interval of the mean over items, resampling whole units (packages) with a fixed seed: each
    draw takes as many units as there are, with replacement, and averages every item of the units drawn."""
    rng = random.Random(0)
    units = sorted(by_unit)
    boots = []
    for _ in range(2000):
        drawn = [v for _ in units for v in by_unit[rng.choice(units)]]
        boots.append(statistics.mean(drawn))
    boots.sort()
    return boots[50], boots[1949]


def _sign(d: float) -> int:
    """The sign of an item's mean delta. Scores are fractions with small denominators, so a mean nearer zero than 1e-9
    is a tie that float addition left as +-3.7e-17 (seeds +0.1, -0.1, 0), not a gain or a loss."""
    return 0 if abs(d) < 1e-9 else (1 if d > 0 else -1)


def paired(base, trained) -> dict:
    """Trained minus base on the items and seeds both ran, by item, unrounded."""
    (sa, a), (sb, b) = load_run(base), load_run(trained)
    if sa["items_sha256"] != sb["items_sha256"]:
        raise SystemExit("the two runs scored different item files")
    keys = sorted(set(a) & set(b))
    ids = sorted({k[0] for k in keys})
    by_item = {i: [b[k]["strict"] - a[k]["strict"] for k in keys if k[0] == i] for i in ids}
    deltas = [statistics.mean(v) for v in by_item.values()]
    out = {
        "base": sa["mean"]["strict"],
        "trained": sb["mean"]["strict"],
        "delta": statistics.mean(deltas),
        "ci95": list(interval(deltas)),
        "n_items": len(ids),
        "pairs": len(keys),
        "items_better": sum(_sign(d) > 0 for d in deltas),
        "items_worse": sum(_sign(d) < 0 for d in deltas),
    }
    unit_of = {k[0]: b[k].get("unit") for k in keys}
    if all(unit_of.values()):  # real-code items: the interval with whole packages resampled, beside the by-item one
        by_unit: dict[str, list[float]] = {}
        for i, d in zip(ids, deltas, strict=True):
            by_unit.setdefault(unit_of[i], []).append(d)
        out["ci95_units"] = list(unit_interval(by_unit))
        out["n_units"] = len(by_unit)
    return out


def compare(args) -> dict:
    """Trained minus base on the same items and seeds, with a paired bootstrap interval over items."""
    result = paired(args.base, args.trained)
    result["delta"], result["ci95"] = round(result["delta"], 4), [round(x, 4) for x in result["ci95"]]
    if "ci95_units" in result:
        result["ci95_units"] = [round(x, 4) for x in result["ci95_units"]]
    print(json.dumps(result, indent=2))
    return result


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="sample and score one model")
    r.add_argument("--items", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--model", default="")
    r.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    r.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    r.add_argument("--reply", choices=["model", "witness", "empty"], default="model")
    r.add_argument("--seeds", type=int, default=3)
    r.add_argument("--seed0", type=int, default=0)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--top-p", type=float, default=1.0)
    r.add_argument("--max-tokens", type=int, default=8192)
    r.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="medium")
    r.add_argument("--prompt", choices=sorted(prompt.VARIANTS), default=PROMPT)
    r.add_argument("--concurrency", type=int, default=64)
    r.add_argument("--timeout", type=float, default=900)
    r.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("compare", help="trained minus base, paired by item and seed")
    c.add_argument("base")
    c.add_argument("trained")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = parser()
    args = ap.parse_args(argv)
    if args.cmd == "run":
        if args.reply == "model" and not args.model:
            ap.error("--model is required unless --reply is witness or empty")
        run(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
