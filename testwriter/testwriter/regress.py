"""The general check: what training may have cost the model. One public benchmark for each area the judges check
(instruction following, knowledge, math, tool use). Each is pinned to a revision and cut to a fixed subset, sampled
on the judged setup, scored here, and compared base against trained, item by item.

    python -m testwriter.regress build --out runs/sets/regress.jsonl              # the `regress` extra
    modal run infra/modal_eval.py --kind regress --items runs/sets/regress.jsonl --model M --seeds 2 \
        --out runs/regress/base
    python -m testwriter.regress score runs/regress/base/<arm>                    # the `regress` extra
    python -m testwriter.regress compare runs/regress/base/<arm> runs/regress/trained/<arm>

The sampling is the judged setting (medium effort, T 1.0, top_p 1.0, max_tokens 16384), so a reply is what a user
of the model gets. Scoring:
- IFEval (google/IFEval, all 541): lm-eval 0.4.13's checkers, prompt-level strict.
- MMLU-Pro (TIGER-Lab/MMLU-Pro test, 50 per category, 700): MMLU-Pro's own instruction and answer patterns. A reply
  with no answer is wrong.
- GSM8K (openai/gsm8k main test, 500): the number after the last ####, else the last number, against the gold.
- BFCL simple (v3, all 400): the function is offered as a tool, and the reply must be one call to it. Every
  required argument must be present, with no unknown one. Each value must be one BFCL allows, under BFCL's string
  normalisation, with an int accepted for a float. This is a reimplementation of BFCL's AST check, not BFCL's code.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .evaluate import _chat

HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
SOURCES = {
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", ["ifeval_input_data.jsonl"]),
    "mmlu_pro": (
        "TIGER-Lab/MMLU-Pro",
        "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        ["data/test-00000-of-00001.parquet"],
    ),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", ["main/test-00000-of-00001.parquet"]),
    "bfcl": (
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        ["BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"],
    ),
}
BENCHES = tuple(SOURCES)
MMLU_PER_CATEGORY, GSM8K_N = 50, 500
LETTERS = "ABCDEFGHIJ"
MMLU_INSTRUCTION = (
    "The following is a multiple choice question about {category}. Think step by step and then "
    'finish your answer with "the answer is (X)" where X is the correct letter choice.'
)
GSM8K_INSTRUCTION = 'Solve the following math problem. End your answer with a final line of the form "#### <number>".'
# BFCL's own type names, mapped to JSON Schema's as BFCL's OpenAI handler maps them.
TYPES = {
    "dict": "object",
    "float": "number",
    "tuple": "array",
    "any": "string",
    "bool": "boolean",
    "list": "array",
    "byte": "integer",
    "short": "integer",
    "long": "integer",
    "double": "number",
    "char": "string",
    "Any": "string",
    "String": "string",
    "Bigint": "integer",
    "ArrayList": "array",
    "Array": "array",
    "HashMap": "object",
    "Hashtable": "object",
    "Queue": "array",
    "Stack": "array",
}


def _order(tag: str) -> str:
    """A fixed order that no one chose: a subset is the first n items under it."""
    return hashlib.sha256(f"regress:{tag}".encode()).hexdigest()


# ---- building the set --------------------------------------------------------------------------------------------


def _fetch(bench: str, cache: Path) -> list[bytes]:
    repo, rev, paths = SOURCES[bench]
    out = []
    for path in paths:
        local = cache / rev / path
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(HF.format(repo=repo, rev=rev, path=path), timeout=120) as resp:  # noqa: S310
                local.write_bytes(resp.read())
        out.append(local.read_bytes())
    return out


def _parquet(data: bytes) -> list[dict]:
    import pyarrow.parquet as pq  # noqa: PLC0415 — the regress extra only

    return pq.read_table(io.BytesIO(data)).to_pylist()


def _jsonl(data: bytes) -> list[dict]:
    return [json.loads(x) for x in data.decode().splitlines() if x.strip()]


def _tool(fn: dict) -> dict:
    def conv(schema):
        if not isinstance(schema, dict):
            return schema
        s = dict(schema)
        if "type" in s:
            s["type"] = TYPES.get(s["type"], s["type"])
        if "properties" in s:
            s["properties"] = {k: conv(v) for k, v in s["properties"].items()}
        if "items" in s:
            s["items"] = conv(s["items"])
        return s

    return {
        "type": "function",
        "function": {
            "name": fn["name"].replace(".", "_"),
            "description": fn.get("description", "") + " Note that the provided function is in Python 3 syntax.",
            "parameters": conv(fn["parameters"]),
        },
    }


def items_from(raw: dict[str, list[list[dict]]]) -> list[dict]:
    """The regression items from each benchmark's loaded files (`raw[bench]` is one record list per file)."""
    items = []
    for r in raw["ifeval"][0]:
        items.append(
            {
                "id": f"ifeval-{r['key']}",
                "bench": "ifeval",
                "messages": [{"role": "user", "content": r["prompt"]}],
                "gold": {
                    "key": r["key"],
                    "instruction_id_list": r["instruction_id_list"],
                    "prompt": r["prompt"],
                    "kwargs": r["kwargs"],
                },
            }
        )
    by_cat: dict[str, list[dict]] = {}
    for r in raw["mmlu_pro"][0]:
        by_cat.setdefault(r["category"], []).append(r)
    for cat in sorted(by_cat):
        for r in sorted(by_cat[cat], key=lambda r: _order(f"mmlu_pro:{r['question_id']}"))[:MMLU_PER_CATEGORY]:
            options = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(r["options"]))
            text = (
                MMLU_INSTRUCTION.format(category=cat) + f"\n\nQuestion: {r['question']}\nOptions:\n{options}\n"
                "Answer: Let's think step by step."
            )
            items.append(
                {
                    "id": f"mmlu_pro-{r['question_id']}",
                    "bench": "mmlu_pro",
                    "category": cat,
                    "messages": [{"role": "user", "content": text}],
                    "gold": r["answer"],
                }
            )
    gsm = sorted(enumerate(raw["gsm8k"][0]), key=lambda p: _order(f"gsm8k:{p[0]}"))[:GSM8K_N]
    for i, r in sorted(gsm):
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        items.append(
            {
                "id": f"gsm8k-{i}",
                "bench": "gsm8k",
                "messages": [{"role": "user", "content": f"{GSM8K_INSTRUCTION}\n\n{r['question']}"}],
                "gold": gold,
            }
        )
    answers = {r["id"]: r["ground_truth"] for r in raw["bfcl"][1]}
    for r in raw["bfcl"][0]:
        turns = r["question"][0]
        items.append(
            {
                "id": f"bfcl-{r['id']}",
                "bench": "bfcl",
                "messages": turns,
                "tools": [_tool(f) for f in r["function"]],
                "functions": r["function"],
                "gold": answers[r["id"]],
            }
        )
    return items


def build(args) -> None:
    cache = Path(args.cache)
    raw, digests = {}, {}
    for bench in BENCHES:
        files = _fetch(bench, cache)
        digests[bench] = [hashlib.sha256(b).hexdigest() for b in files]
        raw[bench] = [
            _parquet(b) if p.endswith(".parquet") else _jsonl(b) for b, p in zip(files, SOURCES[bench][2], strict=True)
        ]
    items = items_from(raw)
    text = "".join(json.dumps(i, default=str) + "\n" for i in items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    counts = {b: sum(i["bench"] == b for i in items) for b in BENCHES}
    print(
        json.dumps(
            {
                "items": len(items),
                "per_bench": counts,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "source_sha256": digests,
            },
            indent=2,
        )
    )


# ---- sampling (runs where the model is served; needs nothing beyond the standard library) ------------------------


def _sample(args, item: dict, seed: int) -> dict:
    body = {
        "model": args.model,
        "messages": item["messages"],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": seed,
        "reasoning_effort": args.reasoning_effort,
        "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort},
    }
    if item.get("tools"):
        body["tools"] = item["tools"]
    try:
        out = _chat(args.base_url, body, args.api_key, args.timeout)
    except Exception as exc:  # noqa: BLE001 - kept as a failed reply, counted wrong and shown in the summary
        return {
            "id": item["id"],
            "bench": item["bench"],
            "seed": seed,
            "content": "",
            "tool_calls": [],
            "finish_reason": "error",
            "error": repr(exc)[:300],
            "usage": {},
        }
    choice = out["choices"][0]
    msg = choice.get("message") or {}
    calls = [
        {"name": c["function"]["name"], "arguments": c["function"].get("arguments") or ""}
        for c in msg.get("tool_calls") or []
    ]
    return {
        "id": item["id"],
        "bench": item["bench"],
        "seed": seed,
        "content": msg.get("content") or "",
        "tool_calls": calls,
        "finish_reason": choice.get("finish_reason"),
        "usage": out.get("usage") or {},
    }


def run(args) -> Path:
    items = [json.loads(x) for x in Path(args.items).read_text().splitlines() if x.strip()]
    jobs = [(item, args.seed0 + k) for k in range(args.seeds) for item in items]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(lambda job: _sample(args, *job), jobs))
    sink = out / "rows.jsonl"
    sink.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"  {len(rows)} replies in {time.time() - started:.0f} s")
    return sink


# ---- scoring -----------------------------------------------------------------------------------------------------

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _number(text: str) -> str | None:
    """The first number after the last ####, else the last number in the reply."""
    nums = NUMBER.findall(text.rsplit("####", 1)[1])[:1] if "####" in text else NUMBER.findall(text)[-1:]
    return nums[0].replace(",", "") if nums else None


def score_gsm8k(item: dict, row: dict) -> bool:
    got = _number(row["content"])
    try:
        return got is not None and math.isclose(float(got), float(item["gold"]), abs_tol=1e-9)
    except ValueError:
        return False


def score_mmlu_pro(item: dict, row: dict) -> bool:
    text = row["content"]
    # MMLU-Pro's own three patterns, in its order (evaluate_from_api.py): "answer is (X)", "Answer: X", the last
    # standalone letter.
    m = (
        re.search(r"answer is \(?([A-J])\)?", text)
        or re.search(r".*[aA]nswer:\s*([A-J])", text)
        or re.search(r"\b([A-J])\b(?!.*\b[A-J]\b)", text, re.DOTALL)
    )
    return bool(m) and m.group(1) == item["gold"]


def score_ifeval(item: dict, row: dict) -> bool:
    from lm_eval.tasks.ifeval.utils import process_results  # noqa: PLC0415 — the regress extra only

    return bool(process_results(item["gold"], [row["content"]])["prompt_level_strict_acc"])


def _std(s: str) -> str:
    """BFCL's string normalisation: lower case, without spaces and , . / - _ * ^, single quotes as double."""
    return re.sub(r"[ ,./\-_*^]", "", s).lower().replace("'", '"')


def _same(got, want) -> bool:
    if isinstance(want, bool) or isinstance(got, bool):
        return isinstance(got, bool) and isinstance(want, bool) and got == want
    if isinstance(want, str):
        return isinstance(got, str) and _std(got) == _std(want)
    if isinstance(want, (int, float)):
        return isinstance(got, (int, float)) and got == want
    if isinstance(want, (list, tuple)):
        return isinstance(got, (list, tuple)) and len(got) == len(want) and all(map(_same, got, want))
    if isinstance(want, dict):
        return isinstance(got, dict) and _args_ok(got, {k: [v] for k, v in want.items()})
    return got == want


def _value_ok(got, allowed: list) -> bool:
    for want in allowed:
        if isinstance(want, dict) and isinstance(got, dict) and all(isinstance(v, list) for v in want.values()):
            if _args_ok(got, want):
                return True
        elif _same(got, want):
            return True
    return False


def _args_ok(got: dict, allowed: dict) -> bool:
    if any(k not in allowed for k in got):
        return False
    return all(_value_ok(got[k], v) if k in got else "" in v for k, v in allowed.items())


def score_bfcl(item: dict, row: dict) -> bool:
    if len(row["tool_calls"]) != 1:
        return False
    call = row["tool_calls"][0]
    try:
        args = json.loads(call["arguments"]) if call["arguments"] else {}
    except json.JSONDecodeError:
        return False
    # As BFCL does, the name comes from the one function offered, not the answer's key (they differ on simple_363).
    fn, allowed = item["functions"][0], next(iter(item["gold"][0].values()))
    required = fn["parameters"].get("required", [])
    return (
        call["name"] == fn["name"].replace(".", "_")
        and isinstance(args, dict)
        and all(k in args for k in required)
        and _args_ok(args, allowed)
    )


SCORERS = {"ifeval": score_ifeval, "mmlu_pro": score_mmlu_pro, "gsm8k": score_gsm8k, "bfcl": score_bfcl}


def score(args) -> dict:
    d = Path(args.dir)
    items = {i["id"]: i for i in (json.loads(x) for x in Path(args.items).read_text().splitlines() if x.strip())}
    rows = [json.loads(x) for x in (d / "rows.jsonl").read_text().splitlines() if x.strip()]
    for r in rows:
        r["ok"] = SCORERS[r["bench"]](items[r["id"]], r)
    (d / "scored.jsonl").write_text(
        "".join(json.dumps({k: r[k] for k in ("id", "bench", "seed", "ok", "finish_reason")}) + "\n" for r in rows)
    )
    seeds = sorted({r["seed"] for r in rows})
    summary = {
        "items_sha256": hashlib.sha256(Path(args.items).read_bytes()).hexdigest(),
        "seeds": seeds,
        "n_rows": len(rows),
        "benches": {},
    }
    for b in BENCHES:
        mine = [r for r in rows if r["bench"] == b]
        if not mine:
            continue
        per_seed = [statistics.mean(r["ok"] for r in mine if r["seed"] == s) for s in seeds]
        summary["benches"][b] = {
            "accuracy": round(statistics.mean(r["ok"] for r in mine), 4),
            "per_seed": [round(x, 4) for x in per_seed],
            "n_items": len({r["id"] for r in mine}),
            "truncated_share": round(sum(r["finish_reason"] == "length" for r in mine) / len(mine), 4),
            "failed_requests": sum(r["finish_reason"] == "error" for r in mine),
        }
    (d / "regress_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def compare(args) -> dict:
    """Trained minus base per benchmark, paired by item over the seeds both ran, with a 95 % normal interval. A
    benchmark whose interval lies wholly below zero has regressed."""

    def load(d):
        s = json.loads((Path(d) / "regress_summary.json").read_text())
        rows = [json.loads(x) for x in (Path(d) / "scored.jsonl").read_text().splitlines() if x.strip()]
        return s, {(r["id"], r["seed"]): r for r in rows}

    (sa, a), (sb, b) = load(args.base), load(args.trained)
    if sa["items_sha256"] != sb["items_sha256"]:
        raise SystemExit("the two runs scored different item files")
    result = {}
    for bench in BENCHES:
        keys = sorted(k for k in set(a) & set(b) if a[k]["bench"] == bench)
        if not keys:
            continue
        ids = sorted({k[0] for k in keys})
        deltas = [statistics.mean(b[k]["ok"] - a[k]["ok"] for k in keys if k[0] == i) for i in ids]
        mean = statistics.mean(deltas)
        half = 1.96 * statistics.stdev(deltas) / math.sqrt(len(deltas)) if len(deltas) > 1 else 0.0
        result[bench] = {
            "base": sa["benches"][bench]["accuracy"],
            "trained": sb["benches"][bench]["accuracy"],
            "delta": round(mean, 4),
            "ci95": [round(mean - half, 4), round(mean + half, 4)],
            "n_items": len(ids),
            "regressed": mean + half < 0,
        }
    print(json.dumps(result, indent=2))
    return result


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="fetch the pinned sources and write the item set")
    b.add_argument("--out", required=True)
    b.add_argument("--cache", default="runs/regress-src")
    r = sub.add_parser("run", help="sample replies from a served model (no scoring)")
    r.add_argument("--items", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--base-url", default="http://localhost:8000/v1")
    r.add_argument("--api-key", default="EMPTY")
    r.add_argument("--seeds", type=int, default=2)
    r.add_argument("--seed0", type=int, default=0)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--top-p", type=float, default=1.0)
    r.add_argument("--max-tokens", type=int, default=16384)
    r.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="medium")
    r.add_argument("--concurrency", type=int, default=64)
    r.add_argument("--timeout", type=float, default=900)
    s = sub.add_parser("score", help="score a run's rows")
    s.add_argument("dir")
    s.add_argument("--items", default="runs/sets/regress.jsonl")
    c = sub.add_parser("compare", help="trained minus base, paired by item")
    c.add_argument("base")
    c.add_argument("trained")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    {"build": build, "run": run, "score": score, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
