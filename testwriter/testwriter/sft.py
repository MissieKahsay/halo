"""Turn sampled replies into training rows for Halo: SFT rows from the replies the task's own scorer passed in full,
and offline GRPO groups from every reply, each rewarded by its strict score.

    python -m testwriter.sft prompts --items <item files> --out prompts.jsonl
    python -m testwriter.sft rows --items <item files> --runs <run dir> --teacher "self: openai/gpt-oss-20b" \\
        --out sft.jsonl
    python -m testwriter.sft groups --items <item files> --runs <run dir> --out grpo.jsonl

README.md gives the commands that made the published files.

A family varies its contract over a few variants, so items share prompts. Each distinct prompt is sampled on the
first item that has it (`prompts`). A reply is checked against that item and against up to --siblings other items
sharing its prompt, which have their own probe inputs and mutants.

An SFT row keeps a reply only if it scored strict 1.0 on its item and on every sibling checked, its format parsed, it
stopped on its own, it stayed within the case budget, and it carries its reasoning. The reasoning is stored as the
model wrote it, with one serving defect undone: Halo's vLLM image leaves the channel's name at its head
("analysisWe need ..."), and that is cut. At most --per-item replies are kept per distinct prompt, in sample-seed
order, so a family with few prompts does not weigh more. Only train-split items are accepted: a held-out family never
reaches training.

Each row is one chat in Halo's conversation format: a `messages` column (system, user, assistant with the final
reply in `content` and the reasoning in `thinking`, which Halo's gpt-oss harmony template renders as the analysis
channel), the `reasoning_effort` the reply was sampled at, and a `meta` column saying where the row came from.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from . import prompt, score
from .families import split_of


def _rows(run_dir: Path) -> list[dict]:
    return [json.loads(x) for x in (run_dir / "rows.jsonl").read_text().splitlines() if x.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reasoning_text(reasoning: str) -> tuple[str, str]:
    """The reasoning as the model wrote it, and what was undone to get there."""
    if reasoning.startswith("analysis") and reasoning[8:9] not in ("", " "):
        return reasoning[8:], "cut analysis"
    return reasoning, ""


def train_only(items: list[dict]) -> None:
    """Refuse any item from a held-out family: it must never reach training."""
    for it in items:
        if split_of(it["family"]) != "train":
            raise SystemExit(f"{it['id']} is from held-out family {it['family']}: refused")


def keep(row: dict) -> bool:
    """A reply worth imitating: verified in full, complete, within budget, with its reasoning whole."""
    return (
        row.get("strict") == 1.0
        and bool(row.get("format_ok"))
        and row.get("finish_reason") == "stop"
        and not row.get("over_budget")
        and bool((row.get("reasoning") or "").strip())
        and bool((row.get("content") or "").strip())
    )


def _text(item: dict) -> str:
    return prompt.messages(item)[-1]["content"]


def representatives(items: list[dict]) -> list[dict]:
    """The first item of each distinct prompt, in file order: what is sampled."""
    seen, out = set(), []
    for it in items:
        if _text(it) not in seen:
            seen.add(_text(it))
            out.append(it)
    return out


def build(
    items: list[dict],
    runs: list[tuple[dict, list[dict]]],
    teacher: str,
    per_item: int,
    items_sha: dict[str, str],
    siblings: int = 8,
) -> tuple[list[dict], dict]:
    by_id = {it["id"]: it for it in items}
    train_only(items)
    sharing = defaultdict(list)  # user prompt -> the items that have it, in file order
    for it in items:
        sharing[_text(it)].append(it)
    pool = defaultdict(list)  # user prompt -> verified replies to it, from every item that has that prompt
    seen = Counter()
    for summary, rows in runs:
        effort = (summary.get("sampling") or {}).get("reasoning_effort", "medium")
        hint = bool((summary.get("sampling") or {}).get("teacher_hint", False))
        sampler = str(summary.get("model", ""))
        for r in rows:
            if r["id"] not in by_id:
                continue
            seen[r["id"]] += 1
            if keep(r):
                item = by_id[r["id"]]
                pool[_text(item)].append((r, (effort, hint, sampler), item))
    out, failed_sibling = [], 0
    for text in sorted(pool):
        chosen = []
        for r, effort, item in sorted(pool[text], key=lambda t: (t[0]["seed"], t[2]["id"])):
            if len(chosen) == per_item:
                break
            others = [s for s in sharing[text] if s["id"] != item["id"]][:siblings]
            if all(score.score(s, r["content"])["strict"] == 1.0 for s in others):
                chosen.append((r, effort, item, len(others)))
            else:
                failed_sibling += 1
        for r, (effort, hint, sampler), item, n_siblings in chosen:
            item_id = item["id"]
            thinking, fix = reasoning_text(r["reasoning"])
            out.append(
                {
                    "messages": prompt.messages(item)
                    + [{"role": "assistant", "content": r["content"], "thinking": thinking}],
                    "reasoning_effort": effort,
                    # Same keys and types on every row: Arrow infers one schema for the column.
                    "meta": {
                        "item": str(item_id),
                        "family": str(item["family"]),
                        "item_seed": int(item["seed"]),
                        "items_sha256": str(items_sha.get(item_id, "")),
                        "teacher": str(teacher),
                        "sampler": sampler,
                        "sample_seed": int(r["seed"]),
                        "strict": float(r["strict"]),
                        "kill": float(r.get("kill") or 0.0),
                        "n_cases": int(r.get("n_cases") or 0),
                        "siblings_passed": int(n_siblings),
                        "teacher_hint": bool(hint),
                        "reasoning_fix": str(fix),
                        "completion_tokens": int((r.get("usage") or {}).get("completion_tokens") or 0),
                    },
                }
            )
    stats = {
        "items": len(items),
        "items_sampled": len(seen),
        "replies": sum(seen.values()),
        "replies_kept_eligible": sum(len(v) for v in pool.values()),
        "replies_failed_on_a_sibling": failed_sibling,
        "rows_by_fix": dict(sorted(Counter(r["meta"]["reasoning_fix"] for r in out).items())),
        "rows_by_sampler": dict(sorted(Counter(r["meta"]["sampler"] for r in out).items())),
        "prompts_with_a_row": len({_text(by_id[r["meta"]["item"]]) for r in out}),
        "items_with_a_row": len({r["meta"]["item"] for r in out}),
        "rows": len(out),
        "rows_by_family": dict(sorted(Counter(r["meta"]["family"] for r in out).items())),
    }
    return out, stats


# Version 2's second variant (v2b): a reply loses up to 0.25 for its length past 4,000
# completion tokens, linearly to the 16,384 limit.
LENGTH_FREE, LENGTH_SPAN, LENGTH_COST = 4_000, 12_384, 0.25


def length_cost(row: dict) -> float:
    tokens = int((row.get("usage") or {}).get("completion_tokens") or 0)
    return LENGTH_COST * max(0, tokens - LENGTH_FREE) / LENGTH_SPAN


def groups(
    items: list[dict], runs: list[tuple[dict, list[dict]]], length_penalty: bool = False
) -> tuple[list[dict], dict]:
    """Offline GRPO rows: every reply to one prompt in one group, rewarded by its strict score on its own item, less
    length_cost when length_penalty is set.

    A reply joins its group only if it stopped on its own and carries its reasoning: a reply cut at max_tokens has no
    end to learn. A group whose rewards are all equal has no advantage and is left out.
    """
    by_id = {it["id"]: it for it in items}
    train_only(items)
    pool = defaultdict(list)  # user prompt -> (item, reply, effort, sampler)
    left_out = Counter()
    for summary, rows in runs:
        effort = (summary.get("sampling") or {}).get("reasoning_effort", "medium")
        for r in rows:
            if r["id"] not in by_id:
                continue
            thinking = reasoning_text(r.get("reasoning") or "")[0]
            if r.get("finish_reason") != "stop" or not thinking or not (r.get("content") or "").strip():
                left_out["reply_cut_failed_or_without_reasoning"] += 1
                continue
            item = by_id[r["id"]]
            pool[_text(item)].append((item, r, thinking, effort, str(summary.get("model", ""))))
    out = []
    for text in sorted(pool):
        members = sorted(pool[text], key=lambda m: (m[1]["seed"], m[0]["id"], m[4]))
        rewards = [round(float(m[1]["strict"]) - (length_cost(m[1]) if length_penalty else 0.0), 6) for m in members]
        if len(set(rewards)) < 2:
            left_out["group_all_" + ("solved" if rewards[0] == 1.0 else "zero" if rewards[0] == 0.0 else "equal")] += 1
            continue
        item = members[0][0]
        out.append(
            {
                "prompt": prompt.messages(item),
                "completions": [
                    [{"role": "assistant", "content": r["content"], "thinking": t}] for _, r, t, _, _ in members
                ],
                "rewards": rewards,
                "reasoning_effort": members[0][3],
                "meta": {
                    "item": str(item["id"]),
                    "family": str(item["family"]),
                    "samplers": sorted({m[4] for m in members}),
                    "seeds": [int(m[1]["seed"]) for m in members],
                },
            }
        )
    stats = {
        "items": len(items),
        "prompts_sampled": len(pool),
        "groups": len(out),
        "length_penalty": length_penalty,
        "completions": sum(len(g["rewards"]) for g in out),
        "left_out": dict(sorted(left_out.items())),
        "mean_reward": round(sum(sum(g["rewards"]) for g in out) / max(1, sum(len(g["rewards"]) for g in out)), 4),
        "groups_by_family": dict(sorted(Counter(g["meta"]["family"] for g in out).items())),
    }
    return out, stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts", help="the first item of each distinct prompt: what is sampled")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--out", required=True)
    r = sub.add_parser("rows", help="verified replies into SFT rows")
    r.add_argument("--items", nargs="+", required=True, help="every item file: the sampled items and their siblings")
    r.add_argument("--runs", nargs="+", required=True, help="run directories, each with rows.jsonl and summary.json")
    r.add_argument("--teacher", required=True, help='where the replies came from, e.g. "self: openai/gpt-oss-20b"')
    r.add_argument("--per-item", type=int, default=2, help="rows per distinct prompt")
    r.add_argument("--siblings", type=int, default=8, help="other items sharing the prompt a reply must also pass")
    r.add_argument("--out", required=True)
    g = sub.add_parser("groups", help="every reply to a prompt as one offline GRPO group, rewarded by strict")
    g.add_argument("--items", nargs="+", required=True)
    g.add_argument("--runs", nargs="+", required=True)
    g.add_argument("--length-penalty", action="store_true", help="v2b: strict less length_cost")
    g.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    items, items_sha = [], {}
    for path in map(Path, args.items):
        digest = _sha256(path)
        for line in path.read_text().splitlines():
            if line.strip():
                it = json.loads(line)
                items.append(it)
                items_sha[it["id"]] = digest
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.cmd == "prompts":
        reps = representatives(items)
        text = "".join(json.dumps(it) + "\n" for it in reps)
        out.write_text(text)
        print(
            json.dumps(
                {
                    "items": len(items),
                    "distinct_prompts": len(reps),
                    "by_family": dict(sorted(Counter(it["family"] for it in reps).items())),
                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                },
                indent=2,
            )
        )
        return
    runs = [(json.loads((Path(d) / "summary.json").read_text()), _rows(Path(d))) for d in args.runs]
    if args.cmd == "groups":
        rows, stats = groups(items, runs, args.length_penalty)
    else:
        rows, stats = build(items, runs, args.teacher, args.per_item, items_sha, args.siblings)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    json.dump(stats, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
