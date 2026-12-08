"""infra/stats.py recomputes the writeup's statistics from two runs' rows, gzipped as artifacts/ holds them or not."""

import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from testwriter import evaluate as ev

SCRIPT = Path(__file__).resolve().parent.parent / "infra" / "stats.py"
spec = importlib.util.spec_from_file_location("stats", SCRIPT)
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)

FAMILY = {"a": "f1", "b": "f1", "c": "f2", "d": "f2"}
# strict by item over seeds 0 and 1: base 1, 0, 0.5, 0.325; ours 1, 0.5, 1, 0.75.
BASE = {"a": [1, 1], "b": [0, 0], "c": [1, 0], "d": [0.25, 0.4]}
OURS = {"a": [1, 1], "b": [1, 0], "c": [1, 1], "d": [0.5, 1]}


def write_run(d: Path, strict: dict, reasoning: str | None = None, gz: bool = False) -> str:
    """A run as evaluate.py writes it, its rows gzipped as artifacts/ holds them if gz. A row's kill, precision and
    format_ok are its strict score; its 2 cases are both correct unless strict is 0; each row's reasoning is the
    given text, or the rows keep none."""
    seeds = [0, 1]
    rows = [
        {"id": i, "seed": s, "family": FAMILY[i], "finish_reason": "stop", **dict.fromkeys(ev.METRICS, v[k])}
        for k, s in enumerate(seeds)
        for i, v in strict.items()
    ]
    for r in rows:
        r |= {"format_ok": r["strict"], "n_cases": 2, "n_correct": 2 if r["strict"] else 1, "n_ambiguous": 0}
        r |= {} if reasoning is None else {"reasoning": reasoning}
    d.mkdir(parents=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    if gz:
        (d / "rows.jsonl.gz").write_bytes(gzip.compress(text.encode()))
    else:
        (d / "rows.jsonl").write_text(text)
    summary = {"model": "m", "items_sha256": "ab" * 32, "n_items": len(strict), "seeds": seeds, "elapsed_s": 1.0}
    summary |= {"sampling": {"temperature": 1.0}, **ev._summarise(rows, seeds)}
    (d / "summary.json").write_text(json.dumps(summary))
    return str(d)


def stats(*args: str) -> dict:
    res = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=True)
    out = json.loads(res.stdout)
    for side in ("base", "ours"):
        out[side].pop("dir")
    return out


def test_gzipped_rows_give_the_same_numbers_as_plain_ones(tmp_path):
    plain = write_run(tmp_path / "b", BASE), write_run(tmp_path / "o", OURS)
    packed = write_run(tmp_path / "bz", BASE, gz=True), write_run(tmp_path / "oz", OURS, gz=True)
    (tmp_path / "ids.json").write_text('["a", "c"]')
    flags = ("--by-module", "--subset", str(tmp_path / "ids.json"))
    out = stats(*plain, *flags)
    assert out == stats(*packed, *flags)
    d, p = out["ours_minus_base"], ev.paired(*plain)
    assert (d["delta"], d["ci95"], d["items_better"], d["items_worse"]) == (
        p["delta"], p["ci95"], p["items_better"], p["items_worse"]
    )  # fmt: skip
    assert d["all_correct"]["delta"] == pytest.approx(0.25)  # by item: a 0, b +0.5, c +0.5, d 0
    assert d["by_family"]["f1"]["n_items"] == 2 and d["by_module"]["n_modules"] == 4
    sub = out["subsets"][str(tmp_path / "ids.json")]
    assert (sub["base"]["strict"], sub["ours"]["strict"], sub["ours_minus_base"]["delta"]) == (0.75, 1, 0.25)
    assert out["base"]["strict"] == pytest.approx(0.45625) and out["ours"]["all_correct"]["share"] == 0.875


def test_rows_in_parts_are_read_in_order(tmp_path):
    whole = write_run(tmp_path / "w", BASE)
    d = Path(write_run(tmp_path / "p", BASE, gz=True))
    lines = gzip.decompress((d / "rows.jsonl.gz").read_bytes()).splitlines(keepends=True)
    (d / "rows.jsonl.gz").unlink()
    for n, chunk in ((10, lines[: len(lines) // 2]), (2, lines[len(lines) // 2 :])):  # 2 before 10
        (d / f"rows.{n}.jsonl.gz").write_bytes(gzip.compress(b"".join(chunk)))
    assert [p.name for p in st.packed(str(d))] == ["rows.2.jsonl.gz", "rows.10.jsonl.gz"]
    got = st.unpacked(str(d), tmp_path / "u")
    assert (Path(got) / "rows.jsonl").read_bytes() == b"".join(lines[len(lines) // 2 :] + lines[: len(lines) // 2])
    (d / "rows.10.jsonl.gz").rename(d / "rows.1.jsonl.gz")
    assert st.run_stats(st.unpacked(str(d), tmp_path / "v")) == st.run_stats(whole)


def test_rows_that_keep_no_reasoning_give_no_non_ascii_share(tmp_path):
    assert st.run_stats(write_run(tmp_path / "r", BASE, reasoning="é a"))["non_ascii_share"] == pytest.approx(1 / 3)
    assert st.run_stats(write_run(tmp_path / "n", BASE))["non_ascii_share"] is None


def test_rows_that_do_not_give_their_summary_are_refused(tmp_path):
    d = Path(write_run(tmp_path / "b", BASE))
    s = json.loads((d / "summary.json").read_text())
    s["per_seed"]["0"]["strict"] += 0.1
    (d / "summary.json").write_text(json.dumps(s))
    with pytest.raises(SystemExit, match="does not give summary.json's strict score"):
        st.run_stats(str(d))
    ours = write_run(tmp_path / "o", OURS)
    res = subprocess.run([sys.executable, str(SCRIPT), str(d), ours], capture_output=True, text=True)
    assert res.returncode == 1 and "strict score" in res.stderr
    with pytest.raises(SystemExit, match="1 of its items are not in both runs"):
        st.subset_stats(write_run(tmp_path / "b2", BASE), ours, {"a", "e"}, FAMILY, "ids.json")
