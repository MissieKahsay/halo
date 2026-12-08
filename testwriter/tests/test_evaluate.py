"""evaluate.paired: an item's seeds that cancel are a tie, not a gain or a loss left by float addition; real-code
items also get an interval with whole packages resampled."""

from __future__ import annotations

import json

from testwriter import evaluate


def _run(d, strict: dict, units: dict | None = None) -> str:
    d.mkdir()
    rows = [{"id": i, "seed": s, "strict": v, **({"unit": units[i]} if units else {})} for (i, s), v in strict.items()]
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "summary.json").write_text(json.dumps({"items_sha256": "x", "mean": {"strict": 0.0}}))
    return str(d)


def test_seeds_that_cancel_are_a_tie(tmp_path):
    # a real item's seeds (fresh, title_case-10000119): +0.1, 0, -0.1, whose float differences sum to 3.7e-17
    base = {("tie", 0): 0.7, ("tie", 1): 0.8, ("tie", 2): 0.9, ("up", 0): 0.5, ("down", 0): 0.5}
    trained = {("tie", 0): 0.8, ("tie", 1): 0.8, ("tie", 2): 0.8, ("up", 0): 0.6, ("down", 0): 0.4}
    p = evaluate.paired(_run(tmp_path / "b", base), _run(tmp_path / "o", trained))
    assert p["n_items"] == 3 and (p["items_better"], p["items_worse"]) == (1, 1)
    assert "ci95_units" not in p


def test_real_code_items_also_get_an_interval_over_whole_units(tmp_path):
    # one package gains on all of its 30 items, the other loses on its 30: by item the interval is tight around 0.05,
    # by unit it must span the two packages' own deltas, since a redraw can hold either package twice
    units = {f"{u}{k}": u for u in ("a", "b") for k in range(30)}
    base = {(i, 0): 0.5 for i in units}
    trained = {(i, 0): 0.7 if units[i] == "a" else 0.4 for i in units}
    p = evaluate.paired(_run(tmp_path / "b", base, units), _run(tmp_path / "o", trained, units))
    assert p["n_units"] == 2 and abs(p["delta"] - 0.05) < 1e-9
    assert p["ci95"][0] > 0 and p["ci95"][1] < 0.1
    assert [round(x, 9) for x in p["ci95_units"]] == [-0.1, 0.2]


def test_the_unit_interval_of_one_unit_is_its_mean():
    assert evaluate.unit_interval({"a": [0.1, 0.3]}) == (0.2, 0.2)
