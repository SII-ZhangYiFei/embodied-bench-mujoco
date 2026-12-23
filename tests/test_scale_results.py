import json
from collections import Counter

import pytest

from physics.scale_panel import Job
from physics.scale_results import DOCS, identity, merge, metrics, summarize


def test_denominator():
    j = Job("libero_goal", 2, 2, "reference")
    r = ["success", 23, 0.3, 4.3, 490, 600, 0]
    c = metrics(j, r)
    assert c["success"] == c["screened"] == c["screened_literal"] == 1
    assert not c["screened_point"] and c["queries"] == 3
    for i, bad in ((1, 10), (2, 5), (3, float("inf")), (4, -1), (5, None), (6, -1)):
        with pytest.raises(ValueError):
            metrics(j, [*r[:i], bad, *r[i + 1 :]])
    for status in ("rejected", "passive_reset"):
        assert metrics(j, [status] + [None] * 6) == Counter(attempts=1, **{status: 1})
    with pytest.raises(ValueError):
        summarize([])


def test_published_slices():
    for name, points in (("launch", "points"), ("coverage", "coverage-points")):
        probes = {
            (identity(p), p["episode"]): p
            for p in map(
                json.loads, (DOCS / (points + ".jsonl")).read_text().splitlines()
            )
        }
        totals = Counter()
        for r in map(json.loads, (DOCS / (name + ".jsonl")).read_text().splitlines()):
            v = merge(r, probes.pop((identity(r), r["episode"])))
            totals.update(
                metrics(Job(r["suite"], r["task"], r["episode"], r["profile"]), v)
            )
        assert not probes
        groups = json.loads((DOCS / (name + ".json")).read_text())["groups"]
        for key in (
            "success",
            "rollouts",
            "rejected",
            "screened",
            "screened_literal",
            "over_5mm",
            "over_500N",
        ):
            assert totals[key] == sum(g.get(key, 0) for g in groups)


def test_all_tasks():
    records = list(map(json.loads, (DOCS / "all.jsonl").read_text().splitlines()))
    result = summarize(records)
    assert sum(g["attempts"] for g in result["groups"]) == 122000
    # Pin both scoring rules and the profile-specific denominators independently.
    by_profile = {p: Counter() for p in ("original", "reference")}
    for group in result["groups"]:
        by_profile[group["profile"]].update(
            {k: v for k, v in group.items() if type(v) is int}
        )
    expected = {
        "original": (61000, 60994, 28007, 13251, 19656, 30843, 10314, 0, 2, 4),
        "reference": (61000, 60022, 27479, 24981, 0, 1719, 8474, 978, 0, 0),
    }
    keys = (
        "attempts",
        "rollouts",
        "success",
        "screened",
        "entry_over_5mm",
        "over_5mm",
        "over_500N",
        "rejected",
        "passive_reset",
        "passive_settle",
    )
    for profile, counts in expected.items():
        assert tuple(by_profile[profile][k] for k in keys) == counts
    index = {identity(r): r["episodes"] for r in records}
    assert len(index) == 2440
    for name, points in (("launch", "points"), ("coverage", "coverage-points")):
        probes = {
            (identity(p), p["episode"]): p
            for p in map(
                json.loads, (DOCS / (points + ".jsonl")).read_text().splitlines()
            )
        }
        for r in map(json.loads, (DOCS / (name + ".jsonl")).read_text().splitlines()):
            k, i = identity(r), r["episode"]
            assert index[k][i] == merge(r, probes[k, i])
    with pytest.raises(ValueError):
        summarize(records[:1] * 2)
