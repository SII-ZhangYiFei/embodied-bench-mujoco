import sqlite3

import pytest

from physics.pro_profile import VERSION
from physics.scale_panel import Job, trial
from physics.scale_runner import open_db, remaining


def test_independent_database(tmp_path):
    path = tmp_path / "pi0.sqlite"
    with open_db(path, "pi0", 8, VERSION) as db:
        tasks = list(remaining(db, "pro", VERSION))
        assert len(tasks) == len(set(tasks)) == 24000
        assert {j.profile for j in tasks} == {VERSION}
        assert not list(remaining(db, "libero", VERSION))
        for j in tasks[:3]:
            db.execute("INSERT INTO results VALUES (?,?,?,?,?,?)", (*j.key, "{}", b""))
        assert list(remaining(db, "pro", VERSION)) == tasks[3:]
    with pytest.raises(ValueError):
        open_db(path, "pi0", 8)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM results").fetchone()[0] == 3


def test_revised_profile_requires_pro():
    with pytest.raises(ValueError, match="outside protocol"):
        trial(Job("libero_10", 0, 0, VERSION), None)


def test_repaired_and_blocked_denominators():
    from physics.pro_arm import envelope
    from physics.pro_results import count

    assert envelope(0.005) == 0.0
    assert envelope(0.025) == pytest.approx(0.18)
    assert envelope(-0.005) == -0.04
    j = Job("pro_goal_03", 0, 37, VERSION)
    before = ["success", 161, 0.0, 41.58, 6340342.0, 3307635.0, 0]
    after = ["success", 180, 0.0, 1.0, 110.0, 120.0, 0, "unchanged", 2, 3, 3, 1]
    r = after + ["blocked", 161, 161, "fixed_fixture", 0.0, None, 0.0, False]
    c = count(j, r, before, None)
    assert c["attempts"] == c["screened"] == c["blocked_success"] == 1
    assert c["retained_screened"] == 0
    with pytest.raises(ValueError):
        count(j, [*r[:-2], 0.1, False], before, None)
    v = after + ["completed", 100, 165, None, 180.0, 3.0, 0.3, False]
    assert count(j, v, before, None)["retained_literal_point"] == 1
    assert not count(j, [*v[:-1], True], before, None)["retained_screened"]
    with pytest.raises(ValueError):
        count(j, [*v[:-3], 5.1, 0.3, False], before, None)
    new = Job("pro_goal_07", 8, 1, VERSION)
    fixed = {
        "mode": "offset",
        "entry_mm": 0.0,
        "literal_initial_failed": [],
        "source_passive": True,
    }
    prior = ["rejected"] + [None] * 6
    c = count(new, [*after[:7], "offset", *after[8:]] + [None] * 8, prior, fixed)
    assert c["repaired_success"] == c["source_passive"] == 1
    assert c["retained_screened"] == 0
    with pytest.raises(ValueError):
        count(new, after + [None] * 8, prior, None)


def test_incomplete_pro_table():
    from physics.pro_results import summarize

    with pytest.raises(ValueError, match="Missing Pro tasks"):
        summarize([])


def test_published_pro_scores():
    import json

    from physics.pro_incidents import PEAKS, flagged
    from physics.pro_results import HERE, summarize

    rows = list(map(json.loads, (HERE / "results.jsonl").read_text().splitlines()))
    summary = summarize(rows)
    by = {g["profile"]: g for g in summary["groups"]}
    assert set(by) == {"original", "reference", VERSION}
    assert all(g["attempts"] == 48000 for g in by.values())
    assert by["reference"]["rejected"] == by[VERSION]["repaired"] == 978
    assert by["original"]["success"] == 22557
    assert by["reference"]["success"] == 22066
    assert (
        by[VERSION]["retained_literal_point"]
        <= by[VERSION]["retained_point"]
        <= by[VERSION]["screened_point"]
        <= by[VERSION]["screened"]
        <= by[VERSION]["success"]
    )
    assert (
        sum(
            by[VERSION].get(k, 0)
            for k in ("active", "incomplete", "completed", "blocked", "not_triggered")
        )
        == 4000
    )
    flagged_rows = {
        (r["model"], r["suite"], r["task"], i): v
        for r in rows
        for i, v in enumerate(r["episodes"])
        if flagged(v)
    }
    for r in map(json.loads, (HERE / "incidents.jsonl").read_text().splitlines()):
        v = flagged_rows.pop((r["model"], r["suite"], r["task"], r["episode"]))
        assert [r["status"], r["steps"]] == v[:2]
        for metric, (_, i, lim) in PEAKS.items():
            peak = r[metric]
            assert peak["value"] == v[i]
            assert 0 <= peak["over_samples"] <= v[1] * 25
            if i != 3 or v[2] < v[3]:
                assert (peak["over_samples"] > 0) == (v[i] > lim)
                if v[i] > lim:
                    assert 1 <= peak["sample"] <= v[1] * 25 and len(peak["pair"]) == 2
    assert not flagged_rows
