import sqlite3
from collections import Counter
from dataclasses import asdict

import numpy as np
import pytest

from physics.scale_panel import MODELS, VERSION, Job, schedule, sizes
from physics.scale_report import check, cohort, score, validate_resets
from physics.scale_runner import open_db, remaining, save


def test_inventory():
    all_jobs = cohort("all")
    assert len(all_jobs) == 610 * 50 * 2
    assert len(sizes()) == 53
    assert Counter(j.suite.split("_")[0] for j in all_jobs) == {
        "libero": 13000,
        "pro": 48000,
    }
    for f in ("libero", "pro"):
        jobs = list(schedule(f))
        assert len(jobs) == len(set(jobs))
        assert all(0 <= j.task < sizes()[j.suite] and 0 <= j.episode < 50 for j in jobs)
        assert sum(j.suite.endswith("_env") for j in jobs) == (
            4000 if f == "pro" else 0
        )
    assert len(cohort("first")) == 106 and len(cohort("launch")) == 302
    assert cohort("first") < cohort("launch") < all_jobs
    with pytest.raises(ValueError):
        list(schedule("plus"))
    assert {
        s: Job("libero_" + s, 0, 0, "original").budget
        for s in ("goal", "object", "spatial", "10", "90")
    } == {"goal": 310, "object": 290, "spatial": 230, "10": 530, "90": 410}


def sample(job):
    return {
        **asdict(job),
        "protocol": VERSION,
        "seed": 0,
        "budget": job.budget,
        "generated": False,
        "initial_sha256": "a" * 64,
        "inputs_sha256": "1" * 64,
        "prompt_sha256": "f" * 64,
        "actions_sha256": "4" * 64,
        "status": "success",
        "steps": 16,
        "queries": 2,
        "samples": 400,
        "clipped": 0,
        "guarded": 0,
        "peak_depth_mm": 4.99,
        "entry_mm": 0.4,
        "pair_N": 500.0,
    }


def test_distinct_starts_and_denominators():
    j = Job("libero_goal", 2, 1, "original")
    r = sample(j)
    assert check(r) == j
    rows = [{**r, "model": m, "width": 8} for m in MODELS]
    summary = score(rows, {j})
    assert summary["complete"] and summary["groups"][0]["screened"] == 1
    rows[0]["peak_depth_mm"] = 5.01
    assert score(rows, {j})["groups"][0]["screened"] == 0
    with pytest.raises(ValueError):
        score(rows[:1], {j})
    with pytest.raises(ValueError):
        score(rows + rows[:1], {j})
    rows[1]["initial_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        score(rows, {j})
    for key, bad in [
        ("steps", 10),
        ("samples", 401),
        ("suite", "plus_goal"),
        ("pair_N", np.nan),
        ("episode", 50),
        ("guarded", 1),
    ]:
        with pytest.raises(ValueError):
            check({**r, key: bad})


def test_rejection_kept_and_restart(tmp_path):
    db = open_db(tmp_path / "pi0.sqlite", "pi0", 8)
    j = Job("libero_goal", 2, 0, "reference")
    r = {
        **asdict(j),
        "protocol": VERSION,
        "seed": 0,
        "budget": j.budget,
        "generated": False,
        "initial_sha256": "f" * 64,
        "status": "rejected",
        "reason": "outside support",
    }
    assert check(r) == j
    save(db, j, r, b"")
    with pytest.raises(sqlite3.IntegrityError):
        save(db, j, r, b"")
    assert j not in set(remaining(db, "libero", "full"))
    assert next(remaining(db, "libero", "full")).profile == "original"
    group = score([{**r, "model": "pi0", "width": 8}], {j}, False)["groups"][1]
    assert group["attempted"] == group["rejected"] == 1 and group["rollouts"] == 0
    with pytest.raises(ValueError):
        save(db, j, r, b"untrusted")
    db.close()
    with pytest.raises(ValueError):
        open_db(tmp_path / "pi0.sqlite", "pi0", 4)


def test_published_contacts():
    import json
    from pathlib import Path

    from physics.scale_contact import jobs
    from physics.vision_revision import DATA

    path = DATA.parent / "scale" / "contact.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert len(rows) == 144
    for r, (old, folder) in zip(rows, jobs(Path(".")), strict=True):
        assert all(
            old[k] == r[k]
            for k in (
                "suite",
                "task",
                "episode",
                "hardware",
                "initial_sha256",
                "actions_sha256",
            )
        )
        assert folder.name == r["source"]
        assert all(old[k] == v for k, v in r["previous"].items())
        assert 10 < r["current"]["steps"] <= 280
        assert all(
            np.isfinite(r["current"][k]) and r["current"][k] >= 0
            for k in ("pair_N", "peak_depth_mm")
        )

    def above(x):
        return x["pair_N"] > 500 or x["peak_depth_mm"] > 5

    assert sum(above(row["previous"]) for row in rows) == 7
    assert not any(above(row["previous"]) and above(row["current"]) for row in rows)


def test_published_cohort():
    import json

    from physics.vision_revision import DATA

    root = DATA.parent / "scale"
    rows = list(map(json.loads, (root / "launch.jsonl").read_text().splitlines()))
    assert score(rows, cohort("launch")) == json.loads(
        (root / "launch.json").read_text()
    )
    validate_resets(rows, root / "reset-v3.jsonl")
    assert len(rows) == 604
    assert {r["width"] for r in rows} == {8}
    for model in MODELS:
        for profile in ("original", "reference"):
            for suite in ("libero_goal", "pro_goal_lan"):
                anchors = [
                    r
                    for r in rows
                    if r["model"] == model
                    and r["profile"] == profile
                    and r["suite"] == suite
                ]
                assert len(anchors) == 50
                assert len({r["initial_sha256"] for r in anchors}) == 50


def test_task_report_and_consistency():
    assert len(cohort("coverage")) == 1220
    first = Job("libero_goal", 2, 0, "original")
    second = Job("libero_goal", 2, 1, "original")
    rows = [
        {**sample(j), "model": m, "width": 8} for j in (first, second) for m in MODELS
    ]
    result = score(rows, {first, second}, by_task=True)
    group = result["groups"][0]
    assert group["planned"] == group["attempted"] == 2
    assert group["distinct_accepted_poses"] == 1
    for k, value in (("width", 1), ("prompt_sha256", "a" * 64)):
        with pytest.raises(ValueError):
            score([{**rows[0], k: value}, *rows[1:]], {first, second})


def test_literal_failure_is_visible():
    j = Job("libero_goal", 2, 0, "reference")
    with pytest.raises(ValueError):
        check(sample(j))
    rows = [
        {**sample(j), "literal_initial_failed": 1, "model": m, "width": 8}
        for m in MODELS
    ]
    summary = score(rows, {j})
    group = summary["groups"][1]
    assert group["screened"] == group["literal_failure_episodes"] == 1
    assert group["screened_literal"] == 0


def test_move_candidates():
    from emb.pro_adjust import candidates

    base = np.array([0.17, 0.06])
    length = np.linalg.norm(base)
    shortened = list(candidates(base, False))
    assert len(shortened) == 60
    for v, mm in shortened:
        assert np.linalg.norm(v) >= 2 * length / 3
        np.testing.assert_allclose(v / np.linalg.norm(v), base / length)
        assert np.isclose(length - np.linalg.norm(v), mm / 1000)
    rotated = list(candidates(base, True))
    assert len(rotated) == 40
    for v, angle in rotated:
        assert np.isclose(np.linalg.norm(v), length)
        assert np.isclose(np.dot(v, base) / length**2, np.cos(np.deg2rad(angle)))
    with pytest.raises(ValueError):
        list(candidates(base * 0, True))


def test_guarded_and_projected_replays():
    import json

    from physics.vision_revision import DATA

    root = DATA.parent / "scale"

    def read(name):
        rows = list(
            map(json.loads, (root / (name + ".jsonl")).read_text().splitlines())
        )
        d = {
            (r["model"], r["suite"], r["task"], r["episode"], r["profile"]): r
            for r in rows
        }
        assert len(rows) == len(d)
        return d

    launch = read("launch")
    guard = read("moves")
    assert len(guard) == 16 and set(guard) <= set(launch)
    assert Counter(r["outcome"] for r in guard.values()) == {
        "blocked": 8,
        "allowed": 4,
        "not_triggered": 4,
    }
    for k, r in guard.items():
        assert all(
            r[f] == launch[k][f]
            for f in ("actions_sha256", "initial_sha256", "peak_depth_mm", "status")
        )
        if r["outcome"] == "blocked":
            assert r["move"]["rejected"] and r["move"]["depth_mm"] > 5
            assert r["move"]["step"] == r["steps"] + 1 <= launch[k]["steps"]
        else:
            assert (
                r["prefix_mm"] == r["peak_depth_mm"]
                and r["steps"] == launch[k]["steps"]
            )
    for name in ("rotated", "lift"):
        other = read(name)
        assert other.keys() == guard.keys()
        for k, r in other.items():
            if r == guard[k]:
                continue
            assert (
                guard[k]["outcome"] == "blocked"
                and guard[k]["move"] == r["original_move"]
            )
            assert r["actions_sha256"] == guard[k]["actions_sha256"]
            assert r["move"]["depth_mm"] <= 0.5 and not r["move"]["rejected"]
            assert r["steps"] == launch[k]["steps"] or r["adjusted_goal"]
            assert np.isfinite([r["adjusted_peak_mm"], r["adjusted_pair_N"]]).all()
            if name == "lift":
                assert 0 < r["lift_mm"] <= 20
            else:
                assert 1 <= abs(r["rotated_deg"]) <= 20


def test_move_scan():
    import json

    from physics.vision_revision import DATA

    def read(name):
        path = DATA.parent / "scale" / (name + ".jsonl")
        rows = list(map(json.loads, path.read_text().splitlines()))
        d = {(r["suite"], r["task"]): r for r in rows}
        assert len(rows) == len(d)
        return d

    starts = read("reset-v3")
    scan = read("destination")
    options = read("options")
    assert len(scan) == 40 and scan.keys() == options.keys()
    assert sum(len(r["blocked"]) for r in scan.values()) == 637
    for k, r in scan.items():
        assert r["episode_zero_sha256"] == starts[k]["episode_zero_sha256"]
        assert len(r["depth_mm"]) == 50 and not r["rejected"]
        assert set(r["blocked"]) == {
            str(i) for i, v in enumerate(r["depth_mm"]) if v > 5
        }
        assert r["blocked"].keys() == options[k]["blocked"].keys()
        for candidate in options[k]["blocked"].values():
            if candidate["shortened_mm"] is not None:
                assert 1 <= candidate["shortened_mm"] <= 60
            if candidate["rotated_deg"] is not None:
                assert 1 <= abs(candidate["rotated_deg"]) <= 20
            if candidate["lift_mm"] is not None:
                assert 0 < candidate["lift_mm"] <= 20


def test_point_traces():
    import json

    from physics.vision_revision import DATA

    root = DATA.parent / "scale"

    def index(file):
        entries = list(map(json.loads, (root / file).read_text().splitlines()))
        rows = {
            (r["model"], r["suite"], r["task"], r["episode"], r["profile"]): r
            for r in entries
        }
        assert len(entries) == len(rows) == 604
        return rows

    rows = index("launch.jsonl")
    points = index("points.jsonl")
    assert rows.keys() == points.keys()
    extra = []
    above = Counter()
    for key, p in points.items():
        r = rows[key]
        assert all(r[k] == p[k] for k in ("status", "initial_sha256", "actions_sha256"))
        assert np.isfinite(p["point_N"]) and p["point_N"] >= 0
        if p["point_N"]:
            assert 1 <= p["sample"] <= r["samples"]
        if p["point_N"] > 500:
            above[r["profile"]] += 1
            assert 0 < p["over_500N_samples"] <= r["samples"]
            if r["pair_N"] <= 500 and r["peak_depth_mm"] <= 5:
                extra.append(r)
        else:
            assert p["over_500N_samples"] == 0
    assert above == {"reference": 12, "original": 14}
    assert len(extra) == 1 and extra[0]["status"] == "timeout"


def test_replay_manifest():
    import hashlib
    import json

    from physics.vision_revision import DATA

    root = DATA.parent / "scale"
    raw = (root / "launch.jsonl").read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    summary = json.loads((root / "launch-replay.json").read_text())
    assert summary == {
        "cohort": "launch",
        "jsonl_sha256": hashlib.sha256(raw).hexdigest(),
        "verified": len(rows),
        "with_actions": sum("steps" in r for r in rows),
        "steps": sum(r.get("steps", 0) for r in rows),
        "queries": sum(r.get("queries", 0) for r in rows),
    }


def test_first_layout_across_all_tasks():
    import json

    from physics.vision_revision import DATA

    root = DATA.parent / "scale"

    def read(name):
        rows = list(
            map(json.loads, (root / (name + ".jsonl")).read_text().splitlines())
        )
        verified = score(rows, cohort(name))
        assert verified == json.loads((root / (name + ".json")).read_text())
        validate_resets(rows, root / "reset-v3.jsonl")
        return {(r["model"], check(r)): r for r in rows}

    coverage = read("coverage")
    pilot = read("launch")
    shared = coverage.keys() & pilot.keys()
    assert len(coverage) == 2440 and len(shared) == 212
    assert all(coverage[k] == pilot[k] for k in shared)
    assert len(coverage.keys() | pilot.keys()) == 2832
    assert Counter(r["status"] for r in coverage.values()) == {
        "success": 1113,
        "timeout": 1309,
        "rejected": 18,
    }
    assert all(
        r["suite"].endswith("_07")
        for r in coverage.values()
        if r["status"] == "rejected"
    )
    assert all(r["width"] == 8 for r in coverage.values())
    for profile, expected in (
        ("original", (565, 255, 646, 231)),
        ("reference", (548, 498, 34, 184)),
    ):
        rows = [r for r in coverage.values() if r["profile"] == profile]
        assert (
            sum(r["status"] == "success" for r in rows),
            sum(
                r["status"] == "success"
                and r["pair_N"] <= 500
                and r["peak_depth_mm"] <= 5
                for r in rows
            ),
            sum(r.get("peak_depth_mm", 0) > 5 for r in rows),
            sum(r.get("pair_N", 0) > 500 for r in rows),
        ) == expected


def test_coverage_point_replays():
    import json

    from physics.vision_revision import DATA

    root = DATA.parent / "scale"

    def read(name, count):
        raw = list(map(json.loads, (root / (name + ".jsonl")).read_text().splitlines()))
        index = {
            (r["model"], r["suite"], r["task"], r["episode"], r["profile"]): r
            for r in raw
        }
        assert len(raw) == len(index) == count
        return index

    points = read("coverage-points", 2440)
    rows = read("coverage", 2440)
    assert rows.keys() == points.keys()
    pilot = read("points", 604)
    common = points.keys() & pilot.keys()
    assert len(common) == 212
    assert all(points[key] == pilot[key] for key in common)
    for key, r in rows.items():
        p = points[key]
        assert p["initial_sha256"] == r["initial_sha256"]
        assert p["status"] == r["status"]
        if "steps" not in r:
            assert p["point_N"] is None and r["status"] == "rejected"
            continue
        assert p["actions_sha256"] == r["actions_sha256"]
        assert np.isfinite(p["point_N"]) and p["point_N"] >= 0
        if p["point_N"]:
            assert 1 <= p["sample"] <= r["samples"] and len(p["point_pair"]) == 2
        assert 0 <= p["over_500N_samples"] <= r["samples"]
        assert bool(p["over_500N_samples"]) == (p["point_N"] > 500)
    for profile, expected in (
        ("original", (181, 10, 254)),
        ("reference", (112, 2, 497)),
    ):
        keys = [k for k in points if k[-1] == profile]
        screen = {
            k
            for k in keys
            if "steps" in rows[k]
            and rows[k]["pair_N"] <= 500
            and rows[k]["peak_depth_mm"] <= 5
        }
        high = {k for k in keys if (points[k]["point_N"] or 0) > 500}
        assert (
            len(high),
            len(screen & high),
            sum(rows[k]["status"] == "success" for k in screen - high),
        ) == expected
    cases = {
        ("pi0", "pro_spatial_task", 5, 0, "original"): (91, 527.23),
        ("pi05", "libero_90", 54, 0, "reference"): (6632, 651.66),
    }
    for key, (step, force) in cases.items():
        assert (
            rows[key]["status"] == "success"
            and rows[key]["peak_depth_mm"] <= 5
            and rows[key]["pair_N"] <= 500
        )
        assert (
            points[key]["sample"] == step and round(points[key]["point_N"], 2) == force
        )
