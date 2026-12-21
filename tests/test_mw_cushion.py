"""Verify the optional Sawyer contact profile against release evidence and old baselines."""

import importlib.util
import json

import numpy as np
import pytest

from emb import mw_panel as mw
from emb.metaworld_cushion import configure
from emb.metaworld_setup import RUNTIME
from emb.scorecard import read
from physics.mw_cushion import run, verify


def panel(split):
    if split == "transfer":
        return read(mw.REVISION / "mw-transfer.jsonl")
    rows = [
        r
        for file in ("test", "hardware", "repaired")
        for r in read(mw.DATA / f"mw-{file}.jsonl")
    ]
    return rows + read(mw.REVISION / "mw-cushioned.jsonl")


@pytest.mark.parametrize("split", ["test", "transfer"])
def test_report(split):
    rows = panel(split)
    report = json.loads((mw.REVISION / "mw-results.json").read_text())[split]
    assert verify(rows, split) == report
    for profile in mw.PANEL_PROFILES:
        starts, after = mw.references(split, profile)
        group = [r for r in rows if r["profile"] == profile]
        summary = mw.evaluate(group, split, starts, after)
        assert summary["ever"] == report["profiles"][profile]["ever"]
        assert summary["n"] == 200
    bad = [{**group[0], "rollout_sha256": "0" * 64}, *group[1:]]
    with pytest.raises(ValueError, match="Unpaired repair"):
        mw.evaluate(bad, split, starts, after)
    old = {(r["task"], r["seed"]): r for r in rows if r["profile"] == "repaired"}
    for r in group:
        base = old[r["task"], r["seed"]]
        assert r["initial_sha256"] == base["initial_sha256"]
        assert (r["rollout_sha256"] != base["rollout_sha256"]) == (
            r["task"] == "door-lock-v3"
        )


@pytest.mark.skipif(
    not (RUNTIME / "metaworld").is_dir() or not importlib.util.find_spec("gymnasium"),
    reason="Optional Meta-World installation",
)
def test_eight_force_regressions():
    cases = read(mw.DATA / "mw-residuals.jsonl")
    assert len(cases) == 8
    records = {
        (r["task"], r["seed"]): r for r in read(mw.REVISION / "mw-cushioned.jsonl")
    }
    for original in cases:
        task, seed = original["task"], original["seed"]
        job = (task, seed, "upstream", "state", "test")
        assert mw.run((*job, "repaired"), details=True) == original
        new = run((*job, "cushioned"))
        assert new == records[task, seed]
        assert new["samples"] == 2500 and new["steps"] == 500 and new["ever"]
        assert new["depth_mm"] <= 5 and max(new["pair_N"], new["point_N"]) <= 500


@pytest.mark.skipif(
    not (RUNTIME / "metaworld").is_dir() or not importlib.util.find_spec("gymnasium"),
    reason="Optional Meta-World installation",
)
def test_isolated_reset():
    with mw.make("door-lock-v3", hardware_control=True) as env:
        obs = env.reset(270002)
        before = mw.fingerprint(env, obs)
        goal = env.env._target_pos.copy()
        mask = env.model.geom_contype.copy(), env.model.geom_conaffinity.copy()
        force = env.model.actuator_forcerange.copy()
        shifted = configure(env, obs)
        assert mw.fingerprint(env, shifted) != before
        assert np.array_equal(env.env._target_pos, goal)
        assert np.array_equal(mask[0], env.model.geom_contype)
        assert np.array_equal(mask[1], env.model.geom_conaffinity)
        assert np.array_equal(force, env.model.actuator_forcerange)
        with pytest.raises(ValueError, match="fresh"):
            configure(env, shifted)
        again = env.reset(270002)
        assert mw.fingerprint(env, again) == before
        assert env.control == "hardware"


def test_development_records():
    rows = read(mw.REVISION / "mw-development.jsonl")
    assert len(rows) == 1200
    summaries = []
    for split in ("train", "validation"):
        base = read(mw.DATA / f"mw-{split}.jsonl")
        starts = {(r["task"], r["seed"]): r["initial_sha256"] for r in base}
        group = [r for r in rows if r["split"] == split]
        assert all(
            r["policy"] == "upstream" and r["profile"] == "cushioned" for r in group
        )
        summaries.append(mw.evaluate(group, split, starts))
    assert sum(s["ever"] for s in summaries) == 964
    assert sum(s["final"] for s in summaries) == 863
    assert all(
        not s["warning_episodes"] and not s["over_5mm"] and not s["over_500N"]
        for s in summaries
    )
