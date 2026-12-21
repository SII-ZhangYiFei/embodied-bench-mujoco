"""Pair the opt-in fixture model against the archived cushioned observations."""

import importlib.util

import numpy as np
import pytest

from emb import mw_panel as mw
from emb.metaworld_cushion import FIXTURE_TASKS, configure, configure_fixture
from emb.metaworld_setup import RUNTIME
from emb.scorecard import read
from physics.mw_fixture import jobs, run

requires_mw = pytest.mark.skipif(
    not (RUNTIME / "metaworld").is_dir() or not importlib.util.find_spec("gymnasium"),
    reason="Optional Meta-World installation",
)


def rows():
    return read(mw.REVISION / "mw-fixture.jsonl")


def test_fixture_evidence():
    saved = rows()
    fields = ("task", "seed", "policy", "track", "split", "profile")
    assert [tuple(r[k] for k in fields) for r in saved] == list(jobs())

    def key(r):
        return r["task"], r["seed"]

    baseline = {
        key(r): r
        for group in ("development", "cushioned", "transfer")
        for r in read(mw.REVISION / f"mw-{group}.jsonl")
        if r["profile"] == "cushioned"
    }
    assert len(baseline) == 1600
    for r in saved:
        assert r["samples"] == 2500 and r["steps"] == 500 and not r["warnings"]
        assert np.isfinite([r["pair_N"], r["point_N"], r["depth_mm"]]).all()
        if "peaks" in r:
            peak = r["peaks"]
            assert r["pair_N"] == peak.get("pair_resultant_N", {}).get("value", 0)
            assert r["point_N"] == peak.get("point_normal_N", {}).get("value", 0)
            assert r["depth_mm"] == max(
                r["entry"].get("depth_mm", 0),
                peak.get("depth_mm", {}).get("value", 0),
            )
        if r["profile"] == "cushioned":
            assert key(r) not in baseline
            baseline[key(r)] = r
            continue
        old = baseline.pop(key(r))
        assert r["initial_sha256"] == old["initial_sha256"]
        assert r["rollout_sha256"] == old["rollout_sha256"]
        if r["task"] not in FIXTURE_TASKS:
            for k in (
                "first",
                "ever",
                "final",
                "action_sha256",
                "pair_N",
                "point_N",
                "depth_mm",
            ):
                assert r[k] == old[k]
    assert not baseline
    for split, expected in (("stress", (60, 55, 0, 0)), ("fresh", (155, 140, 0, 1))):
        new = [r for r in saved if r["split"] == split and r["profile"] == "fixture"]
        assert (
            sum(r["ever"] for r in new),
            sum(r["final"] for r in new),
            sum(max(r["point_N"], r["pair_N"]) > 500 for r in new),
            sum(r["depth_mm"] > 5 for r in new),
        ) == expected
    for split in ("train", "validation", "test", "transfer"):
        group = [r for r in saved if r["split"] == split]
        report = mw.evaluate(group, split, *mw.references(split, "fixture"))
        assert report["over_5mm"] == report["over_500N"] == 0


@requires_mw
@pytest.mark.parametrize(
    "task,seed", [("drawer-open-v3", 713501), ("shelf-place-v3", 713508)]
)
def test_fixture_pressure_cases(task, seed):
    records = {
        r["profile"]: r for r in rows() if (r["task"], r["seed"]) == (task, seed)
    }
    for name, expected in records.items():
        actual = run((task, seed, "upstream", "state", "stress", name))
        assert actual == expected
    old, new = records["cushioned"], records["fixture"]
    assert old["pair_N"] > 500 and old["samples_above"]["pair_resultant_N"] == 1
    assert max(new["pair_N"], new["point_N"]) <= 500 and new["depth_mm"] <= 5
    assert old["ever"] == new["ever"]


@requires_mw
@pytest.mark.parametrize("task", FIXTURE_TASKS)
def test_fixture_isolation(task):
    with mw.make(task, hardware_control=True) as env:
        snap = configure(env, env.reset(713501))
        before = mw.fingerprint(env, snap)
        settings = env.changes[0].copy()
        m = env.model
        fields = (
            "geom_solref",
            "geom_solimp",
            "geom_contype",
            "geom_conaffinity",
            "geom_friction",
            "actuator_forcerange",
        )
        initial = {name: getattr(m, name).copy() for name in fields}
        after = configure_fixture(env, env.reset(713501))
        assert mw.fingerprint(env, after) == before
        assert all(env.changes[0][k] == v for k, v in settings.items())
        m = env.model
        ids = env.changes[0]["fixture_geoms"]
        for i in ids:
            body = m.geom_bodyid[i]
            assert (
                m.body(body).name == "drawer_link"
                or m.body(m.body_rootid[body]).name == "shelf"
            )
        initial["geom_solref"][ids, 0] = np.maximum(
            initial["geom_solref"][ids, 0], 0.008
        )
        initial["geom_solimp"][ids, :3] = [0.80, 0.975, 0.0015]
        for name in fields:
            np.testing.assert_array_equal(getattr(m, name), initial[name])
