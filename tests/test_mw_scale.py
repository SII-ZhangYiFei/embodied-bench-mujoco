"""Isolate model edits and verify all Meta-World scale snapshots."""

import importlib.util
import json

import numpy as np
import pytest

from emb import mw_panel as mw
from emb.metaworld_cushion import configure_fixture
from emb.metaworld_setup import RUNTIME
from emb.metaworld_support import configure
from emb.scorecard import read
from physics.mw_scale import trial
from physics.mw_scale_report import report

installed = pytest.mark.skipif(
    not (RUNTIME / "metaworld").is_dir() or not importlib.util.find_spec("gymnasium"),
    reason="Optional Meta-World installation",
)


def test_reports():
    random20 = read(mw.SCALE / "mw-random20.jsonl")
    other = read(mw.SCALE / "mw-replay.jsonl")
    summary = report(random20, other)
    assert len(random20) == 3000 and len(other) == 2656
    assert summary == json.loads((mw.SCALE / "mw-results.json").read_text())
    for profile in ("original", "fixture", "tabletop"):
        part = [r for r in random20 if r["profile"] == profile]
        assert len({r["initial_sha256"] for r in part}) == 980
        stats = mw.evaluate(part, "random20", *mw.references("random20", profile))
        for field in ("n", "ever", "final", "screened_ever", "over_5mm", "over_500N"):
            assert stats[field] == summary["random20"][profile][field]
    for split in ("train", "validation", "test", "transfer"):
        part = [r for r in other if r["profile"] == "tabletop" and r["split"] == split]
        stats = mw.evaluate(part, split, *mw.references(split, "tabletop"))
        assert stats["over_5mm"] == stats["over_500N"] == 0
    with pytest.raises(ValueError, match="roster"):
        report(random20, other[:-1] + [other[0]])
    with pytest.raises(ValueError, match="initial state"):
        report(random20, [{**other[0], "initial_sha256": "0" * 64}, *other[1:]])
    with pytest.raises(ValueError, match="Unrelated task"):
        report(random20, [{**other[0], "action_sha256": "0" * 64}, *other[1:]])


def test_incident():
    history = read(mw.REVISION / "mw-fixture.jsonl")
    results = read(mw.SCALE / "mw-replay.jsonl")
    incident = json.loads((mw.SCALE / "mw-impact.json").read_text())
    assert [(r["profile"], r["divisor"]) for r in incident] == [
        ("fixture", n) for n in (1, 2, 3)
    ] + [(s, 1) for s in ("tabletop", "wood", "support")]
    for r in incident:
        audit = r["audit"]
        assert audit["samples"] == 2500 * r["divisor"] and audit["dt_s"] * audit[
            "samples"
        ] == pytest.approx(6.25)
        if r["divisor"] != 1:
            assert audit["peaks"]["depth_mm"]["value"] > 5
            continue
        (expected,) = [
            x
            for x in [*history, *results]
            if (x["task"], x["seed"], x["profile"])
            == ("pick-place-v3", 930102, r["profile"])
        ]
        for field in ("first", "final", "rollout_sha256"):
            assert r[field] == expected[field]
        assert audit["peaks"] == expected["peaks"]
        assert audit["samples_above"] == expected["samples_above"]
    a, b, c = incident[0], incident[3], incident[4]
    assert a["mass_kg"] == b["mass_kg"] == 0.75
    assert a["inertia_kg_m2"] == b["inertia_kg_m2"]
    assert a["landing"]["vz_before_m_s"] == pytest.approx(-1.863, abs=0.002)
    assert a["landing"]["sample"] == 2465
    assert a["audit"]["samples_above"]["depth_mm"] == 3
    assert b["audit"]["samples_above"]["depth_mm"] == 0 and not b["final"]
    assert c["mass_kg"] == pytest.approx(700 * np.pi * 0.02**2 * 0.04)
    assert c["inertia_kg_m2"][2] == pytest.approx(c["mass_kg"] * 0.02**2 / 2)


@installed
@pytest.mark.parametrize(
    "task,profile",
    [
        ("pick-place-v3", "tabletop"),
        ("pick-place-v3", "wood"),
        ("pick-place-v3", "support"),
        ("coffee-button-v3", "support"),
    ],
)
def test_isolation(task, profile):
    fields = (
        "body_mass",
        "body_inertia",
        "geom_solref",
        "geom_solimp",
        "geom_friction",
        "geom_contype",
        "geom_conaffinity",
        "geom_size",
        "actuator_forcerange",
        "eq_data",
        "eq_solref",
        "jnt_range",
    )
    with mw.make(task, hardware_control=True) as e:
        obs = configure_fixture(e, e.reset(930102))
        before = mw.fingerprint(e, obs)
        settings = e.changes[0].copy()
        state = {k: getattr(e.model, k).copy() for k in fields}
        obs = configure(e, e.reset(930102), profile)
        assert mw.fingerprint(e, obs) == before
        assert all(e.changes[0][k] == v for k, v in settings.items())
        m = e.model
        assert m.opt.timestep == 0.0025 and e.env.frame_skip == 5
        assert m.opt.impratio == (
            10 if task == "pick-place-v3" and profile == "support" else 1
        )
        if profile == "wood":
            obj = m.body("obj").id
            M = 700 * np.pi * 0.02**2 * 0.04
            state["body_mass"][obj] = M
            state["body_inertia"][obj] = (
                np.array([(3 * 0.02**2 + 0.04**2) / 12] * 2 + [0.02**2 / 2]) * M
            )
        elif profile == "tabletop":
            i = e.changes[0]["table_geom"]
            assert m.geom_bodyid[i] == m.body("tablelink").id
            state["geom_solref"][i, 0] = 0.005
        elif task == "coffee-button-v3":
            ii = e.changes[0]["button_geoms"]
            assert all(m.geom_bodyid[i] == m.body("cmbutton").id for i in ii)
            state["geom_solref"][ii, 0] = 0.010
        for k in fields:
            np.testing.assert_allclose(getattr(m, k), state[k], rtol=1e-14, atol=0)


@installed
@pytest.mark.parametrize(
    "task,seed,profile",
    [
        ("pick-place-v3", 930102, "tabletop"),
        ("pick-place-v3", 930102, "wood"),
        ("pick-place-v3", 930102, "support"),
        ("coffee-button-v3", 151005, "support"),
    ],
)
def test_replay(task, seed, profile):
    (saved,) = [
        r
        for r in read(mw.SCALE / "mw-replay.jsonl")
        if (r["task"], r["seed"], r["profile"]) == (task, seed, profile)
    ]
    assert trial((task, seed, "upstream", "state", saved["split"], profile)) == saved
