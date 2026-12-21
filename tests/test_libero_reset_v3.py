"""Protect the audit trail, including the upstream failures v3 cannot resolve."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from emb import CACHE
from emb.libero import Libero
from emb.libero_reset import supporting
from physics.libero_reset_v3 import summarize

ROOT = Path(__file__).resolve().parents[1]


def read(stem):
    path = ROOT / "docs/physics" / f"{stem}.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    indexed = {(r["suite"], r["task"]): r for r in rows}
    assert len(rows) == len(indexed)
    return indexed


@pytest.mark.parametrize("gap, ok", [(0.0005, True), (0.002, True), (0.0022, False)])
def test_support_has_a_distance_cap_and_a_specific_parent(gap, ok):
    m = mj.MjModel.from_xml_string("""
    <mujoco><worldbody><body name="robot0_base"/>
    <body name="support"><geom type="box" size=".2 .2 .01"/></body>
    <body name="box"><freejoint/><geom type="box" size=".02 .02 .01"/></body>
    </worldbody></mujoco>""")
    d = mj.MjData(m)
    d.qpos[2] = 0.02 + gap
    mj.mj_forward(m, d)
    e = SimpleNamespace(model=m, data=d)
    before = d.qpos.copy()
    b = m.body("box").id
    parent = m.body("support").id
    hit = supporting(e, b, parent)
    assert hit["ok"] is ok
    if ok:
        assert (
            hit["body"] == "support"
            and gap * 1000 <= hit["gap_mm"] <= gap * 1000 + 0.00001
        )
    assert not supporting(e, b, m.body("robot0_base").id)["ok"]
    assert supporting(e, parent) == {"kind": "fixed", "ok": True}
    np.testing.assert_array_equal(before, d.qpos)
    assert not d.ncon and d.time == 0


def test_separate_profile_and_complete_denominator():
    with pytest.raises(ValueError, match="benchmark"):
        Libero("libero_goal", 2, reset_v3=True)
    with pytest.raises(ValueError, match="stack"):
        Libero("libero_goal", 2, benchmark=True, reset_v3=True, contact_guard=True)
    records = {i: ["a", "" if i else "rejected", []] for i in range(50)}
    summary = summarize("synthetic", 0, records)
    assert summary["requested"] == 50 and summary["accepted"] == 49
    assert summary["unique_accepted"] == 1 and summary["rejected"] == {"0": "rejected"}
    del records[1]
    with pytest.raises(ValueError, match="episode"):
        summarize("synthetic", 0, records)


@pytest.mark.parametrize(
    "family,suite,task",
    [
        ("runtime", "libero_90", 35),
        ("runtime-pro", "pro_spatial_env", 3),
        ("runtime-pro", "pro_goal_05", 0),
    ],
)
def test_live_repeatability(family, suite, task):
    if not (CACHE / family / "libero").is_dir():
        pytest.skip("Optional LIBERO runtime")
    code = f"""
from emb.libero import Libero
from physics.libero_demo import pose_hash
with Libero({suite!r},{task},benchmark=True,reset_v3=True) as e:
    stamps=[]
    for episode in (0,1,0):
        e.reset(episode)
        meta=e.clearance["strict"]
        assert not meta["initial_failed"] and not meta["reasons"]
        assert meta["goal_failed_before"] == meta["goal_failed_after"]
        assert meta["depth_mm"] <=5 and not e.env.check_success()
        before=pose_hash(e)
        e.step(e.neutral)
        stamps.append((before,pose_hash(e)))
    assert stamps[0]==stamps[2]
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_first_panel_keeps_prior_poses_and_literal_disagreements():
    prior = {
        key: r
        for key, r in read("revision/libero-resets").items()
        if key[0].startswith(("libero_", "pro_"))
    }
    first = read("scale/reset-first")
    assert len(prior) == 178 and set(prior) == set(first)
    assert sum(bool(r["support_v2"]["rejected"]) for r in prior.values()) == 7
    assert (
        sum(bool(r["result"]["literal_initial_failed"]) for r in first.values()) == 30
    )
    for k, r in first.items():
        x = r["result"]
        old = prior[k]["support_v2"]
        assert x["failed_goal"] == prior[k]["original"]["failed_goal"]
        assert set(x["literal_initial_failed"]) <= set(old["literal_initial_failed"])
        if not old["rejected"]:
            assert x["initial_sha256"] == old["initial_sha256"]
        assert not x["site_frame_mm"]
        facts = x["v3"]["evidence"]
        assert set(x["literal_initial_failed"]) == set(facts)
        for atom, evidence in facts.items():
            assert evidence["ok"]
            kind = evidence["kind"]
            assert kind in {"pinned_visual", "fixed", "top_site", "first_contact"}
            if kind in {"first_contact", "top_site"}:
                assert 0 <= evidence["gap_mm"] <= 2.1
            if kind == "top_site":
                assert atom == "on:white_bowl_1:microwave_1_top_side"
                assert evidence["body"] == "microwave_1_main"
            if kind == "pinned_visual":
                assert k[0].endswith("_05")


def test_neutral_actions_and_generated_fixture_placements():
    first = read("scale/reset-first")
    generated = read("scale/reset-env")
    assert len(generated) == 40 and all(k[0].endswith("_env") for k in generated)
    assert {k for k, r in generated.items() if r["result"]["site_frame_mm"]} == {
        ("pro_spatial_env", i) for i in (3, 4, 6, 7, 9)
    }
    assert len(first.keys() & generated.keys()) == 4
    for k in first.keys() & generated.keys():
        assert first[k] == generated[k]
    for row in (first | generated).values():
        x = row["result"]
        assert row["episode"] == 0 and not x["rejected"] and not x["failed_initial_v3"]
        assert x["failed_goal"] and not x["initial_success"]
        assert x["samples"] == 250 and not x["passive"] and not x["warnings"]
        assert x["peak_depth_mm"] <= 5 and x["pair_N"] <= 500


def test_layout_coverage_and_all_rejections_count():
    before = read("scale/reset-v2")
    after = read("scale/reset-v3")
    first = read("scale/reset-first")
    env = read("scale/reset-env")
    assert set(before) == set(first)
    assert len(after) == 610 and set(after) >= set(first) | set(env)
    assert sum(k[0].startswith("libero_") for k in after) == 130
    assert sum(k[0].startswith("pro_") for k in after) == 480
    for k, r in (first | env).items():
        assert after[k]["episode_zero_sha256"] == r["result"]["initial_sha256"]
    for group in (before, after):
        for r in group.values():
            assert r["requested"] == 50 == r["accepted"] + len(r["rejected"])
            assert 0 <= r["unique_accepted"] <= r["accepted"]
            assert len(r["records_sha256"]) == len(r["episode_zero_sha256"]) == 64
            for episode, reason in r["rejected"].items():
                assert 0 <= int(episode) < 50 and reason.startswith(
                    f"Episode {episode}: "
                )
            assert set(r["literal_failed_episodes"]) <= set(range(50))
    assert sum(len(r["rejected"]) for r in before.values()) == 452
    assert sum(len(after[k]["rejected"]) for k in before) == 1
    assert sum(len(r["rejected"]) for r in after.values()) == 489
    assert sum(not r["accepted"] for r in after.values()) == 9
    assert all(not after[k]["rejected"] for k in env)
    for k, r in before.items():
        assert set(after[k]["rejected"]) <= set(r["rejected"])


def test_counterfactuals_do_not_replace_configured_failures():
    comparisons = read("scale/reset-offset")
    reruns = read("scale/reset-recheck")
    after = read("scale/reset-v3")
    before = read("scale/reset-v2")
    assert len(comparisons) == 40
    assert set(comparisons) == {k for k in after if k[0].endswith("_07")}
    assert set(reruns) == {
        k for k, r in after.items() if k[0].startswith("pro_") and r["rejected"]
    }
    for k, r in reruns.items():
        if k in before:
            assert before[k] == r
    for k, r in comparisons.items():
        assert r["xy_mm"] == [170, -60] and r["yaw_rad"] == pytest.approx(np.pi / 4)
        assert r["v3_sha256"] == after[k]["records_sha256"]
        assert r["v3_sha256"] != r["zero_v3_sha256"]
        assert set(r["v3_rejected"]) == set(after[k]["rejected"])
        assert not r["zero_v3_rejected"]
        if k in reruns:
            assert set(r["v2_rejected"]) == set(reruns[k]["rejected"])
        assert all(0 <= i < 50 for i in r["zero_goal_diff_episodes"])
    assert sum(len(r["v2_rejected"]) for r in comparisons.values()) == 523
    assert sum(len(r["v3_rejected"]) for r in comparisons.values()) == 460
    assert [
        (k, ep) for k, r in comparisons.items() for ep in r["zero_goal_diff_episodes"]
    ] == [(("pro_goal_07", 8), 1)]
    assert (
        sum(len(r["zero_v3_literal_failed_episodes"]) for r in comparisons.values())
        == 500
    )
    assert (
        sum(
            len(set(r["v3_rejected"]) - set(r["v2_rejected"]))
            for r in comparisons.values()
        )
        == 8
    )


def test_new_refusals_have_same_pose_but_missing_support():
    after = read("scale/reset-v3")
    prior = read("scale/reset-recheck")
    expected = {
        (k, ep)
        for k, r in prior.items()
        for ep in set(after[k]["rejected"]) - set(r["rejected"])
    }
    log = ROOT / "docs/physics/scale/reset-refusals.jsonl"
    rows = list(map(json.loads, log.read_text().splitlines()))
    assert len(rows) == len(expected) == 8
    for r in rows:
        k = (r["suite"], r["task"])
        ep = str(r["episode"])
        expected.remove((k, ep))
        old = r["support_v2"]
        new = r["reset_v3"]
        assert new["pose"] == old["pose"]
        assert new["literal"] == old["literal"] == new["failed"]
        assert not old["refused"] and not old["failed"]
        assert new["refused"] == after[k]["rejected"][ep]
        assert not r["sampling_failed_before_exceptions"]
        for atom in new["failed"]:
            assert r["evidence"][atom] == {
                "kind": "first_contact",
                "ok": False,
                "translated": True,
            }
