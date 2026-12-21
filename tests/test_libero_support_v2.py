"""The optional correction must establish real contact without relaxing the judge."""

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
from emb.libero_seat import seat

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "gap,expected", [(0.001, True), (0.004, False), (-0.001, False)]
)
def test_only_small_gaps_are_closed(gap, expected):
    m = mj.MjModel.from_xml_string("""
        <mujoco><worldbody><geom type="plane" size="1 1 0.1"/>
        <body name="box"><freejoint/><geom type="box" size=".02 .03 .01"/></body>
        </worldbody></mujoco>
        """)
    d = mj.MjData(m)
    d.qpos[2] = 0.01 + gap
    mj.mj_forward(m, d)
    q = d.qpos.copy()
    base = SimpleNamespace(
        obj_body_id={"box": 1},
        parsed_problem={"initial_state": [("on", "box", "support")]},
        _eval_predicate=lambda _: d.ncon > 0,
    )
    outer = SimpleNamespace(
        env=base, get_sim_state=lambda: d.qpos, set_init_state=lambda x: x
    )
    e = SimpleNamespace(env=outer, model=m, data=d)
    _, changed = seat(e, {}, None)
    assert bool(changed) == expected
    if expected:
        assert -1e-8 <= min(d.contact.dist) < 0
        assert -1.00001 <= changed["box"] <= -1
    else:
        np.testing.assert_array_equal(q, d.qpos)
    np.testing.assert_array_equal(np.delete(q, 2), np.delete(d.qpos, 2))
    assert d.time == 0


def test_separate_profiles():
    with pytest.raises(ValueError, match="benchmark"):
        Libero("libero_goal", 2, support_v2=True)
    with pytest.raises(ValueError, match="stack"):
        Libero("libero_goal", 2, benchmark=True, support_v2=True, contact_guard=True)


@pytest.mark.skipif(
    not (CACHE / "runtime/libero").is_dir(), reason="Optional LIBERO runtime"
)
def test_camera_task_support_and_repeated_reset():
    code = """
from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected
from physics.libero_demo import pose_hash
import numpy as np

with Libero("libero_spatial",3,benchmark=True,strict_clearance=True) as e:
    try:e.reset(0)
    except ClearanceRejected:pass
    else:raise ValueError("Expected v1 rejection")
for suite,index in [("libero_spatial",3),("libero_object",6)]:
    with Libero(suite,index,benchmark=True,support_v2=True,hardware_control=True) as e:
        stamps=[]
        for ep in (0,1,0):
            e.reset(ep)
            checked=e.clearance["strict"]
            assert not checked["initial_failed"] and checked["depth_mm"]<.001
            assert checked["goal_failed_before"]==checked["goal_failed_after"]
            changes=e.clearance["support_v2"]
            if suite=="libero_spatial":
                assert len(changes["seat_mm"])==2 and changes["table_supports"]==1
            else:
                assert changes["floor_planes"]==1
            start=pose_hash(e)
            e.step(e.neutral)
            stamps.append((start,pose_hash(e)))
        assert stamps[0]==stamps[2]
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_recorded_comparisons():
    d = ROOT / "docs/physics"
    records = list(
        map(json.loads, (d / "revision/libero-support.jsonl").read_text().splitlines())
    )
    sources = list(
        map(json.loads, (d / "protocol/smolvla.jsonl").read_text().splitlines())
    )
    expected = {
        (r["suite"], r["task"], r["episode"], r["hardware"]): r
        for r in sources
        if r["split"] == "test"
    }
    assert len(records) == 216 and len(expected) == 36
    seen = set()
    paired = {}
    for r in records:
        key = r["suite"], r["task"], r["source_episode"], r["hardware"]
        mode = r["mode"]
        ep = r["episode"]
        assert ep - r["source_episode"] in (0, 3)
        assert mode in ("original", "strict", "support_v2")
        assert (key, mode, ep) not in seen
        seen.add((key, mode, ep))
        source = expected[key]
        assert r["actions_sha256"] == source["actions_sha256"]
        if r["rejected"]:
            assert r["reason"] and not r["success"] and mode == "strict"
            continue
        assert r["samples"] == 25 * r["steps"]
        assert r["warnings"] == 0
        k = (*key[:2], ep, mode)
        assert paired.setdefault(k, r["initial_sha256"]) == r["initial_sha256"]
        if mode == "original" and ep < 3:
            assert r["initial_sha256"] == source["initial_sha256"]
            assert r["peak_depth_mm"] == source["peak_depth_mm"]
        if mode == "support_v2":
            assert not r["reset_missing"]
            assert r["entry"].get("depth_mm", 0) <= 5
            if ep < 3:
                assert r["peak_depth_mm"] <= 5
                assert r["pair_N"] <= 500


def test_recorded_guard_tradeoff():
    folder = ROOT / "docs/physics/revision"

    def read(stem):
        return list(
            map(json.loads, (folder / f"libero-{stem}.jsonl").read_text().splitlines())
        )

    def key(row):
        return (row["suite"], row["task"], row["episode"])

    source = {
        key(r): r
        for r in read("support")
        if r["mode"] == "support_v2" and not r["hardware"]
    }
    records = read("guarded")
    assert len(source) == len(records) == 36
    assert {key(r) for r in records} == source.keys()
    for r in records:
        assert r["mode"] == "guarded" and not r["hardware"]
        assert not r["rejected"] and not r["warnings"]
        assert r["peak_depth_mm"] <= 5 and r["pair_N"] <= 500
        for field in ("actions_sha256", "source_episode", "initial_sha256"):
            assert r[field] == source[key(r)][field]
    assert sum(r["success"] for r in records) == 5
    assert sum(r["success"] for r in source.values()) == 21


def test_reset_audit_preserves_goals_and_counts_rejections():
    folder = ROOT / "docs/physics"

    def read(name):
        return list(map(json.loads, (folder / name).read_text().splitlines()))

    def key(row):
        return row["suite"], row["task"]

    reference = {
        key(r): r["start"]
        for r in read("protocol/libero-reset.jsonl")
        if r["benchmark"]
    }
    rows = read("revision/libero-resets.jsonl")
    assert len(rows) == len(reference) == 206
    assert {key(r) for r in rows} == reference.keys()
    refused = set()
    for row in rows:
        assert row["episode"] == 0
        original = row["original"]
        assert original["initial_sha256"] == reference[key(row)]
        candidate = row["support_v2"]
        strict = row["strict"]
        assert set(candidate["failed_initial"]) <= set(original["failed_initial"])
        assert set(candidate["literal_initial_failed"]) <= set(
            strict["literal_initial_failed"]
        )
        if not strict["rejected"]:
            assert not candidate["rejected"]
            assert candidate["initial_sha256"] == strict["initial_sha256"]
        for mode in ("original", "strict", "support_v2"):
            result = row[mode]
            assert result["failed_goal"] == original["failed_goal"]
            assert result["failed_goal"] and not result["initial_success"]
            assert isinstance(result["literal_initial_failed"], list)
            if result["rejected"]:
                assert result["failed_initial"] and "samples" not in result
                if mode == "support_v2":
                    refused.add(key(row))
                continue
            assert result["samples"] == 250 and not result["passive"]
            if mode == "support_v2":
                assert not result["failed_initial"] and not result["warnings"]
                assert result["peak_depth_mm"] <= 5
                assert result["pair_N"] <= 500
    assert len(refused) == 7


def test_posthoc_impedance_pairs():
    folder = ROOT / "docs/physics/revision"

    def read(stem):
        return list(
            map(json.loads, (folder / f"{stem}.jsonl").read_text().splitlines())
        )

    def key(row):
        return row["suite"], row["task"], row["episode"], row["hardware"]

    reference = {key(r): r for r in read("smolvla-support")}
    reference.update(
        {
            key(r): r
            for r in read("libero-support")
            if r["mode"] == "support_v2" and r["episode"] >= 3
        }
    )
    measured = read("libero-impedance")
    assert len(measured) == 144 and len(reference) == 72
    for variant in (False, True):
        group = [r for r in measured if r["progressive"] is variant]
        assert {key(r) for r in group} == reference.keys()
        for r in group:
            original = reference[key(r)]
            assert r["source_episode"] == r["episode"] % 3
            assert r["initial_sha256"] == original["initial_sha256"]
            assert r["actions_sha256"] == original["actions_sha256"]
            assert (
                r["samples"] == r["steps"] * 25
                and 0 <= r["lift_samples"] <= r["samples"]
            )
            if not variant:
                for field in ("steps", "peak_depth_mm", "pair_N"):
                    assert r[field] == original[field]
                assert r["success"] == original.get(
                    "ever_success", original.get("success")
                )
