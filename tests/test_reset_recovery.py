"""The recovery study keeps every refusal and never changes an XY coordinate."""

import json
from collections import Counter

import mujoco as mj
import numpy as np
import pytest

from physics.libero_reset_recovery import (
    PANEL,
    free_z,
    place,
    rejected,
    supported,
    verdict,
)


def scene(robot_support=False):
    support = "robot0_base" if robot_support else "table"
    other = "table" if robot_support else "robot0_base"
    m = mj.MjModel.from_xml_string(f"""
        <mujoco><worldbody>
        <body name="{other}"/>
        <body name="{support}"><geom type="box" size=".2 .2 .01"/></body>
        <body name="bowl" pos=".001 0 .018"><freejoint/><geom type="box" size=".02 .02 .01"/></body>
        <body name="plate" pos="0 0 .018"><freejoint/><geom type="box" size=".04 .04 .01"/></body>
        </worldbody></mujoco>
    """)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    return m, d


@pytest.mark.parametrize("robot", [True, False])
def test_stack_contact_cannot_use_robot(robot):
    m, d = scene(robot)
    free = free_z(m)
    old = d.qpos.copy()
    assert place(m, d, free) is None
    np.testing.assert_array_equal(
        np.delete(d.qpos, list(free.values())), np.delete(old, list(free.values()))
    )
    assert d.qpos[free[m.body("plate").id]] == pytest.approx(0.02, abs=1e-8)
    assert d.qpos[free[m.body("bowl").id]] == pytest.approx(0.04, abs=2e-8)
    assert supported(m, d, free) == (["bowl", "plate"] if robot else [])
    assert d.time == 0


def test_out_of_range_search_rolls_back_every_body():
    m, d = scene()
    free = free_z(m)
    d.qpos[free[m.body("bowl").id]] = 1
    mj.mj_forward(m, d)
    before = d.qpos.copy()
    assert place(m, d, free) == "bowl"
    np.testing.assert_array_equal(before, d.qpos)


def test_report_accounts_for_the_frozen_refusals():
    rows = list(
        map(json.loads, PANEL.with_name("recovery.jsonl").read_text().splitlines())
    )
    expected = list(rejected())
    assert len(rows) == len(expected) == 20
    assert sum(len(eps) for _, _, eps in expected) == 489
    counts = Counter()
    for group, (suite, index, episodes) in zip(rows, expected, strict=True):
        assert (suite, index, episodes) == (
            group["suite"],
            group["task"],
            group["episodes"],
        )
        reasons = group["verdict"]
        assert sorted(i for eps in reasons.values() for i in eps) == episodes
        assert group["samples"] == 250 * len(group["neutral"])
        assert not group["neutral_goal_changed"] and not group["warnings"]
        counts.update({k: len(ids) for k, ids in reasons.items()})
        for x in group["details"]:
            assert verdict(x) == "unstable"
            for alt in x["alternatives"]:
                assert alt["source"] == x["source"] and verdict(alt) == "unstable"
    assert counts == {
        "no_bracket": 178,
        "goal": 1,
        "unsupported": 26,
        "unstable": 254,
        "placement": 30,
    }
    assert sum(len(r["outside_xy"]) for r in rows) == 449
    assert sum(len(set(r["support_xy"]) - set(r["outside_xy"])) for r in rows) == 33
    assert sum(len(r["details"]) for r in rows) == 7
    assert sum(len(x["alternatives"]) for r in rows for x in r["details"]) == 11
    assert sum(len(r["above_5mm"]) for r in rows) == 9
    assert all(r["literal_xy"] == r["episodes"] for r in rows)
    assert sum(r["samples"] for r in rows) == 71000


def test_stability_cannot_override_failed_atoms_or_changed_goals():
    motion = {
        "samples": 250,
        "goal_changed": False,
        "unsupported": [],
        "warnings": 0,
        "displacement_mm": 0,
        "angle_deg": 0,
        "peak_mm": 0,
        "pair_N": 0,
        "point_N": 0,
    }
    base = {
        "initial_success": False,
        "goal_changed": False,
        "unsupported": [],
        "outside_xy": [],
        "missing": [],
        "final_missing": [],
        "literal": [],
        "final_literal": [],
        "neutral": motion,
    }
    assert verdict(base) == "passed"
    assert verdict(dict(base, goal_changed=True)) == "goal"
    assert verdict(dict(base, initial_success=True)) == "goal"
    assert verdict(dict(base, unsupported=["bowl"])) == "unsupported"
    for key in ("missing", "outside_xy", "final_missing", "literal", "final_literal"):
        assert verdict({**base, key: ["failed"]}) != "passed"
    for key, value in (
        ("samples", 249),
        ("peak_mm", 5.001),
        ("goal_changed", True),
        ("angle_deg", 5.001),
        ("unsupported", ["bowl"]),
    ):
        assert verdict(dict(base, neutral={**motion, key: value})) == "unstable"
