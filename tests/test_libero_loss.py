"""Check the diagnostic classifier and the paired loss archive when available."""

import json

import numpy as np
import pytest

from physics.libero_force_report import ROOT, read
from physics.libero_loss import divergence
from physics.libero_loss_report import light_summary, summarize, symptom


def test_pose_divergence():
    x = np.array([[0.0, 0.0, 0.0], [0.003, 0.004, 0], [0.006, 0.008, 0]])
    obs = divergence(x, np.zeros_like(x))
    assert obs["first_5mm"] == 2
    assert obs["peak_mm"] == obs["final_mm"] == pytest.approx(10)
    assert divergence(x, x)["first_5mm"] is None
    assert divergence([], []) is None


def test_symptom_priority_and_boundary():
    guard = {"first": 15, "failed": ["on:a:b"], "max_rise_mm": 5}
    row = {"baseline": {"max_rise_mm": 100}, "guarded": guard}
    assert symptom(row) == "transient_success"
    guard["first"] = None
    assert symptom(row) == "reduced_lift"
    guard["max_rise_mm"] = 50
    assert symptom(row) == "unmet_placement"
    row["baseline"]["max_rise_mm"] = 12
    assert symptom(row) == "planar_transfer"
    guard["failed"].append("close:c")
    assert symptom(row) == "drawer_predicate"


@pytest.mark.skipif(
    not (ROOT / "force/replay.jsonl.gz").exists(),
    reason="Optional archived transfer study",
)
def test_loss_archive():
    rows = read([ROOT / "loss/loss.jsonl.gz"])
    paired = read([ROOT / "force/replay.jsonl.gz"])
    report = summarize(rows, paired)
    assert report == json.loads((ROOT / "loss/summary.json").read_text())
    assert report["isolated_success_contact_control"] == {"00": 14, "10": 20, "11": 5}
    assert report["outcomes"]["contact_only"]["final_without_excursion"] == 20
    assert all(symptom(r) == r["symptom"] for r in rows.values())
    victim = next(iter(rows))
    row = rows.pop(victim)
    with pytest.raises(ValueError, match="Expected all"):
        summarize(rows, paired)
    row["control_only"]["start"] = "different"
    rows[victim] = row
    with pytest.raises(ValueError, match="mismatched"):
        summarize(rows, paired)


@pytest.mark.parametrize(
    "hand,is_free,angle,speed,load,light,relax,brake",
    [
        ("leftfinger", True, 0, 0.24, 0, False, False, True),
        ("leftfinger", True, 0, 0.24, 0, True, True, False),
        ("finger_joint2_tip", True, 0, 0.24, 0, True, True, False),
        ("leftfinger", True, 0, 0.52, 0, True, True, True),
        ("right_gripper", True, 0, 0.24, 0, True, False, True),
        ("rightfinger", False, 0, 0.24, 0, True, False, True),
        ("rightfinger", True, 29, 0.24, 0, True, True, False),
        ("rightfinger", True, 31, 0.24, 0, True, False, True),
        ("rightfinger", True, -31, 0.24, 0, True, False, True),
        ("rightfinger", True, 90, 0.24, 0, True, False, True),
        ("leftfinger", True, 0, 0.24, 1.0, True, True, False),
        ("leftfinger", True, 0, 0.24, 2.5, True, False, True),
        ("leftfinger", True, 0, 0.24, 3.0, True, False, True),
    ],
)
def test_light_grasp_scope(hand, is_free, angle, speed, load, light, relax, brake):
    from types import SimpleNamespace

    import mujoco as mj

    from emb.libero_force import ContactGuard

    alpha = np.deg2rad(angle)
    direction = np.array([np.cos(alpha), 0, -np.sin(alpha)])
    axis = " ".join(map(str, direction))
    pos = " ".join(map(str, direction * (0.019 if load else 0.022)))
    joint = '<body><joint type="hinge"/><inertial pos="0 0 0" mass=".1" diaginertia=".01 .01 .01"/>'
    m = mj.MjModel.from_xml_string(f"""<mujoco>
      <option timestep=".002" cone="elliptic"/>
      <worldbody>
        <body name="robot0_base">
          <joint type="slide" axis="{axis}"/>
          <body name="gripper0_{hand}">
            <geom type="sphere" size=".01" mass=".4"/>
          </body>
          {joint * 6}{"</body>" * 6}
        </body>
        <body name="prop" pos="{pos}">
          {"<freejoint/>" if is_free else ""}
          <geom type="sphere" size=".01" mass=".05"/>
        </body>
      </worldbody>
    </mujoco>""")
    d = mj.MjData(m)
    ctrl = SimpleNamespace(
        run_controller=lambda: np.zeros(7), torque_compensation=np.zeros(7)
    )
    e = SimpleNamespace(
        model=m,
        data=d,
        compliance=[],
        env=SimpleNamespace(robots=[SimpleNamespace(controller=ctrl)]),
    )
    protector = ContactGuard(m, light_grasp=light)
    protector.apply(e)
    d.qvel[0] = speed
    mj.mj_forward(m, d)
    if load:
        assert d.ncon == 1
        d.efc_force[d.contact[0].efc_address] = load
    qpos = d.qpos.copy()
    velocity = d.qvel.copy()
    if not load:
        # An open or neutral command keeps the nominal speed bound.
        opened = ctrl.run_controller()
        assert not e.contact_report.get("light_grasp_relaxations")
        assert bool(opened[0] < 0)
    protector.close_command = True
    tau = ctrl.run_controller()
    assert bool(e.contact_report.get("light_grasp_relaxations", 0)) == relax
    assert bool(tau[0] < 0) == brake
    np.testing.assert_array_equal(qpos, d.qpos)
    np.testing.assert_array_equal(velocity, d.qvel)
    assert d.ncon == int(bool(load))
    if load:
        # First cycle uses the rising force forecast. The steady state
        # remains blocked only at 3 N and above.
        e.contact_report["light_grasp_relaxations"] = 0
        ctrl.run_controller()
        assert bool(e.contact_report["light_grasp_relaxations"]) == (load < 3)


@pytest.mark.skipif(
    not (ROOT / "force/replay.jsonl.gz").exists(),
    reason="Optional archived transfer study",
)
@pytest.mark.parametrize("scope", ["ungated", "close"])
def test_light_grasp_archive(scope):
    rows = read([ROOT / f"loss/{scope}.jsonl.gz"])
    paired = read([ROOT / "force/replay.jsonl.gz"])
    report = light_summary(rows, paired)
    assert report == json.loads((ROOT / f"loss/{scope}.json").read_text())
    assert report["all"]["episodes"] == 668
    assert report["all"]["unique_actions"] == 401
    assert report["all"]["scope"] == scope
    final, gains, losses = (89, 10, 1) if scope == "close" else (83, 11, 8)
    assert report["all"]["light_grasp"]["final"] == final
    assert report["all"]["gained_vs_guard"] == gains
    assert report["all"]["lost_vs_guard"] == losses
    assert report["all"]["light_grasp"]["samples"] == 2_679_125
    assert report["all"]["light_grasp"]["rejected"] == 7
    assert report["all"]["runtime_rejection_changed"] == 0
    assert report["all"]["light_grasp"]["any_excursion"] == 0
    for group in report.values():
        events = group["changed_vs_guard"]
        assert (
            sum(group["final_transition_baseline_guard_light"].values())
            == group["episodes"]
        )
        assert len(events) == group["gained_vs_guard"] + group["lost_vs_guard"]
        assert group["light_grasp"]["final"] == (
            group["guarded"]["final"]
            + group["gained_vs_guard"]
            - group["lost_vs_guard"]
        )
        for event in events:
            k = tuple(event["key"])
            assert event["guarded"] == paired[k]["guarded"]["final"]
            assert event["light_grasp"] == rows[k]["light_grasp"]["final"]
            assert event["guarded"] != event["light_grasp"]
    first = next(iter(rows.values()))
    first["scope"] = "ungated" if scope == "close" else "close"
    with pytest.raises(ValueError, match="Mixed"):
        light_summary(rows, paired)
    first["scope"] = scope
    victim = next(
        k
        for k, r in rows.items()
        if not r["light_grasp"]["guard"]["light_grasp_relaxations"]
    )
    row = rows.pop(victim)
    with pytest.raises(ValueError, match="Incomplete"):
        light_summary(rows, paired)
    rows[victim] = row
    row["light_grasp"]["first"] = -1
    with pytest.raises(ValueError, match="divergence"):
        light_summary(rows, paired)


def test_light_grasp_enables_guard():
    import subprocess
    import sys

    from emb import CACHE

    if not (CACHE / "runtime-pro").exists():
        pytest.skip("optional PRO release")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from emb.libero import Libero

with Libero("pro_spatial_03", 0, repair_clearance=True, light_grasp=True) as e:
    assert e.guard_runtime_move
    for _ in range(2):
        e.reset(2)
        assert e.contact_report["changed"] > 0
        assert e.contact_report["light_grasp_relaxations"] == 0
        assert e.contact_report["approaches"] == 0
        action = e.neutral.copy()
        assert not e._guard.close_command
        action[-1] = 1
        e.step(action)
        assert e._guard.close_command
        action[-1] = -1
        e.step(action)
        assert not e._guard.close_command
        assert not e.data.warning.number.any()
""",
        ],
        check=True,
    )


@pytest.mark.skipif(
    not (ROOT / "force/replay.jsonl.gz").exists(),
    reason="Optional archived transfer study",
)
def test_component_archive():
    rows = read([ROOT / "loss/components.jsonl.gz"])
    paired = read([ROOT / "force/replay.jsonl.gz"])
    report = summarize(rows, paired, components=True)
    assert report == json.loads((ROOT / "loss/components.json").read_text())
    assert all(x["samples"] == 117675 for x in report["outcomes"].values())
    assert report["none_restored"] == 17
    assert report["outcomes"]["without_approach"]["final"] == 19
    assert report["outcomes"]["without_pressure"]["final"] == 9
    assert report["outcomes"]["without_joint"]["final"] == 0
    row = next(iter(rows.values()))
    row["without_approach"]["guard"]["approaches"] = 1
    with pytest.raises(ValueError, match="Unexpected intervention"):
        summarize(rows, paired, components=True)
