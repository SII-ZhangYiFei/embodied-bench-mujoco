"""LIBERO force guard, including a mesh-free 7-DOF controller fixture."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from emb import CACHE
from emb.libero_force import ContactGuard


def fixture():
    joint = '<body><joint type="hinge"/><inertial pos="0 0 0" mass=".1" diaginertia=".01 .01 .01"/>'
    m = mj.MjModel.from_xml_string(f"""<mujoco>
      <option timestep=".002" cone="elliptic"/>
      <worldbody>
        <geom type="box" size=".01 .1 .1" pos=".03 0 0"/>
        <body name="robot0_base">
          <joint type="slide" axis="1 0 0"/>
          <geom type="sphere" size=".01" mass=".4"/>
          {joint * 6}{"</body>" * 6}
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
    return e, ctrl


@pytest.mark.parametrize(
    "velocity,braking", [(0.25, True), (-0.25, False), (0.02, False)]
)
def test_brakes_only_on_fast_approach(velocity, braking):
    e, ctrl = fixture()
    m, d = e.model, e.data
    orig = {
        k: getattr(m, k).copy()
        for k in (
            "geom_solref",
            "geom_solimp",
            "geom_friction",
            "geom_gap",
            "body_margin",
            "body_mass",
        )
    }
    guard = ContactGuard(m)
    guard.apply(e)
    d.qvel[0] = velocity
    mj.mj_forward(m, d)
    tau = ctrl.run_controller()
    assert guard.probe.ncon > 0 and d.ncon == 0
    assert e.contact_report["approaches"] == int(braking)
    assert tau[0] < 0 if braking else tau[0] == 0
    np.testing.assert_array_equal(tau[1:], 0.0)
    assert d.qvel[0] == velocity and d.time == 0.0
    guard.restore(m)
    for key, value in orig.items():
        np.testing.assert_array_equal(getattr(m, key), value)


def test_contact_probe_cleanup(monkeypatch):
    e, ctrl = fixture()
    guard = ContactGuard(e.model)
    guard.apply(e)
    mj.mj_forward(e.model, e.data)
    gap = e.model.geom_gap.copy()
    margin = e.model.body_margin.copy()

    def fail(*args):
        raise RuntimeError("probe")

    monkeypatch.setattr(mj, "mj_collision", fail)
    with pytest.raises(RuntimeError, match="probe"):
        ctrl.run_controller()
    np.testing.assert_array_equal(e.model.geom_gap, gap)
    np.testing.assert_array_equal(e.model.body_margin, margin)


@pytest.mark.skipif(
    not (CACHE / "runtime-plus").exists(), reason="optional Plus release"
)
def test_guard_reset_and_reference_limits():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from emb.libero import Libero
import numpy as np

with Libero("plus_goal",507,repair_clearance=True,control='reference') as e:
    e.reset(49)
    assert not e.contact_report
    start=e.data.qpos.copy()
    ref=e.model.geom_solref.copy()
    friction=e.model.geom_friction.copy()
with Libero("plus_goal",507,repair_clearance=True,control='reference',contact_guard=True) as e:
    for _ in range(2):
        e.reset(49)
        np.testing.assert_array_equal(e.data.qpos,start)
        np.testing.assert_array_equal(e.model.geom_friction,friction)
        assert not np.array_equal(e.model.geom_solref,ref)
        assert e.contact_report["approaches"]==0
        c=e.env.robots[0].controller
        assert hasattr(c,"_unlimited_run")
        e.step(e.neutral)
        assert not e.data.warning.number.any()
        assert e.steps==1
""",
        ],
        check=True,
    )


def test_rising_pressure_unloads_then_releases():
    e, ctrl = fixture()
    guard = ContactGuard(e.model)
    guard.apply(e)
    d = e.data
    d.qpos[0] = 0.0101
    mj.mj_forward(e.model, d)
    assert d.ncon == 1
    # A synthetic normal-force input isolates the derivative term at zero speed.
    address = d.contact[0].efc_address
    d.efc_force[address] = 15
    initial = d.qpos.copy()
    assert ctrl.run_controller()[0] < 0
    assert e.contact_report["unloads"] == 1
    np.testing.assert_array_equal(ctrl.run_controller(), 0)
    assert e.contact_report["unloads"] == 1
    d.efc_force[address] = 120
    for _ in range(3):
        assert ctrl.run_controller()[0] < 0
        assert d.efc_force[address] == 120
    assert e.contact_report["brakes"] == 3
    assert e.contact_report["unloads"] == 4
    d.efc_force[address] = 0
    np.testing.assert_array_equal(ctrl.run_controller(), 0)
    np.testing.assert_array_equal(d.qpos, initial)
    np.testing.assert_array_equal(d.qvel, 0)


@pytest.mark.skipif(
    not (
        Path(__file__).resolve().parents[1]
        / "docs/physics/libero-support/firm.jsonl.gz"
    ).is_file(),
    reason="Source-only package excludes external LIBERO historical replay archives",
)
def test_paired_episode_archive():
    import json

    from physics.libero_force_report import ROOT, read, summary

    root = ROOT / "force"
    rows = read([root / "replay.jsonl.gz"])
    report = summary(rows)
    assert report == json.loads((root / "summary.json").read_text())
    totals = report["all"]
    assert totals["baseline"]["final"] == 95
    assert totals["baseline"]["pair_resultant_N"]["episodes_above"] == 196
    assert totals["separate_strict_reset_rejections"] == 81
    assert totals["guarded"]["rejected"] == 7
    assert totals["guarded"]["depth_mm"]["episodes_above"] == 0
    assert totals["both_rejected"] == 2
    assert totals["guarded"]["any_excursion"] == 0
    assert (
        totals["guarded"]["final_without_excursion"] == totals["guarded"]["final"] > 0
    )
    for task in (497, 517):
        episode = rows[("plus_goal", task, 35)]["guarded"]
        assert episode["guard"]["joint_brakes"] > 0


@pytest.mark.parametrize("side", [-1, 1])
def test_joint_stop_brakes_outward_motion_only(side):
    e, ctrl = fixture()
    m, d = e.model, e.data
    m.jnt_limited[0] = 1
    m.jnt_range[0] = (-0.2, 0.2)
    ContactGuard(m).apply(e)
    d.qpos[0] = side * 0.18
    d.qvel[0] = side * 0.3
    mj.mj_forward(m, d)
    assert d.ncon == 0
    assert ctrl.run_controller()[0] == pytest.approx(-side * 15.6)
    assert e.contact_report["joint_brakes"] == 1
    assert d.qvel[0] == side * 0.3 and d.qpos[0] == side * 0.18
    d.qvel[0] *= -1
    mj.mj_forward(m, d)
    np.testing.assert_array_equal(ctrl.run_controller(), 0.0)
    assert e.contact_report["joint_brakes"] == 1
