"""Exercise actual MuJoCo integrations without third-party task assets."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from emb.contact_audit import ContactAudit
from physics.pro_motion import install


class Case:
    def __init__(self, *, fixed=False, obstacle=False, lifted=False):
        joint = "" if fixed else "<freejoint/>"
        wall = '<geom type="box" size=".01 .2 .1" pos=".1 0 .1"/>' if obstacle else ""
        z = 0.1 if lifted else 0.02
        self.model = m = mj.MjModel.from_xml_string(f"""
        <mujoco>
          <worldbody>
            <site pos="1 0 0"/>
            <geom type="plane" size="2 2 .01"/>
            {wall}
            <body name="box_main" pos="0 0 {z}">
              {joint}
              <geom type="box" size=".02 .02 .02" mass=".1"/>
            </body>
          </worldbody>
        </mujoco>""")
        self.data = d = mj.MjData(m)
        if not lifted:
            mj.mj_step(m, d, nstep=100)
        mj.mj_forward(m, d)
        self.fixed = {"box_main": True} if fixed else {}
        self.steps = 0
        self.guard_runtime_move = False
        self.cfg = {
            "runtime_move": {
                "object": ["box"],
                "delta_xy": [".17", ".06"],
                "fallback_step": ["1"],
                "distance_threshold": [".09"],
            }
        }
        self.env = SimpleNamespace(
            sim=SimpleNamespace(step=lambda: mj.mj_step(m, d)),
            robots=[SimpleNamespace(eef_site_id=0)],
        )

    def step(self, action):
        assert "runtime_move" not in self.cfg
        for _ in range(25):
            self.env.sim.step()
        self.steps += 1
        return action


def test_one_instance_only():
    e = Case()
    original = e.cfg
    saved = e.env.sim.step
    motion = install(e)
    with pytest.raises(ValueError):
        install(e)
    assert e.step(19) == 19 and motion.report(False)["status"] == "not_triggered"
    assert e.cfg is original and "runtime_move" in original
    e.step(20)
    r = motion.report(True)
    assert r["status"] == "active" and r["goal_during_motion"]
    assert r["trigger_step"] == 2
    assert 0 < r["travel_mm"] < 20
    assert not e.data.xfrc_applied.any()
    motion.close()
    assert e.env.sim.step is saved
    with pytest.raises(ValueError):
        install(e)


@pytest.mark.parametrize("obstacle", [False, True])
def test_push(obstacle):
    e = Case(obstacle=obstacle)
    audit = ContactAudit(e.model, e.data)
    motion = install(e)
    with audit.observe():
        for _ in range(46):
            e.step(0)
    result = motion.report(False)
    assert audit.samples == 46 * 25
    assert not e.data.warning.number.any()
    assert not e.data.xfrc_applied.any()
    assert 0 < result["peak_push_N"] <= 1.5
    assert audit.peak_depth_mm() < 5
    if obstacle:
        assert result["status"] == "blocked" and result["reason"] == "obstacle"
        assert 20 < result["travel_mm"] < 100
        assert e.data.qpos[0] < 0.09
    else:
        assert result["status"] == "completed"
        assert result["error_mm"] <= 5
        assert np.linalg.norm(e.data.qpos[:2] - [0.17, 0.06]) < 0.005
    motion.close()


@pytest.mark.parametrize(
    "fixed,reason", [(False, "unsupported"), (True, "fixed_fixture")]
)
def test_unavailable(fixed, reason):
    e = Case(fixed=fixed, lifted=not fixed)
    e.cfg["runtime_move"]["distance_threshold"] = ["2"]
    old = e.model.body_pos.copy()
    motion = install(e)
    e.step(0)
    r = motion.report(False)
    assert r["trigger_step"] == 1
    assert r["status"] == "blocked" and r["reason"] == reason
    assert not r["peak_push_N"] and not r["travel_mm"]
    assert np.array_equal(old, e.model.body_pos)
    motion.close()


def test_restore_on_sim_failure():
    e = Case()

    def crash():
        raise RuntimeError("test interruption")

    e.env.sim.step = crash
    cfg = e.cfg
    e.cfg["runtime_move"]["fallback_step"] = ["0"]
    e.data.xfrc_applied[1, 1] = 0.001
    saved = e.data.xfrc_applied.copy()
    motion = install(e)
    with pytest.raises(RuntimeError, match="test interruption"):
        e.step(0)
    assert np.array_equal(e.data.xfrc_applied, saved)
    assert e.cfg is cfg
    motion.close()
    assert e.env.sim.step is crash


def test_motion_records():
    import json
    from pathlib import Path

    from physics.pro_motion import cases

    docs = Path(__file__).resolve().parents[1] / "docs/physics"
    records = list(
        map(json.loads, (docs / "pro/motion.jsonl").read_text().splitlines())
    )
    required = list(cases())
    assert len(required) == len(set(required)) == len(records) == 83
    old = {}
    with (docs / "scale/all.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            if r["suite"].endswith("_03"):
                for i, ep in enumerate(r["episodes"]):
                    old[r["model"], r["suite"], r["task"], i, r["profile"]] = ep
    for key, r in zip(required, records, strict=True):
        assert (
            tuple(r[k] for k in ("model", "suite", "task", "episode", "profile")) == key
        )
        status, n, _, depth, pair, *_ = old[key]
        assert (r["old_goal"], r["old_steps"], r["old_mm"], r["old_N"]) == (
            status == "success",
            n,
            depth,
            pair,
        )
        assert r["steps"] <= n and (r["goal"] or r["steps"] == n)
        assert 0 <= r["peak_push_N"] <= 2
        if r["status"] == "completed":
            assert r["error_mm"] <= 5 and r["reason"] is None
        if r["status"] == "not_triggered":
            assert r["trigger_step"] is None and r["peak_push_N"] == 0
            assert (r["new_mm"], r["new_N"], r["goal"]) == (
                depth,
                pair,
                status == "success",
            )
        if pair > 100000:
            assert r["reason"] == "fixed_fixture" and r["trigger_step"] == 161
            assert r["new_mm"] < 5 and r["new_N"] < 500 and r["travel_mm"] == 0
    assert sum(r["old_N"] > 100000 for r in records) == 3
    first = records[3:]
    assert sum(r["status"] == "completed" for r in first) == 14
    assert sum(r["status"] == "blocked" for r in first) == 62
    assert sum(r["old_mm"] > 5 for r in first) == 21
    assert max(r["new_mm"] for r in first) <= 5
    assert sum(r["new_N"] > 500 for r in first) == 15
    assert sum(r["goal"] and r["status"] == "completed" for r in first) == 2


@pytest.mark.parametrize("drift", [False, True])
def test_settling_window(drift):
    # Isolate the release state machine with a repeatable, supported measurement.
    e = Case()
    motion = install(e)
    motion.status = "active"
    motion.start = e.data.qpos[:2].copy()
    motion.goal = motion.start.copy()
    for _ in range(31):
        assert motion._drive() is None
    assert motion.status == "active" and motion.stable == 6
    motion.goal[0] += 0.006
    assert motion._drive() is None and motion.stable == 0
    if drift:
        for _ in range(94):
            assert motion._drive() is None
        assert motion.status == "incomplete" and motion.reason == "drift"
    else:
        motion.goal[0] -= 0.006
        for _ in range(10):
            assert motion._drive() is None
        assert motion.status == "active"
        assert motion._drive() is None and motion.status == "completed"
    motion.close()
