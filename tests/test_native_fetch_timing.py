"""Fetch policy diagnostics retain the benchmark horizon as a control."""

import numpy as np
import pytest

from physics.native_fetch_timing import EXTENDED, NATIVE, TASKS, Policy, pair


def test_both_fingers_and_object_lift_gate_transport():
    state = np.zeros(25)
    state[:3] = [0.0, 0.0, 0.048]
    state[9:11] = [0.050, 0.025]
    obs = {"observation": state, "desired_goal": np.array([0.1, 0.2, 0.3])}
    p = Policy()
    assert p.pick(obs)[3] == 1
    assert p.stage == "approach"
    state[9:11] = 0.03
    assert p.pick(obs)[2] < 0
    assert p.stage == "lower"
    state[2] = 0.006
    assert p.pick(obs)[3] == -1
    for _ in range(3):
        p.pick(obs)
    assert p.stage == "close"
    state[9:11] = 0.025
    for _ in range(3):
        p.pick(obs)
    assert p.stage == "lift"
    state[5] = 0.014
    assert p.pick(obs)[0] > 0
    assert p.stage == "transport"


@pytest.mark.parametrize("task", TASKS)
def test_original_horizon_reproduced(task):
    pytest.importorskip("gymnasium_robotics")
    a, b = pair((task, 0, True))
    assert a["steps"] == NATIVE and b["steps"] == EXTENDED
    assert not a["final"] and b["final"] and b["first"] > NATIVE
    for row in (a, b):
        assert len(row["depth_mm_by_step"]) == row["steps"]
        assert row["samples"] == row["steps"] * 20
        assert max(row["depth_mm_by_step"]) == pytest.approx(row["depth_mm"], abs=1e-5)
        assert row["depth_mm"] < 5.0
