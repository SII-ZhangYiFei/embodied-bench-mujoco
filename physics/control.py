"""Compare simulation controllers with documented robot limits, without hardware."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from emb.control import (
    FER_EFFORT,
    FER_SPEED,
    X5_EFFORT,
    X5_MAX,
    X5_MIN,
    X5_SPEED,
    x5_targets,
)
from emb.dojo import RoboDojo
from emb.libero import Libero


def metrics(samples, dt, amplitude):
    y = np.asarray(samples) / amplitude
    outside = np.flatnonzero(abs(y - 1) > 0.02)
    t90 = np.flatnonzero(y >= 0.9)
    settled = int(outside[-1]) + 2 if outside.size else 1
    return {
        "t90_ms": float((t90[0] + 1) * dt * 1000) if len(t90) else None,
        "overshoot_pct": float(max(0, y.max() - 1) * 100),
        "settled_2pct_ms": settled * dt * 1000 if settled <= len(y) else None,
        "final_error_fraction": float(1 - y[-1]),
    }


def x5_step(e, index):
    # 0.05 rad reference change, including the usual 40 ms interpolation.
    e.reset()
    m, d = e.model, e.data
    start = d.ctrl.copy()
    goal = start.copy()
    j = index + 8
    goal[j] += 0.05
    trace = []
    for target in x5_targets(m, start, goal, e.control == "reference"):
        d.ctrl[:] = target
        mj.mj_step(m, d)
        trace.append(d.qpos[j])
    for _ in range(960):
        mj.mj_step(m, d)
        trace.append(d.qpos[j])
    return metrics(trace, m.opt.timestep, 0.05)


def panda_step(e):
    # Freeze one absolute OSC goal. Reissuing a delta each policy tick would move it.
    e.reset()
    for _ in range(10):
        e.step(e.neutral)
    sim = e.env.sim
    robot = e.env.robots[0]
    c = robot.controller
    sid = e.model.site(c.eef_name).id
    sim.forward()
    x0 = e.data.site_xpos[sid, 0]
    action = e.neutral.copy()
    action[0] = 0.2
    trace = []
    for i in range(500):
        sim.forward()
        robot.control(action, policy_step=(i == 0))
        sim.step()
        sim.forward()
        trace.append(e.data.site_xpos[sid, 0] - x0)
    return {
        "goal_delta_m": c.goal_pos[0] - x0,
        **metrics(trace, e.model.opt.timestep, 0.01),
    }


def replay(e):
    dojo = isinstance(e, RoboDojo)
    path = "examples/stack_blocks.npy" if dojo else "examples/libero_goal_6.npy"
    e.reset()
    m = e.model
    ids = slice(8, 14) if dojo else slice(0, 7)
    limits = X5_EFFORT if dojo else FER_EFFORT
    speed = X5_SPEED if dojo else FER_SPEED
    samples = []
    original = mj.mj_step

    def observe(model, data, *a, **kw):
        bias = data.qfrc_bias[ids].copy()
        original(model, data, *a, **kw)
        samples.append(
            (
                data.qpos[ids].copy(),
                data.qvel[ids].copy(),
                data.actuator_force[ids].copy(),
                bias,
            )
        )

    first = None
    # Isolated single-process probe. Restore mj_step even on an exception.
    with patch.object(mj, "mj_step", observe):
        for i, a in enumerate(np.load(path, allow_pickle=False), 1):
            _, _, ok, _, _ = e.step(a)
            if ok and first is None:
                first = i
        for _ in range(25 if dojo else 20):
            _, _, ok, _, _ = e.step(e.neutral)
    q, dq, tau, bias = np.asarray(samples).transpose(1, 0, 2)
    lower, upper = (X5_MIN, X5_MAX) if dojo else m.jnt_range[ids].T
    return {
        "path": path,
        "first_success": first,
        "after_1s": ok,
        "substeps": len(samples),
        "max_abs_rad_s": np.abs(dq).max(0).tolist(),
        "max_abs_Nm": np.abs(tau).max(0).tolist(),
        "peak_delta_tau_per_s": (
            np.abs(np.diff(tau, axis=0)).max(0) / m.opt.timestep
        ).tolist(),
        "peak_osc_residual_rate": None
        if dojo
        else (np.abs(np.diff(tau - bias, axis=0)).max(0) / m.opt.timestep).tolist(),
        "q_exceed_count": ((q < lower) | (q > upper)).sum(0).tolist(),
        "speed_exceed_count": (np.abs(dq) > speed).sum(0).tolist(),
        "effort_exceed_count": (np.abs(tau) > limits + 1e-6).sum(0).tolist(),
    }


def run(mode):
    with (
        RoboDojo("stack_blocks", control=mode) as x5,
        Libero("libero_goal", 6, control=mode) as panda,
    ):
        x5.reset()
        panda.reset()
        m = x5.model
        c = panda.env.robots[0].controller
        return {
            "x5": {
                "kp": m.actuator_gainprm[:6, 0].tolist(),
                "kd": (-m.actuator_biasprm[:6, 2]).tolist(),
                "limits": m.jnt_range[:6].tolist(),
                "effort": m.actuator_forcerange[:6, 1].tolist(),
                "step": [x5_step(x5, i) for i in range(6)],
                "replay": replay(x5),
            },
            "panda": {
                "kp": c.kp.tolist(),
                "kd": c.kd.tolist(),
                "limits": panda.model.jnt_range[:7].tolist(),
                "effort": panda.model.actuator_ctrlrange[:7, 1].tolist(),
                "step": panda_step(panda),
                "replay": replay(panda),
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("artifacts/control.json"))
    dest = parser.parse_args().out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(
            {mode: run(mode) for mode in ("baseline", "reference")},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
