"""Reference controllers must be opt-in and leave the original available."""

import sys

import mujoco as mj
import numpy as np
import pytest

from emb import r1_control
from emb.bddl_scene import BDDLScene
from emb.behavior import BDDL, CACHE, R1, TASK
from emb.contact_audit import ContactAudit

requires_robot = pytest.mark.skipif(
    not ((CACHE / "r1pro.xml").is_file() and R1.is_dir() and BDDL.is_dir()),
    reason="Optional R1Pro and public BDDL files",
)


@pytest.mark.parametrize(
    "args",
    [
        ["mamujoco", "Pusher-3p", "--hardware-control"],
        ["dmc", "cartpole-balance", "--control", "hardware"],
        ["metaworld", "reach-v3", "--force-control", "--hardware-control"],
        ["libero_goal", "6", "--control", "baseline", "--hardware-control"],
        ["libero_goal", "6", "--contact-guard", "--control", "hardware"],
    ],
)
def test_cli_exclusive(monkeypatch, args):
    from emb.__main__ import main

    monkeypatch.setattr(sys, "argv", ["emb", *args])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_interpolation(monkeypatch):
    m = mj.MjModel.from_xml_string(
        "<mujoco><option timestep='.001'/><worldbody><body><joint name='j'/><geom size='.01'/></body></worldbody><actuator>"
        + "<motor joint='j'/>" * 4
        + "</actuator></mujoco>"
    )
    d = mj.MjData(m)
    trace = []

    def step(model, data, nstep):
        trace.extend([data.ctrl[3]] * nstep)

    monkeypatch.setattr(mj, "mj_step", step)
    d.ctrl[:3] = 0.1
    r1_control.advance(m, d, np.array([1.0]), 50)
    np.testing.assert_allclose(trace, np.repeat(np.arange(1, 26) / 25, 2))
    assert np.all(d.ctrl[:3] == 0.1)


@requires_robot
def test_robot_modes_and_reset():
    for hw in (False, True, False):
        with BDDLScene(
            TASK, physics="reference", r1_fingers="split", hardware_control=hw
        ) as e:
            e.reset()
            m = e.model
            for start in [7, 16]:
                sl = slice(start, start + 7)
                np.testing.assert_allclose(
                    m.actuator_gainprm[sl, 0], r1_control.KP if hw else 100
                )
                np.testing.assert_allclose(
                    m.actuator_biasprm[sl, 2], -r1_control.KD if hw else -5
                )
                np.testing.assert_allclose(
                    m.actuator_forcerange[start + 7 : start + 9, 1],
                    r1_control.FINGER_LIMIT if hw else 100,
                )
            test = e.neutral.copy()
            test[7] = 0.2
            test[14:16] = 0.5
            audit = ContactAudit(m, e.data)
            with audit.observe():
                e.step(test)
            assert audit.samples == 25
            assert e.data.time == pytest.approx(0.05)
            position = e.data.qpos.copy()
            e.reset()
            e.step(test)
            np.testing.assert_array_equal(position, e.data.qpos)


@requires_robot
def test_gauge():
    from physics.r1_servo import gauge

    assert min(gauge(66, False)["normal_N"]) > 10
    for width in [35, 66, 80]:
        np.testing.assert_allclose(
            gauge(width, True)["normal_N"], r1_control.FINGER_LIMIT, atol=0.03
        )
