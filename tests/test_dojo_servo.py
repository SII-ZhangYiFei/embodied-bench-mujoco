from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from emb.assets import layout
from emb.control import FER_EFFORT, X5_D, X5_EFFORT, X5_P
from emb.dojo import RoboDojo
from emb.mapped_dojo import MappedDojo
from emb.x5_control import PAD_LIMIT, PEER_RATE, SLIDE_KP, configure, support_drive
from physics.dojo_reset import repaired


def test_calibrate_by_name_with_load_caps():
    arms = [f"{s}_joint{i}" for s in ("left", "right") for i in range(1, 9)]
    names = arms + [f"peer{i}" for i in range(7)] + ["pf0", "pf1"]
    bodies = "".join(
        f'<body><joint name="{n}" armature=".05"/><geom type="sphere" size=".01"/></body>'
        for n in names
    )
    actuators = "".join(
        f'<position name="{n}" joint="{n}" ctrlrange="-1 1" forcerange="-100 100"/>'
        for n in reversed(names)
    )
    m = mj.MjModel.from_xml_string(
        f"<mujoco><worldbody>{bodies}</worldbody><actuator>{actuators}</actuator></mujoco>"
    )
    m.actuator("left_joint7").forcerange[:] = [-4, 4]
    configure(m, peer=True)
    for side in ("left", "right"):
        for i, kp in enumerate(X5_P):
            a = m.actuator(f"{side}_joint{i + 1}")
            assert a.gainprm[0] == -a.biasprm[1] == kp
            assert -a.biasprm[2] >= X5_D[i]
            np.testing.assert_allclose(a.forcerange, [-X5_EFFORT[i], X5_EFFORT[i]])
        for i in (7, 8):
            a = m.actuator(f"{side}_joint{i}")
            limit = 4 if a.name == "left_joint7" else PAD_LIMIT
            assert a.gainprm[0] == -a.biasprm[1] == SLIDE_KP
            np.testing.assert_allclose(a.forcerange, [-limit, limit])
    for i, f in enumerate(FER_EFFORT):
        np.testing.assert_allclose(m.actuator(f"peer{i}").forcerange, [-f, f])
    np.testing.assert_allclose(m.actuator("pf0").forcerange, [-15, 15])


def test_partner_rate_limit_and_tail():
    e = SimpleNamespace(
        frame=0, commands=np.ones((1, 9)), data=SimpleNamespace(ctrl=np.zeros(25))
    )
    for i in range(6):
        support_drive(e)
        np.testing.assert_allclose(e.data.ctrl[16:], (i + 1) * 0.001 * PEER_RATE)
    assert e.frame == 4
    assert np.all(e.data.ctrl[:16] == 0)


@pytest.mark.parametrize("mode", ["baseline", "reference", "published", "mapped"])
def test_opt_in_only(mode):
    if not layout("stack_blocks", 0).exists():
        pytest.skip("optional RoboDojo assets")
    cls = MappedDojo if mode == "mapped" else RoboDojo
    opts = {} if cls is MappedDojo else {"physics": mode}
    for enabled in (True, False):
        with cls("stack_blocks", hardware_control=enabled, **opts) as env:
            env.reset()
            a = env.model.actuator("right_joint7")
            assert bool(a.gainprm[0] == SLIDE_KP) is enabled
            assert (env.control == "hardware") is enabled
            if enabled:
                action = env.neutral.copy()
                action[6] = 0.0
                env.step(action)
                assert env.data.ctrl[6] == pytest.approx(0.044 - 0.15 * 0.04)


def test_repaired_preserves_effort():
    if not layout("make_toast", 36).exists():
        pytest.skip("optional full RoboDojo assets")
    with repaired("make_toast", 36, hardware_control=True) as (e, _):
        a = e.model.actuator("right_joint7")
        assert a.gainprm[0] == SLIDE_KP
        np.testing.assert_allclose(a.forcerange, [-PAD_LIMIT, PAD_LIMIT])


def test_preserve_adult_ref_cap():
    if not layout("fold_clothes", 0).exists():
        pytest.skip("optional RoboDojo assets")
    with RoboDojo(
        "fold_clothes", physics="reference", hardware_control=True, cloth="adult_ref"
    ) as env:
        env.reset(1)
        a = env.model.actuator("right_joint7")
        assert a.gainprm[0] == SLIDE_KP
        np.testing.assert_allclose(a.forcerange, [-4, 4])


def test_report_rejects_nonidentical_inputs():
    from physics.dojo_servo_report import aligned

    rows = [
        {
            "episode": 1,
            "task": "push_T",
            "frames": 101,
            "command_sha256": "same",
            "physics": physics,
            "control": control,
            "success": False,
            "warnings": {},
            "arm_rmse_rad": 0.02,
            "grip_rmse_frac": 0.02,
            "depth_mm": 1.2,
            "peak_normal_N": 12,
            "misses": ["xy", "angle"],
        }
        for physics in ("baseline", "reference")
        for control in (physics, "hardware")
    ]
    report = aligned(rows)
    assert report["push_T"]["reference"]["hardware"]["misses"] == {"xy": 1, "angle": 1}
    with pytest.raises(ValueError, match="Unpaired"):
        aligned(rows[:-1])
    rows[-1]["command_sha256"] = "different"
    with pytest.raises(ValueError, match="Mismatched source"):
        aligned(rows)


def test_adult_target_clock():
    if not layout("fold_clothes", 0).exists():
        pytest.skip("optional RoboDojo assets")
    with RoboDojo(
        "fold_clothes", physics="reference", hardware_control=True, cloth="adult_ref"
    ) as env:
        env.reset()
        assert env.control == "hardware"
        assert env.model.opt.timestep == pytest.approx(0.0005)
        cmd = env.neutral.copy()
        cmd[0] = 0.2
        targets = []
        times = []
        upstream = env.touch.command

        def record(m, d, t):
            targets.append(float(t[0]))
            return upstream(m, d, t)

        env.touch.command = record
        env.observer = lambda: times.append(env.data.time)
        env.step(cmd)
        np.testing.assert_allclose(targets, np.repeat(0.01 * np.arange(1, 21), 2))
        np.testing.assert_allclose(times, np.arange(1, 81) * 0.0005)


def test_panda_4ms_record_and_1ms_drive():
    e = SimpleNamespace(
        frame=0,
        commands=np.vstack([np.full(9, 0.02), np.zeros(9)]),
        data=SimpleNamespace(ctrl=np.zeros(25)),
    )
    for _ in range(4):
        support_drive(e)
    assert e.frame == 4
    np.testing.assert_allclose(e.data.ctrl[16:], 0.004 * PEER_RATE)
    support_drive(e)
    assert e.frame == 5
    np.testing.assert_allclose(e.data.ctrl[16:], 0.003 * PEER_RATE)


def test_x5_stand_4n_limit_with_dynamic_contact():
    from emb.assets import ROBOT
    from physics.x5_grasp import run

    if not (ROBOT / "X5A.urdf").exists():
        pytest.skip("optional RoboDojo URDF")
    trial = run(4.8, 0.5, 4.0, closed_mm=1.2, hardware_control=True)
    assert trial["held"] and trial["released_on_floor"]
    assert trial["peak_actuator_N"] == pytest.approx(4.0)
    assert trial["peak_finger_normal_N"] > 4.0
    np.testing.assert_allclose(trial["mean_finger_normals_held_N"], 4.0, atol=0.01)


def test_open_loop_free_arm_response():
    if not layout("stack_blocks", 0).exists():
        pytest.skip("optional RoboDojo assets")
    from physics.dojo_servo_response import response

    with RoboDojo("stack_blocks", hardware_control=True) as env:
        row = response(env, 2)
        assert 0 < row["rise_to_90_ms"] < row["settled_2pct_ms"] < 1000
        assert row["overshoot_pct"] < 5
        assert row["peak_abs_effort_Nm"] <= X5_EFFORT[2]
