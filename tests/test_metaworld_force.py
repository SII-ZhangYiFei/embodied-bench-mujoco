"""Contact settings, baseline isolation and all-step audits."""

import importlib.util

import mujoco as mj
import numpy as np
import pytest

from emb.metaworld import make
from emb.metaworld_force import configure_force, palm_lead
from emb.metaworld_setup import RUNTIME
from physics.integration_audit import Contacts, run

requires_upstream = pytest.mark.skipif(
    not (RUNTIME / "metaworld").is_dir() or not importlib.util.find_spec("gymnasium"),
    reason="Install Meta-World with ./run emb.metaworld_setup",
)


def test_progressive_contact_and_force_reporting():
    model = mj.MjModel.from_xml_string("""<mujoco>
    <worldbody>
        <geom type="plane" size="1 1 1"/>
        <body pos="0 0 .045">
            <freejoint/>
            <geom type="sphere" size=".05" mass="100"/>
        </body>
    </worldbody></mujoco>""")
    settings = {}
    configure_force("dial-turn-v3", model, settings)
    assert np.all(model.geom_solimp[:, 0] == settings["impedance"])
    assert np.all(model.geom_solimp[:, 1] == settings["impedance_at_width"])
    assert settings["impedance"] < settings["impedance_at_width"]
    assert np.all(model.geom_solref[:, 0] == settings["contact_s"])
    audit = Contacts(model, mj.MjData(model))
    audit.advance([], 1)
    assert audit.summary()["over_500_N_steps"] == 1
    assert audit.summary()["N"]["value"] > 500
    assert audit.summary()["pair_over_500_N_steps"] == 1
    assert audit.summary()["pair_resultant_N"]["value"] > 500


def test_palm_contact_reduces_position_lead():
    model = mj.MjModel.from_xml_string("""<mujoco><worldbody>
        <geom type="plane" size="1 1 1"/>
        <body name="right_hand" pos="0 0 .04">
            <freejoint/>
            <geom type="sphere" size=".05"/>
        </body>
    </worldbody></mujoco>""")
    settings = {"target_lead_m": 0.04}
    configure_force("shelf-place-v3", model, settings)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    assert palm_lead(model, data, settings) == 0.012
    data.qpos[2] = 0.07
    mj.mj_forward(model, data)
    assert palm_lead(model, data, settings) == 0.04


@requires_upstream
def test_profile_isolation():
    with make("door-unlock-v3", force_control=True) as env:
        obs = env.reset(0)
        assert env.physics == env.control == "force_control"
        assert env._speed == 0.27
        assert env.changes[0]["target_lead_m"] == 0.032
        assert np.all(env.model.actuator_forcerange == [-45, 45])
        env.force_control = False
        env.repair = True
        np.testing.assert_array_equal(obs, env.reset(0))
        assert env.physics == "contact_repair"
        assert np.all(env.model.actuator_forcerange == [-60, 60])
        assert env._speed == 0.65
        env.repair = False
        env.reset(0)
        assert env.changes == [] and env._speed is None


@requires_upstream
def test_complete_door_replay():
    row = run(("door-close-v3", 0, False, True))
    assert row["force_control"] and row["repair"]
    assert row["full"]["samples"] == 2500
    assert row["full"]["over_500_N_steps"] == 0
    assert row["full"]["deep_steps"] == 0
    assert row["full"]["pair_over_500_N_steps"] == 0
    assert row["first"] is not None and row["final"]


def test_unload_preserves_slide_and_gripper():
    from emb.metaworld_force import unload_hand

    model = mj.MjModel.from_xml_string("""<mujoco><worldbody>
        <geom type="plane" size="1 1 1"/>
        <body name="right_hand" pos="0 0 .04">
            <freejoint/>
            <geom type="sphere" size=".05" mass="100"/>
            <body name="leftpad"/>
            <body name="rightpad"/>
            <body name="leftclaw"/>
            <body name="rightclaw"/>
        </body>
    </worldbody></mujoco>""")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    a = np.array([0.1, 0.2, -0.5, 0.7])
    before = data.qpos.copy()
    unload_hand(model, data, a, 300)
    np.testing.assert_allclose(a[[0, 1, 3]], [0.1, 0.2, 0.7])
    assert 0 < a[2] <= 1
    np.testing.assert_array_equal(data.qpos, before)
    data.qpos[2] = 0.07
    mj.mj_forward(model, data)
    a[2] = -0.5
    unload_hand(model, data, a, 300)
    assert a[2] == -0.5
