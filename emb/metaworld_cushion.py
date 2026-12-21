"""Opt-in derivative of the repaired Sawyer model. The hardware limits remain active."""

import numpy as np

from .metaworld_repair import hardware_repair

# The gripper housing is a distinct mesh. Leave both finger pads alone.
PALM_CONTACT_S = 0.012
# Deliberate approach to window end stops or a workpiece on a rigid table.
APPROACH = {
    "window-close-v3",
    "window-open-v3",
    "coffee-push-v3",
    "pick-place-v3",
    "push-back-v3",
}


def configure(e, obs):
    """Call exactly once after each hardware reset. Return the policy's starting obs."""
    if not e.hardware_control or e.control != "hardware" or e.steps:
        raise ValueError("Expected a fresh Meta-World hardware reset")
    obs = hardware_repair(e, obs)
    settings = e.changes[0]
    if e.task == "door-lock-v3":
        # At nominal home the left claw can already be in the lock. Let the
        # upstream reset settle the arm again with the same sampled fixture.
        scene = e.env
        if not scene._freeze_rand_vec or not np.isclose(scene.hand_init_pos[1], 0.60):
            raise ValueError("Unexpected door-lock reset")
        placement = scene._last_rand_vec.copy()
        goal = scene._target_pos.copy()
        scene.hand_init_pos = scene.hand_init_pos.copy()
        scene.hand_init_pos[1] -= 0.04
        obs = scene.reset()[0]
        if not (
            np.array_equal(scene._last_rand_vec, placement)
            and np.array_equal(scene._target_pos, goal)
        ):
            raise RuntimeError("Door-lock fixture or goal changed")
        settings["hand_y_offset_m"] = -0.04

    if e.task in APPROACH:
        e._speed = 0.20
        settings.update(
            speed_m_s=e._speed,
            target_lead_m=0.018 if e.task == "push-back-v3" else 0.020,
        )
    model = e.model
    palm = model.geom_bodyid == model.body("right_hand").id
    if not np.any(palm) or np.any(model.geom_solref[palm, 0] <= 0):
        raise ValueError("Expected positive palm contact time constants")
    model.geom_solref[palm, 0] = np.maximum(model.geom_solref[palm, 0], PALM_CONTACT_S)
    settings["min_palm_contact_s"] = PALM_CONTACT_S
    e.control = e.physics = "cushioned"
    return obs


FIXTURE_TASKS = ("drawer-open-v3", "shelf-place-v3")


def configure_fixture(e, obs):
    """Isolate a fixture compliance experiment from the pads and the scripted policy."""
    obs = configure(e, obs)
    if e.task in FIXTURE_TASKS:
        m = e.model
        if e.task == "drawer-open-v3":
            target = m.geom_bodyid == m.body("drawer_link").id
        else:
            target = m.body_rootid[m.geom_bodyid] == m.body("shelf").id
        target &= (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        if not target.any() or np.any(m.geom_solref[target, 0] <= 0):
            raise ValueError("Unexpected fixture collision surfaces")
        # Modify only the fixture side. MuJoCo combines both geoms' settings.
        m.geom_solref[target, 0] = np.maximum(m.geom_solref[target, 0], 0.008)
        m.geom_solimp[target, :3] = [0.80, 0.975, 0.0015]
        e.changes[0].update(
            fixture_geoms=np.flatnonzero(target).tolist(),
            min_fixture_contact_s=0.008,
            fixture_impedance=m.geom_solimp[target][0, :3].tolist(),
        )
    e.control = e.physics = "fixture"
    return obs
