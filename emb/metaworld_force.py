"""Optional contact load reduction on top of Meta-World contact repair.

All settings are fixed by task before stepping. Contact feedback uses no
reward or success flags. Contact forces are outputs of MuJoCo, never saturated here.
"""

import numpy as np

# solref time [s], low/high solimp, transition width [m]. Allow initial
# compliance to absorb impacts and firm up under sustained compression.
PROGRESSIVE = (0.006, 0.93, 0.989, 0.001)
IMPACT = (0.006, 0.86, 0.98, 0.0015)
GRASP = (0.008, 0.88, 0.98, 0.0015)
TOOL = (0.006, 0.925, 0.97, 0.001)
BUTTON = (0.006, 0.9, 0.985, 0.0015)
CONTACT = {
    "assembly-v3": PROGRESSIVE,
    "basketball-v3": GRASP,
    "bin-picking-v3": GRASP,
    "box-close-v3": (0.006, 0.88, 0.98, 0.0015),
    "coffee-button-v3": PROGRESSIVE,
    "coffee-pull-v3": PROGRESSIVE,
    "dial-turn-v3": IMPACT,
    "disassemble-v3": TOOL,
    "door-close-v3": (0.014, 0.925, 0.925, 0.001),
    "door-lock-v3": PROGRESSIVE,
    "door-open-v3": (0.014, 0.965, 0.965, 0.001),
    "door-unlock-v3": (0.010, 0.9, 0.9, 0.001),
    "drawer-close-v3": PROGRESSIVE,
    "drawer-open-v3": (0.006, 0.96, 0.96, 0.001),
    "hammer-v3": TOOL,
    "hand-insert-v3": (0.006, 0.9, 0.985, 0.001),
    "handle-pull-side-v3": TOOL,
    "handle-pull-v3": (0.006, 0.88, 0.985, 0.002),
    "lever-pull-v3": PROGRESSIVE,
    "peg-insert-side-v3": GRASP,
    "pick-place-v3": GRASP,
    "pick-place-wall-v3": GRASP,
    "plate-slide-side-v3": IMPACT,
    "push-back-v3": TOOL,
    "push-v3": (0.005, 0.94, 0.985, 0.001),
    "push-wall-v3": PROGRESSIVE,
    "soccer-v3": IMPACT,
    "stick-pull-v3": PROGRESSIVE,
    "sweep-into-v3": (0.007, 0.91, 0.985, 0.001),
    "sweep-v3": IMPACT,
    "window-close-v3": PROGRESSIVE,
    "window-open-v3": PROGRESSIVE,
}

# Bound motion of the mocap target to reduce the position error that builds up
# against a hard stop. Lead is per axis, speed limits the translation norm.
TOOL_COMMAND = {
    "mocap_weld_s": 0.022,
    "target_lead_m": 0.022,
    "speed_m_s": 0.2,
    "finger_limit_N": 40,
}
COMMANDS = {
    "basketball-v3": {"target_lead_m": 0.025, "speed_m_s": 0.2},
    "box-close-v3": {"target_lead_m": 0.04},
    "button-press-v3": {"target_lead_m": 0.025},
    "button-press-topdown-v3": {"target_lead_m": 0.055},
    "button-press-topdown-wall-v3": {"target_lead_m": 0.025},
    "button-press-wall-v3": {"target_lead_m": 0.025},
    "disassemble-v3": TOOL_COMMAND,
    "door-close-v3": {"speed_m_s": 0.72},
    "door-open-v3": {"speed_m_s": 0.5, "target_lead_m": 0.045},
    "door-unlock-v3": {
        "speed_m_s": 0.27,
        "target_lead_m": 0.032,
        "mocap_weld_s": 0.026,
        "finger_limit_N": 45,
    },
    "drawer-open-v3": {"target_lead_m": 0.028, "mocap_weld_s": 0.03},
    "hammer-v3": TOOL_COMMAND,
    "hand-insert-v3": {
        "target_lead_m": 0.024,
        "mocap_weld_s": 0.018,
        "speed_m_s": 0.24,
    },
    "handle-pull-side-v3": {"target_lead_m": 0.022, "speed_m_s": 0.2},
    "handle-pull-v3": {"target_lead_m": 0.03},
    "peg-insert-side-v3": {"target_lead_m": 0.03},
    "peg-unplug-side-v3": {"target_lead_m": 0.02, "speed_m_s": 0.55},
    "pick-place-v3": {"target_lead_m": 0.025, "speed_m_s": 0.3},
    "plate-slide-side-v3": {"target_lead_m": 0.02},
    "push-back-v3": {"target_lead_m": 0.022, "speed_m_s": 0.2},
    "soccer-v3": {"target_lead_m": 0.025, "speed_m_s": 0.35},
    "stick-pull-v3": {"target_lead_m": 0.025, "speed_m_s": 0.2},
}


def configure_force(task, model, settings):
    button = task.startswith("button-press-")
    if button and task != "button-press-v3":
        # Use the same 23 mm collar as repaired button-press-v3 in the
        # remaining three variants. The hole's half width is only 24 mm.
        (collar,) = [
            i
            for i in range(model.ngeom)
            if model.geom_bodyid[i] == model.body("button").id
            and np.allclose(model.geom_size[i], [0.026, 0.008, 0])
        ]
        model.geom_size[collar, 0] = 0.023
        settings["collar_radius_m"] = 0.023
    profile = BUTTON if button else CONTACT.get(task)
    if profile:
        tau, lo, hi, width = profile
        model.geom_solref[:, 0] = tau
        model.geom_solimp[:, :3] = [lo, hi, width]
        settings.update(
            contact_s=tau, impedance=lo, impedance_at_width=hi, impedance_width_m=width
        )
    if task in {"door-close-v3", "basketball-v3", "push-wall-v3", "shelf-place-v3"}:
        palm = model.body("right_hand").id
        model.geom_solref[model.geom_bodyid == palm, 0] = 0.022
        settings["palm_contact_s"] = 0.022
        if task != "push-wall-v3":
            settings["palm_contact_lead_m"] = (
                0.025 if task == "door-close-v3" else 0.012
            )
    if task in {"dial-turn-v3", "door-open-v3"}:
        settings["hand_unload_N"] = 300.0
    if task in COMMANDS:
        settings.update(COMMANDS[task])
        model.eq_solref[:, 0] = settings["mocap_weld_s"]
        cap = settings["finger_limit_N"]
        model.actuator_forcerange[:] = [-cap, cap]


def palm_lead(model, data, settings):
    """Allow a shorter command lead while the palm is blocked by a fixture."""
    lead = settings["target_lead_m"]
    if "palm_contact_lead_m" in settings:
        palm = model.body("right_hand").id
        if any(palm in model.geom_bodyid[c.geom] for c in data.contact):
            return min(lead, settings["palm_contact_lead_m"])
    return lead


def unload_hand(model, data, action, threshold):
    """Back away from a loaded fixture while preserving tangential commands."""
    import mujoco as mj

    force = np.zeros(3)
    wrench = np.empty(6)
    hand = {
        model.body(name).id
        for name in ("right_hand", "leftclaw", "rightclaw", "leftpad", "rightpad")
    }
    for index, contact in enumerate(data.contact):
        a, b = model.geom_bodyid[contact.geom]
        sign = int(b in hand) - int(a in hand)
        if sign and contact.efc_address >= 0:
            mj.mj_contactForce(model, data, index, wrench)
            force += sign * (wrench[:3] @ contact.frame.reshape(3, 3))
    load = np.linalg.norm(force)
    if load > threshold:
        normal = force / load
        xyz = np.clip(action[:3], -1, 1)
        # Keep any stronger outward command. Full-scale action is 1 cm in
        # this Sawyer interface, subject to its normal lead and speed limits.
        retreat = min(1.0, 0.25 * (load / threshold - 1.0))
        xyz += max(0.0, retreat - xyz @ normal) * normal
        action[:3] = xyz
