"""Optional contact and command settings for the pinned Sawyer v3 scenes."""

import mujoco as mj
import numpy as np


def parameters(task):
    # Target speed (m/s), finger effort (N), mocap weld time constant (s).
    # Chosen once per controller family on the development episodes.
    if task in ("dial-turn-v3", "sweep-into-v3"):
        return 0.25, 40, 0.04
    if task == "door-open-v3":
        return 0.4, 80, 0.03
    if task in ("door-close-v3", "door-unlock-v3"):
        return 0.65, 60, 0.032
    if task == "peg-unplug-side-v3":
        return None, 80, 0.03
    if task == "lever-pull-v3":
        return 0.18, 80, 0.025
    if task == "soccer-v3":
        return 0.7, 60, 0.025
    if task in ("faucet-close-v3", "faucet-open-v3", "plate-slide-v3"):
        return 0.25, 60, 0.03
    if task in ("bin-picking-v3", "box-close-v3", "coffee-pull-v3", "shelf-place-v3"):
        return 0.4, 60, 0.02
    if task in ("pick-place-v3", "sweep-v3"):
        return 0.4, 40, 0.02
    return 0.25, 60, 0.02


def lead_limit(task):
    if task == "plate-slide-v3":
        return 0.015
    if task == "lever-pull-v3":
        return 0.02
    if task in ("faucet-close-v3", "faucet-open-v3"):
        return 0.03
    if task == "door-open-v3":
        return 0.075
    if task in ("door-lock-v3", "door-close-v3"):
        return 0.06
    if task in ("peg-unplug-side-v3", "soccer-v3"):
        return 0.05
    if task in (
        "basketball-v3",
        "button-press-v3",
        "coffee-button-v3",
        "door-unlock-v3",
        "drawer-close-v3",
        "shelf-place-v3",
        "stick-push-v3",
        "window-open-v3",
        "window-close-v3",
    ):
        return 0.04
    return None


def resize_mass(m, name, mass):
    b = m.body(name).id
    m.body_inertia[b] *= mass / m.body_mass[b]
    m.body_mass[b] = mass
    # mj_setConst re-derives the default equality frames. Keep Sawyer's runtime weld.
    weld = m.eq_data.copy()
    mj.mj_setConst(m, mj.MjData(m))
    m.eq_data[:] = weld


def configure(task, e, obs):
    m, d = e.model, e.data
    speed, cap, weld = parameters(task)
    changes = {
        "finger_limit_N": cap,
        "mocap_weld_s": weld,
        "speed_m_s": speed,
        "contact_s": 0.005,
        "impedance": 0.985,
        "target_lead_m": lead_limit(task),
    }
    m.eq_solref[:, 0] = weld
    if task == "handle-press-v3":
        e.hand_init_pos[2] = 0.26
        obs = e.reset()[0]
        changes["hand_initial_z_m"] = 0.26
    if task == "box-close-v3":
        # Some sampled handles overlap a finger at the nominal home pose.
        top = m.body("top_link").id
        if any(
            c.dist < 0
            and top in m.geom_bodyid[c.geom]
            and any(
                m.body(b).name.startswith(("right", "left"))
                for b in m.geom_bodyid[c.geom]
            )
            for c in d.contact
        ):
            e.hand_init_pos[2] = 0.28
            obs = e.reset()[0]
            changes["hand_initial_z_m"] = 0.28
    if task == "bin-picking-v3":
        # Bin A inner x walls at -0.21 and -0.03. Reserve 20 mm for the
        # cube and 2 mm clearance. Preserve the sampled y and the target bin.
        x = float(d.qpos[9])
        bounded = float(np.clip(x, -0.188, -0.052))
        if bounded != x:
            changed = e.obj_init_pos.copy()
            changed[0] = bounded
            e.obj_init_pos = changed
            e._set_obj_xyz(changed)
            obs = e._get_obs()
            obs[18:36] = obs[:18]
            e._last_stable_obs = obs.copy()
            changes["initial_dx_m"] = bounded - x
    if task in ("door-open-v3", "door-close-v3"):
        (g,) = [
            i
            for i in range(m.ngeom)
            if m.geom_bodyid[i] == m.body("door_link").id
            and np.allclose(m.geom_size[i], [0.18, 0.01, 0.123])
        ]
        m.geom_size[g, 0] -= 0.008
        changes["door_half_width_m"] = float(m.geom_size[g, 0])
        if task == "door-open-v3":
            m.dof_damping[-1] = 0.15
            changes["hinge_damping"] = 0.15
    if task == "lever-pull-v3":
        # Upstream scores -qpos near pi/2 but the MJCF admits positive angles only.
        resize_mass(m, "lever_link1", 0.12)
        m.jnt_range[-1] = [-np.pi / 2, 0]
        changes.update(lever_kg=0.12, hinge_range_rad=m.jnt_range[-1].tolist())
    if task == "button-press-v3":
        # Upstream needs 73 mm travel for a 93 mm target gap with 20 mm tolerance.
        m.jnt_range[-1] = [-0.08, 0]
        m.jnt_solimp[-1, :3] = [0.995, 0.995, 0.001]
        (collar,) = [
            i
            for i in range(m.ngeom)
            if m.geom_bodyid[i] == m.body("button").id
            and np.allclose(m.geom_size[i], [0.026, 0.008, 0])
        ]
        m.geom_size[collar, 0] = 0.023
        changes.update(
            button_travel_m=0.08, collar_radius_m=0.023, limit_impedance=0.995
        )
    if task in (
        "lever-pull-v3",
        "faucet-close-v3",
        "faucet-open-v3",
        "button-press-v3",
    ):
        m.jnt_solref[-1] = [0.005, 1]
        changes["limit_s"] = 0.005
    if task.startswith("handle-"):
        m.dof_frictionloss[-1] = 1.0
        m.dof_solref[-1] = [0.005, 1]
        m.dof_solimp[-1, :3] = [0.995, 0.995, 0.001]
        resize_mass(m, "handle_link", 0.08)
        changes.update(
            handle_kg=0.08,
            slider_friction_N=1.0,
            slider_friction_s=0.005,
            slider_friction_impedance=0.995,
        )
    if task == "peg-unplug-side-v3":
        # The 60 mm sphere intersects all four sides of the 44 mm socket.
        # Use a rectangular tang within the original broad-phase bounds.
        (tip,) = [
            i
            for i in range(m.ngeom)
            if m.geom_bodyid[i] == m.body("plug").id
            and np.allclose(m.geom_size[i], [0.03, 0, 0])
        ]
        (flange,) = [
            i
            for i in range(m.ngeom)
            if m.geom_bodyid[i] == m.body("plug").id
            and m.geom_contype[i] + m.geom_conaffinity[i]
            and np.allclose(m.geom_size[i], [0.045, 0.007, 0])
        ]
        m.geom_size[flange, 1] = 0.005
        m.geom_type[tip] = mj.mjtGeom.mjGEOM_BOX
        m.geom_size[tip] = [0.026, 0.021, 0.021]
        if np.any(m.geom_size[tip] > m.geom_aabb[tip, 3:]):
            raise ValueError("Plug tang exceeds the original AABB")
        m.geom_rbound[tip] = np.linalg.norm(m.geom_size[tip])
        changes.update(
            tang_half_size_m=m.geom_size[tip].tolist(), flange_half_length_m=0.005
        )
    if task in ("hammer-v3", "hand-insert-v3", "pick-place-wall-v3"):
        mj.mj_forward(m, d)
        dz = max([-c.dist for c in d.contact] + [0.0])
        if m.jnt_qposadr[9] != 9 or m.jnt_type[9] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError("Unexpected Meta-World object joint")
        d.qpos[11] += dz
        changes["initial_lift_m"] = float(dz)
        mj.mj_forward(m, d)
        obs = e._get_obs()
        obs[18:36] = obs[:18]
        e._last_stable_obs = obs.copy()
    m.geom_solref[:] = [0.005, 1]
    m.geom_solimp[:, :3] = [0.985, 0.985, 0.001]
    m.actuator_forcelimited[:] = True
    m.actuator_forcerange[:] = [-cap, cap]
    # The reset contact list still references the upstream shapes after a
    # resize. Refresh geometry without running a second acceleration solve.
    if task in (
        "peg-unplug-side-v3",
        "door-open-v3",
        "door-close-v3",
        "button-press-v3",
    ):
        mj.mj_fwdPosition(m, d)
    return obs, changes


def limit_lead(e, action, limit):
    # Bound commanded motion relative to the hand when a grasp jams.
    delta = e.data.mocap_pos[0] - e.data.body("hand").xpos
    motion = np.clip(action[:3], -1, 1) * e.action_scale
    correction = np.clip(motion + delta, -limit, limit) - delta
    action[:3] = np.clip(correction / e.action_scale, -1, 1)


def hardware_repair(e, obs):
    # Secondary experiment only. Retain fixture, contact and object
    # changes. Reapply the fixed profile before the first action.
    from emb.metaworld_force import configure_force
    from emb.metaworld_limits import workpiece_limits
    from emb.native_control import sawyer

    obs, changes = configure(e.task, e.env, obs)
    changes.update(workpiece_limits(e.task, e.model))
    configure_force(e.task, e.model, changes)
    if sawyer(e.model) != e.changes[0]:
        raise RuntimeError("Inconsistent Sawyer profile")
    return obs
