"""Optional, logged clearance projection for initial LIBERO contacts."""

import mujoco as mj
import numpy as np


def project(e, obs):
    m, d = e.model, e.data
    state = e.env.get_sim_state().copy()
    origin = d.qpos.copy()
    bodies = m.body_rootid[m.geom_bodyid]
    robot = m.body("robot0_base").id
    free = {
        int(b): int(m.jnt_qposadr[j])
        for j, b in enumerate(m.jnt_bodyid)
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE
    }

    def forward():
        mj.mj_fwdPosition(m, d)

    def contacts(arm):
        return [
            c
            for c in d.contact
            if c.efc_address >= 0
            and c.dist < -1e-7
            and (robot in bodies[c.geom]) == arm
        ]

    # Some Plus layouts place a fixed wine rack across a cabinet drawer.
    # Move only that rack, in the tabletop plane, and check the full model.
    rack = None
    for c in contacts(False):
        roots = bodies[c.geom]
        if {m.body(r).name for r in roots} != {
            "wine_rack_1_main",
            "wooden_cabinet_1_main",
        }:
            continue
        rack = m.body("wine_rack_1_main")
        if m.body_parentid[rack.id] or rack.id in free:
            rack = None
            break
        old = rack.pos.copy()
        axis = old[:2] - d.body("wooden_cabinet_1_main").xpos[:2]
        angle = np.arctan2(axis[1], axis[0])
        for radius in np.arange(0.002, 0.102, 0.002):
            for turn in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
                t = angle + np.deg2rad(turn)
                rack.pos[:2] = old[:2] + radius * np.array([np.cos(t), np.sin(t)])
                forward()
                if not any(rack.id in bodies[k.geom] for k in contacts(False)):
                    break
            else:
                continue
            break
        else:
            rack.pos[:] = old
            forward()
        break

    # A contact normal can point into a concave assembly. Try radial
    # translations if local descent cannot extricate the object.
    touching = contacts(False)
    first_pair = (
        tuple(map(int, bodies[min(touching, key=lambda c: c.dist).geom]))
        if touching
        else None
    )

    def radial(pair):
        a, b = pair
        if a == b or (a not in free and b not in free):
            return
        d.qpos[:] = origin
        forward()
        axis = d.xpos[b, :2] - d.xpos[a, :2]
        angle = np.arctan2(axis[1], axis[0])
        for radius in np.arange(0.002, 0.082, 0.002):
            for turn in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
                t = angle + np.deg2rad(turn)
                move = radius * np.array([np.cos(t), np.sin(t)])
                for body, sign in ((a, -1), (b, 1)):
                    if body in free:
                        i = free[body]
                        d.qpos[i : i + 2] = origin[i : i + 2] + move * sign
                forward()
                if not contacts(False):
                    return
        d.qpos[:] = origin
        forward()

    # Separate free assemblies. Limit translation and never rotate or displace
    # static fixtures. For inclined bowl/plate edges prefer horizontal motion.
    for _ in range(40):
        collisions = contacts(False)
        if not collisions:
            break
        c = min(collisions, key=lambda c: c.dist)
        a, b = map(int, bodies[c.geom])
        if a == b or (a not in free and b not in free):
            break
        v = c.frame[:3].copy()
        amount = -c.dist + 0.0001
        if a in free and b in free and abs(v[2]) < 0.94:
            v[2] = 0
        if abs(v[2]) > 0.94:
            if v[2] < 0:
                a, b, v = b, a, -v
            if b not in free:
                break
            d.qpos[free[b] + 2] += amount / v[2]
        else:
            move = v * amount / ((v @ v) * ((a in free) + (b in free)))
            for body, offset in ((a, -move), (b, move)):
                if body in free:
                    i = free[body]
                    d.qpos[i : i + 3] += offset
        forward()

    def dishes(pair):
        names = [m.body(i).name for i in pair]
        return all(any(token in name for name in names) for token in ("bowl", "plate"))

    if first_pair and (
        dishes(first_pair)
        or contacts(False)
        or any(
            np.linalg.norm(d.qpos[i : i + 3] - origin[i : i + 3]) > 0.1
            for i in free.values()
        )
    ):
        local = d.qpos.copy()
        radial(first_pair)
        if contacts(False):
            # A second independent contact may block every planar search.
            d.qpos[:] = local
            forward()

    if first_pair and contacts(False):
        # Secondary overlaps can prevent every single-pair search from
        # clearing the whole scene. Solve only the incident contacts first.
        d.qpos[:] = origin
        forward()
        for _ in range(5):
            if not contacts(False):
                break
            pair = tuple(
                map(int, bodies[min(contacts(False), key=lambda c: c.dist).geom])
            )
            a, b = pair
            targets = {i for i in pair if i in free}
            if not targets:
                break
            start = d.qpos.copy()
            axis = d.xpos[b, :2] - d.xpos[a, :2]
            angle = np.arctan2(axis[1], axis[0])
            for radius in np.arange(0.002, 0.082, 0.002):
                for turn in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
                    t = angle + np.deg2rad(turn)
                    move = radius * np.array([np.cos(t), np.sin(t)])
                    for body, sign in ((a, -1), (b, 1)):
                        if body in targets:
                            i = free[body]
                            d.qpos[i : i + 2] = start[i : i + 2] + move * sign
                    forward()
                    if not any(
                        targets.intersection(bodies[k.geom]) for k in contacts(False)
                    ):
                        break
                else:
                    continue
                break
            else:
                break

    # Retract the perturbed Panda toward the corresponding unperturbed pose.
    if contacts(True):
        target = (
            e.states[e.episode][1:8]
            if e.variant_pose
            else np.array([0, -0.4, 0, -2.4, 0, 2.0, 0.78])
        )
        for alpha in np.linspace(0.025, 1, 40):
            d.qpos[:7] = (1 - alpha) * origin[:7] + alpha * target
            forward()
            if not contacts(True):
                t = min(1.0, alpha + 0.05)
                d.qpos[:7] = (1 - t) * origin[:7] + t * target
                forward()
                if not contacts(True):
                    break
    if not (contacts(True) or contacts(False)):
        # A published free body can start >10 cm above its support. Lower
        # free assemblies together until each makes its first contact.
        clear = d.qpos.copy()
        moving = set(free)
        for _ in range(140):
            if not moving:
                break
            for b in moving:
                d.qpos[free[b] + 2] -= 0.002
            forward()
            while moving:
                blocked = set()
                for c in d.contact:
                    if c.efc_address >= 0 and c.dist < -1e-7:
                        blocked.update(moving.intersection(bodies[c.geom]))
                if not blocked:
                    break
                moving -= blocked
                for b in blocked:
                    d.qpos[free[b] + 2] += 0.002
                forward()
        # No support found within the search range. Do not lower those bodies.
        if moving:
            for b in moving:
                d.qpos[free[b] + 2] = clear[free[b] + 2]
            forward()
        if contacts(True) or contacts(False):
            d.qpos[:] = clear
            forward()
    if (
        e.family == "plus"
        and "_add_" in e.task.name
        and not (contacts(False) or contacts(True))
    ):
        # Elevated distractors can catch on a book or stove during the
        # vertical sweep. Seek a lower, unobstructed support close by.
        for body, i in free.items():
            point = d.qpos[i : i + 3]
            if origin[i + 2] < 1.1 or point[2] < 1.03:
                continue
            high = point.copy()
            for radius in np.arange(0.01, 0.10, 0.01):
                for t in np.arange(12) * np.pi / 6:
                    xy = high[:2] + radius * np.array([np.cos(t), np.sin(t)])
                    if np.max(np.abs(xy)) > 0.35:
                        continue
                    point[:2] = xy
                    for n in range(1, 106):
                        point[2] = high[2] - n * 0.002
                        forward()
                        if contacts(False) or contacts(True):
                            break
                    else:
                        continue
                    if n > 10 and any(
                        m.body(m.geom_bodyid[g]).name
                        in {
                            "table",
                            "study_table",
                            "study_table_col",
                            "living_room_table",
                            "living_room_table_col",
                            "kitchen_table",
                            "kitchen_table_col",
                        }
                        for c in contacts(False)
                        for g in c.geom
                    ):
                        point[2] += 0.002
                        forward()
                        if not (contacts(False) or contacts(True)):
                            break
                else:
                    continue
                break
            else:
                point[:] = high
                forward()

    delta = d.qpos - origin
    changed = {
        m.body(b).name: np.round(delta[i : i + 3] * 1000, 6).tolist()
        for b, i in free.items()
        if np.any(delta[i : i + 3])
    }
    result = {
        "object_mm": changed,
        "arm_rad": delta[:7].round(7).tolist() if delta[:7].any() else [],
    }
    if (
        any(np.linalg.norm(x[:2]) > 100 or abs(x[2]) > 280 for x in changed.values())
        or np.abs(delta[:7]).max() > 0.5
        or contacts(True)
        or contacts(False)
    ):
        if rack is not None:
            rack.pos[:] = old
        return e.env.set_init_state(state), {"rejected": True}
    if rack is not None:
        result["fixture_mm"] = {
            rack.name: np.round((rack.pos - old) * 1000, 6).tolist()
        }
    state[1 : 1 + m.nq] = d.qpos
    return e.env.set_init_state(state), result


class ClearanceRejected(ValueError):
    """A corrected layout failed one or more explicit preflight checks."""


def failed_predicates(base, field):
    """Return unfulfilled BDDL atoms using the active upstream evaluator."""
    return [
        ":".join(atom)
        for atom in base.parsed_problem[field]
        if not base._eval_predicate(atom)
    ]


def check_clearance(e, previous_goals, previous_missing, boxes, obs):
    """Refuse a modified layout instead of changing the requested episode."""
    from . import libero_regions
    from .diagnostics import deepest

    base = e.env.env

    prior = libero_regions.missing(e, boxes)
    v3 = getattr(e, "reset_v3", False)
    if v3:
        from . import libero_reset

        boxes = libero_reset.movable_boxes(e, boxes)
    obs, shifts = libero_regions.adjust(e, boxes, obs)
    if v3:
        obs, shifts = libero_reset.stacks(e, boxes, obs, shifts)

    if getattr(e, "support_v2", False):
        from .libero_seat import seat

        obs, dz = seat(e, boxes, obs)
        e.clearance["support_v2"] = {"seat_mm": dz}
    missing = libero_regions.missing(e, boxes)
    if v3:
        obs, missing = libero_reset.check(e, boxes, obs)
    current = failed_predicates(base, "goal_state")
    depth = deepest(e).get("depth_mm", 0.0)
    reasons = []
    if e.clearance.get("rejected"):
        reasons.append("projection rejected")
    if not np.isfinite(depth) or depth > 5:
        reasons.append("active penetration above 5 mm")
    if missing:
        reasons.append("initial predicates false: " + ", ".join(missing))
    if previous_goals != current:
        reasons.append("goal truth changed")
    if not current or e.env.check_success():
        reasons.append("already successful at reset")
    if not np.isfinite(e.data.qacc).all() or e.data.warning.number.any():
        reasons.append("invalid dynamics")
    e.clearance["strict"] = {
        "initial_failed": missing,
        "original_failed": previous_missing,
        "pre_adjustment_failed": prior,
        "correction_xy_mm": shifts,
        "literal_initial_failed": failed_predicates(base, "initial_state"),
        "goal_failed_before": previous_goals,
        "goal_failed_after": current,
        "depth_mm": depth,
        "reasons": reasons,
    }
    if reasons:
        raise ClearanceRejected(f"Episode {e.episode}: " + " / ".join(reasons))
    return obs
