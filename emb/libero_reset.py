"""Independent support evidence for structurally incompatible initial On atoms.

Do not move a goal site, replace a predicate, inflate a collision mesh or
advance time. Literal upstream failures remain observable on the live scene.
"""

import itertools

import mujoco as mj
import numpy as np

from .libero_regions import inside, missing
from .libero_seat import vertical_support


def movable_boxes(e, boxes):
    """Exclude PRO's pinned rendering prop from sampled *physical* objects."""
    pinned = e.cfg.get("object_placement", {}).get("targets", [])
    return {k: v for k, v in boxes.items() if k.split(":")[1] not in pinned}


def stacks(e, boxes, obs, shifts):
    """Retry rejected horizontal corrections with directly supported children."""
    if shifts or all(inside(e.data.xpos[b, :2], bb) for b, bb in boxes.values()):
        return obs, shifts
    m, d, base = e.model, e.data, e.env.env
    state = e.env.get_sim_state().copy()
    q = state[1 : 1 + m.nq]
    changes = {}
    for b, bounds in boxes.values():
        if len(bounds) != 1 or inside(d.xpos[b, :2], bounds):
            continue
        bb = bounds[0]
        pad = np.minimum(1e-6, (bb[1] - bb[0]) / 2)
        xy = d.xpos[b, :2]
        v = np.clip(xy, bb[0] + pad, bb[1] - pad) - xy
        if np.linalg.norm(v) > 0.030:
            return obs, shifts
        changes[b] = v
    for atom in base.parsed_problem["initial_state"]:
        if atom[0] != "on" or ":".join(atom) in boxes:
            continue
        obj = base.obj_body_id.get(atom[1])
        site = base.object_states_dict[atom[2]]
        parent = base.obj_body_id.get(getattr(site, "parent_name", None) or atom[2])
        if parent in changes and obj is not None:
            changes[obj] = changes[parent]
    if not changes:
        return obs, shifts
    for body, v in changes.items():
        j = m.body_jntadr[body]
        if j < 0 or m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
            return obs, shifts
        i = m.jnt_qposadr[j]
        q[i : i + 2] += v
    before = e.env.get_sim_state().copy()
    obs = e.env.set_init_state(state)
    contacts = [c for c in d.contact if c.efc_address >= 0 and c.dist < -1e-7]
    depth_changes = {}
    if contacts:
        roots = m.body_rootid[m.geom_bodyid]
        a, b = map(int, roots[min(contacts, key=lambda c: c.dist).geom])
        bounds = {
            k: bb[0]
            for k, bb in boxes.values()
            if len(bb) == 1
            and m.body_jntadr[k] >= 0
            and m.jnt_type[m.body_jntadr[k]] == mj.mjtJoint.mjJNT_FREE
        }
        if a == b or a not in bounds or b not in bounds:
            return e.env.set_init_state(before), shifts

        def candidates(body):
            idx = m.jnt_qposadr[m.body_jntadr[body]]
            center = before[idx + 1 : idx + 3]
            bb = bounds[body]
            pad = np.minimum(1e-6, (bb[1] - bb[0]) / 2)
            grid = np.linspace(bb[0] + pad, bb[1] - pad, 5)
            for xy in itertools.product(*grid.T):
                diff = xy - center
                if np.linalg.norm(diff) <= 0.030:
                    yield (np.linalg.norm(diff), np.array(xy), diff)

        pairs = itertools.product(candidates(a), candidates(b))
        for l, r in sorted(pairs, key=lambda pair: pair[0][0] + pair[1][0]):
            for body, choice in ((a, l), (b, r)):
                i = m.jnt_qposadr[m.body_jntadr[body]]
                d.qpos[i : i + 2] = choice[1]
                changes[body] = choice[2]
            mj.mj_fwdPosition(m, d)
            if not any(c.efc_address >= 0 and c.dist < -1e-7 for c in d.contact):
                break
        else:
            return e.env.set_init_state(before), shifts
    for body in sorted(changes, key=lambda k: d.xpos[k, 2]):
        z = m.jnt_qposadr[m.body_jntadr[body]] + 2
        original = d.qpos[z]
        # A tiny lateral correction can leave a box propped on the rim of
        # a neighbour. Seek an unobstructed support within its own region.
        origin = before[z - 1 : z + 1]
        points = [d.qpos[z - 2 : z].copy()]
        for candidate, bb in boxes.values():
            if body != candidate or len(bb) != 1:
                continue
            pad = np.minimum(1e-6, (bb[0, 1] - bb[0, 0]) / 2)
            grid = np.linspace(bb[0, 0] + pad, bb[0, 1] - pad, 5)
            points.extend(
                sorted(
                    itertools.product(*grid.T), key=lambda p: np.linalg.norm(p - origin)
                )
            )
        ok = False
        for xy in points:
            if np.linalg.norm(xy - origin) > 0.030:
                continue
            d.qpos[z - 2 : z] = xy
            for j in range(11):
                d.qpos[z] = original - 0.002 * j
                mj.mj_fwdPosition(m, d)
                if any(c.efc_address >= 0 and c.dist < -1e-7 for c in d.contact):
                    break
                if supporting(e, body)["ok"]:
                    changes[body] = xy - origin
                    ok = True
                    break
            if ok:
                break
        if not ok:
            return e.env.set_init_state(before), shifts
        if original != d.qpos[z]:
            depth_changes[m.body(body).name] = 1000 * (d.qpos[z] - original)
    if any(c.efc_address >= 0 and c.dist < -1e-7 for c in d.contact):
        return e.env.set_init_state(before), shifts
    obs = e.env.set_init_state(e.env.get_sim_state().copy())
    e.clearance["stack_translation"] = {"vertical_mm": depth_changes}
    return obs, {m.body(b).name: (v * 1000).tolist() for b, v in changes.items()}


def pin(e, obs):
    """Restore the PRO position from the corrected reference, never the parking site."""
    from .pro import address, vec

    c = e.cfg.get("object_placement")
    if not c:
        return obs, {}
    if (
        c.get("mode") != ["front_occlusion"]
        or c.get("pin_targets") != ["true"]
        or len(c["targets"]) != 1
    ):
        raise ValueError("Unsupported PRO placement mode")
    m, d = e.model, e.data
    target = c["targets"][0]
    name = target + "_main"
    b = m.body(name).id
    i, v = address(m, name)
    ref = d.body(c["reference"][0] + "_main").xpos
    offset = np.asarray(c["offsets_xy"][0][0], float)
    desired = ref + np.r_[offset, float(c["z_offset"][0])]
    delta = desired - d.xpos[b]
    if np.any(delta):
        state = e.env.get_sim_state().copy()
        state[i + 1 : i + 4] = desired
        obs = e.env.set_init_state(state)
    geoms = m.body_rootid[m.geom_bodyid] == b
    ok = bool(
        not (m.geom_contype[geoms].any() or m.geom_conaffinity[geoms].any())
        and m.body_gravcomp[b] == 1
        and not d.qvel[v : v + 6].any()
        and np.allclose(d.qpos[i + 3 : i + 7], vec(c, "target_quat"), atol=1e-8)
        and np.allclose(d.xpos[b], desired, atol=1e-8, rtol=0)
        and offset @ vec(c, "front_direction") > 0
        and np.linalg.norm(offset) >= float(c["min_reference_distance"][0])
    )
    return obs, {
        target: {"kind": "pinned_visual", "delta_mm": (1000 * delta).tolist(), "ok": ok}
    }


def supporting(e, body, parent=None):
    """Find the first active contact under a body within one coarse sweep interval."""
    m, d = e.model, e.data
    j = m.body_jntadr[body]
    if j < 0 or m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
        return {
            "kind": "fixed",
            "ok": bool(m.body_weldid[body] == 0 and parent is None),
        }
    z = m.jnt_qposadr[j] + 2
    old = d.qpos[z]
    roots = m.body_rootid[m.geom_bodyid]

    def contacts(drop):
        d.qpos[z] = old - drop
        mj.mj_fwdPosition(m, d)
        return [
            c
            for c in d.contact
            if c.efc_address >= 0 and c.dist < 0 and body in roots[c.geom]
        ]

    result = {"kind": "first_contact", "ok": False}
    try:
        lo, hi = 0.0, 0.0021
        hits = contacts(0.0)
        if hits:
            hi = 0.0
        else:
            if not contacts(hi):
                return result
            while hi - lo > 1e-8:
                mid = (lo + hi) / 2
                if contacts(mid):
                    hi = mid
                else:
                    lo = mid
            hits = contacts(hi)
        for c in hits:
            second = roots[c.geom2] == body
            other = roots[c.geom1 if second else c.geom2]
            if (
                other == body
                or other == m.body("robot0_base").id
                or not vertical_support(c, second)
            ):
                continue
            if parent is not None and parent != other:
                continue
            result.update(ok=True, body=m.body(other).name, gap_mm=1000 * hi)
            break
        return result
    finally:
        d.qpos[z] = old
        mj.mj_fwdPosition(m, d)


def microwave(e, atom, obs):
    """Require physical contact at the declared top attachment with its XY footprint."""
    base, m, d = e.env.env, e.model, e.data
    _, obj, name = atom
    b = base.obj_body_id[obj]
    site = d.site(name)
    delta = site.xmat.reshape(3, 3) @ (d.xpos[b] - site.xpos)
    size = base.object_sites_dict[name].size
    parent = base.obj_body_id[base.object_states_dict[name].parent_name]
    if not (
        np.all(np.abs(delta[:2]) < size[:2]) and -0.02 < delta[2] < size[2] - 0.005
    ):
        return obs, {"kind": "top_site", "ok": False}
    r = supporting(e, b, parent)
    if r["ok"]:
        state = e.env.get_sim_state().copy()
        state[1 + m.jnt_qposadr[m.body_jntadr[b]] + 2] -= r["gap_mm"] / 1000
        obs = e.env.set_init_state(state)
        r["ok"] = bool(
            base.check_contact(
                base.get_object(obj),
                base.get_object(base.object_states_dict[name].parent_name),
            )
        )
        r["kind"] = "top_site"
    return obs, r


def check(e, boxes, obs):
    """Keep the raw predicates and require independent evidence for exceptions."""
    base = e.env.env
    obs, pinned = pin(e, obs)
    facts = {}
    failures = missing(e, boxes)
    for atom in base.parsed_problem["initial_state"]:
        if atom[0] != "on":
            continue
        key = ":".join(atom)
        obj, name = atom[1:]
        if obj in pinned:
            facts[key] = pinned[obj]
        elif (
            name == "microwave_1_top_side" and obj == "white_bowl_1" and key in failures
        ):
            obs, facts[key] = microwave(e, atom, obs)
        elif key in boxes and not base._eval_predicate(atom):
            body, bb = boxes[key]
            if not inside(e.data.xpos[body, :2], bb):
                continue
            facts[key] = supporting(e, body)
            facts[key]["translated"] = obj in e.cfg.get("initial_pose", {}).get(
                "target", []
            )
    raw = missing(e, boxes)
    failures = [k for k in raw if not facts.get(k, {}).get("ok")]
    failures.extend(k for k, r in facts.items() if not r["ok"] and k not in failures)
    e.clearance["reset_v3"] = {
        "evidence": facts,
        "sampling_failed_before_exceptions": raw,
    }
    if facts:
        # Position-only probe calls do not restore constraint forces.
        mj.mj_forward(e.model, e.data)
    return obs, failures


def site_frame(e, obs):
    """Generate PRO fixture placements from their current, not stale, world pose."""
    m, d, base = e.model, e.data, e.env.env
    changes = {}
    state = e.env.get_sim_state().copy()
    for atom in base.parsed_problem["initial_state"]:
        if atom[0] not in ("on", "in") or atom[2] not in base.object_sites_dict:
            continue
        kind, obj, name = atom
        parent = base.object_states_dict[name].parent_name
        if parent not in base.fixtures_dict or base._eval_predicate(atom):
            continue
        b = base.obj_body_id[obj]
        j = m.body_jntadr[b]
        if j < 0 or m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
            continue
        site = d.site(name)
        position = site.xpos.copy()
        if np.linalg.norm(d.xpos[b] - position) < 0.25:
            continue
        if kind == "on":
            position[2] += 0.080
        changes[obj] = (1000 * (position - d.xpos[b])).tolist()
        i = m.jnt_qposadr[j] + 1
        state[i : i + 3] = position
    if changes:
        obs = e.env.set_init_state(state)
    return obs, changes
