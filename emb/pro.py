"""Interpret the extended PRO dataset's perturbation_config in MuJoCo."""

import copy
import xml.etree.ElementTree as ET
from functools import lru_cache

import mujoco as mj
import numpy as np
from bddl.parsing import scan_tokens


@lru_cache(maxsize=512)
def config(path):
    for group in scan_tokens(filename=str(path)):
        if isinstance(group, list) and group[0] == ":perturbation_config":
            return {
                node[0][1:]: {k[0][1:]: k[1:] for k in node[1:]}
                for node in group[1:]
                if node[1] == [":enabled", "true"]
            }
    return {}


def scale_map(cfg):
    for k, key in [("object_shape", "target"), ("object_placement", "targets")]:
        if k in cfg:
            return {n + "_main": float(cfg[k]["mesh_scale"][0]) for n in cfg[k][key]}
    return {}


def transform(xml, path):
    cfg = config(path)
    if not cfg:
        return xml
    root = ET.fromstring(xml)

    def multiply(node, attr, factor):
        if attr in node.attrib:
            node.set(
                attr, " ".join(str(float(x) * factor) for x in node.get(attr).split())
            )

    for name, scale in scale_map(cfg).items():
        obj = root.find(f'.//body[@name="{name}"]')
        if obj is None:
            raise KeyError(name)
        meshes = set()
        for child in obj.iter():
            if child is not obj:
                multiply(child, "pos", scale)
            if child.tag in ("geom", "site"):
                multiply(child, "size", scale)
                multiply(child, "fromto", scale)
                if child.get("mesh"):
                    meshes.add(child.get("mesh"))
            if child.tag in ("geom", "inertial"):
                multiply(child, "mass", scale**3)
                multiply(child, "diaginertia", scale**5)
        for node in root.findall("./asset/mesh"):
            if node.get("name") in meshes:
                if "scale" not in node.attrib:
                    node.set("scale", "1 1 1")
                multiply(node, "scale", scale)
        if "object_placement" in cfg:
            # A pinned visual occluder must not impart impulses.
            obj.set("gravcomp", "1")
            for g in obj.iter("geom"):
                g.set("contype", "0")
                g.set("conaffinity", "0")
    if "object_appearance" in cfg:
        C = cfg["object_appearance"]
        for name in C["targets"]:
            obj = root.find(f'.//body[@name="{name}_main"]')
            if obj is None:
                raise KeyError(name)
            for g in obj.iter("geom"):
                if g.get("group") == "1":
                    g.attrib.pop("material", None)
                    g.set("rgba", " ".join(C["rgba"]))
    return ET.tostring(root, encoding="unicode")


def vec(c, k):
    return np.array(c[k], dtype=float)


def setup(e):
    m = e.model
    cfg = e.cfg
    if "camera" in cfg:
        c = cfg["camera"]
        cam = m.camera(c["name"][0])
        cam.pos[:] = vec(c, "pos")
        cam.quat[:] = vec(c, "quat") / np.linalg.norm(vec(c, "quat"))
    if "lighting" in cfg:
        for attr in ("ambient", "diffuse", "specular"):
            getattr(m, "light_" + attr)[:] = vec(cfg["lighting"], attr)
    e.fixed = {}
    for k in ("runtime_move", "initial_pose"):
        if k in cfg:
            name = cfg[k]["object" if k == "runtime_move" else "target"][0] + "_main"
            b = m.body(name)
            if b.jntnum[0] == 0:
                e.fixed[name] = (b.pos.copy(), b.quat.copy())


def address(m, name):
    b = m.body(name)
    j = int(b.jntadr[0])
    if j < 0 or m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected free joint for " + name)
    return m.jnt_qposadr[j], m.jnt_dofadr[j]


def move(e, state, name, delta, yaw=0):
    name += "_main"
    if name in e.fixed:
        b = e.model.body(name)
        p, q = b.pos, b.quat
    else:
        i, _ = address(e.model, name)
        p, q = state[1 + i : 4 + i], state[4 + i : 8 + i]
    p[:2] += delta
    if yaw:
        mj.mju_mulQuat(q, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), q.copy())


def initialize(e, state):
    e.moved = False
    m = e.model
    for n, (p, q) in e.fixed.items():
        m.body(n).pos[:] = p
        m.body(n).quat[:] = q
    if "initial_pose" in e.cfg:
        c = e.cfg["initial_pose"]
        move(e, state, c["target"][0], vec(c, "delta_xy"), float(c["yaw"][0]))
    if "object_placement" in e.cfg:
        c = e.cfg["object_placement"]
        name = c["targets"][0] + "_main"
        i, v = address(m, name)
        if len(state) == 1 + m.nq + m.nv - 13:
            state = np.insert(state, 1 + i, [0, 0, 0, 1, 0, 0, 0])
            state = np.insert(state, 1 + m.nq + v, np.zeros(6))
        e.env.set_init_state(state)
        pos = e.data.body(c["reference"][0] + "_main").xpos.copy()
        offset = np.asarray(c["offsets_xy"][0][0], float)
        if getattr(e, "repair_occlusion", False):
            offset = place_occluder(e, c, pos, offset)
        pos[:2] += offset
        pos[2] += float(c["z_offset"][0])
        state[1 + i : 8 + i] = np.r_[pos, vec(c, "target_quat")]
        state[1 + m.nq + v : 1 + m.nq + v + 6] = 0
    return state


def check_destination(e, name, delta):
    """Test the actual PRO teleport endpoint without committing a state or changing reward."""
    from .libero_clearance import ClearanceRejected

    m = e.model
    target = name + "_main"
    bid = m.body(target).id
    trial = copy.copy(e.data)
    fixed = target in e.fixed
    if fixed:
        m = copy.copy(m)
        m.body_pos[bid, :2] += delta
    else:
        j, _ = address(m, target)
        trial.qpos[j : j + 2] += delta
    mj.mj_forward(m, trial)
    # Only inspect active contacts involving this object or its children.
    related = {bid}
    for i in range(bid + 1, m.nbody):
        if int(m.body_parentid[i]) in related:
            related.add(i)
    peak = 0.0
    pair = []
    for c in trial.contact:
        if c.efc_address < 0 or min(c.geom) < 0:
            continue
        bodies = m.geom_bodyid[c.geom]
        if not related.intersection(bodies) or -c.dist <= peak:
            continue
        peak = -float(c.dist)
        pair = [m.body(i).name for i in bodies]
    rejected = (
        peak > 0.005
        or not np.isfinite(trial.qacc).all()
        or bool(trial.warning.number.any())
    )
    e.runtime_move_check = {
        "step": e.steps + 1,
        "object": name,
        "bodies": pair,
        "depth_mm": peak * 1000,
        "rejected": rejected,
    }
    if rejected:
        raise ClearanceRejected(
            f"Invalid runtime move at action {e.steps + 1}: {pair}, {peak * 1000:.3f} mm"
        )


def before_step(e):
    c = e.cfg.get("runtime_move")
    if not c or e.moved:
        return
    n = c["object"][0]
    ee = e.data.site_xpos[e.env.robots[0].eef_site_id]
    distance = np.linalg.norm(ee - e.data.body(n + "_main").xpos)
    if distance <= float(c["distance_threshold"][0]) or e.steps >= int(
        c["fallback_step"][0]
    ):
        if getattr(e, "guard_runtime_move", False):
            check_destination(e, n, vec(c, "delta_xy"))
        state = np.r_[e.data.time, e.data.qpos, e.data.qvel]
        move(e, state, n, vec(c, "delta_xy"))
        e.env.set_init_state(state)
        e.moved = True


def place_occluder(e, c, anchor, offset):
    """Local planar clearance heuristic for an invisible-to-physics book."""

    def point(name):
        try:
            return e.data.body(name + "_main").xpos[:2].copy()
        except KeyError:
            return e.data.site(name).xpos[:2].copy()

    ref = anchor[:2]
    avoid = [point(n) for n in c.get("avoid_targets", [])]
    direction = vec(c, "front_direction")
    direction /= np.linalg.norm(direction)
    reference_min = float(c["min_reference_distance"][0])
    avoid_min = float(c.get("min_avoid_distance", [0])[0])
    between_ok = True
    if "between_object" in c:
        pt = point(c["between_object"][0])
        between_ok = bool(
            np.linalg.norm(pt - ref) >= float(c["min_between_distance"][0])
        )
        if between_ok and (pt - ref) @ direction > 0:
            direction = (pt - ref) / np.linalg.norm(pt - ref)
    side = np.array([-direction[1], direction[0]])
    candidates = [offset]
    if not between_ok:
        candidates.append(offset + vec(c, "between_delta_xy"))
    for distance in np.arange(0.005, 0.201, 0.005):
        for sign in (-1, 1):
            candidates.append(offset + sign * distance * side)

    def valid(x):
        return (
            x @ direction > 0
            and np.linalg.norm(x) >= reference_min
            and all(np.linalg.norm(ref + x - y) >= avoid_min for y in avoid)
        )

    choice = next((x for x in candidates if valid(x)), None)
    chosen = offset if choice is None else choice
    e.occlusion = {
        "avoids_centers": choice is not None,
        "between_separation_ok": between_ok,
        "adjustment_m": float(np.linalg.norm(chosen - offset)),
    }
    return chosen
