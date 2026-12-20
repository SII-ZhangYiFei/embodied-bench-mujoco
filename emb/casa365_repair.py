"""Opt-in corrections for the pinned RoboCasa365 v1.0 kitchen fixtures."""

import hashlib
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

# Each entry identifies an installation, not a task. Trim dimensions are
# in metres, with axis 0 across the panel, 2 vertical. +1 trims the high end.
_PANELS = {
    (33, 39): [
        ("singlecabinet_1_main_group_1_door", 0, 1, 0.012),
        ("singlecabinet_2_main_group_1_door", 0, -1, 0.002),
    ],
    (33, 5): [
        ("singlecabinet_1_main_group_1_door", 0, 1, 0.008),
        ("singlecabinet_2_main_group_1_door", 0, -1, 0.006),
    ],
    (21, 23): [
        ("cab_2_right_group_left_door", 2, -1, 0.032),
        ("cab_1_right_group_left_door", 2, -1, 0.032),
        ("cab_1_right_group_right_door", 2, -1, 0.032),
    ],
    (10, 25): [
        ("stack_left_left_group_1_door", 2, -1, 0.025),
        ("stack_right_left_group_1_door", 2, -1, 0.025),
    ],
}


def ordered_regions(get_regions):
    """Do not let XML node identities decide which side of a sink is sampled."""

    def stable(*args, **kwargs):
        regions = get_regions(*args, **kwargs)
        if len(regions) < 2 or kwargs.get("ref") is None:
            return regions
        values = sorted(
            regions.values(), key=lambda r: (tuple(r["offset"]), tuple(r["size"]))
        )
        return dict(zip(regions, values, strict=True))

    return stable


def _vector(node, key, default="0 0 0"):
    return np.fromstring(node.get(key, default), sep=" ")


def _write(node, key, v):
    node.set(key, " ".join(map(str, v)))


def trim(xml, scene, log):
    if scene not in _PANELS:
        return xml
    root = ET.fromstring(xml)
    for name, axis, side, amount in _PANELS[scene]:
        panel = root.find(f".//body[@name='{name}_main']")
        if panel is None:
            raise ValueError(f"Missing panel {name} in {scene}")
        geom = panel.find(f"./geom[@name='{name}_g1']")
        size = _vector(geom, "size")
        if geom.get("type") != "box" or amount > 0.10 * size[axis] * 2:
            raise ValueError(f"Unexpected panel geometry {name}")
        factor = 1 - amount / (2 * size[axis])
        # Keep the hinge, handle, frame and opposite edge fixed.
        for g in panel.findall("./geom"):
            pos = _vector(g, "pos")
            pos[axis] -= side * amount / 2
            _write(g, "pos", pos)
            if g.get("type") == "box":
                extent = _vector(g, "size")
                extent[axis] *= factor
                _write(g, "size", extent)
            elif g.get("type") == "mesh":
                mesh = g.get("mesh")
                if len(root.findall(f".//geom[@mesh='{mesh}']")) != 1:
                    raise ValueError("Panel mesh must be local to one door")
                asset = root.find(f"./asset/mesh[@name='{mesh}']")
                scale = _vector(asset, "scale", "1 1 1")
                scale[axis] *= factor
                _write(asset, "scale", scale)
            else:
                raise ValueError("Unsupported panel geom")
        log.append(
            {"panel": name, "axis": axis, "side": side, "trim_mm": 1000 * amount}
        )
    return ET.tostring(root, encoding="unicode")


def clear_handles(m, d, log):
    """Back off an open cabinet door if it intersects another door, wall or housing."""
    mj.mj_forward(m, d)
    hits = set()
    for c in d.contact:
        if c.dist >= -0.005:
            continue
        bodies = m.geom_bodyid[c.geom]
        names = [m.body(b).name for b in bodies]
        leaves = [name for name in names if "cabinet" in name and "door" in name]
        if not leaves or (
            len(leaves) == 1
            and not any(
                n.startswith(("wall_", "fridgefrenchdoor_housing_")) for n in names
            )
        ):
            continue
        for body in bodies:
            while body:
                joint = m.body_jntadr[body]
                if joint >= 0 and m.jnt_type[joint] == mj.mjtJoint.mjJNT_HINGE:
                    addr = m.jnt_qposadr[joint]
                    if abs(d.qpos[addr]) > 1.0:
                        hits.add(int(joint))
                    break
                body = m.body_parentid[body]
    if not hits:
        return
    selected = sorted(hits)
    addr = m.jnt_qposadr[selected]
    before = d.qpos[addr].copy()
    roots = m.jnt_bodyid[selected]
    affected = np.isin(m.body_weldid[m.geom_bodyid], roots)
    # Search in 1-degree increments. Reject positions that would touch
    # any other collider on that leaf, including a placed object.
    for degrees in range(1, 31):
        d.qpos[addr] = before - np.sign(before) * np.deg2rad(degrees)
        mj.mj_forward(m, d)
        if not any(c.dist < 0 and affected[c.geom].any() for c in d.contact):
            log.append(
                {"hinges": [m.joint(j).name for j in selected], "backoff_deg": degrees}
            )
            return
    d.qpos[addr] = before
    mj.mj_forward(m, d)
    log.append({"unresolved": [m.joint(j).name for j in selected]})


def install(e, log):
    from robocasa.models.fixtures.counter import Counter

    setup = e._setup_model

    def stable_setup():
        setup()
        for fixture in e.fixtures.values():
            if isinstance(fixture, Counter):
                fixture.get_reset_regions = ordered_regions(fixture.get_reset_regions)

    e._setup_model = stable_setup
    e.set_xml_processor(lambda xml: trim(xml, (int(e.layout_id), int(e.style_id)), log))


def clear_placements(e, m, d, log):
    """Fix audited placement patterns before the first dynamics step."""
    if not any(c.dist < -0.005 for c in d.contact):
        return
    scene = (int(e.layout_id), int(e.style_id))
    pairs = [
        tuple(m.geom(g).name for g in c.geom) for c in d.contact if c.dist < -0.005
    ]
    row = {}
    if (
        scene == (40, 2)
        and hasattr(e, "stove")
        and any(
            any(name.startswith("saucepan_g") for name in pair)
            and any(name.startswith("fridge") for name in pair)
            for pair in pairs
        )
    ):
        # Mirror the yaw in the stove frame into the other allowed interval.
        joint = m.joint("saucepan_joint0").id
        if m.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
            return
        a = m.jnt_qposadr[joint] + 3
        idx = np.arange(a, a + 4)
        old = d.qpos[idx].copy()
        if not np.allclose(old[1:3], 0):
            return
        yaw = 2 * np.arctan2(old[3], old[0])
        relative = (yaw - e.stove.rot + np.pi) % (2 * np.pi) - np.pi
        if not np.pi / 4 <= abs(relative) <= 3 * np.pi / 8:
            return
        half = (e.stove.rot - relative) / 2
        d.qpos[idx] = [np.cos(half), 0, 0, np.sin(half)]
        row = {
            "object": "saucepan",
            "stove_yaw_before_deg": float(np.rad2deg(relative)),
            "stove_yaw_after_deg": float(-np.rad2deg(relative)),
        }
    elif (
        scene == (37, 46)
        and "cake_container" in e.objects
        and any(
            any(name.startswith("cake_g") for name in pair)
            and any(name.startswith("oven_") for name in pair)
            for pair in pairs
        )
    ):
        # The upper rack cuts into the top of the cake. Lower both objects
        # together within the available free drop above the supporting rack.
        joints = [m.joint(name + "_joint0").id for name in ("cake", "cake_container")]
        if not np.all(m.jnt_type[joints] == mj.mjtJoint.mjJNT_FREE):
            return
        idx = m.jnt_qposadr[joints] + 2
        old = d.qpos[idx].copy()
        d.qpos[idx] -= 0.007
        row = {"objects": ["cake", "cake_container"], "dz_mm": -7}
    else:
        return
    row["before_mm"] = round(max(-1000 * c.dist for c in d.contact), 4)
    mj.mj_forward(m, d)
    if any(c.dist < -0.001 for c in d.contact):
        d.qpos[idx] = old
        mj.mj_forward(m, d)
        log.append({"unresolved": row})
        return
    log.append(row)


def before_settle(e, log):
    step = e.sim.step1

    def first_step():
        e.sim.step1 = step
        m, d = e.sim.model._model, e.sim.data._data
        clear_handles(m, d, log)
        clear_placements(e, m, d, log)
        # Compare complete pre-settle poses and velocities across profiles.
        e.initial_pose_hash = hashlib.sha256(
            np.r_[d.qpos, d.qvel].tobytes()
        ).hexdigest()
        e.initial_depth_mm = round(max([0.0] + [-1000 * c.dist for c in d.contact]), 4)
        return step()

    e.sim.step1 = first_step
