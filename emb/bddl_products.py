"""Preallocated free bodies for BDDL products; source meshes are never read."""

from xml.etree.ElementTree import SubElement as add

import mujoco as mj
import numpy as np

from .bddl_fabric import flex_id
from .x5 import vec


def reserve(e, positions):
    """Place disabled slots under the ground plane; omit these from camera framing."""
    outputs = next((d["outputs"] for d in e.specs.values() if "outputs" in d), {})
    for i, (n, (syn, size, mass)) in enumerate(outputs.items()):
        e.specs[n] = {
            "size": np.array(size),
            "mass": mass,
            "kind": syn.split(".")[0],
            "ground": False,
            "button": False,
            "fixed": False,
            "box": False,
            "table": False,
            "lid": False,
            "reserved": True,
            "product_syn": syn,
        }
        positions[n] = np.array([0.0, 0.0, -2.0 - i])


def decorate(world, specs):
    for n, d in specs.items():
        b = world.find(f"body[@name='{n}']")
        if d.get("reserved"):
            b.set("gravcomp", "1")
        if b is None or not d.get("process"):
            continue
        x, y, z = d["size"] / 2
        if d["box"]:
            add(
                b,
                "site",
                name=n + "_level",
                type="cylinder" if d.get("round") else "box",
                size=vec(
                    [0.85 * x, 0.001] if d.get("round") else [0.84 * x, 0.84 * y, 0.001]
                ),
                group="1",
                rgba=".16 .61 .84 0",
            )
        add(
            b,
            "site",
            name=n + "_film",
            type="ellipsoid",
            size=vec([0.6 * x, 0.55 * y, 0.001]),
            pos=vec([0, 0, z + 0.001]),
            group="1",
            rgba=".35 .19 .055 0",
        )


def visible(p):
    e = p.e
    for n, i in p.textiles.items():
        wet = min(1.0, sum(p.saturation[n].values()))
        dirty = 0.0 if e.patches else min(1.0, sum(p.coatings[n].values()))
        base = e.dry_colors[i, :3]
        e.model.flex_rgba[i, :3] = (1 - 0.35 * wet) * base * (
            1 - 0.42 * dirty
        ) + dirty * np.array([0.14, 0.06, 0.02])
    for n, sites in p.marks.items():
        mark, level = sites
        wet = sum(p.saturation[n].values())
        covered = sum(p.coatings[n].values()) if not e.patches else 0
        if wet and not covered:
            mark.rgba[:3] = [0.1, 0.55, 0.81]
        else:
            mark.rgba[:3] = [0.36, 0.21, 0.048]
        mark.rgba[3] = min(0.85, covered + wet)
        if level is not None:
            amount = sum(p.contents[n].values())
            level.rgba[3] = 0.68 if amount > 0.01 else 0
            h = e.specs[n]["size"][2] / 2 - 0.01
            level.pos[2] = -h + min(1, amount) * h * 1.85


def hide(p, n, enabled):
    m, d = p.e.model, p.e.data
    body = m.body(n)
    # Only simple free products and simple raw solids are converted.
    g = slice(body.geomadr[0], body.geomadr[0] + body.geomnum[0])
    if enabled:
        p.inactive.discard(n)
        m.geom_contype[g] = 1
        m.geom_conaffinity[g] = 1
        m.geom_rgba[g, 3] = 1
        m.body_gravcomp[body.id] = 0
    else:
        p.inactive.add(n)
        m.geom_contype[g] = 0
        m.geom_conaffinity[g] = 0
        m.geom_rgba[g, 3] = 0
        m.body_gravcomp[body.id] = 1
        d.joint(n).qpos[:3] = [0, 0, -2 - body.id]
        d.joint(n).qvel[:] = 0


def reset(p):
    e = p.e
    p.inactive = set()
    p.slots = {}
    p.marks = {}
    p.textiles = {}
    if not hasattr(e, "dry_colors") or e.color_model is not e.model:
        e.dry_colors = e.model.flex_rgba.copy()
        e.color_model = e.model
    for n, s in e.specs.items():
        if s.get("reserved"):
            p.slots[n] = p.syn[n]
            hide(p, n, False)
        if s.get("process"):
            i = flex_id(e.model, n)
            if i >= 0:
                p.textiles[n] = i
                continue
            p.marks[n] = (
                e.model.site(n + "_film"),
                e.model.site(n + "_level") if s["box"] else None,
            )
    if p.slots:
        for n, s in e.specs.items():
            if not s.get("reserved") and simple(s):
                hide(p, n, True)
    visible(p)


def simple(s):
    return not (
        s["fixed"]
        or s["button"]
        or s["lid"]
        or s["box"]
        or s.get("cloth")
        or s.get("textile")
        or s.get("fabric")
    )


def produce(p, n, solids, r, slice_body=False):
    """Stage a batch and roll back on >2 mm overlap. Never spawn at the goal."""
    e = p.e
    out, count = next(iter(r["output_synsets"].items()))
    slots = [
        x
        for x, v in p.slots.items()
        if v == out and x in p.inactive and x not in p.transformed
    ][:count]
    if len(slots) != count or any(not simple(e.specs[x]) for x in solids):
        return False
    center = p.pos[n].copy()
    rot = p.rot[n].copy()
    quat = e.data.body(n).xquat.copy()
    velocity = e.data.body(n).cvel[3:].copy()
    half = p.half[slots[0]]
    nx = int(np.ceil(np.sqrt(count)))
    ny = int(np.ceil(count / nx))
    if slice_body:
        z = 0.0
    else:
        bottom = -p.half[n][2] + 0.01 if n in p.openings else p.half[n][2]
        z = bottom + half[2] + 0.001
        if n in p.openings and (
            np.any(half[:2] * [nx, ny] + 0.011 > p.half[n][:2])
            or z + half[2] > p.half[n][2]
        ):
            return False
    old = {
        s: (e.data.joint(s).qpos.copy(), e.data.joint(s).qvel.copy()) for s in solids
    }
    for s in solids:
        hide(p, s, False)
    for k, x in enumerate(slots):
        hide(p, x, True)
        a, b = k % nx - (nx - 1) / 2, k // nx - (ny - 1) / 2
        joint = e.data.joint(x)
        joint.qpos[:] = np.r_[
            center
            + rot @ np.array([a * (2 * half[0] + 0.002), b * (2 * half[1] + 0.002), z]),
            quat,
        ]
        joint.qvel[:] = np.r_[velocity, 0, 0, 0]
    mj.mj_forward(e.model, e.data)
    ids = {e.model.body(s).id for s in slots}
    if any(
        c.dist < -0.002 and ids.intersection(e.model.geom_bodyid[c.geom[c.geom >= 0]])
        for c in e.data.contact
    ):
        for x in slots:
            hide(p, x, False)
        for s, (q, v) in old.items():
            hide(p, s, True)
            e.data.joint(s).qpos[:] = q
            e.data.joint(s).qvel[:] = v
        mj.mj_forward(e.model, e.data)
        return False
    for x in slots:
        p.temperature[x] = p.temperature[n]
        if slice_body and n in p.cooked:
            p.cooked.add(x)
        for k, v in (r.get("output_states") or {}).get(out, []):
            if k == "cooked" and v:
                p.cooked.add(x)
            if k == "hot" and v:
                p.temperature[x] = 75.0
    for raw in solids:
        p.transformed[raw] = out
    p.note("created", n, out)
    return True
