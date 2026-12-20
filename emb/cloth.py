"""Flexible panel models based on the source garment's semantic vertex positions."""

import json
from functools import lru_cache
from xml.etree.ElementTree import SubElement as add

import numpy as np

from emb.adult import ADULT, SIZED

from . import adult, cotton, sewn
from .dojo_assets import folder, rotation
from .x5 import vec


@lru_cache(maxsize=16)
def markers(path):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path / "object.usdz"))
    (mesh,) = (UsdGeom.Mesh(o) for o in stage.Traverse() if o.GetTypeName() == "Mesh")
    v = np.asarray(mesh.GetPointsAttr().Get())
    f = json.loads((path / "metadata.json").read_text())["passive"]["functional"]
    return {n: v[p["id"], :2].mean(0).astype(float) for n, p in f.items() if p["id"]}


def flat_panel(m, w, y0, y1, subdivisions):
    pts = []
    faces = []

    def point(v):
        pts.append(v)
        return len(pts) - 1

    def strip(a, b):
        for i in range(len(a) - 1):
            faces.extend([[a[i], b[i], b[i + 1]], [a[i], b[i + 1], a[i + 1]]])

    rows = []
    for y in np.linspace(y0, y1, 9 * subdivisions + 1):
        row = [point([x, y]) for x in np.linspace(-w, w, 7 * subdivisions + 1)]
        if rows:
            strip(row, rows[-1])
        rows.append(row)
    for sign, side in [(-1, "left"), (1, "right")]:
        prev = [r[0 if sign < 0 else -1] for r in rows[-(3 * subdivisions + 1) :]]
        start = np.array([pts[j] for j in prev])
        end = m[side + "_sleeve"] + np.linspace(-1, 1, 3 * subdivisions + 1)[
            :, None
        ] * [
            0.027 * sign,
            0.026,
        ]
        for a in np.linspace(0, 1, 7 * subdivisions + 1)[1:]:
            current = [point(v) for v in (1 - a) * start + a * end]
            strip(*([prev, current] if sign > 0 else [current, prev]))
            prev = current
    return np.asarray(pts), np.asarray(faces)


def pattern(layout, cloth="flex"):
    """Subdivide each original interval while keeping semantic landmark targets."""
    if cloth in ADULT:
        return adult.pattern(cloth, layout.get("_adult_seed", 0))
    subdivisions = 1 if cloth == "legacy" else 2
    o = layout["Garment"]["Top_Long"][0]
    m = markers(folder("Garment", o))
    w = max(abs(m[side + "_chest"][0]) for side in ("left", "right")) + 0.012
    y0 = m["left_hem"][1] - 0.01
    y1 = m["left_shoulder"][1] + 0.018
    if cloth in (
        "sewn",
        "sewn_contact",
        "sewn_guard",
        "sewn_recovery",
        "sewn_strain",
        "sewn_panel",
        *SIZED,
    ):
        # Allow a flared hem and a single bad shoulder height (asset 00007).
        w = max(
            w,
            *(
                abs(m[side + "_" + part][0]) + 0.004
                for side in ("left", "right")
                for part in ("hem", "shoulder")
            ),
        )
        y1 = max(y1, m["right_shoulder"][1] + 0.018)
        rest, faces = sewn.panels(m, w, y0, y1)
        pts = rest[:, :2]
        z = 0.778 + rest[:, 2]
    else:
        pts, faces = flat_panel(m, w, y0, y1, subdivisions)
        z = np.full(len(pts), 0.778)
    tags = {
        n: int(np.argmin(np.linalg.norm(np.asarray(pts) - v, axis=1)))
        for n, v in m.items()
    }
    r = rotation(o["default_ori"])
    c, s = r[0, 0], r[1, 0]
    axes = np.array([[c, -s], [s, c]]) / np.hypot(c, s)
    xy = (np.asarray(pts) * o["scale"][:2]) @ axes.T + o["default_pos"][:2]
    return np.c_[xy, z], np.asarray(faces), tags, axes


def garment(world, layout, cloth="flex"):
    p, t, _, _ = pattern(layout, cloth)
    stitched = cloth in (
        "sewn",
        "sewn_contact",
        "sewn_guard",
        "sewn_recovery",
        "sewn_strain",
        "sewn_panel",
        *SIZED,
    )
    knit = stitched or cloth == "cotton"
    material = adult.fabric(cloth) if cloth in SIZED else sewn if stitched else cotton
    legacy = cloth == "legacy"
    config = layout["Garment"]["Top_Long"][0]["physics"]
    particle = config["particle_material"]
    # Proxy for the particle friction against solids. PhysX mixing differs.
    mu = particle["friction"] * particle["particle_friction_scale"]
    radius = config["particle_system"]["solid_rest_offset"]
    mass = config["mass"]
    if knit:
        mass = cotton.masses(p, t, layers=1 if stitched else 2).sum()
        if cloth in SIZED:
            mass = adult.weights(p, t, cloth).sum()
        mu = cotton.SELF_MU
        radius = material.RADIUS
    f = add(
        world,
        "flexcomp",
        name="shirt",
        type="direct",
        dim="2",
        point=vec(p.ravel()),
        element=vec(t.ravel()),
        mass=".05" if legacy else str(mass),
        radius=".004" if legacy else str(radius),
        rgba=".15 .46 .78 1",
    )
    if legacy:
        add(
            f, "contact", selfcollide="auto", friction=".55 .005 .0001", solref=".005 1"
        )
        add(f, "edge", equality="true")
    else:
        add(
            f,
            "contact",
            selfcollide="auto",
            friction=f"{mu} .005 .0001",
            solref=".001 1",
        )
        # Near-rigid edge constraints lock the two curved layers together.
        # The sewn setting allows a small in-plane strain at the seams and panels.
        add(
            f,
            "edge",
            equality="true",
            solref=".003 1" if stitched else ".001 1",
            solimp=".85 .85 .003" if stitched else ".99 .999 .001",
        )
        # Resolve thin contact against the tabletop and both sets of finger pads.
        pads = [world.find("geom[@name='table']")]
        for side in ("left", "right"):
            for link in (7, 8):
                pads.append(
                    world.find(
                        f".//body[@name='{side}_link{link}']/geom[@priority='1']"
                    )
                )
        for g in pads:
            g.set("solref", ".001 1")
            g.set("solimp", ".96 .995 .001")
    if cloth in ("sewn_guard", "sewn_recovery", "sewn_strain", "sewn_panel", *SIZED):
        from .sewn_guard import backing

        backing(world, f)
    add(
        f,
        "elasticity",
        young=str(
            12 * (1 - cotton.POISSON**2) * material.BENDING / material.THICKNESS**3
        )
        if knit
        else "50000",
        poisson=".25",
        thickness=str(material.THICKNESS) if knit else ".001",
        damping=".002",
        elastic2d="bend",
    )


def folded(e):
    def p(n):
        return e.data.flexvert_xpos[e.landmarks[n], :2] @ e.axes

    if not e.home() or min(e.data.qpos[[6, 7, 14, 15]]) < 0.7 * 0.044:
        return False
    for side, other, sign in [("left", "right", 1), ("right", "left", -1)]:
        x, y = p(side + "_sleeve") - p(other + "_chest")
        if not (-0.125 < sign * x < 0.14 and -0.125 < y < 0.14):
            return False
        x, y = p(side + "_hem") - p(side + "_shoulder")
        if not (abs(x) < 0.12 and -0.095 < y < 0.17):
            return False
    a, b = (p("left_" + k) - p("right_" + k) for k in ("hem", "shoulder"))
    return abs(a @ b) > np.cos(np.pi / 4) * np.linalg.norm(a) * np.linalg.norm(b)
