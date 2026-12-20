"""Deformable garment and sheet geometry, reset and spatial predicates."""

from xml.etree.ElementTree import SubElement as add

import mujoco as mj
import numpy as np

from .bddl_fabric import expand
from .bddl_fabric import points as vertices
from .x5 import vec

TASKS = ("taking_clothes_off_the_line", "taking_clothes_off_of_the_drying_rack")
# Half-length, width, longitudinal half-grid, colour.
PATTERNS = {
    "curtain": (0.44, 0.65, 14, ".24 .45 .47 1"),
    "tank_top": (0.271, 0.274, 9, ".12 .43 .54 1"),
    "blouse": (0.293, 0.305, 10, ".78 .33 .23 1"),
    "trouser": (0.376, 0.277, 12, ".18 .29 .47 1"),
    "undergarment": (0.155, 0.226, 6, ".75 .53 .23 1"),
}
ROD = 0.016
SKIN = 0.003
HALF_EDGE = (ROD + SKIN) * np.tan(np.pi / 10)


def cut(kind, u, v):
    if kind in ("tank_top", "blouse"):
        u = -u
    # u runs from the shoulders (-1) to the bottom hem (+1).
    if kind == "tank_top" and u < -0.70:
        return 0.37 < abs(v) < 0.84
    if kind == "blouse":
        if u < -0.84 and abs(v) < 0.31:
            return False
        return abs(v) < 0.68 or -0.99 < u < -0.49
    if kind == "trouser":
        return u < 0.22 or abs(v) > 0.16
    if kind == "undergarment":
        return u < 0.44 or abs(v) > 0.18
    return True


def pattern(name, spec):
    """Use a curved reference only for the items initially on a rod."""
    if spec.get("rest") != "draped":
        x, y = spec["size"][:2]
        # Aim for 3 cm edges. Bound cost on bedsheets, keep skinny strips connected.
        nx, ny = np.clip(np.ceil(np.array([x, y]) / 0.03).astype(int), [6, 2], [20, 16])
        # Preserve a minimum spacing between adjacent non-neighbour triangles.
        nx = min(nx, max(2, int(x / 0.012)))
        ny = min(ny, max(1, int(y / 0.012)))
        kind = spec["kind"]
        silhouette = {
            "long_trousers": "trouser",
            "tights": "trouser",
            "short_pants": "undergarment",
            "shirt": "blouse",
            "jersey": "blouse",
            "sweater": "blouse",
            "vest": "tank_top",
            "coat": "blouse",
            "raincoat": "blouse",
            "fur_coat": "blouse",
            "wool_coat": "blouse",
        }.get(kind, kind)
        u = np.linspace(-x / 2, x / 2, nx + 1)
        v = np.linspace(-y / 2, y / 2, ny + 1)
        if silhouette in PATTERNS and silhouette != "curtain":
            color = PATTERNS[silhouette][3]
        elif kind == "aluminum_foil":
            color = ".68 .70 .73 1"
        elif kind == "plastic_wrap":
            color = ".82 .91 .96 .52"
        else:
            colors = (
                ".82 .72 .57 1",
                ".24 .49 .48 1",
                ".41 .53 .68 1",
                ".72 .45 .38 1",
            )
            color = colors[sum(map(ord, name)) % len(colors)]
        return triangulate(u, v, silhouette, x / 2, y, color)

    kind = name.split(".")[0]
    length, width, n, color = PATTERNS[kind]
    if kind == "undergarment" and name.endswith("_2"):
        length, width, color = 0.135, 0.212, ".44 .28 .46 1"
    # Resolve the curved contact patch more densely than the hanging hem.
    s = np.r_[HALF_EDGE, 3 * HALF_EDGE, np.linspace(5 * HALF_EDGE, length, n - 1)]
    u = np.r_[-s[::-1], s]
    v = np.linspace(-width / 2, width / 2, 17)
    # Slightly uneven hem lengths on either side of the rail.
    if kind != "curtain":
        u += 0.12 * np.maximum(0, np.abs(u) - 5 * HALF_EDGE)
    points, tri, color = triangulate(u, v, kind, length, width, color)
    a, b, _ = points.T
    if kind in ("trouser", "undergarment"):
        points[:, 1] *= 1 - 0.16 * np.maximum(0, a / length)
    if kind == "blouse":
        points[:, 0] += 0.024 * np.clip((abs(b) / width - 0.32) / 0.18, 0, 1)
    if kind == "tank_top":
        points[:, 1] *= 1 - 0.10 * np.exp(-(((a - 0.06) / 0.13) ** 2))
    points[:, 2] = (
        0.009 * np.cos(56 * b + n) * np.clip((abs(a) - 5 * HALF_EDGE) / 0.12, 0, 1)
    )
    return points, tri, color


def triangulate(u, v, kind, length, width, color):
    points = np.array([[a, b, 0.0] for a in u for b in v])
    faces = []
    for i, a in enumerate((u[:-1] + u[1:]) / (2 * length)):
        for j, b in enumerate((v[:-1] + v[1:]) / width):
            if not cut(kind, a, b):
                continue
            k = i * len(v) + j
            l = k + len(v)
            if (i + j) % 2:
                faces.extend([[k, l, k + 1], [k + 1, l, l + 1]])
            else:
                faces.extend([[k, l, l + 1], [k, l + 1, k + 1]])
    ids, tri = np.unique(faces, return_inverse=True)
    return points[ids], tri.reshape(-1, 3), color


def build(world, name, position, spec, mu):
    if spec.get("volume"):
        from .bddl_fabric import volume

        return volume(world, name, position, spec, mu)
    pts, tri, color = pattern(name, spec)
    mass = spec["mass"]
    if spec.get("rest") != "draped":
        # Layout assumes a 0.2 mm gap under the volume of each placed object.
        position = position + [0, 0, SKIN - spec["size"][2] / 2 - 0.00021]
    flex = add(
        world,
        "flexcomp",
        name=name,
        type="direct",
        dim="2",
        group="1",
        point=vec(pts.ravel()),
        element=vec(tri.ravel()),
        pos=vec(position),
        mass=str(mass),
        radius=str(SKIN),
        rgba=color,
    )
    add(
        flex,
        "contact",
        selfcollide="auto",
        priority="1",
        friction=mu + " .005 .0001",
        solref=".001 1",
    )
    add(flex, "edge", equality="true", solref=".001 1", solimp=".995 .9999 .001")
    add(
        flex,
        "elasticity",
        young="120000",
        poisson=".25",
        thickness=".0012",
        damping=".002",
        elastic2d="bend",
    )


def reset(m, d, specs):
    for i in range(m.nflex):
        name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, i)
        if specs[name].get("rest") != "draped":
            continue
        flat, _, _ = pattern(name, specs[name])
        j = m.flex_vertadr[i]
        bodies = m.flex_vertbodyid[j : j + len(flat)]
        u, v, w = flat.T
        # Start folded over a rail, with a gently pleated material reference.
        a = np.abs(u)
        r = (ROD + SKIN) / np.cos(np.pi / 10)
        angle = np.minimum(a / (5 * HALF_EDGE), 1) * np.pi / 2
        tail = np.maximum(0, a - 5 * HALF_EDGE)
        tilt = 0.025 if specs[name]["kind"] == "curtain" else 0.23 + 0.03 * np.sign(u)
        x = np.sign(u) * (r * np.sin(angle) + tail * np.sin(tilt) + w * np.cos(tilt))
        z = r * np.cos(angle) - ROD - tail * np.cos(tilt) + w * np.sin(tilt)
        # A 10 micron preload avoids losing a tangential contact to round-off
        # on the elevated curtain support. Preserve the original laundry resets.
        preload = 1e-5 if specs[name]["kind"] == "curtain" else 0.0
        disp = np.c_[x - u, 0 * v, z - 0.0042 - w - preload]
        d.qpos[m.jnt_qposadr[m.body_jntadr[bodies, None] + np.arange(3)]] = disp


RELATIONS = {
    "inside",
    "draped",
    "touching",
    "ontop",
    "overlaid",
    "folded",
    "unfolded",
    "nextto",
    "under",
}


def mode(task, selection, specs=None):
    """Resolve the model and expand eligible object specs before layout."""
    if selection not in ("auto", "flex", "panels"):
        raise ValueError("Expected cloth=auto, flex or panels")
    if selection == "panels":
        return "panels"
    if specs is None:
        from .bddl_scene import compile_task

        specs = compile_task(task)[0]
    expand(specs)
    if not any(d.get("cloth") for d in specs.values()):
        if selection == "flex":
            raise ValueError(f"No flexible textile in {task}")
        return "panels"
    for d in specs.values():
        if d["kind"] == "clothesline_pole":
            d["size"][:2] = 0.065
        if d["kind"] in {"curtain_rod", "hanger", "pole"} and d.get("rail"):
            d["size"][2] = 2 * ROD
        if d["kind"] == "curtain_rod" and d.get("rail"):
            for mount in d.get("mounts", {}):
                specs[mount]["end_posts"] = 0.45 * d["size"][1]
    return "flex"


def triangles(m, i, p):
    first = m.flex_elemdataadr[i]
    return p[m.flex_elem[first : first + 3 * m.flex_elemnum[i]].reshape(-1, 3)]


def folded_state(faces, op):
    """Opposed, overlapping layers in a thin packet, independent of world axes."""
    pts = faces.reshape(-1, 3)
    pts = pts - pts.mean(0)
    _, axes = np.linalg.eigh(pts.T @ pts)
    normal = axes[:, 0]
    u, v, w = faces.transpose(1, 0, 2)
    cross = np.cross(v - u, w - u)
    area = np.linalg.norm(cross, axis=1)
    signed = cross @ normal
    total = area.sum()
    if total < 1e-10:
        return False
    thickness = np.ptp(pts @ normal)
    if op == "unfolded":
        return bool(
            abs(signed.sum()) > 0.95 * total and thickness < 0.1 * np.sqrt(total * 0.5)
        )
    if (
        thickness > max(0.025, 0.1 * np.sqrt(total * 0.5))
        or abs(signed).sum() < 0.82 * total
        or abs(signed.sum()) > 0.38 * total
    ):
        return False
    # Require opposing triangles at nearby projected locations, not just a curl.
    centers = faces.mean(axis=1) @ axes[:, 1:]
    near = centers[:, None] - centers[None, :]
    opposite = signed[:, None] * signed[None, :] < 0
    overlap = (opposite & ((near**2).sum(axis=2) < area[:, None])).any(axis=1)
    return bool(area[overlap].sum() > 0.6 * total)


def coverage(faces, half):
    """Fraction of a 10 by 10 grid covered by triangles close to the top."""
    samples = (
        np.array(np.meshgrid(*[np.linspace(-0.9, 0.9, 10) * h for h in half[:2]]))
        .reshape(2, -1)
        .T
    )
    near = np.min(abs(faces[:, :, 2] - half[2]), axis=1) < 0.025
    if not near.any():
        return 0.0
    a, b, c = faces[near].transpose(1, 0, 2)
    u, v = b - a, c - a
    xy = samples[:, None] - a[:, :2]

    def det(x, y):
        return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]

    area = det(u, v)
    area[abs(area) < 1e-10] = np.nan
    i = det(xy, v) / area
    j = det(u, xy) / area
    z = a[:, 2] + i * u[:, 2] + j * v[:, 2]
    return np.mean(
        (
            (i >= -1e-8)
            & (j >= -1e-8)
            & (i + j <= 1 + 1e-8)
            & (abs(z - half[2]) < 0.025)
        ).any(axis=1)
    )


def relation(env, op, a, b, i, j):
    """Spatial predicates measured from the deformed surfaces."""
    m, d = env.model, env.data
    if op in ("folded", "unfolded"):
        return folded_state(triangles(m, i, vertices(m, d, i)), op)
    if i < 0 and op in ("touching", "nextto"):
        return relation(env, op, b, a, j, i)
    if j >= 0:
        # A flexible place mat may itself support another item.
        support = vertices(m, d, j)
        lo, hi = support.min(0), support.max(0)
        if i >= 0:
            pts = vertices(m, d, i)
            bottom = pts[:, 2].min() - SKIN
            center = pts.mean(0)
            if op == "touching":
                pair = (d.contact.flex == [i, j]).all(1) | (
                    d.contact.flex == [j, i]
                ).all(1)
                return bool(np.any(pair & (d.contact.dist <= 0.001)))
            gap = np.maximum(lo - pts.max(0), pts.min(0) - hi)
        else:
            body = d.body(a)
            center = body.xpos
            extent = abs(body.xmat.reshape(3, 3)) @ (env.specs[a]["size"] / 2)
            bottom = center[2] - extent[2]
        if op == "nextto":
            return bool(np.linalg.norm(np.maximum(gap, 0)) <= 0.12)
        if op == "ontop":
            if np.any(center[:2] < lo[:2]) or np.any(center[:2] > hi[:2]):
                return False
            closest = np.argmin(np.linalg.norm(support[:, :2] - center[:2], axis=1))
            return bool(abs(bottom - support[closest, 2] - SKIN) < 0.005)
        raise ValueError(f"Unsupported cloth target {op}")

    body = d.body(b)
    p = (vertices(m, d, i) - body.xpos) @ body.xmat.reshape(3, 3)
    h = env.specs[b]["size"] / 2
    if op == "inside":
        wall = 0.009 if env.specs[b]["box"] else 0.0
        return bool(
            np.all(abs(p[:, :2]) + SKIN <= h[:2] - wall + 0.003)
            and p[:, 2].min() - SKIN >= -h[2] + wall - 0.003
            and p[:, 2].max() + SKIN <= h[2] + 0.003
        )
    if op == "nextto":
        gap = np.maximum(p.min(0), -p.max(0)) - h - SKIN
        return bool(np.linalg.norm(np.maximum(gap, 0)) <= 0.12)
    if op == "under":
        ceiling = h[2] - 0.048 if env.specs[b]["table"] else -h[2]
        return bool(
            p[:, 2].max() + SKIN <= ceiling + 0.003
            and np.all(abs(p[:, :2].mean(0)) <= h[:2])
        )
    if op == "ontop":
        return bool(
            np.all(abs(p[:, :2].mean(0)) <= h[:2] + 0.003)
            and abs(p[:, 2].min() - h[2] - SKIN) < 0.005
        )
    other = 0 if env.specs[b]["ground"] else body.id
    rail = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, b + "_bar") if op == "draped" else -1
    touches = any(
        c.dist <= 0.001
        and i in c.flex
        and any(
            g >= 0 and m.geom_bodyid[g] == other and (rail < 0 or g == rail)
            for g in c.geom
        )
        for c in d.contact
    )
    if op == "touching" or not touches:
        return touches
    if op == "overlaid":
        return bool(coverage(triangles(m, i, p), h) >= 0.5)
    low = p[:, 2] < h[2] - 2 * ROD
    if rail < 0:
        return bool(np.mean(low & (abs(p[:, 0]) > h[0])) > 0.08 and np.mean(~low) > 0.2)
    return all(np.mean(low & (p[:, 0] * sign > ROD * 0.75)) > 0.08 for sign in (-1, 1))
