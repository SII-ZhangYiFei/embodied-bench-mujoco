"""Compare a sampled wrist contact against the unhulled collision triangles.

This is a read-only geometric diagnostic. Never substitute the measured
mesh gap for the actual MuJoCo contact or its effect on the simulated arm.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.dojo import RoboDojo

# Truncate lower bounds to avoid a search across distant triangles.
RANGE = 0.008
EPS = 1e-9


def closed_faces(vertices, faces):
    """Weld exactly coincident vertices and check directed edge incidence."""
    v, inverse = np.unique(vertices, axis=0, return_inverse=True)
    f = inverse[faces]
    edges = np.stack([f, np.roll(f, -1, axis=1)], axis=-1).reshape(-1, 2)
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if not np.all(counts == 2) or len(np.unique(edges, axis=0)) != len(edges):
        raise ValueError("Expected consistently oriented closed mesh")
    return v[f]


def winding(mesh, point):
    """Oriented solid angle in turns of 4 pi, evaluated away from the faces."""
    vec = mesh - point
    a, b, c = vec.transpose(1, 0, 2)
    u, v, w = np.linalg.norm(vec, axis=2).T

    def dot(x, y):
        return np.sum(x * y, axis=-1)

    half = np.arctan2(
        dot(a, np.cross(b, c)),
        u * v * w + dot(a, b) * w + dot(b, c) * u + dot(c, a) * v,
    )
    return float(half.sum() / (2 * np.pi))


def lower_bound(mesh, triangle, lo, hi):
    """Every positive projection gap is a Euclidean separation lower bound."""
    aabb = np.maximum(lo - triangle.max(0), triangle.min(0) - hi).max(axis=1)
    nearby = mesh[aabb <= RANGE]
    if not len(nearby):
        return RANGE
    u = np.roll(nearby, -1, axis=1) - nearby
    v = np.roll(triangle, -1, axis=0) - triangle
    norm = np.cross(v[0], v[1])
    axes = np.concatenate(
        [
            np.cross(u[:, 0], u[:, 1])[:, None],
            np.broadcast_to(norm, (len(u), 1, 3)),
            np.cross(u[:, :, None], v[None, None]).reshape(len(u), 9, 3),
            np.cross(u, norm),
        ],
        axis=1,
    )
    axes = axes / np.maximum(1e-16, np.linalg.norm(axes, axis=2)[:, :, None])
    a = axes @ nearby.transpose(0, 2, 1)
    b = axes @ triangle.T
    separation = np.maximum(a.min(2) - b.max(2), b.min(2) - a.max(2)).max(axis=1)
    return max(0.0, min(RANGE, float(separation.min()) - EPS))


def measure(mesh, panel, index, radius):
    """Check the named contact element and the rest of the panel separately."""
    lo, hi = mesh.min(1), mesh.max(1)
    candidates = (
        np.maximum(lo.min(0) - panel.max(1), panel.min(1) - hi.max(0)).max(axis=1)
        <= RANGE
    )
    candidates[index] = True
    best = RANGE
    outside = True
    for k in np.flatnonzero(candidates):
        gap = lower_bound(mesh, panel[k], lo, hi)
        best = min(gap, best)
        turns = winding(mesh, panel[k].mean(0)) if gap > EPS else None
        clear = gap > radius and turns is not None and abs(turns) < 1e-6
        if k == index:
            hit = {
                "element_gap_lower_mm": 1000 * (gap - radius) if clear else None,
                "winding_at_centroid": turns,
            }
        outside &= clear
    return {**hit, "panel_gap_lower_mm": 1000 * (best - radius) if outside else None}


def boundary_distance(mesh, p):
    """Closest point of any triangle, including projections onto its edges."""
    a, b, c = mesh.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    norm = np.linalg.norm(normal, axis=1)
    inside = norm > 0
    dist = np.inf
    for start, end in ((a, b), (b, c), (c, a)):
        e = end - start
        w = p - start
        inside &= (np.cross(e, w) * normal).sum(1) >= 0
        t = np.clip((w * e).sum(1) / np.maximum(1e-30, (e * e).sum(1)), 0, 1)
        dist = min(dist, np.linalg.norm(w - t[:, None] * e, axis=1).min())
    plane = np.abs(((p - a) * normal).sum(1)[inside]) / norm[inside]
    return float(min(dist, plane.min(initial=np.inf)))


def shell(m, g):
    if m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
        raise ValueError("Expected an X5 wrist collision mesh")
    shape = m.geom_dataid[g]
    v, f = m.mesh_vertadr[shape], m.mesh_faceadr[shape]
    verts = m.mesh_vert[v : v + m.mesh_vertnum[shape]].astype(float)
    faces = m.mesh_face[f : f + m.mesh_facenum[shape]]
    return closed_faces(verts, faces)


def scan(m, d, q):
    """Scan every control frame, including times without reported wrist contact."""
    wrists = {
        m.body(body).name: g
        for g, body in enumerate(m.geom_bodyid)
        if m.body(body).name.endswith("_link6")
        and (m.geom_contype[g] or m.geom_conaffinity[g])
    }
    if set(wrists) != {"left_link6", "right_link6"} or m.flex_dim[0] != 2:
        raise ValueError("Unexpected sleeve or wrist geometry")
    shells = {g: shell(m, g) for g in wrists.values()}
    limits = {g: (v.min((0, 1)), v.max((0, 1))) for g, v in shells.items()}
    n = int(m.flex_vertnum[0])
    start = m.flex_vertadr[0]
    active = {side: [] for side in wrists}
    inside = []
    for step, pos in enumerate(q, 1):
        d.qpos[:] = pos
        mj.mj_fwdPosition(m, d)
        c = d.contact
        hands = set(c.geom[(c.flex == 0).any(axis=1) & (c.dist < 0)].ravel())
        for side, g in wrists.items():
            if g in hands:
                active[side].append(step)
            points = (
                d.flexvert_xpos[start : start + n] - d.geom_xpos[g]
            ) @ d.geom_xmat[g].reshape(3, 3)
            lo, hi = limits[g]
            for i in np.flatnonzero(((lo <= points) & (points <= hi)).all(axis=1)):
                w = winding(shells[g], points[i])
                if abs(w) > 0.5:
                    depth = boundary_distance(shells[g], points[i])
                    if abs(abs(w) - 1) > 1e-5 or depth <= EPS:
                        raise ValueError("Ambiguous point on shell")
                    inside.append(
                        {
                            "frame": step,
                            "link": side,
                            "vertex": int(i),
                            "turns": round(w, 5),
                            "depth_mm": 1000 * depth,
                        }
                    )
    return {
        "frames": len(q),
        "vertices": n,
        "hull_contact_frames": active,
        "inside_vertices": inside,
    }, shells


def face_forces(m, d, g, mesh, local, radius):
    """mj_forward reconstruction using the saved pose, velocity and command."""
    lo, hi = mesh.min(1), mesh.max(1)
    force = np.zeros(6)
    evidence = []
    for i, c in enumerate(d.contact):
        if g not in c.geom or 0 not in c.flex:
            continue
        j = int(c.elem.max())
        if not 0 <= j < len(local):
            raise ValueError("Expected a surface element contact")
        gap = lower_bound(mesh, local[j], lo, hi)
        clear = gap > radius and abs(winding(mesh, local[j].mean(0))) < 1e-6
        mj.mj_contactForce(m, d, i, force)
        evidence.append(
            {
                "element": j,
                "depth_mm": float(-c.dist * 1000),
                "reconstructed_normal_N": float(force[0]),
                "gap_lower_mm": 1000 * (gap - radius) if clear else None,
            }
        )
    return evidence


def check(args):
    root, r = args
    peak = r["overlap_25hz"]
    output = {"profile": r["profile"], "episode": r["episode"], "overlap_25hz": peak}
    path = root / r["profile"] / str(r["episode"]) / "fold/trace.npz"
    with (
        RoboDojo(
            "fold_clothes",
            physics="reference",
            cloth="adult_ref",
            hardware_control=r["hardware_control"],
        ) as e,
        np.load(path, allow_pickle=False) as trace,
    ):
        e.reset(r["episode"])
        m, d = e.model, e.data
        q = trace["qpos"]
        if hashlib.sha256(q[-1].tobytes()).hexdigest() != r["final_state_sha256"]:
            raise ValueError("Different dynamics trace")
        survey, shells = scan(m, d, q)
        output.update(survey)
        if not any(x.endswith("_link6") for x in peak.get("pair", ())):
            return output
        for k in ("qpos", "qvel", "ctrl"):
            getattr(d, k)[:] = trace[k][peak["frame"] - 1]
        d.time = trace["time"][peak["frame"] - 1]
        mj.mj_forward(m, d)
        c = d.contact
        k = int(c.dist.argmin())
        g = int(c.geom[k].max())
        if (
            g < 0
            or not m.body(m.geom_bodyid[g]).name.endswith("_link6")
            or c.flex[k].max() != 0
            or m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH
            or m.flex_dim[0] != 2
            or not np.isclose(-1000 * c.dist[k], peak["depth_mm"], atol=1e-9, rtol=0)
        ):
            raise ValueError("Unexpected peak contact")
        element = int(c.elem[k].max())
        if not 0 <= element < m.flex_elemnum[0]:
            raise ValueError("Invalid panel triangle")
        mesh = shells[g]
        start = m.flex_elemdataadr[0]
        ids = m.flex_elem[start : start + m.flex_elemnum[0] * 3].reshape(-1, 3)
        panel = d.flexvert_xpos[ids + m.flex_vertadr[0]]
        local = (panel - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
        radius = float(m.flex_radius[0])
        # The sample after control step t is stamped at t*40 ms before
        # integration. It uses the same geometry but may have the next command.
        index = 80 * peak["frame"]
        channel = m.body(m.geom_bodyid[g]).name.split("_")[0] + "_wrist_N"
        values = path.with_name("metrics.npz")
        if hashlib.sha256(values.read_bytes()).hexdigest() != str(
            trace["metrics_sha256"]
        ):
            raise ValueError("Unexpected force history")
        with np.load(values, allow_pickle=False) as metrics:
            if not np.isclose(metrics["time_s"][index], peak["frame"] * 0.04):
                raise ValueError("Incorrect measurement time")
            normal = float(metrics[channel][index])
            maximum = float(metrics[channel].max())
        return {
            **output,
            "wrist_faces": len(mesh),
            "peak_contacts": face_forces(m, d, g, mesh, local, radius),
            "wrist_total_normal_N": normal,
            "wrist_peak_normal_N": maximum,
            "panel_triangles": len(panel),
            "element": element,
            "radius_mm": radius * 1000,
            **measure(mesh, local, element, radius),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    rows = map(json.loads, args.report.read_text().splitlines())
    with ProcessPoolExecutor(args.workers) as pool:
        for out in pool.map(check, [(args.root, r) for r in rows]):
            print(json.dumps(out, allow_nan=False), flush=True)
