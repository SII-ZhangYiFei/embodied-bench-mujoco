"""Conservative arm-to-shirt clearance at a single sampled configuration."""

import mujoco as mj
import numpy as np


def _projection_gap(mesh, element, radius):
    """Prove separation on any axis. Failure to find one means unknown.

    Search for a short vector in the convex hull of all point differences
    by a Frank-Wolfe step. Its length is NOT a lower bound. Only the
    projected support interval gap on the resulting axis can prove a gap.
    """
    v = mesh.mean(0) - element.mean(0)
    best = 0.0
    for _ in range(1024):
        norm = np.linalg.norm(v)
        if norm <= radius:
            break
        axis = v / norm
        a = mesh @ axis
        b = element @ axis
        gap = a.min() - b.max() - radius
        # A short search can miss submillimetre gaps around the base.
        # Keep the best proven lower bound, never the iterate's distance.
        best = max(best, float(gap - 1e-9))
        if best > 0 and norm - radius - best < 1e-5:
            break
        step = mesh[a.argmin()] - element[b.argmax()] - v
        denom = step @ step
        if denom <= 1e-24:
            break
        v += step * np.clip(-(v @ step) / denom, 0, 1)
    return best


def triangle_gap_m(m, d, arm_geoms):
    """Lower bound in metres for finite arm geoms versus all flex elements.

    Includes collision-only wire segments with their own vertices and
    radii. Refine overlapping boxes of mesh links using projections of
    the full mesh vertex cloud, which enclose its collision convex hull.
    A zero result is inconclusive. Call after mj_forward at each sample.
    """
    ids = np.asarray(arm_geoms, dtype=int)
    if not len(ids) or not m.nflex:
        raise ValueError("Expected arm collision geometry and a flex garment")
    bounds = m.geom_aabb[ids]
    rotation = d.geom_xmat[ids].reshape(-1, 3, 3)
    center = d.geom_xpos[ids] + np.einsum("ijk,ik->ij", rotation, bounds[:, :3])
    extents = np.einsum("ijk,ik->ij", np.abs(rotation), bounds[:, 3:])
    meshes = {}
    closest = np.inf
    for i in range(m.nflex):
        width = 1 + m.flex_dim[i]
        start = m.flex_elemdataadr[i]
        idx = m.flex_elem[start : start + width * m.flex_elemnum[i]]
        vertices = d.flexvert_xpos[m.flex_vertadr[i] + idx.reshape(-1, width)]
        radius = m.flex_radius[i]
        delta = np.maximum(
            center[:, None] - vertices.max(1), vertices.min(1) - center[:, None]
        )
        gap = np.linalg.norm(np.maximum(0, delta - extents[:, None] - radius), axis=2)
        if not np.isfinite(gap).all():
            return 0.0
        for j, k in np.argwhere(gap <= 1e-9):
            geom = ids[j]
            if m.geom_type[geom] != mj.mjtGeom.mjGEOM_MESH:
                return 0.0
            if geom not in meshes:
                mesh = m.geom_dataid[geom]
                offset = m.mesh_vertadr[mesh]
                points = m.mesh_vert[offset : offset + m.mesh_vertnum[mesh]]
                meshes[geom] = points @ rotation[j].T + d.geom_xpos[geom]
            gap[j, k] = _projection_gap(meshes[geom], vertices[k], radius)
            if gap[j, k] == 0:
                return 0.0
        closest = min(closest, gap.min())
    return float(closest) if np.isfinite(closest) else 0.0
