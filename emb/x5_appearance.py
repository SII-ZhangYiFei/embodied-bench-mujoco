"""ARX X5A appearance for the pinned RoboDojo STL files. No collision edits."""

import mujoco as mj
import numpy as np


def _finish(rgb, roughness, metallic):
    return [*(c / 255 for c in rgb), roughness, metallic]


# sRGB estimates. X5A.urdf assigns white to link3 and black elsewhere.
BLACK = _finish((37, 39, 42), 0.42, 0.25)
WHITE = _finish((228, 231, 234), 0.38, 0.09)
MOTOR = _finish((30, 32, 34), 0.32, 0.46)
STEEL = _finish((158, 161, 166), 0.31, 0.78)
JAW = _finish((30, 31, 33), 0.65, 0.02)
MARK = _finish((81, 86, 92), 0.46, 0.12)
FASTENER = _finish((51, 53, 56), 0.34, 0.62)

# Each STL contains disconnected CAD pieces. Vertex counts below are local to
# one mesh of the pinned X5A, after MuJoCo welds duplicate STL vertices. This
# selects entire pieces independently of triangle order or the current pose.
# Unrecognized pieces inherit the link finish.
LINKS = {
    "base_link": (BLACK, {2791: MOTOR, 2244: MOTOR, 489: FASTENER, 481: FASTENER}),
    "link1": (BLACK, {}),
    "link2": (BLACK, {5032: MOTOR, 489: FASTENER, 481: FASTENER, 396: FASTENER}),
    # Two white shell halves, cylindrical wrist drive and raised ARX lettering.
    "link3": (WHITE, {944: MOTOR, **dict.fromkeys((96, 16, 14, 12, 8), MARK)}),
    "link4": (BLACK, {347: MOTOR}),
    "link5": (BLACK, {2284: MOTOR}),
    # Steel linear rail and the two sliding carriages inside the fingers.
    "link6": (BLACK, {1979: MOTOR, 1720: STEEL}),
    "link7": (JAW, {392: STEEL}),
    "link8": (JAW, {392: STEEL}),
}


def _link(model, geom_id):
    if model.geom_type[geom_id] != mj.mjtGeom.mjGEOM_MESH:
        return None
    name = model.mesh(model.geom_dataid[geom_id]).name
    if name in LINKS:
        body = model.body(model.geom_bodyid[geom_id]).name
        part = "base" if name == "base_link" else name
        if body in ("left_" + part, "right_" + part):
            return name
    return None


def apply(model):
    """Set just the two arms' visible mesh colors in the compiled model."""
    for geom_id in np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_MESH):
        if name := _link(model, geom_id):
            model.geom_rgba[geom_id, :3] = LINKS[name][0][:3]


def _piece_sizes(nverts, faces):
    # Union vertices sharing a triangle. Hook larger roots to smaller roots
    # and compress paths, avoiding an extra graph library in the render stack.
    roots = np.arange(nverts, dtype=np.int32)
    while True:
        corners = roots[faces]
        lo = corners.min(axis=1)
        if np.all(corners == lo[:, None]):
            return np.bincount(roots)[lo]
        np.minimum.at(roots, corners, lo[:, None])
        while not np.array_equal(roots, roots[roots]):
            roots = roots[roots]


def decorate(model, data, item, geom_id, meshes):
    """Add Cycles materials, sharing the face map between the two arms."""
    name = _link(model, geom_id)
    if name is None:
        return False
    base, parts = LINKS[name]
    item["rgba"][:3] = base[:3]
    item["surface"] = base[3:]
    if parts:
        i = item["mesh"]
        palette = [base]
        for finish in parts.values():
            if finish not in palette:
                palette.append(finish)
        item["palette"] = palette
        key = f"palette{i}"
        if key not in meshes:
            sizes = _piece_sizes(len(meshes[f"v{i}"]), meshes[f"f{i}"])
            indices = np.zeros(len(sizes), dtype=np.int32)
            for count, finish in parts.items():
                indices[sizes == count] = palette.index(finish)
            meshes[key] = indices
    return True
