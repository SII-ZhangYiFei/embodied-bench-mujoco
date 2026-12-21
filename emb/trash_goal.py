"""Independent cylinder containment and release scoring for the R1 pickup task."""

import mujoco as mj
import numpy as np

BIN = "ashcan.n.01_1"


def final_geometry(e, n):
    m, d = e.model, e.data
    bin_body = d.body(BIN)
    can = d.body(n)
    R = bin_body.xmat.reshape(3, 3).T
    center = R @ (can.xpos - bin_body.xpos)
    axis = R @ can.xmat.reshape(3, 3)[:, 2]
    g = m.body_geomadr[can.id]
    if m.geom_type[g] != mj.mjtGeom.mjGEOM_CYLINDER:
        raise ValueError("Expected an upright cylindrical can model")
    half = e.specs[BIN]["size"] / 2
    radius, h = m.geom_size[g, :2]
    extent = h * np.abs(axis) + radius * np.sqrt(np.maximum(0, 1 - axis**2))
    wall = 2 * m.geom_size[m.body_geomadr[bin_body.id], 2]
    return {
        "center_in_bin_m": center.tolist(),
        "cylinder_wall_margin_mm": float(
            1000 * (half[:2] - wall - np.abs(center[:2]) - extent[:2]).min()
        ),
        "cylinder_bottom_margin_mm": float(
            1000 * (center[2] + half[2] - wall - extent[2])
        ),
        "cylinder_top_margin_mm": float(1000 * (half[2] - center[2] - extent[2])),
    }


def inside(e, n):
    margins = final_geometry(e, n)
    return all(
        margins[k] >= -0.1
        for k in (
            "cylinder_wall_margin_mm",
            "cylinder_bottom_margin_mm",
            "cylinder_top_margin_mm",
        )
    )


class TrashGoal:
    """Count consecutive 20 Hz intervals with all cans inside and released."""

    def __init__(self, e):
        self.names = tuple(n for n in e.specs if n.startswith("can__of__soda."))
        if len(self.names) != 3:
            raise ValueError("Expected three soda cans")
        self.cans = {e.model.body(n).id for n in self.names}
        self.robot = e.model.body("base_link").id
        self.since = None
        self.last = -1

    def update(self, e):
        contained = all(inside(e, n) for n in self.names)
        released = True
        if contained:
            for c in e.data.contact:
                if c.efc_address < 0 or min(c.geom) < 0:
                    continue
                roots = e.model.body_rootid[e.model.geom_bodyid[c.geom]]
                if self.robot in roots and self.cans.intersection(roots):
                    released = False
                    break
        if not (contained and released):
            self.since = None
        elif self.since is None or self.last not in (e.steps - 1, e.steps):
            self.since = e.steps
        self.last = e.steps
        held = 0 if self.since is None else e.steps - self.since
        return {
            "cylinders_inside": contained,
            "released_inside_steps": held,
            "released_inside": held >= 20,
        }
