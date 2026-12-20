"""Substep contact loads and final shape, independent of RoboDojo's scoring.

Call sample() immediately after each single discrete mj_step. MuJoCo's
contact constraints and flex positions then describe the start of that
integration step. Save after the last mj_forward for the terminal shape.
All force channels sum compressive contact normals (not vector resultants).
"""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from emb.adult import SIZED


def footprint_mm2(vertices, faces):
    """XY union area estimated by rasterizing triangles at 0.25 mm pitch."""
    p = np.rint((vertices[:, :2] - vertices[:, :2].min(axis=0)) * 4000).astype(int)
    size = p.max(axis=0) + 1
    if np.any(size > 16000):
        raise ValueError("Unexpected garment span")
    canvas = Image.new("L", tuple(size))
    draw = ImageDraw.Draw(canvas)
    for tri in p[faces]:
        draw.polygon(tri.ravel().tolist(), fill=1)
    return canvas.histogram()[1] / 16


def shape(vertices, faces, initial_mm2, table_z):
    """Smaller footprint can indicate either a successful fold or crumpling."""
    area = footprint_mm2(vertices, faces)
    # Minimum enclosing box approximated over angles in 1 degree increments.
    angle = np.deg2rad(np.arange(180))
    axes = np.array([np.cos(angle), np.sin(angle)])
    spans = np.ptp((vertices[:, :2] * 1000) @ axes, axis=0)
    box = np.min(spans[:90] * spans[90:])
    z = (vertices[:, 2] - table_z) * 1000
    return {
        "footprint_mm2": area,
        "footprint_to_initial": area / initial_mm2,
        "box_coverage": min(1.0, float(area / box)) if box > 0 else 0.0,
        "max_height_mm": float(z.max()),
        "height_p95_p05_mm": float(np.diff(np.percentile(z, [5, 95]))[0]),
    }


class FoldMetrics:
    """Read-only audit of a single sheet and a stationary horizontal table."""

    channels = (
        "time_s",
        "min_z_mm",
        "table_penetration_mm",
        "inter_arm_contact",
        "inter_arm_N",
        "table_N",
        "left_fingers_N",
        "right_fingers_N",
        "left_wrist_N",
        "right_wrist_N",
    )

    def __init__(self, env):
        m, d = env.model, env.data
        if (
            m.nflex
            != (
                2
                if getattr(env, "cloth", None)
                in (
                    "sewn_contact",
                    "sewn_guard",
                    "sewn_recovery",
                    "sewn_strain",
                    "sewn_panel",
                    *SIZED,
                )
                else 1
            )
            or m.flex_dim[0] != 2
            or m.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC
        ):
            raise ValueError("Expected a single garment with elliptical friction")
        self.data = d
        self.dt = float(m.opt.timestep)
        self.table = m.geom("table").id
        self.table_z = float(d.geom_xpos[self.table, 2] + m.geom_size[self.table, 2])
        self.vertices = d.flexvert_xpos[: m.flex_vertnum[0]]
        self.faces = m.flex_elem[: 3 * m.flex_elemnum[0]].reshape(-1, 3)
        self.initial_mm2 = footprint_mm2(self.vertices, self.faces)
        # MuJoCo uses geom id -1 on each flex side of a contact.
        self.arm = np.zeros(m.ngeom + 1, dtype=int)
        self.category = np.zeros(m.ngeom + 1, dtype=int)
        self.category[self.table] = 1
        for i, body in enumerate(m.geom_bodyid):
            name = m.body(body).name
            for j, side in enumerate(("left", "right")):
                if name.startswith(side + "_"):
                    self.arm[i] = 1 if j == 0 else -1
                    if name.endswith(("_link7", "_link8")):
                        self.category[i] = 2 + j
                    elif name.endswith("_link6"):
                        self.category[i] = 4 + j
        self.rows = []
        self.edge_contact = None
        if m.nflex == 2:
            self.edge_contact = {
                "samples": 0,
                "first_s": None,
                "peak_overlap_mm": 0.0,
                "simultaneous_pairs_max": 0,
                "radius_mm": float(m.flex_radius[1] * 1000),
                "edge_count": int(m.flex_elemnum[1]),
            }

    def sample(self):
        d = self.data
        c = d.contact
        a, b = c.geom.T
        if self.edge_contact is not None:
            edges = c.flex[:, 0] == 1
            if edges.any():
                record = self.edge_contact
                if not record["samples"]:
                    record["first_s"] = float(d.time - self.dt)
                record["samples"] += 1
                record["peak_overlap_mm"] = max(
                    record["peak_overlap_mm"], float(-1000 * c.dist[edges].min())
                )
                record["simultaneous_pairs_max"] = max(
                    record["simultaneous_pairs_max"], int(edges.sum())
                )
        active = c.efc_address >= 0
        pair = active & (self.arm[a] * self.arm[b] < 0)
        # Exactly one flex and one rigid geom. Skip self contacts.
        rigid = np.maximum(a, b)
        mixed = active & ((a < 0) != (b < 0))
        # With an elliptic cone each contact's first constraint is its normal.
        loads = np.bincount(
            self.category[rigid[mixed]],
            weights=d.efc_force[c.efc_address[mixed]],
            minlength=6,
        )
        penetration = -c.dist[mixed & (rigid == self.table)].min(initial=0.0)
        self.rows.append(
            (
                d.time - self.dt,
                (self.vertices[:, 2].min() - self.table_z) * 1000,
                penetration * 1000,
                pair.any(),
                d.efc_force[c.efc_address[pair]].sum(),
                *loads[1:],
            )
        )

    def save(self, out):
        if not self.rows:
            raise ValueError("No contact samples")
        data = dict(zip(self.channels, map(np.asarray, zip(*self.rows)), strict=True))
        times = data["time_s"]
        if not np.allclose(np.diff(times), self.dt, rtol=0, atol=1e-9):
            raise ValueError("Expected one sample per integration step")
        peak = data["table_N"].argmax()
        after_drop = data["table_N"][times >= 0.1 - 1e-9]
        z = data["min_z_mm"]
        summary = {
            "samples": len(times),
            "dt_s": self.dt,
            "table_peak_N": float(data["table_N"][peak]),
            "table_peak_after_100ms_N": float(after_drop.max())
            if len(after_drop)
            else None,
            "table_peak_s": float(times[peak]),
            "table_over_10N_ms": float(np.sum(data["table_N"] > 10) * self.dt * 1000),
            "min_z_mm": float(z.min()),
            "center_below_table_ms": float(np.sum(z < 0) * self.dt * 1000),
            "max_table_penetration_mm": float(data["table_penetration_mm"].max()),
            "inter_arm_ms": float(data["inter_arm_contact"].sum() * self.dt * 1000),
            "peak_N": {
                k[:-2]: float(v.max()) for k, v in data.items() if k.endswith("_N")
            },
            "wrist_loaded_ms": {
                s: float(np.sum(data[s + "_wrist_N"] > 0) * self.dt * 1000)
                for s in ("left", "right")
            },
            "initial_footprint_mm2": self.initial_mm2,
            "final": shape(self.vertices, self.faces, self.initial_mm2, self.table_z),
        }
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "metrics.npz", **data)
        (out / "metrics.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        if self.edge_contact is not None:
            (out / "contact.json").write_text(
                json.dumps(self.edge_contact, indent=2, allow_nan=False) + "\n"
            )
        return summary
