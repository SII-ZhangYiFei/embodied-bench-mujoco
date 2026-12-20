"""Locate garment extension peaks and distinguish opening, binding and panel edges."""

import numpy as np

from emb.sewn_strain import binding_mask


class StrainAudit:
    """Accumulate geometric strain on the primary flex, excluding its collision proxy."""

    def __init__(self, faces, edges, rest, dt):
        unique, counts = np.unique(
            np.sort(np.vstack([faces[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1),
            axis=0,
            return_counts=True,
        )
        self.edges = np.asarray(edges)
        self.rest = np.asarray(rest)
        if (
            not np.array_equal(self.edges, unique)
            or self.rest.shape != (len(edges),)
            or not np.isfinite(self.rest).all()
            or np.any(self.rest <= 0)
            or not np.isfinite(dt)
            or dt <= 0
        ):
            raise ValueError("Invalid rest mesh or timestep")
        self.dt = float(dt)
        band = binding_mask(self.edges, counts)
        self.groups = {
            "all": np.arange(len(edges)),
            "open_rims": np.flatnonzero(counts == 1),
            "inside_binding": np.flatnonzero(band & (counts == 2)),
            "panels": np.flatnonzero(~band),
        }
        self.maximum = np.full(len(edges), -np.inf)
        self.peak_step = np.zeros(len(edges), dtype=np.int64)
        self.samples = 0
        self.above = {0.2: 0, 0.3: 0, 0.4: 0, 0.5: 0}

    def sample(self, strain):
        """Record extension at the start of a step, or at the terminal state."""
        if strain.shape != self.rest.shape or not np.isfinite(strain).all():
            raise ValueError("Invalid strain vector")
        self.peak_step[strain > self.maximum] = self.samples
        np.maximum(self.maximum, strain, out=self.maximum)
        peak = float(strain.max())
        for threshold in self.above:
            self.above[threshold] += int(peak > threshold)
        self.samples += 1

    def edge(self, index):
        return {
            "edge": self.edges[index].tolist(),
            "time_s": float(self.peak_step[index] * self.dt),
            "rest_mm": float(1000 * self.rest[index]),
            "peak_mm": float(1000 * self.rest[index] * (1 + self.maximum[index])),
            "max_extension": float(self.maximum[index]),
        }

    def summary(self):
        if not self.samples:
            raise ValueError("No mesh samples")
        return {
            "geometry_samples": self.samples,
            "dt_s": self.dt,
            "states_above": {str(t): n for t, n in self.above.items()},
            "peaks": {
                name: {
                    "edges": len(group),
                    **self.edge(group[self.maximum[group].argmax()]),
                }
                for name, group in self.groups.items()
                if len(group)
            },
            "top_edges": [
                self.edge(i) for i in np.argsort(-self.maximum, kind="stable")[:5]
            ],
        }


def edge_probe(model, data, edge, rest):
    """Read the previous mj_step's contact and tendon limit loads at one sample.

    Finger forces include all active contacts with the main flex, so they
    are not the tensile load carried by the selected edge.
    """
    import mujoco as mj

    a, b = sorted(edge)
    xy = data.flexvert_xpos[[a, b]]
    length = np.linalg.norm(xy[0] - xy[1])
    tendon = mj.mj_name2id(model, mj.mjtObj.mjOBJ_TENDON, f"hem_{a}_{b}")
    force = None
    if tendon >= 0:
        limited = (data.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_TENDON) & (
            data.efc_id == tendon
        )
        force = float(data.efc_force[limited].sum())
    fingers = {}
    for i, contact in enumerate(data.contact):
        geom = contact.geom.max()
        if geom < 0 or contact.efc_address < 0 or contact.flex.max() != 0:
            continue
        name = model.body(model.geom_bodyid[geom]).name
        if not name.endswith(("_link7", "_link8")):
            continue
        wrench = np.zeros(6)
        mj.mj_contactForce(model, data, i, wrench)
        gap = float(1000 * np.linalg.norm(xy - contact.pos, axis=1).min())
        row = fingers.setdefault(
            name, {"normal_sum_N": 0.0, "closest_endpoint_mm": gap}
        )
        row["normal_sum_N"] += float(wrench[0])
        row["closest_endpoint_mm"] = min(row["closest_endpoint_mm"], gap)
    return {
        "time_s": round(float(data.time - model.opt.timestep), 10),
        "edge": [int(a), int(b)],
        "rest_mm": float(rest * 1000),
        "length_mm": float(length * 1000),
        "extension": float(length / rest - 1),
        "limit_force_N": force,
        "fingers": fingers,
    }
