"""Streaming maximum edge extension, retaining only the peak and its location."""

import numpy as np

from physics.sewn_audit import edges_of


class EdgePeak:
    def __init__(self, env):
        m, d = env.model, env.data
        self.vertices = d.flexvert_xpos[: m.flex_vertnum[0]]
        faces = m.flex_elem[: 3 * m.flex_elemnum[0]].reshape(-1, 3)
        self.edges = edges_of(faces)
        self.rest = self.lengths()
        self.peak = -np.inf
        self.samples = 0
        self.dt = float(m.opt.timestep)
        self.record = {}

    def lengths(self):
        x = self.vertices[self.edges[:, 0]] - self.vertices[self.edges[:, 1]]
        return np.sqrt(np.einsum("ij,ij->i", x, x))

    def sample(self):
        ext = self.lengths() / self.rest - 1
        i = ext.argmax()
        if ext[i] > self.peak:
            self.peak = float(ext[i])
            self.record = {
                "max_extension": self.peak,
                "time_s": self.samples * self.dt,
                "edge_id": int(i),
                "vertices": self.edges[i].tolist(),
                "midpoint_m": self.vertices[self.edges[i]].mean(axis=0).tolist(),
                "rest_m": float(self.rest[i]),
            }
        self.samples += 1

    def finish(self, time):
        self.sample()  # final mj_forward, after all solver starts
        if not np.isclose((self.samples - 1) * self.dt, time, atol=1e-7, rtol=0):
            raise ValueError("Incomplete edge samples")
        return {"geometry_samples": self.samples, "dt_s": self.dt, **self.record}
