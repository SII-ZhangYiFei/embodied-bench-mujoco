"""Optional per-integration-step load measurements for the single-process CLI."""

from contextlib import contextmanager
from unittest.mock import patch

import mujoco as mj
import numpy as np


class ContactAudit:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.dt = float(model.opt.timestep)
        self.samples = 0
        self.peaks = {}
        self.exceed = {"point_normal_N": 0, "pair_resultant_N": 0, "depth_mm": 0}
        self.f = np.empty(6)
        # Distinguish unnamed bodies. Negative ids identify flexes, including self-contact.
        self.names = {i: f"body/{i}/{model.body(i).name}" for i in range(model.nbody)}
        self.names.update(
            {
                -1 - i: f"flex/{i}/{mj.mj_id2name(model, mj.mjtObj.mjOBJ_FLEX, i)}"
                for i in range(model.nflex)
            }
        )

    def record(self, key, value, pair):
        if value > self.peaks.get(key, {}).get("value", 0):
            self.peaks[key] = {
                "value": float(value),
                "pair": [self.names[p] for p in pair],
                "sample": self.samples,
                "step_end_s": self.samples * self.dt,
            }

    def sample(self):
        m, d = self.model, self.data
        self.samples += 1
        if d.warning.number.any() or not np.isfinite(d.qacc).all():
            raise RuntimeError("MuJoCo warning or nonfinite acceleration during audit")
        sums = {}
        high = deep = False
        for i, c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            a, b = (
                int(m.geom_bodyid[g]) if g >= 0 else -1 - int(f)
                for g, f in zip(c.geom, c.flex, strict=True)
            )
            pair = (min(a, b), max(a, b))
            mj.mj_contactForce(m, d, i, self.f)
            if not np.isfinite(self.f).all() or not np.isfinite(c.dist):
                raise RuntimeError("Nonfinite contact measurement")
            self.record("point_normal_N", self.f[0], pair)
            self.record("depth_mm", -1000 * c.dist, pair)
            high |= self.f[0] > 500
            deep |= c.dist < -0.005
            # Transform normal and both tangential components to world axes.
            # Self-contact has no external resultant on the body or flex.
            if a != b:
                v = self.f[:3] @ c.frame.reshape(3, 3)
                if pair not in sums:
                    sums[pair] = np.zeros(3)
                sums[pair] += v if a < b else -v
        net_high = False
        for pair, vector in sums.items():
            force = np.linalg.norm(vector)
            self.record("pair_resultant_N", force, pair)
            net_high |= force > 500
        self.exceed["point_normal_N"] += int(high)
        self.exceed["pair_resultant_N"] += int(net_high)
        self.exceed["depth_mm"] += int(deep)

    @contextmanager
    def observe(self):
        start = self.data.time
        advance = mj.mj_step

        def step(m, d, nstep=1):
            if m is not self.model or d is not self.data:
                return advance(m, d, nstep=nstep)
            for _ in range(nstep):
                advance(m, d)
                self.sample()

        with patch.object(mj, "mj_step", step):
            yield
        if not self.samples or not np.isclose(
            self.samples * self.dt, self.data.time - start, rtol=0, atol=1e-7
        ):
            raise RuntimeError("Incomplete integration-step audit")

    def summary(self):
        return {
            "samples": self.samples,
            "dt_s": self.dt,
            "peaks": self.peaks,
            "thresholds": {
                "point_normal_N": 500,
                "pair_resultant_N": 500,
                "depth_mm": 5,
            },
            "samples_above": self.exceed,
        }
