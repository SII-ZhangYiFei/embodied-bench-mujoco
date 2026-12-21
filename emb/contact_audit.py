"""Optional per-integration-step load measurements for the single-process CLI."""

import math
import re
from contextlib import contextmanager
from unittest.mock import patch

import mujoco as mj
import numpy as np


def _role(name):
    # Conservative hints only. Unknown names include scene objects AND robot parts.
    if name.startswith("flex/"):
        return "flex"
    name = name.split("/", 2)[-1].lower()
    if name in ("world", "floor", "tablelink", "table", "table_collision"):
        return "support"
    if name in ("rightclaw", "leftclaw", "hand", "rightpad", "leftpad") or re.search(
        r"(^|[:_/])(gripper[0-9]*|finger[0-9]*|hand)([:_/]|$)", name
    ):
        return "hand"
    if re.match(
        r"(robot[0-9]+[:_]|panda[0-9]*_|(left|right)_(arm_|link[0-9])|peer[0-9]+|right_l[0-9])",
        name,
    ):
        return "robot"
    return "other"


class ContactAudit:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.dt = float(model.opt.timestep)
        self.samples = 0
        self.peaks = {}
        self.phase_peaks = {"first_substep": {}, "later_substeps": {}}
        self.entry = {}
        self._observing = False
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

        self.roles = {i: _role(n) for i, n in self.names.items()}

    def _capture_entry(self):
        # No forward call or stale force read: some adapters rebuild contacts
        # at reset. Keep entry geometry distinct from the first solver step.
        for c in self.data.contact:
            if c.efc_address < 0:
                continue
            if not math.isfinite(c.dist):
                raise RuntimeError("Nonfinite entry depth")
            depth = -1000 * c.dist
            if depth > self.entry.get("depth_mm", 0):
                self.entry = {
                    "depth_mm": float(depth),
                    "pair": [
                        self.names[
                            int(self.model.geom_bodyid[g]) if g >= 0 else -1 - int(f)
                        ]
                        for g, f in zip(c.geom, c.flex, strict=True)
                    ],
                }

    def peak_depth_mm(self, sampled=None):
        return max(
            self.entry.get("depth_mm", 0.0),
            (sampled or {}).get("depth_mm", 0.0),
            self.peaks.get("depth_mm", {}).get("value", 0.0),
        )

    def exceeds_depth(self, threshold, sampled=None):
        if threshold is None:
            return False
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("Depth threshold must be finite and nonnegative")
        return self.peak_depth_mm(sampled) > threshold

    def record(self, key, value, pair):
        phase = self.phase_peaks[
            "first_substep" if self.samples == 1 else "later_substeps"
        ]
        if value > phase.get(key, {}).get("value", 0):
            phase[key] = {
                "value": float(value),
                "pair": [self.names[p] for p in pair],
                "roles": [self.roles[p] for p in pair],
                "sample": self.samples,
            }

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
        if self._observing:
            raise RuntimeError("Cannot nest an audit on the same object")
        start = self.data.time
        count = self.samples
        if not count:
            self._capture_entry()
        advance = mj.mj_step
        split_advance = mj.mj_step2

        def step(m, d, nstep=1):
            if m is not self.model or d is not self.data:
                return advance(m, d, nstep=nstep)
            for _ in range(nstep):
                advance(m, d)
                self.sample()

        def step2(m, d):
            # dm_control and robosuite may refresh contact ids with mj_step1
            # immediately after mj_step2. Read the force before that refresh.
            split_advance(m, d)
            if m is self.model and d is self.data:
                self.sample()

        self._observing = True
        try:
            with patch.object(mj, "mj_step", step), patch.object(mj, "mj_step2", step2):
                yield
        finally:
            self._observing = False
        if self.samples == count or not np.isclose(
            (self.samples - count) * self.dt,
            self.data.time - start,
            rtol=0,
            atol=min(1e-7, self.dt / 4),
        ):
            raise RuntimeError("Incomplete integration-step audit")

    def summary(self):
        return {
            "samples": self.samples,
            "dt_s": self.dt,
            "entry_contact": self.entry,
            "phase_peaks": self.phase_peaks,
            "peaks": self.peaks,
            "thresholds": {
                "point_normal_N": 500,
                "pair_resultant_N": 500,
                "depth_mm": 5,
            },
            "samples_above": self.exceed,
        }
