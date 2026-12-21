"""Inspect a single held-cylinder drop and change only the solver step for sensitivity."""

import json

import numpy as np

from emb.contact_audit import ContactAudit
from emb.metaworld_cushion import configure_fixture
from emb.metaworld_support import configure
from emb.mw_panel import fingerprint, make


class DropAudit(ContactAudit):
    def __init__(self, m, d):
        super().__init__(m, d)
        self.obj = m.body("obj").id
        self.table = m.body("tablelink").id
        self.pads = {m.body(name).id for name in ("leftpad", "rightpad")}
        self.dof = int(m.jnt_dofadr[m.joint("objjoint").id]) + 2
        self.previous_vz = float(d.qvel[self.dof])
        self.peak_z = 0.0
        self.last_pad = None
        self.landing = None

    def sample(self):
        super().sample()
        m, d = self.model, self.data
        # Post-step MuJoCo contact records and xpos refer to the solve geometry.
        z = float(d.xpos[self.obj, 2])
        self.peak_z = max(self.peak_z, z)
        if self.landing is None:
            for c in d.contact:
                if c.efc_address < 0:
                    continue
                a, b = m.geom_bodyid[c.geom]
                if self.obj not in (a, b):
                    continue
                other = b if a == self.obj else a
                if other in self.pads:
                    self.last_pad = self.samples
                if other == self.table and self.peak_z >= 0.1:
                    self.landing = {
                        "sample": self.samples,
                        "solve_end_s": self.samples * self.dt,
                        "vz_before_m_s": self.previous_vz,
                        "center_z_m": z,
                        "last_pad_sample": self.last_pad,
                    }
        self.previous_vz = float(d.qvel[self.dof])


def measure(profile, divisor=1):
    with make("pick-place-v3", hardware_control=True) as e:
        obs = e.reset(930102)
        obs = (
            configure_fixture(e, obs)
            if profile == "fixture"
            else configure(e, obs, profile)
        )
        initial = fingerprint(e, obs)
        m = e.model
        m.opt.timestep /= divisor
        e.env.frame_skip *= divisor
        audit = DropAudit(m, e.data)
        first = None
        with audit.observe():
            for i in range(500):
                obs, _, term, trunc, info = e.step(e.scripted_action(obs))
                if first is None and info["success"]:
                    first = i + 1
                if term or trunc:
                    break
        if audit.samples != 2500 * divisor or not np.isclose(
            audit.dt * audit.samples, 6.25
        ):
            raise RuntimeError("Changed episode duration")
        return {
            "profile": profile,
            "divisor": divisor,
            "rollout_sha256": initial,
            "mass_kg": float(m.body("obj").mass[0]),
            "inertia_kg_m2": m.body("obj").inertia.tolist(),
            "first": first,
            "final": bool(info["success"]),
            "peak_z_m": audit.peak_z,
            "landing": audit.landing,
            "audit": audit.summary(),
        }


if __name__ == "__main__":
    out = [measure("fixture", n) for n in (1, 2, 3)] + [
        measure(k) for k in ("tabletop", "wood", "support")
    ]
    print(json.dumps(out, allow_nan=False, indent=2))
