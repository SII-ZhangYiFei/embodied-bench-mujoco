"""Post-hoc impedance and bilateral lift diagnostic on locked support_v2 commands."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.contact_audit import ContactAudit
from emb.libero import Libero
from physics.libero_demo import pose_hash

ROOT = Path("docs/physics/revision")


def progressive(m):
    """Experimental solver profile. Retain masks, friction and controller gains."""
    active = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    arm = m.body_rootid[m.geom_bodyid] == m.body("robot0_base").id
    m.geom_solref[active, 0] = 0.004
    m.geom_solimp[active & ~arm, :] = [0.06, 0.99, 0.0016, 0.5, 2]
    m.geom_solimp[active & arm, :] = [0.05, 0.99, 0.0037, 0.5, 2]


class LiftAudit(ContactAudit):
    def __init__(self, env):
        m = env.model
        super().__init__(m, env.data)
        # The first elliptic EFC row gives the normal load in newtons.
        if m.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC or not np.isclose(self.dt, 0.002):
            raise ValueError("Expected a 2 ms elliptic LIBERO model")
        (goal,) = env.env.env.parsed_problem["goal_state"]
        self.target = goal[1]
        self.body = env.env.env.obj_body_id[self.target]
        self.which = np.zeros(m.nbody, dtype=np.int8)
        for side, names in enumerate(
            (("leftfinger", "finger_joint1_tip"), ("rightfinger", "finger_joint2_tip")),
            start=1,
        ):
            for name in names:
                self.which[m.body("gripper0_" + name).id] = side
        self.count = self.longest = 0
        self.z0 = None

    def sample(self):
        super().sample()
        if self.z0 is None or self.data.xpos[self.body, 2] < self.z0 + 0.02:
            self.count = 0
            return
        sides = 0
        m = self.model
        for c in self.data.contact:
            if c.efc_address < 0 or self.data.efc_force[c.efc_address] < 0.05:
                continue
            a, b = m.geom_bodyid[c.geom]
            if m.body_rootid[a] == self.body:
                sides |= int(self.which[b])
            if m.body_rootid[b] == self.body:
                sides |= int(self.which[a])
        self.count = self.count + 1 if sides == 3 else 0
        self.longest = max(self.longest, self.count)


def trial(job):
    r, root, variant = job
    s, t, p, h = r["suite"], r["task"], r["episode"], r["hardware"]
    source = r.get("source_episode", p)
    actions = np.load(root / f"{s}-{t}-{source}-{int(h)}.npy", allow_pickle=False)
    if (
        actions.ndim != 2
        or actions.shape[1] != 7
        or not 10 < len(actions) <= 280
        or hashlib.sha256(actions.tobytes()).hexdigest() != r["actions_sha256"]
    ):
        raise ValueError("Action mismatch")
    with Libero(s, t, benchmark=True, support_v2=True, hardware_control=h) as e:
        e.reset(p)
        if pose_hash(e) != r["initial_sha256"] or e.env.check_success():
            raise ValueError("Invalid start")
        if variant:
            progressive(e.model)
        audit = LiftAudit(e)
        with audit.observe():
            for a in actions:
                _, _, done, trunc, info = e.step(a)
                if e.steps == 10:
                    audit.z0 = e.data.xpos[audit.body, 2]
                if done or trunc:
                    break
        ok = bool(info["success"])
        if audit.samples != e.steps * 25 or (ok and e.steps <= 10):
            raise ValueError("Incomplete audit or passive success")
        out = {
            k: r[k]
            for k in (
                "suite",
                "task",
                "episode",
                "hardware",
                "initial_sha256",
                "actions_sha256",
            )
        }
        out.update(
            source_episode=source,
            progressive=variant,
            success=ok,
            steps=e.steps,
            samples=audit.samples,
            target=audit.target,
            lift_samples=audit.longest,
            pair_N=audit.peaks["pair_resultant_N"]["value"],
            peak_depth_mm=audit.peak_depth_mm(),
            depth_pair=audit.peaks["depth_mm"]["pair"],
            force_pair=audit.peaks["pair_resultant_N"]["pair"],
            exceed=audit.exceed,
        )
        if not variant and (
            any(out[k] != r[k] for k in ("steps", "samples", "pair_N", "peak_depth_mm"))
            or ok != r.get("success", r.get("ever_success"))
        ):
            raise ValueError("Frozen support_v2 result changed")
        return out


def jobs(original, closed):
    for name, root in (("smolvla-support", closed), ("libero-support", original)):
        for r in map(json.loads, (ROOT / f"{name}.jsonl").read_text().splitlines()):
            if name == "libero-support" and (
                r["episode"] < 3 or r["mode"] != "support_v2"
            ):
                continue
            for variant in (False, True):
                yield r, root, variant


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("closed", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for out in pool.map(trial, jobs(args.original, args.closed)):
            print(json.dumps(out, allow_nan=False), flush=True)
