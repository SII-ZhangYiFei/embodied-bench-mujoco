"""Reexecute the 25D motion commands, recompute scores and inspect all contacts."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from examples.house_trash import PROFILES, ROOT, cylinder_inside, make_env
from examples.trash import BIN, DT
from physics.trash_sensitivity import final_geometry
from physics.trash_verify import Loads


class HouseLoads(Loads):
    def __init__(self, env, cans):
        super().__init__(env, cans)
        self.room = {
            i: self.model.geom(i).name
            for i in range(self.model.ngeom)
            if self.model.geom(i).name.startswith("room_")
        }
        self.touches = set()

    def sample(self):
        super().sample()
        for pair in self.data.contact.geom:
            for g in pair:
                if g in self.room:
                    self.touches.add(self.room[g])


def first(flags):
    idx = np.flatnonzero(flags)
    return float(idx[0] * DT) if len(idx) else None


def verify(folder, profile, dt_ms=1, *, hardware_control=False, transfer=False):
    with np.load(folder / "trace.npz", allow_pickle=False) as z:
        tr = {k: z[k] for k in z.files}
    actions = np.load(folder / "actions.npy", allow_pickle=False)
    np.testing.assert_array_equal(actions, tr["actions"])
    if (
        actions.shape != (len(tr["time"]) - 1, 25)
        or np.abs(actions).max() > 1
        or int(tr["episode"]) != 0
    ):
        raise ValueError("Unexpected action stream")
    np.testing.assert_allclose(
        tr["time"], np.arange(len(actions) + 1) * DT, atol=1e-8, rtol=0
    )
    with make_env(profile, hardware_control=hardware_control) as e:
        e.reset()
        m, d = e.model, e.data
        m.opt.timestep = dt_ms * 0.001
        mj.mj_forward(m, d)
        names = [k for k in e.specs if k.startswith("can__")]
        audit = HouseLoads(e, names)
        xyz = []
        positions = []
        inside = []
        contained = []

        def check(i, info):
            a = [e.test("inside", n, BIN) for n in names]
            b = [cylinder_inside(e, n) for n in names]
            if not info["scored"] or info["success"] != all(a):
                raise ValueError("Inconsistent outcome")
            if dt_ms == 1 and not transfer:
                for k in ("qpos", "qvel", "ctrl"):
                    np.testing.assert_array_equal(getattr(d, k), tr[k][i])
                np.testing.assert_array_equal(a, tr["inside"][i])
                np.testing.assert_array_equal(b, tr["contained"][i])
                if all(a) != tr["success"][i]:
                    raise ValueError("Score mismatch")
            xyz.append([d.body(n).xpos.copy() for n in names])
            positions.append(d.qpos.copy())
            inside.append(a)
            contained.append(b)

        check(0, e.outcome()[-1])
        with audit.observe():
            for i, a in enumerate(actions, 1):
                _, reward, done, trunc, info = e.step(a)
                if trunc or done != bool(reward) or done != info["success"]:
                    raise ValueError("Unexpected termination")
                check(i, info)
        xyz = np.array(xyz)
        positions = np.array(positions)
        inside = np.array(inside)
        contained = np.array(contained)
        loads = np.array(audit.loads)
        last = round(1 / DT)
        stride = round(DT / audit.dt)
        items = []
        for j, n in enumerate(names):
            z = xyz[:, j, 2]
            fingers = loads[:, j].reshape(-1, 2, 2)
            double = (fingers > 0.01).all(axis=2)
            lifted = np.repeat(z[1:] > 0.50, stride)
            hold = double & lifted[:, None]
            carried = tr["phase"] == f"carry_{j + 1}"
            slosh = None
            if profile not in ("baseline", "empty"):
                idx = [m.joint(f"slosh_{j + 1}_{a}").qposadr[0] for a in "xy"]
                slosh = float(
                    np.max(np.linalg.norm(positions[carried][:, idx], axis=1)) * 1000
                )
            items.append(
                {
                    "name": n,
                    "mass_g": float(1000 * m.body_subtreemass[m.body(n).id]),
                    "peak_center_height_m": float(z.max()),
                    "paired_contact_above_50cm_s": float(hold.sum(0).max() * audit.dt),
                    "peak_per_finger_N": float(fingers.max()),
                    "peak_surge_during_carry_mm": slosh,
                    "first_inside_s": first(inside[:, j]),
                    "first_contained_s": first(contained[:, j]),
                    "final_tilt_deg": float(
                        np.degrees(np.arccos(np.clip(d.body(n).xmat[-1], -1, 1)))
                    ),
                    "final_geometry": final_geometry(e, n),
                    "last_second_drift_mm": float(
                        1000
                        * np.linalg.norm(xyz[-last - 1 :, j] - xyz[-1, j], axis=1).max()
                    ),
                }
            )
        return {
            "profile": profile,
            "mujoco": mj.__version__,
            "dt_ms": dt_ms,
            "exact_replay": dt_ms == 1 and not transfer,
            "controller": e.control,
            "transfer": transfer,
            "actions": len(actions),
            "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
            "positions_sha256": hashlib.sha256(positions.tobytes()).hexdigest(),
            "duration_s": DT * len(actions),
            "base_path_m": float(
                np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1).sum()
            ),
            "first_success_s": first(inside.all(1)),
            "first_all_contained_s": first(contained.all(1)),
            "inside": inside[-1].tolist(),
            "contained": contained[-1].tolist(),
            "all_contained_last_second": bool(contained[-last - 1 :].all()),
            "final_release": bool(loads[-round(1 / audit.dt) :].max() <= 0.01),
            "furniture_contacts": sorted(audit.touches),
            "other_can_contacts": sorted(audit.obstacles),
            "warnings": int(d.warning.number.sum()),
            "cans": items,
            "contacts": audit.summary(),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=PROFILES)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--step-ms", type=float, choices=(0.5, 1.0, 2.0), default=1.0)
    p.add_argument("--hardware-control", action="store_true")
    p.add_argument(
        "--transfer",
        action="store_true",
        help="Use the selected controller on recorded actions, allowing state divergence",
    )
    args = p.parse_args()
    if args.hardware_control and not args.transfer and args.root == ROOT:
        args.root = ROOT / "hardware"
    folder = args.root / args.profile
    result = verify(
        folder,
        args.profile,
        args.step_ms,
        hardware_control=args.hardware_control,
        transfer=args.transfer,
    )
    prefix = "transfer" if args.transfer else "audit"
    dest = folder / f"{prefix}-{args.step_ms:g}ms.json"
    dest.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(dest, result["inside"], result["contained"])
