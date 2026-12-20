"""Replay all R1 actions from reset, check every pose and audit integration contacts."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.bddl_scene import BDDLScene
from emb.contact_audit import ContactAudit
from examples.trash import BIN, DT, TASK


class Loads(ContactAudit):
    def __init__(self, e, cans):
        super().__init__(e.model, e.data)
        self.bin = self.model.body(BIN).id
        self.ids = {self.model.body(n).id: k for k, n in enumerate(cans)}
        self.fingers = {
            self.model.body(f"{side}_gripper_finger_link{i}").id: k * 2 + i - 1
            for k, side in enumerate(("left", "right"))
            for i in (1, 2)
        }
        self.loads = []
        self.obstacles = set()

    def sample(self):
        super().sample()
        loads = np.zeros((len(self.ids), 4))
        for c in self.data.contact:
            if c.efc_address < 0:
                continue
            a, b = self.model.geom_bodyid[c.geom]
            if b in self.ids:
                a, b = b, a
            if a in self.ids and b in self.fingers:
                loads[self.ids[a], self.fingers[b]] += self.data.efc_force[
                    c.efc_address
                ]
            elif a in self.ids and b not in self.ids and b not in (self.bin, 0):
                self.obstacles.add(self.model.body(b).name)
        self.loads.append(loads)


def verify(folder):
    with np.load(folder / "trace.npz", allow_pickle=False) as z:
        trace = {k: z[k] for k in z.files}
    actions = np.load(folder / "actions.npy", allow_pickle=False)
    np.testing.assert_array_equal(actions, trace["actions"])
    if (
        actions.shape != (len(trace["time"]) - 1, 25)
        or np.max(np.abs(actions)) > 1
        or int(trace["episode"]) != 0
    ):
        raise ValueError("Bad command stream")
    np.testing.assert_allclose(
        trace["time"], np.arange(len(actions) + 1) * DT, atol=1e-8, rtol=0
    )
    with BDDLScene(TASK, physics="reference", r1_fingers="split") as e:
        e.reset(0)
        m, d = e.model, e.data
        cans = [n for n in e.specs if n.startswith("can__")]
        audit = Loads(e, cans)
        xyz = []

        def check(i, info):
            for k in ("qpos", "qvel", "ctrl"):
                np.testing.assert_array_equal(getattr(d, k), trace[k][i])
            inside = [e.test("inside", n, BIN) for n in cans]
            np.testing.assert_array_equal(inside, trace["inside"][i])
            if (
                not info["scored"]
                or info["success"] != all(inside)
                or info["success"] != trace["success"][i]
            ):
                raise ValueError("Replay score diverged")
            xyz.append([d.body(n).xpos.copy() for n in cans])

        check(0, e.outcome()[-1])
        with audit.observe():
            for i, action in enumerate(actions, 1):
                _, reward, done, trunc, info = e.step(action)
                if trunc or done != bool(reward) or done != info["success"]:
                    raise ValueError("Inconsistent step result")
                check(i, info)
        loads = np.array(audit.loads)
        xyz = np.array(xyz)
        last = round(1 / DT)
        if (
            trace["inside"][0].any()
            or not trace["success"][-last - 1 :].all()
            or loads[-round(1 / audit.dt) :].max() > 0.01
            or audit.obstacles
        ):
            raise ValueError(
                f"Invalid initial state, incomplete release or obstacle contact: {audit.obstacles}"
            )
        items = []
        for i, n in enumerate(cans):
            z = xyz[:, i, 2]
            fingers = loads[:, i].reshape(-1, 2, 2)
            paired = (fingers > 0.01).all(axis=2)
            at_height = np.repeat(z[1:] > 0.5, round(DT / audit.dt))
            raised = (paired & at_height[:, None]).sum(axis=0) * audit.dt
            if raised.max() < 1 or z[0] > 0.063:
                raise ValueError("No sustained two-finger lift from floor")
            items.append(
                {
                    "name": n,
                    "mass_g": 1000 * m.body(n).mass[0],
                    "peak_center_height_m": z.max(),
                    "hand": ("left", "right")[raised.argmax()],
                    "paired_contact_above_50cm_s": raised.max(),
                    "peak_single_finger_N": fingers.max(),
                    "first_inside_s": DT
                    * int(np.flatnonzero(trace["inside"][:, i])[0]),
                    "final_center_m": xyz[-1, i].tolist(),
                    "last_second_drift_mm": 1000
                    * np.linalg.norm(xyz[-last - 1 :, i] - xyz[-1, i], axis=1).max(),
                }
            )
        return {
            "task": TASK,
            "goal": e.goal,
            "episode": 0,
            "physics": e.physics,
            "control": e.control,
            "split_fingers": True,
            "mujoco": mj.__version__,
            "actions": len(actions),
            "frames": len(xyz),
            "seconds": len(actions) * DT,
            "first_success_s": DT * int(np.flatnonzero(trace["success"])[0]),
            "terminal_success": info["success"],
            "warnings": int(d.warning.number.sum()),
            "cans": items,
            "contacts": audit.summary(),
            "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
            "positions_sha256": hashlib.sha256(trace["qpos"].tobytes()).hexdigest(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("artifacts/trash"))
    args = parser.parse_args()
    result = json.dumps(verify(args.folder), indent=2, allow_nan=False)
    (args.folder / "verification.json").write_text(result + "\n")
    print(result)
