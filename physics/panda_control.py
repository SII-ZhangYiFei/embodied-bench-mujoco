"""Paired, action-identical demo/controller comparisons including all substeps."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from emb import suite_tasks
from emb.contact_audit import ContactAudit
from emb.control import FER_SPEED
from emb.libero import Libero
from physics.libero_demo import pose_hash, release_models, restore, task_map


class Audit(ContactAudit):
    def __init__(self, e):
        super().__init__(e.model, e.data)
        m = e.model
        self.arm = np.array([i for i in range(m.nu) if "_torq_j" in m.actuator(i).name])
        self.hand = np.array(
            [i for i in range(m.nu) if "gripper_finger_joint" in m.actuator(i).name],
            dtype=int,
        )
        self.dofs = m.jnt_dofadr[m.actuator_trnid[self.arm, 0]]
        self.vmax = np.tile(FER_SPEED, len(self.arm) // 7)
        self.nfast = 0
        self.torque_rate = 0
        self.hand_rate = 0
        self.hand_effort = 0
        self.last = None

    def sample(self):
        super().sample()
        d = self.data
        if self.last is not None:
            rate = np.abs(d.ctrl - self.last) / self.dt
            self.torque_rate = max(self.torque_rate, rate[self.arm].max())
            if len(self.hand):
                self.hand_rate = max(self.hand_rate, rate[self.hand].max())
        if len(self.hand):
            self.hand_effort = max(
                self.hand_effort, np.abs(d.actuator_force[self.hand]).max()
            )
        self.last = d.ctrl.copy()
        self.nfast += int((np.abs(d.qvel[self.dofs]) > self.vmax).any())

    def report(self):
        return {
            "substeps": self.samples,
            "overspeed_steps": self.nfast,
            "torque_slew_Nm_s": round(float(self.torque_rate), 5),
            "finger_target_mm_s": round(float(self.hand_rate) * 1000, 5),
            "finger_actuator_N": round(float(self.hand_effort), 5),
            "depth_mm": round(self.peaks.get("depth_mm", {}).get("value", 0), 5),
            "pair_N": round(self.peaks.get("pair_resultant_N", {}).get("value", 0), 5),
            "above": self.exceed,
        }


def compare(job, *, ablation=False):
    suite, index, episode, src = job
    results = []
    try:
        for hardware in (True,) if ablation else (False, True):
            native = suite == "robosuite"
            env = (
                suite_tasks.make(index, hardware_control=hardware)
                if native
                else Libero(suite, index, hardware_control=hardware)
            )
            with env as e:
                if native:
                    e.reset(episode)
                    actions = np.tile(e.neutral, (50, 1))
                    origin = "neutral_probe"
                else:
                    with np.load(src, allow_pickle=False) as tr:
                        restore(e, tr["model"].item(), tr["states"][0], episode)
                        actions = tr["actions"]
                    origin = e.origin
                initial = pose_hash(e)
                audit = Audit(e)
                ever = False
                with audit.observe():
                    for a in actions:
                        _, _, _, _, info = e.step(a)
                        final = info["success"]
                        ever |= bool(final)
                row = {
                    "suite": suite,
                    "task": index,
                    "episode": episode,
                    "origin": origin,
                    "hardware": hardware,
                    "start_hash": initial,
                    "action_hash": hashlib.sha256(actions.tobytes()).hexdigest(),
                    "steps": len(actions),
                    "ever": ever,
                    "final": bool(final),
                    **audit.report(),
                }
                if ablation:
                    row["ablation"] = "100mm_s"
                if hardware and not ablation:
                    for k in ("action_hash", "start_hash", "steps", "substeps"):
                        if row[k] != results[0][k]:
                            raise ValueError(f"{k} mismatch")
                results.append(row)
        return results
    finally:
        release_models()


def fast_finger_probe(job):
    # Isolate only the trajectory rate. Never used by the environment API.
    with patch("emb.panda_control.FINGER_SPEED", 0.1):
        return compare(job, ablation=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["libero", "plus", "pro", "robosuite"])
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--group", choices=["short", "long", "perturb"], default="short")
    p.add_argument("--fast-finger-probe", action="store_true")
    args = p.parse_args()
    if args.fast_finger_probe and (args.family != "libero" or args.group != "short"):
        p.error("Fast finger diagnostic is limited to LIBERO short tasks")
    runner = fast_finger_probe if args.fast_finger_probe else compare
    if args.family == "robosuite":
        jobs = [(args.family, name, 0, None) for name in suite_tasks.names()]
    else:
        tasks = task_map(args.family)
        jobs = []
        if args.cache is None:
            p.error("--cache is required for LIBERO families")
        if args.group == "perturb" and args.family == "libero":
            p.error("--group perturb requires a Pro or Plus family")
        for key, items in sorted(tasks.items()):
            long = key.startswith(("libero_90/", "libero_10/"))
            if (args.group == "short" and long) or (args.group == "long" and not long):
                continue
            if args.group == "perturb":
                from emb.variants import catalogue

                category = (
                    "03_runtime_object_move"
                    if args.family == "pro"
                    else "Objects Layout"
                )
                lookup = catalogue(args.family)
                items = [(s, i) for s, i in items if lookup[s][i].category == category]
                if not items:
                    raise ValueError(f"Missing perturbation for {key}")
            suite, index = items[0]
            jobs.append((suite, index, 0, args.cache / "traces" / key / "0.npz"))
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for rows in pool.imap(runner, jobs[args.start : args.stop]):
            for row in rows:
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
