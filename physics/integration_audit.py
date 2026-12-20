"""Inspect every Meta-World integration step, then compare with untouched batched stepping."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from emb.contact_audit import ContactAudit
from emb.metaworld import make, names
from physics.metaworld import pair_names


class Contacts:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.count = 0
        self.deep = 0
        self.loaded = 0
        self.contacts = ContactAudit(model, data)
        self.peaks = {}
        self.wrench = np.zeros(6)
        self.axes = []
        for kind, key, scale in (
            (mj.mjtJoint.mjJNT_SLIDE, "slide_excess_mm", 1000),
            (mj.mjtJoint.mjJNT_HINGE, "hinge_excess_deg", 180 / np.pi),
        ):
            ids = np.flatnonzero((model.jnt_type == kind) & (model.jnt_limited != 0))
            if ids.size:
                self.axes.append(
                    (ids, model.jnt_qposadr[ids], model.jnt_range[ids].T, key, scale)
                )

    def peak(self, name, value, contact):
        if value > self.peaks.get(name, {}).get("value", 0.0):
            self.peaks[name] = {
                "value": float(value),
                "sample": self.count,
                "pair": pair_names(self.model, contact),
            }

    def advance(self, ctrl, n_frames):
        # Gymnasium 1.4.0 uses a single nstep call then recomputes constraint forces.
        # Keep that order. At each step inspect the solver contact before any forward pass.
        m, d = self.model, self.data
        d.ctrl[:] = ctrl
        for _ in range(n_frames):
            mj.mj_step(m, d)
            self.count += 1
            if d.warning.number.any() or not np.isfinite(d.qacc).all():
                raise RuntimeError("Solver warning or invalid acceleration")
            for ids, addresses, (lower, upper), key, scale in self.axes:
                q = d.qpos[addresses]
                violation = np.maximum(lower - q, q - upper)
                j = violation.argmax()
                value = violation[j] * scale
                if value > self.peaks.get(key, {}).get("value", 0.0):
                    idx = int(ids[j])
                    self.peaks[key] = {
                        "value": float(value),
                        "sample": self.count,
                        "joint": m.joint(idx).name or f"joint_{idx}",
                        "body": m.body(m.jnt_bodyid[idx]).name,
                    }
            self.contacts.sample()
            deep = loaded = False
            for i, c in enumerate(d.contact):
                if c.efc_address < 0:
                    continue
                mj.mj_contactForce(m, d, i, self.wrench)
                normal = self.wrench[0]
                if not np.isfinite(normal):
                    raise RuntimeError("Invalid contact force")
                mm = -1000 * c.dist
                self.peak("N", normal, c)
                self.peak("mm", mm, c)
                deep |= mm > 5
                if normal > 0.01:
                    self.peak("loaded_mm", mm, c)
                    loaded |= mm > 5
            self.deep += int(deep)
            self.loaded += int(loaded)
        mj.mj_rnePostConstraint(m, d)

    def summary(self):
        return {
            "samples": self.count,
            "deep_steps": self.deep,
            "over_500_N_steps": self.contacts.exceed["point_normal_N"],
            "pair_over_500_N_steps": self.contacts.exceed["pair_resultant_N"],
            **(
                {"pair_resultant_N": self.contacts.peaks["pair_resultant_N"]}
                if "pair_resultant_N" in self.contacts.peaks
                else {}
            ),
            "loaded_deep_steps": self.loaded,
            **self.peaks,
        }


def episode(env, obs, audit=None):
    digest = hashlib.sha256()
    first = None
    first_check = None
    start = env.data.time
    for _ in range(env.horizon):
        obs, reward, terminated, truncated, info = env.step(env.scripted_action(obs))
        if (
            env.env._did_see_sim_exception
            or not np.isfinite(obs).all()
            or not np.isfinite(reward)
        ):
            raise RuntimeError("Invalid solver state or reward")
        ok = bool(info["success"])
        for x in (
            obs,
            env.data.qpos,
            env.data.qvel,
            env.data.ctrl,
            np.array([reward, terminated, truncated, ok]),
        ):
            digest.update(x.tobytes())
        if ok and first is None:
            first = env.steps
            if audit is not None:
                first_check = audit.summary()
        if terminated or truncated:
            break
    if audit is not None and (
        not audit.count
        or not np.isclose(
            env.data.time - start,
            audit.count * env.model.opt.timestep,
            atol=1e-9,
            rtol=0,
        )
    ):
        raise RuntimeError("Incomplete integration coverage")
    return {
        "steps": env.steps,
        "first": first,
        "final": ok,
        "sha256": digest.hexdigest(),
    }, first_check


def run(job):
    task, seed, repair, *extra = job
    (force_control,) = extra or [False]
    opts = {"repair": repair, "force_control": force_control}
    with make(task, **opts) as env:
        obs = env.reset(seed)
        initial = hashlib.sha256(obs.tobytes()).hexdigest()
        settings = env.changes
        audit = Contacts(env.model, env.data)
        with patch.object(env.env, "_step_mujoco_simulation", audit.advance):
            result, early = episode(env, obs, audit)
        dt = env.model.opt.timestep
    with make(task, **opts) as clean:
        expected, _ = episode(clean, clean.reset(seed))
    if result != expected:
        raise ValueError(f"Stepper changed the replay for {task} {seed}")
    return {
        "task": task,
        "episode": seed,
        "repair": repair or force_control,
        "force_control": force_control,
        "initial_observation_sha256": initial,
        "changes": settings,
        "dt": dt,
        "engine": mj.__version__,
        **result,
        "until_first_or_end": early or audit.summary(),
        "full": audit.summary(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--repair", action="store_true")
    p.add_argument(
        "--force-control", action="store_true", help="Includes contact repair"
    )
    p.add_argument("--seeds", type=int, default=3, help="Number of consecutive seeds")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--seed-start", type=int, default=0)
    args = p.parse_args()
    if args.seeds < 1 or args.seed_start < 0:
        p.error("Expected a positive seed count and nonnegative start")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [
        (task, n, args.repair, args.force_control)
        for task in (args.tasks or names())
        for n in range(args.seed_start, args.seed_start + args.seeds)
    ]
    with (
        ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
        args.out.open("w") as f,
    ):
        for row in pool.map(run, jobs):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
