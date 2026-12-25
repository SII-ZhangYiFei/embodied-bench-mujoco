"""Replace one PRO runtime teleport with a bounded planar push in this episode."""

import math

import mujoco as mj
import numpy as np


def install(e):
    """Call after reset, before stepping. Close this handle before another reset."""
    if e.steps or getattr(e, "moved", False) or "runtime_move" not in e.cfg:
        raise ValueError("Expected a fresh PRO runtime_move episode")
    if getattr(e, "_pro_push", None) is not None or e.guard_runtime_move:
        raise ValueError("Cannot combine runtime move handlers")
    return Push(e)


class Push:
    """No reward, language, target predicates, action or policy information used."""

    def __init__(self, e):
        c = e.cfg["runtime_move"]
        self.name = c["object"][0]
        self.delta = np.asarray(c["delta_xy"], dtype=float)
        self.distance = float(np.linalg.norm(self.delta))
        self.threshold = float(c["distance_threshold"][0])
        self.fallback = int(c["fallback_step"][0])
        self.e = e
        self.m, self.d = e.model, e.data
        self.dt = float(self.m.opt.timestep)
        if (
            self.delta.shape != (2,)
            or not 0 < self.distance <= 1
            or not 0 < self.dt <= 0.002
        ):
            raise ValueError("Unsupported move or integration period")
        target = self.name + "_main"
        body = self.m.body(target)
        self.bid = body.id
        self.fixed = target in e.fixed
        if not self.fixed:
            j = body.jntadr[0]
            if j < 0 or self.m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
                raise ValueError("Expected a free body")
            self.q, self.v = self.m.jnt_qposadr[j], self.m.jnt_dofadr[j]
            self.mass = float(body.mass[0])
            if self.mass <= 0 or not np.isclose(self.mass, body.subtreemass[0]):
                raise ValueError("The push requires one rigid target")
        self.robot = np.array(
            [
                self.m.body(i).name.startswith(("gripper", "robot"))
                for i in range(self.m.nbody)
            ]
        )
        self.status = "not_triggered"
        self.reason = None
        self.trigger_step = None
        self.end_step = None
        self.travel = 0.0
        self.error = None
        self.peak_force = 0.0
        self.samples = 0
        self.rest = 0
        self.stable = 0
        self.unsupported = 0
        self.plane = None
        self.sim = e.env.sim
        self.original_step = e.step
        self.integrate = self.sim.step
        # The source config is cached and shared across simultaneous instances.
        self.override = {k: v for k, v in e.cfg.items() if k != "runtime_move"}
        e._pro_push = self
        e.step = self._step
        self.sim.step = self._integrate

    def close(self):
        """Detach only the two instance-local wrappers installed by this handle."""
        if getattr(self.e, "_pro_push", None) is self:
            self.e.step = self.original_step
            self.sim.step = self.integrate
            del self.e._pro_push

    def _step(self, action):
        e = self.e
        if self.trigger_step is None:
            ee = self.d.site_xpos[e.env.robots[0].eef_site_id]
            if (
                e.steps >= self.fallback
                or np.linalg.norm(ee - self.d.xpos[self.bid]) <= self.threshold
            ):
                self.trigger_step = e.steps + 1
                if self.fixed:
                    self._stop("blocked", "fixed_fixture")
                else:
                    self.start = self.d.qpos[self.q : self.q + 2].copy()
                    self.goal = self.start + self.delta
                    self.status = "active"
        previous = e.cfg
        e.cfg = self.override
        before = self.samples
        active = self.status == "active"
        try:
            result = self.original_step(action)
        finally:
            e.cfg = previous
        if active and self.samples == before:
            raise RuntimeError("The runtime push missed an integration step")
        return result

    def _stop(self, status, reason):
        self.status = status
        self.reason = reason
        self.end_step = self.e.steps + 1

    def _position(self):
        xy = self.d.qpos[self.q : self.q + 2]
        self.travel = float(np.linalg.norm(xy - self.start))
        diff = self.goal - xy
        self.error = float(np.linalg.norm(diff))
        return diff

    def _support(self):
        heights = []
        for c in self.d.contact:
            if c.efc_address < 0 or min(c.geom) < 0:
                continue
            a, b = self.m.geom_bodyid[c.geom]
            if self.bid != a and self.bid != b:
                continue
            other = b if a == self.bid else a
            normal_z = -c.frame[2] if a == self.bid else c.frame[2]
            if self.robot[other]:
                self._stop("blocked", "robot_contact")
                return None
            if normal_z < 0.95 or c.dist < -0.001:
                self._stop("blocked", "obstacle")
                return None
            heights.append(c.pos[2])
        if not heights:
            self.unsupported += 1
            if self.plane is None or self.unsupported * self.dt > 0.05:
                self._stop("blocked", "unsupported")
                return None
            # Very short gaps occur in the light PRO meshes during sliding.
            # Never keep pushing into a fall or use a stale plane beyond 12 ms.
            if (
                self.unsupported * self.dt > 0.012
                or abs(self.d.qpos[self.q + 2] - self.last_z) > 0.001
            ):
                return None
        else:
            self.unsupported = 0
            self.plane = min(heights)
            self.last_z = self.d.qpos[self.q + 2]
        return self.plane

    def _drive(self):
        diff = self._position()
        vel = self.d.qvel[self.v : self.v + 3]
        if np.linalg.norm(vel) > 0.35:
            self._stop("blocked", "speed")
            return None
        height = self._support()
        if self.status == "blocked":
            return None
        if self.rest or self.error <= 0.003:
            # Wait 50 ms after release, then require 20 ms of steady support.
            self.rest += 1
            if (self.rest - 1) * self.dt >= 0.05:
                steady = (
                    self.error <= 0.005
                    and np.linalg.norm(vel) <= 0.04
                    and not self.unsupported
                )
                self.stable = self.stable + 1 if steady else 0
                if (self.stable - 1) * self.dt >= 0.02:
                    self._stop("completed", None)
                elif (self.rest - 1) * self.dt >= 0.25:
                    self._stop("incomplete", "drift")
            return None
        if self.samples * self.dt > 2.0:
            self._stop("incomplete", "time_limit")
            return None
        if height is None:
            return None
        # Velocity feedback against Coulomb friction, at most 15 N/kg and 2 N.
        desired = min(0.20, math.sqrt(6 * self.error)) * diff / self.error
        force = self.mass * 150 * (desired - vel[:2])
        size = float(np.linalg.norm(force))
        cap = min(2.0, 15 * self.mass)
        if size > cap:
            force *= cap / size
        self.peak_force = max(self.peak_force, min(cap, size))
        # Lower the horizontal line of action from the COM toward the support.
        # Cap the moment at one body weight times the vertical lever arm.
        z = (height - self.d.xipos[self.bid, 2]) * min(
            1, self.mass * 9.81 / max(1e-9, min(size, cap))
        )
        x, y = force
        return np.array([x, y, 0.0, -z * y, z * x, 0.0])

    def _integrate(self):
        if self.status != "active":
            return self.integrate()
        self.samples += 1
        wrench = self._drive()
        if wrench is None:
            return self.integrate()
        applied = self.d.xfrc_applied[self.bid]
        previous = applied.copy()
        try:
            applied[:] += wrench
            return self.integrate()
        finally:
            applied[:] = previous

    def report(self, done):
        """Raw goal status is unchanged. Do not credit interrupted perturbations."""
        if self.status == "active":
            self._position()
        return {
            "object": self.name,
            "status": self.status,
            "reason": self.reason,
            "trigger_step": self.trigger_step,
            "end_step": self.end_step,
            "goal_during_motion": bool(
                done
                and self.peak_force > 0
                and (self.end_step is None or self.end_step == self.e.steps)
            ),
            "travel_mm": 1000 * self.travel,
            "requested_mm": 1000 * self.distance,
            "error_mm": None if self.error is None else 1000 * self.error,
            "peak_push_N": self.peak_force,
            "samples": self.samples,
        }


def cases():
    """Three extreme LP50 records and the two models' first reference starts."""
    yield "pi0", "pro_goal_03", 0, 38, "original"
    yield "pi0", "pro_goal_03", 0, 10, "reference"
    yield "pi05", "pro_goal_03", 0, 37, "reference"
    for parent in ("10", "goal", "object", "spatial"):
        for task in range(10):
            for model in ("pi0", "pi05"):
                yield model, f"pro_{parent}_03", task, 0, "reference"


def replay(item):
    """Only the runtime move changes. Stop at goal or exhaustion of saved actions."""
    import json
    import sqlite3

    from emb.contact_audit import ContactAudit
    from emb.libero import Libero
    from emb.libero_shell import configure
    from physics.libero_demo import pose_hash, release_models
    from physics.panda_retract import WristAudit
    from physics.scale_report import check, decode

    root, key = item
    model, s, t, i, p = key
    path = root / (model + ".sqlite")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        cfg = dict(db.execute("SELECT k,v FROM config"))
        if cfg["model"] != model or cfg["version"] != "lp50-v1" or cfg["width"] != "8":
            raise ValueError("Expected the original LP50 database")
        raw, blob = db.execute(
            "SELECT record,data FROM results WHERE suite=? AND task=? AND episode=? AND profile=?",
            key[1:],
        ).fetchone()
        row = json.loads(raw)
        if check(row).key != key[1:]:
            raise ValueError("Mismatched episode")
        actions = decode(row, blob)
    hw = p == "reference"
    with Libero(s, t, benchmark=True, reset_v3=hw, hardware_control=hw) as e:
        e.reset(i)
        if pose_hash(e) != row["initial_sha256"] or e.env.check_success():
            raise ValueError("Different or passive start")
        if hw:
            configure(e.model)
            wrist = WristAudit(e)
            wrist.install(e.env.robots[0].controller)
        motion = install(e)
        audit = ContactAudit(e.model, e.data)
        with audit.observe():
            for a in actions:
                _, _, done, trunc, _ = e.step(a)
                if done or trunc:
                    break
        if trunc or audit.samples != 25 * e.steps or e.data.warning.number.any():
            raise RuntimeError("Invalid replay")
        result = dict(
            model=model,
            suite=s,
            task=t,
            episode=i,
            profile=p,
            old_goal=row["status"] == "success",
            goal=bool(done),
            old_steps=len(actions),
            steps=e.steps,
            old_N=row["pair_N"],
            new_N=audit.peaks.get("pair_resultant_N", {}).get("value", 0),
            new_point_N=audit.peaks.get("point_normal_N", {}).get("value", 0),
            old_mm=row["peak_depth_mm"],
            new_mm=audit.peak_depth_mm(),
            **motion.report(done),
        )
        motion.close()
    del e, audit, motion
    if hw:
        del wrist
    release_models()
    return result


if __name__ == "__main__":
    import argparse
    import json
    from multiprocessing import get_context
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with get_context("spawn").Pool(args.workers, maxtasksperchild=12) as pool:
        for result in pool.imap(replay, ((args.root, k) for k in cases())):
            print(json.dumps(result, allow_nan=False), flush=True)
