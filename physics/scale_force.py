"""Compare fixed LP50 commands with a local fixture-approach limiter."""

import argparse
import json
import multiprocessing as mp
import sqlite3
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.contact_audit import ContactAudit
from emb.libero import Libero
from emb.libero_shell import configure
from physics.libero_demo import pose_hash, release_models
from physics.panda_retract import WristAudit, damp
from physics.scale_report import check, cohort, decode, score


def ratio(gap, inward):
    """Keep a 2.5 mm allowance plus half of the available normal gap."""
    if not np.isfinite([gap, inward]).all():
        raise ValueError("Nonfinite approach")
    limit = 0.0025 + max(0.0, gap) * 0.5
    return limit / inward if inward > limit else 1.0


def imminent(gap, closing):
    """Already in contact or approaching within one 50 ms command."""
    if not np.isfinite([gap, closing]).all():
        raise ValueError("Nonfinite gap or speed")
    return gap <= 0.05 * max(0.0, closing)


def install(e, *, predictive=False):
    """Apply after LP50 wrist and table limits. Keep the motor envelope."""
    from scipy.spatial.transform import Rotation

    m, d, c = e.model, e.data, e.env.robots[0].controller
    if c.interpolator_pos is not None or c.interpolator_ori is not None:
        raise ValueError("Expected direct OSC targets")
    roots = m.body_rootid[m.geom_bodyid]
    free = np.isin(roots, m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE])
    robot = roots == m.body("robot0_base").id
    fixture = ~free & ~robot
    active = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    hand = (
        robot
        & active
        & np.array([m.body(b).name.startswith("gripper0_") for b in m.geom_bodyid])
    )
    if not hand.any():
        raise ValueError("Missing hand collisions")
    bodies = np.unique(m.geom_bodyid[hand])
    probe = mj.MjData(m)
    jhand, jfixture = np.empty((2, 3, m.nv))
    upstream = c.set_goal
    limited = []

    def goal(*args, **kwargs):
        result = upstream(*args, **kwargs)
        # Probe contacts on isolated data. Restore the model before stepping.
        for field in (
            "xpos",
            "xipos",
            "ximat",
            "subtree_com",
            "xmat",
            "xquat",
            "geom_xpos",
            "geom_xmat",
        ):
            getattr(probe, field)[:] = getattr(d, field)
        gap, margin = m.geom_gap[hand].copy(), m.body_margin[bodies].copy()
        try:
            m.geom_gap[hand] = 0.06
            m.body_margin[bodies] = 0.06
            mj.mj_collision(m, probe)
        finally:
            m.geom_gap[hand] = gap
            m.body_margin[bodies] = margin
        gain = 1.0
        turn = Rotation.from_matrix(c.goal_ori @ c.ee_ori_mat.T).as_rotvec()
        delta = c.goal_pos - c.ee_pos
        for contact in probe.contact:
            a, b = contact.geom
            if hand[a] and fixture[b]:
                g, f = a, b
                normal = contact.frame[:3]
            elif fixture[a] and hand[b]:
                g, f = b, a
                normal = -contact.frame[:3]
            else:
                continue
            if predictive:
                mj.mj_jac(m, d, jhand, None, contact.pos, m.geom_bodyid[g])
                mj.mj_jac(m, d, jfixture, None, contact.pos, m.geom_bodyid[f])
                closing = normal @ (jhand - jfixture) @ d.qvel
                if not imminent(contact.dist, closing):
                    continue
            inward = normal @ (delta + np.cross(turn, contact.pos - c.ee_pos))
            gain = min(gain, ratio(contact.dist, inward))
        if gain < 1:
            damp(c, gain)
            limited.append(gain)
        return result

    c.set_goal = goal
    return limited


class Load(ContactAudit):
    def __init__(self, e):
        super().__init__(e.model, e.data)
        if e.model.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC:
            raise ValueError("Need elliptic contact rows")
        self.details = {}
        self.first_high = None

    def record(self, key, value, pair):
        high = key == "pair_resultant_N" and value > 500
        if high and self.first_high is None:
            self.first_high = self.samples
        if high and value > self.peaks.get(key, {}).get("value", 0):
            hits = []
            for c in self.data.contact:
                addr = c.efc_address
                if addr < 0 or tuple(sorted(self.model.geom_bodyid[c.geom])) != pair:
                    continue
                hits.append(
                    (
                        float(self.data.efc_force[addr]),
                        -float(self.data.efc_vel[addr]),
                        -1000 * float(c.dist),
                    )
                )
            point, speed, depth = max(hits)
            self.details = {
                "contacts": len(hits),
                "dominant_normal_N": point,
                "closing_m_s": speed,
                "depth_here_mm": depth,
            }
        super().record(key, value, pair)


class Incident(Load):
    """Collect one command interval of history for the largest high-force pair."""

    def __init__(self, e):
        super().__init__(e)
        self.history = deque(maxlen=25)
        self.window = None

    def record(self, key, value, pair):
        if key == "pair_resultant_N":
            self.now[pair] = float(value)
        super().record(key, value, pair)

    def sample(self):
        self.now = {}
        super().sample()
        if self.now:
            pair = max(self.now, key=self.now.get)
            if (
                self.now[pair] > 500
                and self.peaks["pair_resultant_N"]["sample"] == self.samples
            ):
                other = sorted(
                    [
                        (force, ids)
                        for ids, force in self.now.items()
                        if force > 1 and ids != pair and set(ids).intersection(pair)
                    ],
                    reverse=True,
                )
                speeds = []
                for b in pair:
                    vel = np.empty(6)
                    mj.mj_objectVelocity(
                        self.model, self.data, mj.mjtObj.mjOBJ_BODY, b, vel, 0
                    )
                    speeds.append(float(np.linalg.norm(vel[3:])))
                self.window = {
                    "com_speed_m_s": speeds,
                    "preceding_N": [x.get(pair, 0.0) for x in self.history],
                    "other_contacts": [
                        {"pair": [self.names[b] for b in ids], "force_N": force}
                        for force, ids in other[:4]
                    ],
                }
        self.history.append(self.now)


class PointIncident(Load):
    """Resolve opposing point loads on the same pair, including tangential force."""

    def __init__(self, e):
        super().__init__(e)
        self.window = None

    def sample(self):
        super().sample()
        peak = self.peaks.get("point_normal_N")
        if not peak or peak["sample"] != self.samples or peak["value"] <= 500:
            return
        vectors = []
        for i, c in enumerate(self.data.contact):
            if c.efc_address < 0:
                continue
            a, b = self.model.geom_bodyid[c.geom]
            pair = [self.names[p] for p in sorted((a, b))]
            if pair != peak["pair"]:
                continue
            mj.mj_contactForce(self.model, self.data, i, self.f)
            world = self.f[:3] @ c.frame.reshape(3, 3)
            vectors.append(
                {
                    "normal_N": float(self.f[0]),
                    "world_N": (world if a < b else -world).tolist(),
                    "geom_ids": c.geom.tolist(),
                    "depth_mm": -float(c.dist) * 1000,
                }
            )
        if (
            max(v["normal_N"] for v in vectors) != peak["value"]
            or peak["pair"][0] == peak["pair"][1]
        ):
            raise ValueError("Unexpected point peak")
        self.window = {
            "point_pair": peak["pair"],
            "point_sample": self.samples,
            "at_point_peak": vectors,
            "point_pair_N": float(
                np.linalg.norm(np.sum([v["world_N"] for v in vectors], axis=0))
            ),
        }


def run(row, actions, limit, *, context=False, predictive=False, point=False):
    with Libero(
        row["suite"], row["task"], hardware_control=True, benchmark=True, reset_v3=True
    ) as e:
        e.reset(row["episode"])
        if pose_hash(e) != row["initial_sha256"] or e.env.check_success():
            raise ValueError("Unexpected reset")
        audit = PointIncident(e) if point else Incident(e) if context else Load(e)
        if configure(e.model) != row["shell"]:
            raise ValueError("Changed contact settings")
        guard = WristAudit(e)
        guard.install(e.env.robots[0].controller)
        limited = install(e, predictive=predictive) if limit else []
        move = None
        with audit.observe():
            for a in actions:
                _, _, done, trunc, _ = e.step(a)
                if getattr(e, "moved", False) and move is None:
                    move = e.steps
                if done or trunc:
                    break
        if (
            trunc
            or audit.samples != e.steps * 25
            or e.steps <= 10
            or e.data.warning.number.any()
        ):
            raise ValueError("Unexpected dynamics")
        peak = audit.peaks["pair_resultant_N"]
        result = dict(
            steps=e.steps,
            success=done,
            pair_N=peak["value"],
            force_pair=peak["pair"],
            peak_depth_mm=audit.peak_depth_mm(),
            sample=peak["sample"],
            high_samples=audit.exceed["pair_resultant_N"],
            first_high=audit.first_high,
            move_step=move,
            point_N=audit.peaks["point_normal_N"]["value"],
            limited=len(limited),
            **audit.details,
        )
        if not limit and (
            any(
                result[k] != row[k]
                for k in ("pair_N", "force_pair", "peak_depth_mm", "steps")
            )
            or done != (row["status"] == "success")
        ):
            raise ValueError(f"LP50 mismatch {row['suite']}")
        if context or point:
            if audit.window is None:
                raise ValueError("Expected a force incident")
            result.update(audit.window)
        return result


def points(item):
    row, blob = item
    try:
        return {
            "model": row["model"],
            "suite": row["suite"],
            "task": row["task"],
            "episode": row["episode"],
            **run(row, decode(row, blob), False, point=True),
        }
    finally:
        release_models()


def incident(item):
    row, blob = item
    try:
        return {
            "model": row["model"],
            "suite": row["suite"],
            "task": row["task"],
            "episode": row["episode"],
            **run(row, decode(row, blob), False, context=True),
        }
    finally:
        release_models()


def predict_pair(item):
    row, blob = item
    try:
        return {
            **{
                k: row[k]
                for k in (
                    "model",
                    "suite",
                    "task",
                    "episode",
                    "initial_sha256",
                    "actions_sha256",
                )
            },
            "predictive": run(row, decode(row, blob), True, predictive=True),
        }
    finally:
        release_models()


def pair(item):
    row, blob = item
    actions = decode(row, blob)
    data = {
        k: row[k]
        for k in (
            "model",
            "suite",
            "task",
            "episode",
            "initial_sha256",
            "actions_sha256",
        )
    }
    for key in ("reference", "approach"):
        try:
            data[key] = run(row, actions, key == "approach")
        finally:
            release_models()
    return data


def records(root, manifest=None):
    expected = cohort("first")
    rows = []
    for model in ("pi0", "pi05"):
        with sqlite3.connect(
            (root / (model + ".sqlite")).resolve().as_uri() + "?mode=ro", uri=True
        ) as db:
            cfg = dict(db.execute("select k,v from config"))
            if cfg["model"] != model or cfg["width"] != "8":
                raise ValueError("Wrong model or width")
            for job in sorted(expected, key=lambda j: j.key):
                raw = db.execute(
                    "select record,data from results where suite=? and task=? and episode=? and profile=?",
                    job.key,
                ).fetchone()
                if not raw:
                    raise ValueError("Incomplete panel")
                row = {**json.loads(raw[0]), "model": model, "width": 8}
                if check(row) != job:
                    raise ValueError("Record mismatch")
                rows.append((row, raw[1]))
    score([r for r, _ in rows], expected)
    if manifest is not None:
        snapshot = [
            r
            for r in map(json.loads, manifest.read_text().splitlines())
            if check(r) in expected
        ]
        score(snapshot, expected)
        pinned = {(r["model"], check(r)): r for r in snapshot}
        if any(pinned[(r["model"], check(r))] != r for r, _ in rows):
            raise ValueError("Stored LP50 results differ from manifest")
    panel = [(r, b) for r, b in rows if r["profile"] == "reference"]
    if any(r["status"] not in ("success", "timeout") for r, _ in panel):
        raise ValueError("Need complete action traces for the first reference panel")
    return panel


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--manifest",
        type=Path,
        help="Require exact match to first cohort in a JSONL snapshot",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--predictive",
        action="store_true",
        help="Limit only contacts predicted within a single control interval",
    )
    mode.add_argument(
        "--incidents",
        action="store_true",
        help="Inspect only reference trajectories above 500 N",
    )
    mode.add_argument(
        "--point-only",
        type=Path,
        help="Inspect single-point exceptions in a completed transfer JSONL",
    )
    args = p.parse_args()
    rows = records(args.source, args.manifest)
    if args.incidents:
        rows = [i for i in rows if i[0]["pair_N"] > 500]
    worker = incident if args.incidents else predict_pair if args.predictive else pair
    if args.point_only:
        archived = list(map(json.loads, args.point_only.read_text().splitlines()))
        index = {(r["model"], r["suite"]): r for r in archived}
        if len(archived) != len(rows) or len(index) != len(rows):
            raise ValueError("Incomplete transfer report")
        selected = []
        for r, b in rows:
            old = index[r["model"], r["suite"]]
            if (
                any(
                    old[k] != r[k]
                    for k in ("task", "episode", "initial_sha256", "actions_sha256")
                )
                or old["reference"]["pair_N"] != r["pair_N"]
            ):
                raise ValueError("Changed transfer identity")
            if old["reference"]["point_N"] > 500 and r["pair_N"] <= 500:
                selected.append((r, b))
        rows = selected
        worker = points
    for family in ("libero", "pro"):
        work = sorted(
            [i for i in rows if i[0]["suite"].startswith(family + "_")],
            key=lambda i: -i[0]["pair_N"],
        )
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=6) as pool:
            for row in pool.imap(worker, work):
                print(json.dumps(row, allow_nan=False), flush=True)
