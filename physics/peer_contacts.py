"""Paired Panda finger geometry and friction experiments for the three X5 support tasks."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import mujoco as mj
import numpy as np

from emb.dojo import RoboDojo
from emb.peer import CELLS, drive, finger_vertices, start


def _setup_tic(e, index):
    piece, cell = divmod(index, 9)
    start(e, f"{piece}_{cell}")
    e.turns = piece + 1
    e.pending = (f"opponent_piece{piece}", cell)


def support_replay(job, *, hardware_control=False):
    """Replay one real recording and retain only the support-arm outcome."""
    task, index, profile, shape = job
    tic = task == "play_tic_tac_toe"
    imitation = task == "imitate_sorting_sequence"
    with RoboDojo(
        task, physics=profile, peer_fingers=shape, hardware_control=hardware_control
    ) as e:
        e.reset(0 if tic else index)
        if tic:
            _setup_tic(e, index)
        if imitation:
            names = [f"aim{i}" for i in range(5)]
            ids = [e.model.body(n).id for n in names]
            z = e.data.xpos[ids, 2].copy()
            lift = np.zeros(5)
        steps = (len(e.commands) + 9) // 10 + 10
        row = {
            "task": task,
            **({"hardware_control": True} if hardware_control else {}),
            "case": index,
            "physics": profile,
            "shape": shape,
            "steps": steps,
        }
        for _ in range(steps):
            e.step(e.neutral)
            if imitation:
                lift = np.maximum(lift, e.data.xpos[ids, 2] - z)
        row["warnings"] = int(e.data.warning.number.sum())
        row["ok"] = not e.support_failed and row["warnings"] == 0
        if tic:
            piece, cell = divmod(index, 9)
            d = e.pose(f"opponent_piece{piece}")[:2] - e.pose("checkerboard")[:2]
            row["error_mm"] = round(1000 * np.linalg.norm(d - CELLS[cell]), 3)
        elif imitation:
            b = e.data.body("basket1")
            xyz = (e.data.xpos[ids] - b.xpos) @ b.xmat.reshape(3, 3)
            # Separately flag center-only passes close to a rim. Never modify scoring.
            row["max_lift_mm"] = np.round(1000 * lift, 1).tolist()
            row["centers_mm"] = np.round(1000 * xyz, 1).tolist()
            row["categories"] = [e.targets[name]["category"] for name in names]
        else:
            n = f"mahjong{5 + e.tile}_0"
            row["slot_x_mm"] = round(1000 * e.initial[n][0])
            row["final_up"] = round(e.data.body(n).xmat[8], 6)
        return row


def friction_probe(job):
    """Change only two sliding coefficients at fixed mass and controller."""
    case, shape, table_mu, finger_mu = job
    with RoboDojo("make_kong", physics="reference", peer_fingers=shape) as e:
        e.reset(case)
        m, d = e.model, e.data
        tile = f"mahjong{e.tile + 5}_0"
        tid = m.body(tile).id
        fingers = [m.body(n).id for n in ("pf0", "pf1")]
        for name in e.targets:
            m.geom_friction[m.geom_bodyid == m.body(name).id, 0] = table_mu
        m.geom_friction[np.isin(m.geom_bodyid, fingers), 0] = finger_mu
        mj.mj_forward(m, d)
        table = m.geom("table").id
        seen = set()
        impulse = 0.0
        peak_n = 0.0
        max_up = -1.0
        force = np.empty(6)
        b = d.body(tile)
        steps = (len(e.commands) + 9) // 10 + 10
        for k in range(steps):
            for _ in range(40):
                drive(e)
                mj.mj_step(m, d)
                max_up = max(max_up, b.xmat[8])
                # Vectorized filter removes simultaneous contacts of the other 21 tiles.
                contacts = d.contact
                bodies = m.geom_bodyid[contacts.geom]
                for j in np.flatnonzero((bodies[:, 0] == tid) | (bodies[:, 1] == tid)):
                    c = contacts[j]
                    if c.efc_address < 0:
                        continue
                    if table in c.geom:
                        seen.add(("table", float(c.friction[0])))
                    elif any(t in bodies[j] for t in fingers):
                        seen.add(("finger", float(c.friction[0])))
                        mj.mj_contactForce(m, d, int(j), force)
                        impulse += force[0] * m.opt.timestep
                        peak_n = max(peak_n, force[0])
            mj.mj_forward(m, d)
            e.steps = k + 1
            e.evaluate()
        if seen != {("table", table_mu), ("finger", finger_mu)}:
            raise ValueError(f"effective contacts differ from test plan: {seen}")
        return {
            "case": case,
            "slot_x_mm": round(e.initial[tile][0] * 1000),
            "mass_g": round(m.body_mass[tid] * 1000, 3),
            "shape": shape,
            "table_mu": table_mu,
            "finger_mu": finger_mu,
            "peak_single_normal_N": round(float(peak_n), 4),
            "summed_normal_impulse_Ns": round(float(impulse), 5),
            "dy_mm": round((b.xpos[1] - e.initial[tile][1]) * 1000, 3),
            "max_up": round(float(max_up), 5),
            "final_up": round(b.xmat[8], 5),
            "warnings": int(d.warning.number.sum()),
            "ok": not e.support_failed and not d.warning.number.any(),
        }


def compliance_probe(job):
    """Isolate the explicit table-pair time constant, preserving published friction."""
    case, shape, time_ms = job
    with RoboDojo("make_kong", physics="published", peer_fingers=shape) as e:
        e.reset(case)
        m, d = e.model, e.data
        table = m.geom("table").id
        table_pairs = (m.pair_geom1 == table) | (m.pair_geom2 == table)
        if not table_pairs.any():
            raise ValueError("no explicit table pair")
        m.pair_solref[table_pairs, 0] = time_ms / 1000
        tile = f"mahjong{e.tile + 5}_0"
        tid = m.body(tile).id
        max_depth = 0.0
        max_up = -1.0
        contacts = set()
        for _ in range((len(e.commands) + 9) // 10 + 10):
            e.step(e.neutral)
            max_up = max(max_up, d.body(tile).xmat[-1])
            for c in d.contact:
                if (
                    table in c.geom
                    and tid in m.geom_bodyid[c.geom]
                    and c.efc_address >= 0
                ):
                    max_depth = max(max_depth, -c.dist * 1000)
                    contacts.add(
                        (float(c.friction[0]), round(1000 * float(c.solref[0]), 3))
                    )
        if contacts != {(0.65, time_ms)}:
            raise ValueError(contacts)
        return {
            "case": case,
            "slot_x_mm": round(e.initial[tile][0] * 1000),
            "shape": shape,
            "table_mu": 0.65,
            "table_time_ms": time_ms,
            "mass_g": round(m.body_mass[tid] * 1000, 3),
            "max_depth_25hz_mm": round(max_depth, 3),
            "max_up_25hz": round(float(max_up), 5),
            "warnings": int(d.warning.number.sum()),
            "ok": not e.support_failed and not d.warning.number.any(),
        }


def jobs(mode):
    if mode == "compliance":
        return list(itertools.product((0, 1, 4, 9), ("box", "usd"), (4, 8, 12, 16, 20)))
    if mode == "sensitivity":
        return list(
            itertools.product(
                (0, 1, 4, 9), ("box", "usd"), (0.30, 0.50, 0.65, 1.0), (0.50, 0.70, 1.0)
            )
        )
    return [
        (t, i, p, g)
        for t, n in [
            ("make_kong", 55),
            ("play_tic_tac_toe", 36),
            ("imitate_sorting_sequence", 55),
        ]
        for i in range(n)
        for p in (
            ("baseline", "reference", "published")
            if t == "make_kong"
            else ("baseline", "reference")
        )
        for g in ("box", "usd")
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("replay", "sensitivity", "compliance"), required=True
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hardware-control", action="store_true")
    args = parser.parse_args()
    if args.hardware_control and args.mode != "replay":
        parser.error("--hardware-control requires --mode replay")
    finger_vertices("left")
    fn = {
        "replay": partial(support_replay, hardware_control=args.hardware_control),
        "sensitivity": friction_probe,
        "compliance": compliance_probe,
    }[args.mode]
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:
        for row in pool.map(fn, jobs(args.mode)):
            print(json.dumps(row, allow_nan=False), flush=True)
