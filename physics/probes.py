"""Controlled trials in disposable copies of compiled scenes. SI units unless noted."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.dojo import RoboDojo
from emb.libero import Libero

from .inventory import collision_boxes


def modify(e, *, density=None, table_mu=None, pad_mu=None):
    """Change only this instance. Scale inertia with mass and recompute constants."""
    m = e.model
    for name in e.targets:
        bid = m.body(name).id
        if density is not None:
            ratio = density * collision_boxes(m, bid).sum() / m.body_mass[bid]
            m.body_mass[bid] *= ratio
            m.body_inertia[bid] *= ratio
        if table_mu is not None:
            m.geom_friction[m.geom_bodyid == bid, 0] = table_mu
    if table_mu is not None:
        m.geom("table").friction[0] = table_mu
    if pad_mu is not None:
        for g in range(m.ngeom):
            if m.geom_priority[g] == 1 and m.body(m.geom_bodyid[g]).name.endswith(
                ("_link7", "_link8")
            ):
                m.geom_friction[g, 0] = pad_mu
    if density is not None:
        mj.mj_setConst(m, e.data)
    e.reset()


def contact_mu(m, d, bid):
    values = {
        float(c.friction[0])
        for c in d.contact
        if c.efc_address >= 0
        and bid in m.geom_bodyid[c.geom]
        and m.geom("table").id in c.geom
    }
    if len(values) != 1:
        raise ValueError(values)
    return values.pop()


def bench(task, dt, *, physics="baseline", **config):
    with RoboDojo(task, physics=physics) as e:
        e.reset()
        modify(e, **config)
        m, d = e.model, e.data
        m.opt.timestep = dt
        name = next(iter(e.targets))
        bid = m.body(name).id
        floor = float(m.geom("table").pos[2] + m.geom("table").size[2])
        bottom = floor + float(m.geom_size[m.body_geomadr[bid], 2])
        j = d.joint(name)
        j.qpos[:] = [-0.10, 0.20, bottom + 0.10, 1, 0, 0, 0]
        mj.mj_forward(m, d)
        first = None
        peak = 0
        rebound = 0
        for _ in range(round(0.65 / dt)):
            mj.mj_step(m, d)
            if first is None and j.qpos[2] <= bottom:
                first = d.time
                peak = abs(float(j.qvel[2]))
            if first:
                rebound = max(rebound, j.qpos[2] - bottom)
        rest_z = float(j.qpos[2])
        mu = contact_mu(m, d, bid)
        x0 = j.qpos[0]
        j.qvel[0] = 0.5
        xs = []
        speeds = []
        for _ in range(round(0.5 / dt)):
            mj.mj_step(m, d)
            xs.append(j.qpos[0] - x0)
            speeds.append(j.qvel[0])
        distance = max(xs)
        # Distance-equivalent mu includes rotational and contact compliance effects.
        return dict(
            task=task,
            dt_ms=dt * 1000,
            **config,
            mass_g=m.body_mass[bid] * 1000,
            inertia_kgm2=m.body_inertia[bid].tolist(),
            drop_ms=first * 1000,
            impact_m_s=peak,
            rebound_mm=rebound * 1000,
            rest_sink_mm=(bottom - rest_z) * 1000,
            contact_mu=mu,
            slide_mm=distance * 1000,
            coulomb_mm=1000 * 0.5**2 / (2 * 9.81 * mu),
            distance_mu=0.5**2 / (2 * 9.81 * distance),
            final_vx=speeds[-1],
            final_upright=float(d.body(name).xmat[-1]),
        )


def grip_forces(m, d, grippers, targets):
    force = np.zeros(6)
    fingers = {}
    coeffs = set()
    for i, c in enumerate(d.contact):
        if c.efc_address < 0:
            continue
        bodies = {m.body(k).name for k in m.geom_bodyid[c.geom]}
        if not (bodies & targets and bodies & grippers):
            continue
        mj.mj_contactForce(m, d, i, force)
        if force[0] <= 0:
            continue
        finger = next(iter(bodies & grippers))
        fingers[finger] = fingers.get(finger, 0.0) + force[0]
        coeffs.add(float(c.friction[0]))
    return fingers, coeffs


def replay(dojo=True, **config):
    with RoboDojo("stack_blocks") if dojo else Libero("libero_goal", 6) as e:
        e.reset()
        m, d = e.model, e.data
        if dojo:
            modify(e, **config)
            grippers = {"right_link7", "right_link8"}
            names = set(e.targets)
            path = "examples/stack_blocks.npy"
        else:
            grippers = {
                m.body(i).name for i in range(m.nbody) if "finger" in m.body(i).name
            }
            names = {"cream_cheese_1_main"}
            path = "examples/libero_goal_6.npy"
            bid = m.body("cream_cheese_1_main").id
            if "density" in config:
                ratio = (
                    collision_boxes(m, bid).sum() * config["density"] / m.body_mass[bid]
                )
                m.body_mass[bid] *= ratio
                m.body_inertia[bid] *= ratio
                mj.mj_setConst(m, d)
            if "pad_mu" in config:
                for g in range(m.ngeom):
                    if m.body(m.geom_bodyid[g]).name in grippers:
                        m.geom_friction[g, 0] = config["pad_mu"]
                        # Here use a shared coefficient for both partners to preserve condim.
                m.geom_friction[m.geom_bodyid == bid, 0] = config["pad_mu"]
            if config:
                e.reset()
        mus = set()
        forces = []
        start = {n: d.body(n).xpos.copy() for n in names}
        rise = {n: 0.0 for n in names}
        success_at = None
        for step, a in enumerate(np.load(path, allow_pickle=False), 1):
            _, _, done, _, _ = e.step(a)
            if done and success_at is None:
                success_at = step
            for name in names:
                rise[name] = float(
                    max(rise[name], d.body(name).xpos[2] - start[name][2])
                )
            finger, coefs = grip_forces(m, d, grippers, names)
            forces.extend(finger.values())
            mus.update(coefs)
        # Continue for 1 s with open fingers. For LIBERO, keep the last OSC pose.
        for _ in range(25 if dojo else 20):
            _, _, retained, _, _ = e.step(e.neutral)
        return {
            "config": config,
            "trajectory": path,
            "success_step": success_at,
            "success_after_hold": retained,
            "lift_mm": {k: v * 1000 for k, v in sorted(rise.items())},
            "finger_contact_mu": sorted(mus),
            "max_sampled_finger_N": max(forces, default=0.0),
            "median_loaded_finger_N": float(np.median(forces)) if forces else None,
        }


def angular_response(task):
    with RoboDojo(task) as env:
        env.reset()
        m, d = env.model, env.data
        name = next(iter(env.targets))
        bid = m.body(name).id
        d.joint(name).qpos[:] = [0, 0.15, 1.2, 1, 0, 0, 0]
        d.xfrc_applied[bid, 5] = 0.001
        mj.mj_forward(m, d)
        return float(d.joint(name).qacc[5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("artifacts/physics.json"))
    args = p.parse_args()
    probes = [
        bench(t, dt, **cfg)
        for t in ("stack_blocks", "push_T", "swap_T")
        for cfg in (
            {},
            {"table_mu": 0.3},
            {"density": 720},
            {"density": 720, "table_mu": 0.3},
        )
        for dt in (0.001, 0.0005)
    ]
    trials = [
        replay(False, **cfg)
        for cfg in ({}, {"density": 1000}, {"density": 1000, "pad_mu": 0.5})
    ] + [
        replay(**cfg)
        for cfg in (
            {},
            {"pad_mu": 0.8},
            {"pad_mu": 0.5},
            {"pad_mu": 0.3},
            {"pad_mu": 0.05},
            {"pad_mu": 0.1},
            {"table_mu": 0.3},
            {"density": 720},
            {"density": 720, "table_mu": 0.3, "pad_mu": 0.8},
            {"density": 720, "table_mu": 0.3, "pad_mu": 0.5},
        )
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "mujoco": mj.__version__,
                "probes": probes,
                "replays": trials,
                "angular_accel": {t: angular_response(t) for t in ("push_T", "swap_T")},
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
