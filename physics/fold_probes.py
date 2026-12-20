"""Static contact, sliding, equivalent tilt and free drape probes on layout 0."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.dojo import RoboDojo


def _step(env, seconds):
    m, d = env.model, env.data
    mj.mj_step(m, d, nstep=round(seconds / m.opt.timestep))
    mj.mj_forward(m, d)
    if d.warning.number.any() or not np.isfinite(d.qpos).all():
        raise RuntimeError("Unstable probe")


def _addresses(m):
    """Both variants have one xyz slide triplet per free vertex."""
    ids = m.flex_vertbodyid[: m.flex_vertnum[0]]
    joints = m.body_jntadr[ids, None] + np.arange(3)
    if not np.all(m.body_dofnum[ids] == 3) or not np.allclose(
        m.jnt_axis[joints], np.eye(3)
    ):
        raise ValueError("Expected xyz slide joints")
    return m.jnt_qposadr[joints], m.jnt_dofadr[joints]


def _active(d, geom):
    c = d.contact
    if geom is None:
        return (c.efc_address >= 0) & (c.flex >= 0).all(1)
    return (c.efc_address >= 0) & (c.flex >= 0).any(1) & (c.geom == geom).any(1)


def _mu(d, geom=None):
    mu = np.unique(d.contact.friction[_active(d, geom), :2])
    if len(mu) != 1:
        raise RuntimeError("Expected one sliding coefficient")
    return float(mu[0])


def properties(env):
    m, d = env.model, env.data
    pos, _ = _addresses(m)
    v = d.flexvert_xpos[: m.flex_vertnum[0]]
    a, b, c = v[m.flex_elem[: 3 * m.flex_elemnum[0]].reshape(-1, 3)].transpose(1, 0, 2)
    area = float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)
    mass = float(m.body_mass[m.flex_vertbodyid[: m.flex_vertnum[0]]].sum())
    table = m.geom("table").id
    _step(env, 0.1)
    load = d.efc_force[d.contact.efc_address[_active(d, table)]].sum()
    mu = {"table": _mu(d, table)}
    # Static overlap fixtures only. Read resolved coefficients directly from
    # contact records. Never integrate these synthetic configurations.
    for name, link in (("finger_pad", 7), ("wrist", 6)):
        env.reset(0)
        geom = np.flatnonzero(
            (m.geom_bodyid == m.body(f"left_link{link}").id) & (m.geom_contype != 0)
        )
        g = geom[m.geom_priority[geom].argmax()]
        d.qpos[pos] += d.geom_xpos[g] - v.mean(axis=0)
        mj.mj_forward(m, d)
        mu[name] = _mu(d, g)
    env.reset(0)
    x = v[:, 0] - v[:, 0].mean()
    d.qpos[pos[x > 0, 0]] -= 2 * x[x > 0]
    d.qpos[pos[x > 0, 2]] += 1.7 * m.flex_radius[0]
    mj.mj_forward(m, d)
    mu["self"] = _mu(d)
    return {
        "mass_g": 1000 * mass,
        "flat_area_m2": area,
        "equivalent_g_m2": mass * 1000 / area,
        "collision_radius_mm": float(m.flex_radius[0] * 1000),
        "contact_mu": mu,
        "gravity_m_s2": float(-m.opt.gravity[2]),
        "weight_N": float(-mass * m.opt.gravity[2]),
        "rest_table_N": float(load),
        "predicted_slip_angle_deg": float(np.rad2deg(np.arctan(mu["table"]))),
    }


def probe(task):
    mode, kind, x = task
    with RoboDojo("fold_clothes", physics="reference", cloth=mode) as env:
        env.reset(0)
        if kind == "properties":
            return properties(env)
        m, d = env.model, env.data
        pos, vel = _addresses(m)
        v = d.flexvert_xpos[: m.flex_vertnum[0]]
        mass = m.body_mass[m.flex_vertbodyid[: m.flex_vertnum[0]]]
        if kind == "drape":
            table = m.geom("table")
            top = table.pos[2] + table.size[2]
            edge = table.pos[0] + table.size[0]
            tip = int(v[:, 0].argmax())
            d.qpos[pos[:, 0]] += edge + x - v[tip, 0]
            mj.mj_forward(m, d)
            _step(env, 0.5)
            return {
                "overhang_mm": x * 1000,
                "tip_drop_below_table_mm": float((top - v[tip, 2]) * 1000),
                "tip_x_relative_edge_mm": float((v[tip, 0] - edge) * 1000),
            }

        _step(env, 0.1)
        g = -m.opt.gravity[2]
        start = np.average(v[:, 0], weights=mass)
        if kind == "slide":
            d.qvel[vel[:, 0]] = x
        elif kind == "tilt":
            angle = np.deg2rad(x)
            m.opt.gravity[:] = [g * np.sin(angle), 0, -g * np.cos(angle)]
        else:
            raise ValueError(kind)
        _step(env, 0.4)
        distance = np.average(v[:, 0], weights=mass) - start
        result = {
            "dx_mm": float(1000 * distance),
            "vx_m_s": float(np.average(d.qvel[vel[:, 0]], weights=mass)),
        }
        if kind == "slide":
            if abs(result["vx_m_s"]) > 0.001 or distance <= 0:
                raise RuntimeError("Shirt did not slide to rest")
            result.update(initial_m_s=x, inferred_mu=float(x**2 / (2 * g * distance)))
        else:
            result["angle_deg"] = x
        return result


def run(workers, modes=("flex", "cotton")):
    jobs = [
        (mode, kind, x)
        for mode in modes
        for kind, values in (
            ("properties", [None]),
            ("slide", [0.5]),
            ("drape", [0.06, 0.10, 0.14]),
            ("tilt", [15, 16.5, 17, 18, 20, 24, 24.5, 26]),
        )
        for x in values
    ]
    results = {
        "mujoco": mj.__version__,
        "task": "fold_clothes",
        "episode": 0,
        "physics": "reference",
        "method": {
            "slide_and_tilt": "Settle 0.1 s, then measure mass-weighted center displacement over 0.4 s. Tilt rotates gravity.",
            "slide": "All vertices start with common +x speed. Effective sliding mu = v0^2/(2*g*dx).",
            "drape": "Start flat at reset height with rightmost vertex over +x edge. Measure its final position after 0.5 s.",
            "contact_mu": "Read active contacts on settled table and synthetic static pad, wrist and self overlaps. Never integrate artificial overlaps.",
        },
        **{mode: {} for mode in modes},
    }
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (mode, kind, _), result in zip(jobs, pool.map(probe, jobs), strict=True):
            if kind in ("slide", "properties"):
                results[mode][kind] = result
            else:
                results[mode].setdefault(kind, []).append(result)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("artifacts/cotton/probes.json"))
    p.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    p.add_argument(
        "--cloth",
        choices=[
            "flex",
            "cotton",
            "sewn",
            "sewn_contact",
            "sewn_guard",
            "sewn_recovery",
            "sewn_strain",
            "sewn_panel",
        ],
        nargs="+",
        default=["flex", "cotton"],
    )
    args = p.parse_args()
    report = run(args.workers, args.cloth)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
