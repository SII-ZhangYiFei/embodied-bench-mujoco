"""Check edge strain, crossings and rigid contacts at every integration sample."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emb.adult import SIZED
from emb.dojo import RoboDojo
from physics.fold_judge import trace_layout
from physics.sewn_audit import crossings, edges_of


def summarize(mesh, depths, dt):
    """Each mesh row has the crossing count, max edge strain and min edge strain.

    Geometry includes the terminal state. Contact depths are sampled immediately
    before each integration step and therefore exclude the terminal state.
    """
    mesh = np.asarray(mesh, dtype=float)
    depths = np.asarray(depths, dtype=float)
    if (
        mesh.shape != (len(depths) + 1, 3)
        or depths.shape != (len(depths), 2)
        or not len(depths)
        or not np.isfinite(mesh).all()
        or not np.isfinite(depths).all()
        or not np.isfinite(dt)
        or dt <= 0
    ):
        raise ValueError("Expected finite integration samples and a final mesh")
    bad = np.flatnonzero(mesh[:, 0])
    return {
        "hz": round(1 / dt),
        "geometry_samples": len(mesh),
        "contact_samples": len(depths),
        "mesh_summary_sha256": hashlib.sha256(mesh.astype("<f8").tobytes()).hexdigest(),
        "states_with_crossings": len(bad),
        "crossing_pairs": int(mesh[:, 0].sum()),
        "first_crossing_s": float(dt * bad[0]) if len(bad) else None,
        "max_relative_extension": float(mesh[:, 1].max()),
        "max_extension_s": float(dt * mesh[:, 1].argmax()),
        "max_relative_shortening": float(-mesh[:, 2].min()),
        "max_housing_depth_mm": float(depths[:, 0].max()),
        "max_rigid_depth_mm": float(depths[:, 1].max()),
        "max_rigid_depth_s": float(dt * depths[:, 1].argmax()),
    }


def replay(trace, *, strain=False, probe=None):
    with np.load(trace, allow_pickle=False) as tr:
        task, episode = trace_layout(tr)
        mode = str(tr["cloth"])
        actions = tr["actions"]
        expected = tr["qpos"]
        rates = tuple(
            tr[key].item()
            for key in ("recovery_yaw_rad_s", "recovery_wrist_rad_s")
            if key in tr
        )
    if mode not in (
        "sewn_guard",
        "sewn_contact",
        "sewn_recovery",
        "sewn_strain",
        "sewn_panel",
        *SIZED,
    ) or len(actions) != len(expected):
        raise ValueError("Expected sewn contact or guarded trace")
    with RoboDojo(task, physics="reference", cloth=mode) as e:
        e.reset(episode)
        if rates:
            from emb.sewn_guard import SnagRecovery

            if (
                mode not in ("sewn_recovery", "sewn_strain", "sewn_panel", *SIZED)
                or rates not in SnagRecovery.TESTED_RATES
            ):
                raise ValueError("Invalid recovery rates")
            e.touch.YAW_RATE, e.touch.WRIST_RATE = rates
        m, d = e.model, e.data
        housings = [
            i
            for i in range(m.ngeom)
            if m.body(m.geom_bodyid[i]).name.endswith(("_link7", "_link8"))
            and m.geom_priority[i] == 1
            and (m.geom_contype | m.geom_conaffinity)[i]
        ]
        points = d.flexvert_xpos[: m.flex_vertnum[0]]
        faces = m.flex_elem[: 3 * m.flex_elemnum[0]].reshape(-1, 3)
        edges = edges_of(faces)

        def lengths():
            return np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)

        rest = lengths()
        audit = None
        if strain:
            from physics.strain_audit import StrainAudit

            audit = StrainAudit(faces, edges, rest, m.opt.timestep)
        probe_step = None
        if probe is not None:
            from physics.strain_audit import edge_probe

            t, a, b = probe
            t = float(t)
            pair = sorted((int(a), int(b)))
            index = np.flatnonzero((edges == pair).all(axis=1))
            if len(index) != 1:
                raise ValueError("Probe must specify an edge in the garment")
            probe_step = round(t / m.opt.timestep)
            if t < 0 or not np.isclose(
                probe_step * m.opt.timestep, t, rtol=0, atol=1e-10
            ):
                raise ValueError("Probe time must be on the integration grid")
        observation = None
        mesh = []
        depths = []

        def sample_mesh():
            strain = lengths() / rest - 1
            mesh.append((crossings(points, edges, faces), strain.max(), strain.min()))
            if audit is not None:
                audit.sample(strain)

        def sample():
            nonlocal observation
            if probe_step == len(depths):
                observation = edge_probe(m, d, pair, rest[index[0]])
            sample_mesh()
            c = d.contact
            g = c.geom.max(1)
            fabric = (c.flex >= 0).any(1)
            mask = np.isin(g, housings) & fabric
            depths.append(
                (
                    -1e3 * c.dist[mask].min(initial=0),
                    -1e3 * c.dist[fabric & (g >= 0)].min(initial=0),
                )
            )

        e.observer = sample
        for k, command in enumerate(actions):
            e.step(command)
            if d.warning.number.any() or d.qfrc_applied.any() or d.xfrc_applied.any():
                raise RuntimeError(f"Unexpected dynamics at step {k + 1}")
            np.testing.assert_array_equal(d.qpos, expected[k])
        sample_mesh()
        if not np.isclose(len(depths) * m.opt.timestep, d.time, rtol=0, atol=1e-8):
            raise ValueError("Missing integration states")
        result = summarize(mesh, depths, m.opt.timestep)
        if audit is not None:
            result["strain"] = audit.summary()
        if probe is not None:
            if observation is None:
                raise ValueError("Probe must precede the terminal state")
            result["probe"] = observation
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--strain",
        action="store_true",
        help="Locate the most stretched edges and separate the bindings from the panels",
    )
    parser.add_argument(
        "--probe",
        nargs=3,
        metavar=("SECONDS", "VERTEX_A", "VERTEX_B"),
        help="Read finger load and edge reinforcement at one integration time",
    )
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(
            replay(args.trace, strain=args.strain, probe=args.probe),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
