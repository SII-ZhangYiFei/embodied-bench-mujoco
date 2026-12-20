"""Open-loop R1 pickup diagnostics. Vary only the integration step or finger geometry."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.bddl_scene import BDDLScene
from emb.contact_audit import ContactAudit
from examples.trash import BIN, DT, TASK


def final_geometry(e, n):
    # The predicate uses a rotated bounding box. Inspect the true cylinder
    # extent separately without replacing or relaxing that predicate.
    m, d = e.model, e.data
    bin_body = d.body(BIN)
    can = d.body(n)
    R = bin_body.xmat.reshape(3, 3).T
    center = R @ (can.xpos - bin_body.xpos)
    axis = R @ can.xmat.reshape(3, 3)[:, 2]
    g = m.body_geomadr[can.id]
    if m.geom_type[g] != mj.mjtGeom.mjGEOM_CYLINDER:
        raise ValueError("Expected an upright cylindrical can model")
    half = e.specs[BIN]["size"] / 2
    radius, h = m.geom_size[g, :2]
    extent = h * np.abs(axis) + radius * np.sqrt(np.maximum(0, 1 - axis**2))
    wall = 2 * m.geom_size[m.body_geomadr[bin_body.id], 2]
    return {
        "center_in_bin_m": center.tolist(),
        "cylinder_wall_margin_mm": float(
            1000 * (half[:2] - wall - np.abs(center[:2]) - extent[:2]).min()
        ),
        "cylinder_bottom_margin_mm": float(
            1000 * (center[2] + half[2] - wall - extent[2])
        ),
        "cylinder_top_margin_mm": float(1000 * (half[2] - center[2] - extent[2])),
    }


def run(actions, fingers, timestep):
    with BDDLScene(TASK, physics="reference", r1_fingers=fingers) as e:
        e.reset(0)
        m, d = e.model, e.data
        if not np.isclose(round(DT / timestep) * timestep, DT):
            raise ValueError("Timestep must divide the control interval")
        m.opt.timestep = timestep
        mj.mj_forward(m, d)
        audit = ContactAudit(m, d)
        cans = [n for n in e.specs if n.startswith("can__")]
        first = None
        with audit.observe():
            for step, action in enumerate(actions, 1):
                _, _, ok, trunc, _ = e.step(action)
                if trunc:
                    raise ValueError("Truncated")
                if ok and first is None:
                    first = DT * step
        return {
            "timestep_s": timestep,
            "fingers": fingers,
            "mujoco": mj.__version__,
            "actions": len(actions),
            "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
            "first_success_s": first,
            "final_geometry": [final_geometry(e, n) for n in cans],
            "inside_at_end": [bool(e.test("inside", n, BIN)) for n in cans],
            "terminal_success": bool(ok),
            "contacts": audit.summary(),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=Path("artifacts/trash"))
    p.add_argument("--fingers", choices=["hull", "split"], default="split")
    p.add_argument("--step-ms", type=float, choices=[0.5, 1.0, 2.0], default=1.0)
    args = p.parse_args()
    actions = np.load(args.folder / "actions.npy", allow_pickle=False)
    row = run(actions, args.fingers, args.step_ms / 1000)
    output = args.folder / f"{args.fingers}-{args.step_ms:g}ms.json"
    output.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    print(row)


if __name__ == "__main__":
    main()
