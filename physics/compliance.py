"""Paired static load checks on real kitchen and tabletop task layouts."""

import argparse
import json

import mujoco as mj
import numpy as np


def probe(family, task, on):
    kw = {"physics": "reference", "compliant": on}
    if family == "365":
        from emb.casa365 import Casa365

        e = Casa365(task, **kw)
    elif family == "02":
        from emb.casa import Casa

        e = Casa(task, **kw)
    else:
        from emb.libero import Libero

        suite, index = task.split("/")
        e = Libero(suite, int(index), **kw)
    with e:
        e.reset(0)
        m, d = e.model, e.data
        if family == "plus":
            name = next(
                m.body(i).name
                for i in range(m.nbody)
                if m.body(i).name.startswith("bag_of_yeast")
                and m.body(i).name.endswith("_main")
            )
        else:
            name = next(
                o["name"] + "_main"
                for o in e.env.object_cfgs
                if o["info"]["cat"] == "sponge"
            )
        if on and not any(c["body"] == name for c in e.compliance):
            raise ValueError("Missing compliance target " + name)
        b = m.body(name).id
        root = m.body_rootid[m.geom_bodyid]

        def depth():
            active = (d.contact.efc_address >= 0) & (root[d.contact.geom] == b).any(
                axis=1
            )
            return round(float(-1000 * d.contact.dist[active].min(initial=0)), 5)

        initial = d.xipos[b].copy()
        passive = False
        for _ in range(25 if family == "plus" else 5):
            passive |= bool(e.step(e.neutral)[2])
        rest = d.xipos[b].copy()
        before = depth()
        force = 0.5 if family == "plus" else 2.0
        samples = []
        for load in (force, 0):
            d.xfrc_applied[b, 2] = -load
            mj.mj_step(m, d, nstep=round(0.25 / m.opt.timestep))
            mj.mj_forward(m, d)
            samples.append(depth())
        if not np.isfinite(d.qacc).all():
            raise ValueError("non-finite dynamics")
        return {
            "body": name,
            "enabled": on,
            "load_N": force,
            "passive_success": passive,
            "neutral_motion_mm": round(float(1000 * np.linalg.norm(initial - rest)), 4),
            "depth_mm": [before, *samples],
            "warnings": int(d.warning.number.sum()),
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["365", "02", "plus"])
    ap.add_argument("task")
    a = ap.parse_args()
    print(
        json.dumps(
            {
                "family": a.family,
                "task": a.task,
                "trials": [probe(a.family, a.task, on) for on in (False, True)],
            }
        )
    )
