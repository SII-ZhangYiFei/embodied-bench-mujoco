"""Reproduce a large overlap and inspect the solver status, bodies and contact force."""

import argparse
import json

import mujoco as mj
import numpy as np

from emb.casa import Casa
from emb.libero import Libero


def worst(e):
    m, d = e.model, e.data
    if not d.ncon:
        return {}
    i = int(np.argmin(d.contact.dist))
    c = d.contact[i]
    f = np.zeros(6)
    if c.efc_address >= 0:
        mj.mj_contactForce(m, d, i, f)
    return {
        "bodies": [m.body(m.geom_bodyid[g]).name for g in c.geom],
        "geoms": [m.geom(g).name for g in c.geom],
        "depth_mm": float(-1000 * c.dist),
        "exclude": int(c.exclude),
        "active": bool(c.efc_address >= 0),
        "normal_N": float(f[0]),
        "sliding": float(c.friction[0]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("suite")
    p.add_argument("task")
    p.add_argument("--physics", default="baseline")
    a = p.parse_args()
    with (
        Casa(a.task, physics=a.physics)
        if a.suite == "robocasa"
        else Libero(a.suite, int(a.task), physics=a.physics)
    ) as e:
        e.reset()
        results = {0: worst(e)}
        for step in range(1, 21):
            e.step(e.neutral)
            if step in (2, 3, 5, 10, 20):
                results[step] = worst(e)
        print(json.dumps(results))
