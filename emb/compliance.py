"""Optional, local soft-contact proxies for sponges and flexible packaging."""

import re

import mujoco as mj
import numpy as np

# Experimental solver parameters, not compression moduli. Retain the other
# geom's normal mixing, friction and priority. Stiffen the response near the
# end of each transition. See physics.compliance for load tests.
PARAMS = {
    "sponge": ((0.014, 1), (0.40, 0.985, 0.004, 0.5, 2)),
    "bag_of_yeast": ((0.008, 1), (0.65, 0.99, 0.0015, 0.5, 2)),
}


def configure(m, cfgs=None):
    """Match the sampled RoboCasa category or a LIBERO packet's exact body name."""
    cats = {
        o["name"] + "_main": str(o.get("info", {}).get("cat", "")) for o in cfgs or ()
    }
    active = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    changes = []
    for b in m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE]:
        name = m.body(b).name
        cat = (
            cats.get(name)
            if cfgs is not None
            else re.sub(r"_(?:occluder_)?\d+_main$", "", name)
        )
        if cat not in PARAMS:
            continue
        gs = np.flatnonzero((m.body_rootid[m.geom_bodyid] == b) & active)
        if not len(gs):
            continue
        ref, imp = PARAMS[cat]
        m.geom_solref[gs] = ref
        m.geom_solimp[gs] = imp
        changes.append(
            {
                "body": name,
                "category": cat,
                "collision_geoms": len(gs),
                "solref": ref,
                "solimp": imp,
            }
        )
    return changes
