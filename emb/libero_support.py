"""Secondary support repair for generated PRO layouts with thin table slabs."""

from collections import defaultdict

import mujoco as mj
import numpy as np


def project_straddlers(e, obs):
    """Only move box assemblies with opposing vertical hits on one tabletop."""
    if e.states is not None:
        raise ValueError("only locally generated scenes")
    m, d = e.model, e.data
    roots = m.body_rootid[m.geom_bodyid]
    box = m.geom_type == mj.mjtGeom.mjGEOM_BOX
    active = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    hits = defaultdict(set)
    for c in d.contact:
        if c.efc_address < 0 or c.dist >= 0 or abs(c.frame[2]) < 0.995:
            continue
        i, j = c.geom
        for slab, g in ((i, j), (j, i)):
            if (
                box[slab]
                and m.body(m.geom_bodyid[slab]).name == "living_room_table_col"
            ):
                hits[slab, int(roots[g])].add((c.frame[2] > 0) == (slab == i))
    for (slab, root), signs in hits.items():
        if len(signs) != 2:
            continue
        joint = m.body_jntadr[root]
        if joint < 0 or m.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
            continue
        ids = np.flatnonzero(active & (roots == root))
        if not len(ids) or not box[ids].all():
            continue
        sizes = m.geom_size[slab]
        axis = int(np.argmin(sizes))
        if (
            sizes[axis] > 0.025
            or np.partition(sizes, 1)[1] < 0.1
            or abs(d.geom_xmat[slab, 6 + axis]) < 0.999999
        ):
            continue
        top = d.geom_xpos[slab, 2] + sizes[axis]
        zhalf = (np.abs(d.geom_xmat[ids, 6:]) * m.geom_size[ids]).sum(axis=1)
        bottom = np.min(d.geom_xpos[ids, 2] - zhalf)
        dz = float(top - bottom)
        name = m.body(root).name
        if not 0.005 < dz < 0.1 or name in e.shifts:
            continue
        state = e.env.get_sim_state().copy()
        candidate = state.copy()
        candidate[3 + m.jnt_qposadr[joint]] += dz
        obs = e.env.set_init_state(candidate)
        if any(
            c.efc_address >= 0 and c.dist < -0.005 and root in roots[c.geom]
            for c in d.contact
        ):
            obs = e.env.set_init_state(state)
        else:
            e.shifts[name] = dz
    return obs
