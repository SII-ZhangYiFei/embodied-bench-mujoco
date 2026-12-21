"""Optional contact profile for the 220 gsm adult X5 trajectory experiment."""

from contextlib import contextmanager
from unittest.mock import patch

import mujoco as mj
import numpy as np


def match_housings(m):
    """Copy the existing pad's time constant and impedance to the finger base and wrist."""
    if (
        m.nflex < 1
        or m.flex_vertnum[0] != 420
        or not np.isclose(m.opt.timestep, 0.0005)
    ):
        raise ValueError("Expected the 420-vertex double layer and 0.5 ms integration")
    active = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    affected = []
    pads = []
    for side in ("left", "right"):

        def geoms(link, side=side):
            return np.flatnonzero(
                active & (m.geom_bodyid == m.body(f"{side}_link{link}").id)
            )

        (wrist,) = geoms(6)
        if m.geom_type[wrist] != mj.mjtGeom.mjGEOM_MESH:
            raise ValueError("Expected the original single wrist hull")
        affected.append(wrist)
        for link in (7, 8):
            ids = geoms(link)
            if len(ids) != 3 or np.any(m.geom_type[ids] != mj.mjtGeom.mjGEOM_BOX):
                raise ValueError("Expected pad, housing and backing boxes")
            (pad,) = ids[m.geom_priority[ids] == 2]
            (root,) = [
                g for g in ids if np.allclose(m.geom_size[g], [0.018, 0.010, 0.018])
            ]
            pads.append(pad)
            affected.append(root)
    if not (
        np.allclose(m.geom_solref[affected], [0.02, 1])
        and np.allclose(m.geom_solref[pads], [0.001, 1])
        and np.allclose(m.geom_solimp[pads], [0.96, 0.995, 0.001, 0.5, 2])
    ):
        raise ValueError("Expected original collision response")
    m.geom_solref[affected] = m.geom_solref[pads[0]]
    m.geom_solimp[affected] = m.geom_solimp[pads[0]]
    return tuple(affected)


@contextmanager
def housing_context():
    """Use only in a dedicated CLI process, including for trace verification."""
    from emb import cotton

    original = cotton.configure

    def configure(m, *args, **kwargs):
        result = original(m, *args, **kwargs)
        match_housings(m)
        return result

    with patch.object(cotton, "configure", configure):
        yield


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from physics.dojo_servo_jersey import trial

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    plan = args.root / "loft" / "plans" / str(args.seed) / "fold.csv"
    directory = args.root / "housing" / str(args.seed) / "fold"
    with housing_context():
        result = trial(plan, directory, args.seed, hardware=True)
    print(json.dumps(result, allow_nan=False))
