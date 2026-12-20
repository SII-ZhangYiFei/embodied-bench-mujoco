"""Optional decomposition of R1 Pro finger convex hulls, preserving URDF inertia."""

from functools import lru_cache
from xml.etree.ElementTree import SubElement as add

import numpy as np

from .behavior import R1
from .x5 import vec


@lru_cache(maxsize=4)
def vertices(name):
    path = R1 / f"urdf/meshes/{name}.obj"
    with path.open() as f:
        xyz = np.array(
            [line.split()[1:4] for line in f if line.startswith("v ")], float
        )
    if not (-0.045 < xyz[:, 2].min() < -0.035 and 0.045 < xyz[:, 2].max() < 0.055):
        raise ValueError("unrecognized R1Pro finger mesh")
    # Separate the crossing linkage from the distal pad. No effect on visual meshes.
    return tuple(
        vec(part.ravel()) for part in (xyz[xyz[:, 2] <= 0.014], xyz[xyz[:, 2] > 0.014])
    )


def split(root):
    count = 0
    for b in root.find("worldbody").iter("body"):
        name = b.get("name", "")
        if "_gripper_finger_link" not in name:
            continue
        collision = b.find('geom[@contype="2"]')
        if collision is None or b.find("inertial") is None:
            raise ValueError(name)
        b.remove(collision)
        for i, v in enumerate(vertices(name)):
            key = f"{name}_{i}"
            add(root.find("asset"), "mesh", name=key, vertex=v)
            add(b, "geom", **(collision.attrib | {"mesh": key}))
        count += 1
    if count != 4:
        raise ValueError("expected four fingers")
