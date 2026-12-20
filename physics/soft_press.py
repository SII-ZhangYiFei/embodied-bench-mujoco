"""Measure compression and recovery under a planar platen, in SI units."""

import json
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from emb.bddl_fabric import VOLUME, points, volume


def probe():
    scene = ET.fromstring("""<mujoco><option timestep=".0005" integrator="discrete"/>
    <worldbody><geom type="plane" size="1 1 .01" solref=".001 1"/>
    <body mocap="true" name="platen" pos="0 0 .055">
    <geom type="box" size=".080 .060 .005" solref=".001 1"/></body>
    </worldbody></mujoco>""")
    size = np.array(VOLUME["sponge"])
    # Isolate the material law with a 30 g test sample.
    spec = {"kind": "sponge", "size": size, "mass": 0.03}
    volume(scene.find("worldbody"), "sample", np.array([0, 0, 0.01921]), spec, ".30")
    m = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    d = mj.MjData(m)
    depth = 0.0
    thickness = []
    for k in range(1600):
        # A guided plate approaches, dwells, then retracts.
        d.mocap_pos[0, 2] = 0.055 - 0.018 * np.interp(
            k, [200, 600, 800, 1200], [0, 1, 1, 0]
        )
        mj.mj_step(m, d)
        thickness.append(1000 * (np.ptp(points(m, d, 0)[:, 2]) + 2 * m.flex_radius[0]))
        depth = max(depth, -1000 * d.contact.dist.min(initial=0))
    return {
        "mass_g": 30,
        "rest_mm": round(thickness[199], 4),
        "compressed_mm": round(thickness[799], 4),
        "recovered_mm": round(thickness[-1], 4),
        "peak_depth_mm": round(depth, 4),
        "warnings": int(d.warning.number.sum()),
    }


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
