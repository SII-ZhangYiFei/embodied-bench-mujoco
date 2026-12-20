"""Load and unload an isolated strip with the same mesh pitch as a shirt hem.

Only this fixture applies test loads. Neither folding nor scoring imports it.
"""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from emb import adult, cotton, sewn, sewn_strain

ADULT_PROFILES = ("adult_fine_220", "adult_strain")


def strip(reinforced, *, panels=False, adult_profile=None):
    if adult_profile is not None and (
        adult_profile not in ADULT_PROFILES or not panels
    ):
        raise ValueError("Use a 220 g/m² panel profile")
    material = adult.fabric(adult_profile) if adult_profile is not None else sewn
    # Ten intervals along the edge, four across the specimen. A single layer
    # is enough to distinguish the perimeter response from the panel response.
    columns, rows = 11, 5
    nodes = np.arange(columns * rows).reshape(rows, columns)
    y, x = np.indices(nodes.shape)
    p = np.column_stack([x.ravel() * 0.021386, y.ravel() * 0.02, np.zeros(nodes.size)])
    cells = np.array(
        [
            [a, b, c, d]
            for top, bottom in zip(nodes[1:], nodes[:-1], strict=True)
            for a, b, c, d in zip(
                top[:-1], bottom[:-1], bottom[1:], top[1:], strict=True
            )
        ]
    )
    faces = np.vstack((cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]))
    weights = cotton.masses(p, faces, layers=1)
    if adult_profile is not None:
        weights = weights * material.gsm / cotton.GSM
    xml = ET.Element("mujoco")
    ET.SubElement(
        xml,
        "option",
        gravity="0 0 0",
        integrator="discrete",
        timestep=".0005",
        cone="elliptic",
        impratio="5",
    )
    flex = ET.SubElement(
        ET.SubElement(xml, "worldbody"),
        "flexcomp",
        name="shirt",
        type="direct",
        dim="2",
        point=" ".join(map(str, p.ravel())),
        element=" ".join(map(str, faces.ravel())),
        mass=str(weights.sum()),
        radius=str(material.RADIUS),
    )
    ET.SubElement(flex, "contact", selfcollide="none", contype="0", conaffinity="0")
    ET.SubElement(flex, "edge", equality="true", solref=".003 1", solimp=".85 .85 .003")
    young = 12 * (1 - cotton.POISSON**2) * material.BENDING / material.THICKNESS**3
    ET.SubElement(
        flex,
        "elasticity",
        young=str(young),
        poisson=str(cotton.POISSON),
        thickness=str(material.THICKNESS),
        damping=".002",
        elastic2d="bend",
    )
    spec = mj.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))
    if reinforced or panels:
        edges, counts = np.unique(
            np.sort(
                np.vstack([faces[:, [a, b]] for a, b in [(0, 1), (1, 2), (2, 0)]]),
                axis=1,
            ),
            axis=0,
            return_counts=True,
        )
        sewn_strain.hems(
            spec,
            spec.flexes[0],
            edges,
            counts,
            panels=panels,
            jersey=adult_profile == "adult_strain",
        )
    model = spec.compile()
    ids = model.flex_vertbodyid[: nodes.size]
    model.body_inertia[ids] *= (weights / model.body_mass[ids])[:, None]
    model.body_mass[ids] = weights
    data = mj.MjData(model)
    mj.mj_setConst(model, data)
    return model, nodes


def measure(model, nodes, load, *, corners=False):
    """Balanced tension [N per end] along the long axis, applied to each short end."""
    if not np.isfinite(load) or load < 0:
        raise ValueError("Invalid tensile load")
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    ids = model.flex_vertbodyid[nodes]
    outer = nodes[[0, -1]]
    center = nodes[len(nodes) // 2]
    distribution = np.zeros(len(nodes)) if corners else np.ones(len(nodes))
    distribution[[0, -1]] = 0.5
    distribution /= distribution.sum()

    def length():
        dx = np.diff(d.flexvert_xpos[outer], axis=1)
        return np.linalg.norm(dx, axis=2)

    def center_lengths():
        return np.linalg.norm(np.diff(d.flexvert_xpos[center], axis=0), axis=1)

    initial = length()
    center_initial = center_lengths()
    stats = []
    for i in range(800):
        # 100 ms ramp, 100 ms hold, 100 ms ramp down and 100 ms recovery.
        f = load * np.clip(min(i, 600 - i) / 200, 0, 1)
        d.xfrc_applied[ids[:, 0], 0] = -f * distribution
        d.xfrc_applied[ids[:, -1], 0] = f * distribution
        mj.mj_step(model, d)
        strain = length() / initial - 1
        stats.append(
            (
                float(strain.mean()),
                float(strain.max()),
                float((center_lengths() / center_initial - 1).max()),
            )
        )
    if d.warning.number.any() or not np.isfinite(stats).all():
        raise RuntimeError("Unstable strip")
    s = np.array(stats)
    return {
        "force_each_end_N": load,
        "mean_at_load": float(s[380:400, 0].mean()),
        "peak_local": float(s[:, 1].max()),
        "residual_mean": float(s[-20:, 0].mean()),
        "peak_center": float(s[:, 2].max()),
    }


def run(*, jersey=False):
    profiles = {}
    keys = ADULT_PROFILES if jersey else ("sewn_recovery", "sewn_strain", "sewn_panel")
    for key in keys:
        m, n = strip(
            key != "sewn_recovery",
            panels=jersey or key == "sewn_panel",
            adult_profile=key if jersey else None,
        )
        profiles[key] = {
            mode: [
                measure(m, n, f, corners=mode == "corners")
                for f in (0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
            ]
            for mode in ("distributed", "corners")
        }
    return {
        "mujoco": mj.__version__,
        "ease": sewn_strain.EASE,
        "panel_ease": sewn_strain.PANEL_EASE,
        "solref_s": sewn_strain.RESPONSE_S,
        "impedance": sewn_strain.IMPEDANCE,
        **(
            {
                "gsm": adult.fabric("adult_fine_220").gsm,
                "jersey_ease": sewn_strain.JERSEY_BINDING_EASE,
                "jersey_panel_ease": sewn_strain.JERSEY_EASE,
            }
            if jersey
            else {}
        ),
        "profiles": profiles,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--jersey",
        action="store_true",
        help="Compare two 220 g/m² adult panel profiles",
    )
    args = p.parse_args()
    out = args.out
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(
        json.dumps(run(jersey=args.jersey), indent=2, allow_nan=False) + "\n"
    )
