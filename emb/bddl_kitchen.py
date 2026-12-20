"""Procedural kitchen pieces, dimensioned from the independent layout.

Rings, handles and panels explicitly marked visual carry no inertia or contact.
Vessel floors, segmented walls and knife blades have physical collision shapes.
"""

from xml.etree.ElementTree import SubElement as add

import numpy as np

from .x5 import vec

STEEL = ".56 .65 .69 1"
DARK = ".08 .12 .15 1"
ENAMEL = ".095 .37 .38 1"
CREAM = ".94 .87 .70 1"
WOOD = ".55 .31 .13 1"


def visual(b, kind, size, pos, color, **kwargs):
    return add(
        b,
        "geom",
        type=kind,
        size=vec(size),
        pos=vec(pos),
        mass="0",
        group="1",
        contype="0",
        conaffinity="0",
        rgba=color,
        **kwargs,
    )


def rail(b, a, c, r, color):
    add(
        b,
        "geom",
        type="capsule",
        fromto=vec([*a, *c]),
        size=str(r),
        group="1",
        mass="0",
        contype="0",
        conaffinity="0",
        rgba=color,
    )


def vessel(b, d, mu):
    """Sixteen facets, equal opposite walls, normalized floor/wall mass split."""
    x, _, z = d["size"] / 2
    color = (
        ENAMEL if d["kind"] in {"kettle", "stockpot", "saucepan", "saucepot"} else CREAM
    )
    opts = {"group": "1", "friction": mu + " .005 .0001", "solref": ".006 1"}
    add(
        b,
        "geom",
        type="cylinder",
        pos=vec([0, 0, -z + 0.0045]),
        size=vec([x, 0.0045]),
        rgba=STEEL,
        mass=str(0.25 * d["mass"]),
        **opts,
    )
    segments = 16
    r = x * np.cos(np.pi / segments)
    for j in range(segments):
        t = j * 2 * np.pi / segments
        a = np.cos(t)
        c = np.sin(t)
        add(
            b,
            "geom",
            type="box",
            size=vec([0.0025, x * np.sin(np.pi / segments), z - 0.0045]),
            pos=vec([(r - 0.0025) * a, (r - 0.0025) * c, 0.0045]),
            quat=vec([np.cos(t / 2), 0, 0, np.sin(t / 2)]),
            mass=str(0.75 * d["mass"] / segments),
            rgba=color,
            **opts,
        )
        start = [(r - 0.0025) * a, (r - 0.0025) * c, z - 0.002]
        end = [
            (r - 0.0025) * np.cos(t + 2 * np.pi / segments),
            (r - 0.0025) * np.sin(t + 2 * np.pi / segments),
            z - 0.002,
        ]
        rail(b, start, end, 0.0028, STEEL)
    if d["kind"] == "kettle":
        for sign in [-1, 1]:
            rail(
                b,
                [0, sign * 0.92 * x, z - 0.012],
                [0, sign * 0.69 * x, z + 0.061],
                0.006,
                DARK,
            )
        rail(b, [0, -0.69 * x, z + 0.061], [0, 0.69 * x, z + 0.061], 0.011, DARK)
        rail(b, [-x * 0.9, 0, 0], [-x * 1.46, 0, z * 0.85], 0.014, STEEL)
    if d["kind"] in {"stockpot", "saucepot"}:
        for sign in [-1, 1]:
            rail(b, [sign * x, -0.04, 0.5 * z], [sign * x, 0.04, 0.5 * z], 0.011, DARK)


def shape(b, d, panel, mu):
    if d.get("round"):
        vessel(b, d, mu)
        return True
    if d["kind"] in {"carving_knife", "knife", "parer", "table_knife"} and not d["box"]:
        x, y, z = d["size"] / 2
        panel([0.62 * x, 0.92 * y, 0.34 * z], [-0.38 * x, 0, 0], 0.57, c=STEEL)
        panel([0.38 * x, 0.64 * y, z], [0.62 * x, 0, 0], 0.43, c=DARK)
        for v in [0.4, 0.78]:
            visual(b, "cylinder", [min(0.003, 0.3 * y), 0.0006], [x * v, 0, z], STEEL)
        return True
    return False


def detail(b, d):
    name = d["kind"]
    x, y, z = d["size"] / 2
    if name == "stove" and not d["box"]:
        b.find("geom").set("rgba", STEEL)
        visual(b, "box", [x, y, 0.003], [0, 0, z - 0.002], DARK)
        for i in [-1, 1]:
            for j in [-1, 1]:
                for frac, offset, col in [
                    (0.40, 0.0012, STEEL),
                    (0.38, 0.0016, DARK),
                    (0.21, 0.002, STEEL),
                    (0.19, 0.0024, DARK),
                ]:
                    visual(
                        b,
                        "cylinder",
                        [frac * min(x, y), 0.0004],
                        [i * 0.49 * x, j * 0.5 * y, z + offset],
                        col,
                    )
        for i in [-0.66, -0.22, 0.22, 0.66]:
            visual(
                b,
                "cylinder",
                [0.022, 0.012],
                [-x - 0.008, i * y, 0.84 * z],
                DARK,
                quat=".70710678 0 .70710678 0",
            )
        visual(b, "box", [0.004, 0.84 * y, 0.55 * z], [-x - 0.003, 0, -0.09 * z], DARK)
        rail(
            b,
            [-x - 0.026, -0.78 * y, 0.59 * z],
            [-x - 0.026, 0.78 * y, 0.59 * z],
            0.013,
            STEEL,
        )
    if name == "sink" and d["box"]:
        for g in b.findall("geom"):
            g.set("rgba", STEEL)
        for a, c in [
            ([0.92 * x, 0, z], [0.92 * x, 0, z + 0.19]),
            ([0.92 * x, 0, z + 0.19], [0, 0, z + 0.19]),
            ([0, 0, z + 0.19], [0, 0, z + 0.12]),
        ]:
            rail(b, a, c, 0.014, STEEL)
        visual(b, "cylinder", [0.031, 0.001], [0, 0, -z + 0.0095], DARK)
    if (
        name
        in {
            "washer",
            "clothes_dryer",
            "electric_refrigerator",
            "deep-freeze",
            "oven",
            "microwave",
            "dishwasher",
        }
        and d["box"]
    ):
        for g in b.findall("geom"):
            g.set("rgba", ".74 .79 .79 1")
        for g in b.findall("body/geom"):
            g.set("rgba", DARK)
        visual(b, "box", [0.002, 0.68 * y, 0.058 * z], [-x, 0, 0.77 * z], DARK)
        for j in range(3):
            visual(
                b,
                "box",
                [0.002, 0.052 * y, 0.018 * z],
                [-x - 0.002, 0.3 * y - j * 0.16 * y, 0.77 * z],
                ".20 .85 .72 1",
            )
    if name == "chopping_board" and not d["box"]:
        b.find("geom").set("rgba", WOOD)
        for i in range(6):
            visual(
                b,
                "box",
                [0.07 * x, 0.98 * y, 0.0001],
                [(i / 3 - 0.85) * x, 0, z],
                ".65 .40 .19 1",
            )
