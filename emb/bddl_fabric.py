"""Movable textile objects in BDDL scenes without explicit folding predicates."""

import mujoco as mj
import numpy as np

# Horizontal envelope in metres. Compact, single-layer approximations.
SIZES = {
    "rag": (0.135, 0.09),
    "hand_towel": (0.30, 0.20),
    "dishtowel": (0.27, 0.18),
    "towel": (0.30, 0.19),
    "paper_towel": (0.19, 0.14),
    "sheet": (0.58, 0.44),
    "bath_towel": (0.46, 0.26),
    "sock": (0.20, 0.08),
    "curtain": (0.56, 0.40),
    "ribbon": (0.36, 0.04),
    "sleeping_bag": (0.78, 0.39),
    "mat": (0.52, 0.33),
    "napkin": (0.21, 0.19),
    "dinner_napkin": (0.25, 0.22),
    "blanket": (0.68, 0.51),
    "quilt": (0.68, 0.51),
    "brassiere": (0.28, 0.15),
    "undergarment": (0.23, 0.19),
}

EXTRA = {
    "belt": (0.57, 0.042),
    "place_mat": (0.39, 0.28),
    "rope": (0.65, 0.028),
    "rug": (1.2, 0.85),
    "necktie": (0.265, 0.055),
    "apron": (0.48, 0.36),
    "glove": (0.19, 0.105),
    "batting_glove": (0.20, 0.12),
    "kid_glove": (0.19, 0.105),
    "goalkeeper_gloves": (0.22, 0.14),
    "lace": (0.32, 0.033),
    "national_flag": (0.48, 0.32),
    "newspaper": (0.31, 0.24),
    "paper": (0.28, 0.21),
    "wax_paper": (0.33, 0.24),
    "emery_paper": (0.14, 0.09),
    "hose": (0.74, 0.037),
    "clothesline_rope": (0.76, 0.03),
}
VOLUME = {
    "sponge": (0.12, 0.075, 0.038),
    "pillow": (0.47, 0.31, 0.12),
    "boxing_glove": (0.24, 0.15, 0.11),
    "baseball_glove": (0.25, 0.21, 0.08),
    "life_jacket": (0.48, 0.36, 0.10),
}


def expand(specs):
    """Mark thin objects before packing. Leave the panels control untouched."""
    from .bddl_process import annotations

    ann = annotations()
    for name, d in specs.items():
        kind = d["kind"]
        if (
            d.get("cloth")
            or d["box"]
            or d["fixed"]
            or (d.get("mounts") and kind != "clothesline_rope")
        ):
            continue
        if kind in VOLUME:
            d.update(cloth=True, volume=True, size=np.array(VOLUME[kind]))
            continue
        if "cloth" in ann.get(name.rsplit("_", 1)[0], {}) or kind in EXTRA:
            d["cloth"] = True
            d["size"] = np.array(
                [*EXTRA.get(kind, SIZES.get(kind, (0.43, 0.28))), 0.008]
            )


def flex_id(m, name):
    return mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, name) if m.nflex else -1


def object_id(m, name):
    """Body ids first, then one logical id per deformable object."""
    i = flex_id(m, name)
    return m.nbody + i if i >= 0 else m.body(name).id


def pair(m, contact):
    return tuple(
        m.nbody + int(f) if f >= 0 else int(m.geom_bodyid[g])
        for f, g in zip(contact.flex, contact.geom, strict=True)
    )


def points(m, d, i):
    j = m.flex_vertadr[i]
    return d.flexvert_xpos[j : j + m.flex_vertnum[i]]


def envelope(m, d, i):
    p = points(m, d, i)
    lo, hi = p.min(axis=0), p.max(axis=0)
    return 0.5 * (lo + hi), 0.5 * (hi - lo) + m.flex_radius[i]


def volume(world, name, position, spec, mu):
    """Low-resolution solid elastomer proxy with tetrahedral elements."""
    from xml.etree.ElementTree import SubElement as add

    from .x5 import vec

    sponge = spec["kind"] == "sponge"
    count = np.array([5, 4, 3])
    f = add(
        world,
        "flexcomp",
        name=name,
        type="grid",
        dim="3",
        count="5 4 3",
        spacing=vec((spec["size"] - 0.006) / (count - 1)),
        pos=vec(position - [0, 0, 0.00021]),
        group="1",
        mass=str(spec["mass"]),
        radius=".003",
        rgba=".91 .68 .19 1" if sponge else ".68 .77 .85 1",
    )
    add(
        f,
        "contact",
        selfcollide="auto",
        priority="1",
        friction=mu + " .005 .0001",
        solref=".001 1",
    )
    add(
        f,
        "elasticity",
        young="18000" if sponge else "8000",
        poisson=".22",
        damping=".002",
    )
