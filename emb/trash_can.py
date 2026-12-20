"""Opt-in soda can inertias and passive first-mode liquid surge (SI units)."""

from math import isfinite, pi, sqrt, tanh
from xml.etree.ElementTree import SubElement as add

PROFILES = ("empty", "10", "50", "165", "baseline")
R, H, SHELL = 0.033, 0.122, 0.013
BORE, BASE = 0.032, 0.004
XI, DAMPING_RATIO = 1.84118, 0.08
TRAVEL = 0.010


def parameters(profile):
    """Return locked inertia and equivalent oscillator for a single upright can."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown can profile: {profile}")
    if profile == "baseline":
        mass = 0.353
        return {
            "mass": mass,
            "z": 0.0,
            "ixx": mass * (R**2 / 4 + H**2 / 12),
            "izz": mass * R**2 / 2,
            "depth": 0.0,
            "moving": 0.0,
            "omega": 0.0,
            "z_water": None,
        }
    # Thin cylindrical wall plus two circular ends at equal areal density.
    wall = SHELL * H / (H + R)
    ends = SHELL - wall
    ixx = wall * (R**2 / 2 + H**2 / 12) + ends * (R**2 / 4 + H**2 / 4)
    izz = (wall + ends / 2) * R**2
    water = 0.0 if profile == "empty" else int(profile) * 0.001
    mass = SHELL + water
    depth = water / (1000 * pi * BORE**2)
    z_water = -H / 2 + BASE + depth / 2
    z = water * z_water / mass
    ixx += (
        water * (BORE**2 / 4 + depth**2 / 12)
        + SHELL * z**2
        + water * (z_water - z) ** 2
    )
    izz += water * BORE**2 / 2
    # First antisymmetric mode of an upright circular cylindrical tank.
    k = XI / BORE
    omega = sqrt(9.81 * k * tanh(k * depth))
    moving = water * 2 * tanh(k * depth) / (k * depth * (XI**2 - 1)) if water else 0.0
    return {
        "mass": mass,
        "z": z,
        "ixx": ixx,
        "izz": izz,
        "depth": depth,
        "moving": moving,
        "omega": omega,
        "z_water": z_water if water else None,
    }


def configure(root, profile, *, solref=0.0045):
    """Modify BDDL can bodies in-place before compilation. Use subtree masses."""
    if not isfinite(solref) or solref <= 0:
        raise ValueError("positive contact time constant required")
    p = parameters(profile)
    cans = [
        b
        for b in root.find("worldbody").findall("body")
        if b.get("name", "").startswith("can__of__soda.")
    ]
    if not cans:
        raise ValueError("no free soda cans found")
    for b in cans:
        name = b.get("name")
        g = b.find("geom")
        if (
            b.find("freejoint") is None
            or b.find("inertial") is not None
            or g is None
            or g.get("type") != "cylinder"
            or tuple(map(float, g.get("size", "").split())) != (R, H / 2)
        ):
            raise ValueError(f"expected a fresh 66 x 122 mm cylinder: {name}")
        g.attrib.pop("mass", None)
        g.set("solref", f"{solref} 1")
        moving = p["moving"]
        rigid = p["mass"] - moving
        offset = (p["z_water"] or 0.0) - p["z"]
        z = p["z"] - moving * offset / rigid
        # Split frozen-water inertia without double counting the slider.
        j = moving * 1e-6
        ix = p["ixx"] - rigid * (z - p["z"]) ** 2 - moving * offset**2 - j
        iz = p["izz"] - j
        add(
            b,
            "inertial",
            pos=f"0 0 {z}",
            mass=str(rigid),
            diaginertia=f"{ix} {ix} {iz}",
        )
        if moving:
            suffix = name.rsplit("_", 1)[1]
            m = add(b, "body", name=f"slosh_{suffix}", pos=f"0 0 {p['z_water']}")
            add(
                m, "inertial", mass=str(moving), pos="0 0 0", diaginertia=f"{j} {j} {j}"
            )
            for tag, axis in (("x", "1 0 0"), ("y", "0 1 0")):
                add(
                    m,
                    "joint",
                    name=f"slosh_{suffix}_{tag}",
                    type="slide",
                    axis=axis,
                    limited="true",
                    range=f"{-TRAVEL} {TRAVEL}",
                    stiffness=str(moving * p["omega"] ** 2),
                    damping=str(2 * DAMPING_RATIO * moving * p["omega"]),
                    solreflimit=".005 1",
                )
