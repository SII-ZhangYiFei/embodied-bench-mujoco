"""Reduced repair and ignition mechanics for publicly specified BDDL scenes."""

from xml.etree.ElementTree import SubElement as add

import mujoco as mj
import numpy as np

from .formula import referenced
from .x5 import vec

REPAIR = {
    "armchair": (0.78, 0.71, 0.85),
    "coffee_table": (1.04, 0.58, 0.46),
    "mailbox": (0.38, 0.25, 0.30),
}
FIRE = {
    "wood_fireplace": (0.85, 0.62, 0.53),
    "firewood": (0.27, 0.065, 0.06),
    "newspaper": (0.37, 0.28, 0.009),
    "cigar_lighter": (0.058, 0.034, 0.083),
}


def prepare(specs, scope, facts, positive, unknown, issues):
    broken = {p[1] for p in positive if p[0] == "broken"}
    if broken and all(n in specs and specs[n]["kind"] in REPAIR for n in broken):
        for n in broken:
            s = specs[n]
            s["size"] = np.array(REPAIR[s["kind"]])
            s["repair"] = True
        issues.discard("broken")
        if all(
            n in broken
            for p in facts
            if p[0] == "broken"
            for n in referenced(p[1], scope)
        ):
            unknown.discard("broken")
    if "on_fire" in unknown:
        fuel = {n for p in facts if p[0] == "on_fire" for n in referenced(p[1], scope)}
        if (
            fuel
            and all(
                n in specs and specs[n]["kind"] in {"newspaper", "firewood"}
                for n in fuel
            )
            and any(
                s["kind"] == "cigar_lighter" and s["button"] for s in specs.values()
            )
        ):
            for n, s in specs.items():
                if s["kind"] in FIRE:
                    s["size"] = np.array(FIRE[s["kind"]])
                    s["fuel"] = n in fuel
            unknown.discard("on_fire")


def assemble(root, body, spec, panel):
    """A loose side piece slides back into the furniture and clips into place."""
    name = body.get("name") + "_pin"
    x, y, z = spec["size"] / 2
    if spec["kind"] == "mailbox":
        panel([x - 0.01, y, z], [0.01, 0, 0], 0.925)
        position = [-x + 0.01, 0, 0]
        size = [0.01, y, z]
    else:
        chair = spec["kind"] == "armchair"
        top = 0 if chair else z
        panel([x, y, 0.03], [0, 0, top - 0.03], 0.445 if chair else 0.645)
        for i in (-1, 1):
            for j in (-1, 1):
                panel(
                    [0.032, 0.032, (top + z - 0.06) / 2],
                    [i * (x - 0.06), j * (y - 0.06), (top - z - 0.06) / 2],
                    0.07,
                )
        if chair:
            panel([0.05, y, z / 2], [x - 0.05, 0, z / 2], 0.1)
            for i in (-1, 1):
                panel([x - 0.05, 0.04, z / 4], [-0.05, i * (y - 0.04), z / 4], 0.05)
        depth = 0.015 if chair else 0.027
        position = [-x - depth, 0, top - 0.083]
        size = [depth, y * 0.8, 0.068]
    pin = add(body, "body", name=name, pos=vec(position))
    add(
        pin,
        "joint",
        name=name,
        type="slide",
        axis="1 0 0",
        range="-.045 0",
        frictionloss="2",
        damping="12",
    )
    panel(size, [0, 0, 0], 0.075, b=pin, c=".86 .34 .09 1")
    equality = root.find("equality")
    if equality is None:
        equality = add(root, "equality")
    add(
        equality,
        "joint",
        name=name,
        joint1=name,
        active="false",
        polycoef="0 0 0 0 0",
        solref=".006 1",
    )


def reset(env):
    env.repairs = {}
    env.burning = set()
    env.exposure = {}
    env.ignition_step = 0
    for n, s in env.specs.items():
        if s.get("repair"):
            name = n + "_pin"
            env.data.joint(name).qpos[0] = -0.04
            env.repairs[n] = env.model.equality(name).id
        if s.get("fuel"):
            env.exposure[n] = 0.0
        if s["kind"] == "cigar_lighter":
            env.lighter = n


def test(env, op, a):
    if op == "broken":
        return not bool(env.data.eq_active[env.repairs[a]])
    return a in env.burning


def near_fuel(env, a, b):
    """Distance from flexible newsprint nodes to the other fuel or lighter box."""
    from .bddl_fabric import flex_id, points

    m, d = env.model, env.data
    if flex_id(m, b) >= 0:
        a, b = b, a
    i = flex_id(m, a)
    g = m.body(b).geomadr[0]
    if i < 0:
        return mj.mj_geomDistance(m, d, m.body(a).geomadr[0], g, 0.025, None) < 0.012
    local = (points(m, d, i) - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
    distance = np.linalg.norm(np.maximum(abs(local) - m.geom_size[g], 0), axis=1)
    return bool(distance.min() < 0.012 + m.flex_radius[i])


def update(env):
    d, m = env.data, env.model
    for n, i in env.repairs.items():
        pin = n + "_pin"
        if d.eq_active[i] or d.joint(pin).qpos[0] < -0.002:
            continue
        # Seating without direct robot contact never repairs the item.
        if any(
            min(c.geom) >= 0
            and d.body(pin).id in m.geom_bodyid[c.geom]
            and m.body_rootid[m.jnt_bodyid[0]] in m.body_rootid[m.geom_bodyid[c.geom]]
            and c.dist <= 0
            for c in d.contact
        ):
            d.eq_active[i] = True
    if not env.exposure or env.ignition_step == env.steps:
        return
    env.ignition_step = env.steps
    sources = env.burning.copy()
    if env.switches[env.lighter]:
        sources.add(env.lighter)
    for n in env.exposure:
        if n in env.burning:
            continue
        paper = env.specs[n]["kind"] == "newspaper"
        exposed = any(
            (paper or other in env.burning) and near_fuel(env, n, other)
            for other in sources
        )
        env.exposure[n] = env.exposure[n] + 0.05 if exposed else 0.0
        if env.exposure[n] >= (0.25 if paper else 1.0):
            env.burning.add(n)
