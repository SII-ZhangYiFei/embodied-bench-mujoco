"""Approximate dry surface removal by contact and tangential tool motion."""

from xml.etree.ElementTree import SubElement as add

import mujoco as mj
import numpy as np

from .bddl_fabric import object_id, points
from .bddl_fabric import pair as contact_pair
from .formula import referenced
from .x5 import vec

RESIDUES = {
    "stain",
    "dust",
    "dirt",
    "sand",
    "crumb",
    "breadcrumb",
    "lint",
    "mud",
    "debris",
}
TOOLS = {
    "rag",
    "towel",
    "scrub_brush",
    "brush",
    "dishtowel",
    "hand_towel",
    "broom",
    "sponge",
    "scraper",
    "emery_paper",
    "duster",
    "mop",
}


def patches(specs, scope, facts, positive):
    if not any(s["kind"] in TOOLS for s in specs.values()):
        return []
    requested = {
        (n, r)
        for op, *args in facts
        if op == "covered"
        for n in referenced(args[0], scope)
        for r in referenced(args[1], scope)
    }
    initial = {(a[1], a[2]) for a in positive if a[0] == "covered"}
    if not initial or not requested:
        return []
    if not all(
        n in specs and r.split(".")[0] in RESIDUES for n, r in initial | requested
    ):
        return []
    if any(r not in {s for _, s in initial} for _, r in requested):
        return []
    # Dry removal only. No coating, spraying or transfer.
    return sorted(initial)


def draw(world, patches, specs, positions=None):
    for j, (n, _) in enumerate(patches):
        b = world.find(f"body[@name='{n}']")
        # A flex surface has no single rigid parent. Its noncolliding
        # indicators are projected onto tracked material vertices in wipe().
        if b is None:
            b = world
        x, y, z = specs[n]["size"] / 2
        scale = min(0.035, x * 0.18, y * 0.18)
        for k, (u, v) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
            offset = 0.08 * (j % 3)
            p = np.array([x * (0.36 * u + offset), y * (0.36 * v + offset), z + 0.001])
            add(
                b,
                "geom",
                name=f"mark{j}_{k}",
                type="cylinder",
                pos=vec(p + positions[n] if b is world else p),
                size=vec([scale, 0.0007]),
                contype="0",
                conaffinity="0",
                group="1",
                rgba=".24 .12 .04 1",
                mass="0",
            )


def reset(e):
    e.residue = {
        pair: [e.model.geom(f"mark{j}_{k}").id for k in range(4)]
        for j, pair in enumerate(e.patches)
    }
    for marks in e.residue.values():
        e.model.geom_rgba[marks, 3] = 1.0
    e.tools = {object_id(e.model, n) for n, s in e.specs.items() if s["kind"] in TOOLS}
    e.previous_tools = {}
    e.flex_marks = {}
    for (name, _), marks in e.residue.items():
        i = object_id(e.model, name) - e.model.nbody
        if i < 0:
            continue
        j = e.model.flex_vertadr[i]
        ids = e.model.flex_vertbodyid[j : j + e.model.flex_vertnum[i]]
        rest = e.model.body_pos[ids]
        for g in marks:
            e.flex_marks[g] = np.linalg.norm(
                rest - e.model.geom_pos[g], axis=1
            ).argmin()


def wipe(e):
    m, d = e.model, e.data
    loads = {}
    for i, c in enumerate(d.contact):
        if c.efc_address < 0:
            continue
        ids = contact_pair(m, c)
        if ids[0] == ids[1] or e.tools.isdisjoint(ids):
            continue
        force = np.zeros(6)
        mj.mj_contactForce(m, d, i, force)
        if force[0] > 0:
            loads.setdefault(tuple(sorted(ids)), []).append((force[0], c.pos))
    for pair, marks in e.residue.items():
        if not marks:
            continue
        n, _ = pair
        surface = object_id(m, n)
        flexible = surface >= m.nbody
        if flexible:
            p = points(m, d, surface - m.nbody)
            center, rotation = p.mean(axis=0), np.eye(3)
            for g in marks:
                d.geom_xpos[g] = p[e.flex_marks[g]] + [0, 0, 0.0036]
        else:
            center, rotation = d.xpos[surface], d.xmat[surface].reshape(3, 3)
        for tool in e.tools:
            point = (
                points(m, d, tool - m.nbody).mean(0)
                if tool >= m.nbody
                else d.xpos[tool]
            )
            local = (point - center) @ rotation
            key = (pair, tool)
            previous = e.previous_tools.get(key, local)
            e.previous_tools[key] = local
            travel = np.linalg.norm((local - previous)[:2])
            if not 0.001 < travel < 0.15:
                continue
            contacts = loads.get(
                tuple(sorted((tool, 0 if e.specs[n]["ground"] else surface))), []
            )
            # Distributed loads can be very small at each vertex.
            for g in marks.copy():
                load = 0.0
                for force, pos in contacts:
                    if (
                        not flexible
                        and abs(
                            ((pos - center) @ rotation)[2] - e.specs[n]["size"][2] / 2
                        )
                        > 0.012
                    ):
                        continue
                    if np.linalg.norm(pos - d.geom_xpos[g]) < m.geom_size[g, 0] + 0.027:
                        load += force
                if load >= 0.05:
                    m.geom_rgba[g, 3] = 0
                    marks.remove(g)
