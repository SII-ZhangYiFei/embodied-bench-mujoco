"""Physical proxies for spatial relations in scenes generated from public BDDL."""

from itertools import product
from xml.etree.ElementTree import SubElement as add

import mujoco as mj
import numpy as np

from .formula import referenced
from .x5 import vec

FABRIC = {"folded", "unfolded", "draped", "overlaid"}
SPATIAL = FABRIC | {"attached"}

# Nominal dimensions in metres, independent of mass estimates and common to both
# profiles. Shape and articulation assumptions are documented in docs/physics.
DIMENSIONS = {
    "wine_bottle": (0.084, 0.084, 0.29),
    "hingeless_jar": (0.105, 0.105, 0.165),
    "lid": (0.12, 0.12, 0.014),
    "cork": (0.026, 0.026, 0.038),
    "carryall": (0.45, 0.42, 0.29),
    "wicker_basket": (0.45, 0.42, 0.32),
    "hamper": (0.49, 0.45, 0.52),
    "cedar_chest": (0.88, 1.4, 0.45),
    "steak": (0.160, 0.1, 0.022),
    "brisket": (0.235, 0.145, 0.075),
    "bratwurst": (0.145, 0.034, 0.034),
    "money": (0.142, 0.068, 0.003),
    "pillow": (0.55, 0.36, 0.095),
    "book": (0.22, 0.155, 0.035),
    "newspaper": (0.34, 0.24, 0.009),
    "cookie_sheet": (0.41, 0.29, 0.018),
    "ice_cube": (0.027, 0.027, 0.027),
    "tupperware": (0.24, 0.18, 0.11),
    "bucket": (0.30, 0.30, 0.28),
    "stockpot": (0.27, 0.27, 0.17),
    "tray": (0.42, 0.32, 0.025),
    "carving_knife": (0.32, 0.038, 0.018),
    "table_knife": (0.21, 0.022, 0.014),
    "tablespoon": (0.19, 0.04, 0.016),
    "grocery_shelf": (1.25, 0.52, 1.05),
    "wardrobe": (1.15, 0.58, 1.38),
    "light_bulb": (0.061, 0.061, 0.106),
    "broken__light_bulb": (0.061, 0.061, 0.106),
    "table_lamp": (0.18, 0.18, 0.32),
    "hanger": (0.052, 0.36, 0.16),
    "clothesline": (0.095, 1.8, 1.1),
    "towel_rack": (0.08, 0.78, 0.88),
    "coatrack": (0.09, 1.1, 1.2),
    "curtain_rod": (0.048, 1.5, 0.05),
    "wall_nail": (0.1, 0.09, 1.28),
    "camera_tripod": (0.225, 0.225, 0.83),
    "digital_camera": (0.095, 0.128, 0.089),
    "salt__shaker": (0.05, 0.05, 0.1),
    "water_bottle": (0.074, 0.074, 0.218),
    "mason_jar": (0.09, 0.09, 0.146),
    "water_glass": (0.08, 0.08, 0.128),
    "disinfectant__bottle": (0.092, 0.074, 0.26),
    "detergent__bottle": (0.144, 0.095, 0.272),
    "liquid_soap__bottle": (0.08, 0.067, 0.203),
}

TEXTILES = {
    "napkin": (0.24, 0.22),
    "dinner_napkin": (0.26, 0.235),
    "sock": (0.21, 0.085),
    "rag": (0.165, 0.12),
    "hand_towel": (0.38, 0.24),
    "bath_towel": (0.68, 0.39),
    "dishtowel": (0.36, 0.23),
    "sheet": (1.42, 1.34),
    "blanket": (1.5, 1.25),
    "tablecloth": (1.32, 0.82),
    "curtain": (0.88, 0.65),
    "tarpaulin": (1.5, 1.3),
    "aluminum_foil": (0.31, 0.26),
    "plastic_wrap": (0.34, 0.3),
}


def prepare(specs, scope, facts, positive, unknown, initial_issues):
    """Register candidate connections. No goal is treated as an initial fact."""
    for d in specs.values():
        if d["kind"] in DIMENSIONS:
            size = np.array(DIMENSIONS[d["kind"]])
            d["size"] = np.maximum(size, [0.11, 0.1, 0.075]) if d["box"] else size

    for statements, gaps, initial in (
        (positive, initial_issues, True),
        (facts, unknown, False),
    ):
        for op in SPATIAL:
            uses = [p for p in statements if p[0] == op]
            if not uses:
                continue
            pairs = [
                tuple(product(*(referenced(arg, scope) for arg in args)))
                for _, *args in uses
            ]
            if not all(pairs) or any(
                n not in specs
                or specs[n]["fixed"]
                or specs[n]["box"]
                or (targets and targets[0] not in specs)
                for group in pairs
                for n, *targets in group
            ):
                continue
            for group in pairs:
                for n, *targets in group:
                    d = specs[n]
                    if op == "attached":
                        mounts = d.setdefault("mounts", {})
                        mounts.setdefault(targets[0], initial)
                    else:
                        d["cloth"] = True
                        d["size"] = np.array(
                            [*TEXTILES.get(d["kind"], (0.43, 0.28)), 0.008]
                        )
                        if initial and op in {"overlaid", "draped"}:
                            d["rest"] = op
                        if op == "draped":
                            specs[targets[0]]["rail"] = True
            gaps.discard(op)

    # Reserve room for the three-panel folded envelope in packing containers.
    for op, *args in facts:
        if op != "inside":
            continue
        for cloth, box in product(*(referenced(x, scope) for x in args)):
            if specs.get(cloth, {}).get("cloth") and specs.get(box, {}).get("box"):
                folded = specs[cloth]["size"] * [0.5, 1, 2]
                specs[box]["size"] = np.maximum(specs[box]["size"], folded + 0.036)


def supports(specs, positive, issues):
    """Construct a support forest. Detect a sloped object spanning two levels."""
    parent = {}
    for op, a, b in (
        x
        for x in positive
        if x[0] in ("ontop", "inside", "under", "draped", "overlaid", "attached")
    ):
        if a not in specs or b not in specs:
            continue
        if op == "attached" and not specs[a].get("mounts", {}).get(b):
            continue
        if op in FABRIC and specs[a].get("rest") != op:
            continue
        if a in parent and (op, b) != parent[a]:
            if op == parent[a][0] == "ontop":
                lower = parent[a][1]
                if ["ontop", lower, b] in positive:
                    lower, b = b, lower
                height = specs[b]["size"][2]
                if ["ontop", b, lower] in positive and height < 0.5 * specs[a]["size"][
                    0
                ]:
                    specs[a]["bridge"] = True
                    parent[a] = (op, b)
                    continue
            issues.add("multiple supports")
            continue
        parent[a] = (op, b)
    return parent


def bridge(child, lower):
    """Lean a plank's underside on one edge of a block, with its end on the floor."""
    length, _, thickness = child["size"]
    width, _, height = lower["size"]
    angle = np.arcsin(height / (0.72 * length))
    child["pitch"] = angle
    x = width / 2 + 0.22 * length * np.cos(angle) + thickness / 2 * np.sin(angle)
    z = 0.5 * (thickness * np.cos(angle) + length * np.sin(angle))
    return x, z


def welds(root, specs):
    pairs = [
        (a, b, on) for a, s in specs.items() for b, on in s.get("mounts", {}).items()
    ]
    if not pairs:
        return
    eq = add(root, "equality")
    for a, b, on in pairs:
        add(
            eq,
            "weld",
            name=f"{a}:{b}",
            body1=b,
            # A flexcomp gives every movable vertex a body named <flex>_<index>.
            body2=f"{a}_0" if specs[a].get("cloth") else a,
            active="true" if on else "false",
            solref=".008 1",
            torquescale=".08",
        )


def textile(body, spec, panel):
    x, y, z = spec["size"] / 2
    panel([x / 2, y, z], [0, 0, 0], 0.5)
    # Outer quarters share a hinge along each top seam of the centre half.
    for side in (-1, 1):
        name = f"{body.get('name')}_flap{side}"
        flap = add(body, "body", name=name, pos=vec([side * x / 2, 0, z]))
        inertia = spec["mass"] * x * x / 48
        add(
            flap,
            "joint",
            name=name,
            axis=vec([0, -side, 0]),
            range="-1.56 3.142",
            damping=str(12 * inertia),
            armature=str(0.2 * inertia),
        )
        panel([x / 4, y, z], [side * x / 4, 0, -z], 0.25, b=flap)


def reset(env):
    m, d = env.model, env.data
    if m.nflex:
        from .bddl_cloth import reset as reset_cloth

        reset_cloth(m, d, env.specs)
    env.mounts = {}
    env.detached = set()
    for n, s in env.specs.items():
        if not m.nflex and s.get("rest") == "draped":
            for side in (-1, 1):
                d.joint(f"{n}_flap{side}").qpos[0] = -1.51
        for b in s.get("mounts", {}):
            i = m.equality(f"{n}:{b}").id
            env.mounts[n, b] = i
            # A previous dynamic weld may have captured a different relpose.
            if m.eq_active0[i]:
                m.eq_data[i, 3:6] = m.body(m.eq_obj2id[i]).pos - m.body(b).pos
                m.eq_data[i, 6:10] = [1, 0, 0, 0]


def update(env):
    """Latch only a compatible, aligned contact. A separating pull breaks it."""
    m, d = env.model, env.data
    if not env.mounts:
        return
    engaged = {n for (n, _), i in env.mounts.items() if d.eq_active[i]}
    for (a, b), i in env.mounts.items():
        A, B = d.body(m.eq_obj2id[i]), d.body(b)
        endpoint = env.specs[a].get("cloth", False)
        rb = B.xmat.reshape(3, 3).T
        delta = rb @ (A.xpos - B.xpos)
        rel = rb @ A.xmat.reshape(3, 3)
        if d.eq_active[i]:
            rows = (d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == i)
            force = np.linalg.norm(d.efc_force[rows][:3])
            # Leave headroom for weight. A lateral pull or separation can release.
            if (
                np.linalg.norm(delta - m.eq_data[i, 3:6]) > 0.012
                or force > 25 + 2 * m.body(A.id).mass[0] * 9.81
            ):
                d.eq_active[i] = False
                env.detached.add(i)
            continue
        if i in env.detached:
            if np.linalg.norm(delta - m.eq_data[i, 3:6]) > 0.02:
                env.detached.remove(i)
            continue
        if a in engaged:
            continue
        half = env.specs[b]["size"] / 2
        if rel[2, 2] < 0.97 or np.any(
            np.abs(delta[:2]) > np.maximum(0.018, half[:2] * 0.8)
        ):
            continue
        if abs(delta[2] - half[2] - env.specs[a]["size"][2] / 2) > 0.003:
            continue
        if endpoint:
            # Only latch if the first node itself is touching the cap.
            idx = mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, a)
            touching = any(
                idx in c.flex
                and c.dist <= 0
                and np.linalg.norm(c.pos - A.xpos) <= m.flex_radius[idx] + 0.001
                and any(g >= 0 and m.geom_bodyid[g] == B.id for g in c.geom)
                for c in d.contact
            )
        else:
            touching = any(
                min(c.geom) >= 0
                and {A.id, B.id} == set(m.geom_bodyid[c.geom])
                and c.dist <= 0
                for c in d.contact
            )
        if not touching:
            continue
        m.eq_data[i, 3:6] = delta
        mj.mju_mat2Quat(m.eq_data[i, 6:10], rel.ravel())
        d.eq_active[i] = True
        engaged.add(a)


def test(env, op, a, b):
    d = env.data
    if op == "attached":
        i = env.mounts.get((a, b))
        return i is not None and bool(d.eq_active[i])
    angles = np.array([d.joint(f"{a}_flap{s}").qpos[0] for s in (-1, 1)])
    if op == "folded":
        return bool(np.all(angles > 2.85))
    if op == "unfolded":
        return bool(np.all(np.abs(angles) < 0.15))
    A, B = d.body(a), d.body(b)
    half = env.specs[b]["size"] / 2
    x, y, z = env.specs[a]["size"] / 2
    rb = B.xmat.reshape(3, 3).T
    rel = rb @ A.xmat.reshape(3, 3)
    delta = rb @ (A.xpos - B.xpos)
    if abs(rel[2, 2]) < 0.95 or abs(delta[2] - half[2] - z) > 0.004:
        return False
    # Confirm that the middle panel actually rests on one of the support geoms.
    m = env.model
    if not any(
        mj.mj_geomDistance(m, d, m.body_geomadr[A.id], g, 0.003, None) < 0.001
        for g in range(
            m.body_geomadr[B.id], m.body_geomadr[B.id] + m.body_geomnum[B.id]
        )
    ):
        return False
    if op == "draped":
        if np.any(np.abs(delta[:2]) > half[:2]):
            return False
        # On a broad surface only the outer flap needs to hang over an edge.
        return bool(
            np.all(angles < -1.0)
            or (min(angles) < -1.0 and abs(delta[0]) + x / 2 >= half[0] - 0.01)
        )
    # Sample the target's top face in textile coordinates.
    if np.any(np.abs(angles) > 0.4):
        return False
    samples = np.array(list(product(np.linspace(-0.9, 0.9, 10), repeat=2)))
    projected = (samples * half[:2] - delta[:2]) @ rel[:2, :2]
    return bool(np.mean(np.all(np.abs(projected) <= [x, y], axis=1)) >= 0.5)


def rests_on(env, A, B, half):
    """A sloped box can contact the edge of another without centre overlap."""
    segment = np.empty(6)
    rb = B.xmat.reshape(3, 3).T
    for geom in range(
        env.model.body_geomadr[B.id],
        env.model.body_geomadr[B.id] + env.model.body_geomnum[B.id],
    ):
        dist = mj.mj_geomDistance(
            env.model, env.data, env.model.body_geomadr[A.id], geom, 0.002, segment
        )
        if dist < 0.002 and abs((rb @ (segment[3:] - B.xpos))[2] - half[2]) < 0.002:
            return True
    return False


def inside(env, a, B, half):
    """Bound each panel in the container frame to account for actual folds."""
    rb = B.xmat.reshape(3, 3).T
    for name in (a, f"{a}_flap-1", f"{a}_flap1"):
        i = env.model.body(name).geomadr[0]
        g = env.data.geom(i)
        projected = np.abs(rb @ g.xmat.reshape(3, 3)) @ env.model.geom_size[i]
        if np.any(np.abs(rb @ (g.xpos - B.xpos)) + projected > half + 0.003):
            return False
    return True


def furniture(body, spec, panel, mu, *, round_bar=False):
    """Compound proxies with total mass preserved across components."""
    if spec["box"] or spec["button"]:
        return False
    x, y, z = spec["size"] / 2
    k = spec["kind"]

    def part(shape, size, pos, weight, color, **extra):
        add(
            body,
            "geom",
            type=shape,
            size=vec(size),
            rgba=color,
            mass=str(weight * spec["mass"]),
            group="1",
            friction=mu + " .005 .0001",
            solref=".006 1",
            **({"pos": vec(pos)} if pos else {}),
            **extra,
        )

    brass = ".74 .51 .24 1"
    slate = ".15 .23 .29 1"
    if round_bar and k in {"curtain_rod", "pole", "hanger"} and spec.get("rail"):
        from .bddl_cloth import ROD

        part(
            "capsule",
            [ROD],
            None,
            1.0,
            slate,
            name=body.get("name") + "_bar",
            fromto=vec([0, -y + ROD, z - ROD, 0, y - ROD, z - ROD]),
        )
    elif round_bar and k == "wall_nail" and spec.get("end_posts"):
        # A centre post intersects both hanging curtain tails. Support the ends.
        for side in (-1, 1):
            panel([0.016, 0.018, z], [0, side * spec["end_posts"], 0], 0.5, c=slate)
    elif k in {"coatrack", "clothesline", "towel_rack"}:
        if round_bar:
            from .bddl_cloth import ROD

            part(
                "capsule",
                [ROD],
                None,
                0.24,
                slate,
                name=body.get("name") + "_bar",
                fromto=vec([0, -y + ROD, z - ROD, 0, y - ROD, z - ROD]),
            )
        else:
            panel([x, y, 0.02], [0, 0, z - 0.02], 0.24, c=slate)
        for i in (-1, 1):
            panel(
                [0.017, 0.017, z - (0.028 if round_bar else 0.038)],
                [0, i * (y - 0.018), 0.008 if round_bar else -0.002],
                0.19,
                c=slate,
            )
            panel([0.14, 0.035, 0.018], [0, i * (y - 0.035), -z + 0.018], 0.19, c=brass)
    elif k == "grocery_shelf":
        for h in np.linspace(-z + 0.022, z - 0.022, 4):
            panel([x, y, 0.022], [0, 0, h], 0.18)
        for i, j in product((-1, 1), repeat=2):
            panel(
                [0.025, 0.025, z], [i * (x - 0.026), j * (y - 0.026), 0], 0.07, c=slate
            )
    elif k == "camera_tripod":
        r = 0.011
        for angle in np.arange(3) * np.pi * 2 / 3:
            foot = [(x - r) * np.cos(angle), (y - r) * np.sin(angle), -z + r]
            part("capsule", [r], None, 0.25, slate, fromto=vec([*foot, 0, 0, z - 0.03]))
        panel([0.055, 0.048, 0.015], [0, 0, z - 0.015], 0.25, c=brass)
    elif k == "digital_camera":
        panel([x - 0.012, y, z], [0.012, 0, 0], 0.8, c=slate)
        part(
            "cylinder",
            [0.034, 0.012],
            [-x + 0.012, 0, 0],
            0.2,
            ".07 .1 .17 1",
            euler="0 1.570796 0",
        )
    elif k == "table_lamp":
        part("cylinder", [x, 0.014], [0, 0, -z + 0.014], 0.58, slate)
        part("cylinder", [0.016, z - 0.035], [0, 0, -0.007], 0.27, brass)
        part("cylinder", [0.04, 0.021], [0, 0, z - 0.021], 0.15, slate)
    elif k in {"broken__light_bulb", "light_bulb"}:
        part("cylinder", [0.016, 0.022], [0, 0, -z + 0.022], 0.45, brass)
        part(
            "ellipsoid",
            [x, y, z - 0.022],
            [0, 0, 0.022],
            0.55,
            ".50 .52 .54 1" if k.startswith("broken") else ".96 .95 .8 1",
        )
    else:
        return False
    return True
