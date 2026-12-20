"""Recorded Panda auxiliary player with contact-driven objects and validity gates."""

from functools import cache
from xml.etree.ElementTree import SubElement as add

import numpy as np

from .trajectories import read
from .x5 import vec

TASKS = {"play_tic_tac_toe", "make_kong", "imitate_sorting_sequence"}
OFFSETS = [
    [0, 0, 0.333],
    [0, 0, 0],
    [0, -0.316, 0],
    [0.0825, 0, 0],
    [-0.0825, 0.384, 0],
    [0, 0, 0],
    [0.088, 0, 0],
]
TWIST = [0, -1, 1, 1, -1, 1, 1]
CELLS = np.array([[x, y] for y in [-0.074, 0, 0.074] for x in [-0.074, 0, 0.074]])
HOME = [0, 0.19634954, 0, -2.617994, 0, 2.941593, 0.785398, 0.04, 0.04]


@cache
def finger_vertices(side):
    """Load only the two convex finger colliders from the pinned Panda asset."""
    from pxr import Sdf

    from .assets import ROOT, fetch

    path = fetch(ROOT / "Robots/franka/Props/instanceable_collision_meshes.usd")
    layer = Sdf.Layer.FindOrOpen(str(path))
    geom = layer.GetPrimAtPath(f"/panda_{side}finger_collisions/collisions")
    if geom.attributes["physics:approximation"].default != "convexHull":
        raise ValueError("unexpected Panda collision approximation")
    transform = np.asarray(geom.attributes["xformOp:transform"].default)
    points = np.asarray(geom.attributes["points"].default, dtype=float)
    # USD stores translation on the last row. The right collider is rotated by pi.
    vertices = points @ transform[:3, :3] + transform[3, :3]
    return vec(vertices.ravel())


def build(root, world, *, peer_fingers="box"):
    b = add(world, "body", name="support", pos="0 .6 .765", euler="0 0 -1.57079633")

    def servo(n, k, d, u):
        add(
            root.find("actuator"),
            "position",
            name=n,
            joint=n,
            kp=str(k),
            kv=str(d),
            forcerange=vec([-u, u]),
        )

    for i, (p, r) in enumerate(zip(OFFSETS, TWIST, strict=True)):
        n = f"peer{i}"
        if np.linalg.norm(p) > 0.05:
            add(
                b,
                "geom",
                type="capsule",
                fromto=vec([0, 0, 0, *p]),
                size=".037",
                contype="0",
                conaffinity="0",
                rgba=".8 .82 .85 1",
                mass="0",
            )
        b = add(
            b,
            "body",
            name=n,
            pos=vec(p),
            euler=vec([r * np.pi / 2, 0, 0]),
            gravcomp="1",
        )
        add(b, "joint", axis="0 0 1", name=n, armature=".05")
        add(
            b,
            "geom",
            type="sphere",
            size=".042",
            mass=str([4.97, 0.65, 3.23, 3.59, 1.23, 1.67, 0.74][i]),
            contype="0",
            conaffinity="0",
            rgba=".26 .27 .3 1",
        )
        servo(n, 1000, 200, 87) if i < 4 else servo(n, 400, 80, 12)
    hand = add(
        b,
        "body",
        name="support_hand",
        pos="0 0 .107",
        euler="0 0 -.78539816",
        gravcomp="1",
    )
    add(
        hand,
        "geom",
        type="box",
        size=".026 .066 .024",
        pos="0 0 .029",
        mass=".73",
        rgba=".75 .78 .8 1",
    )
    for i, s in enumerate([-1, 1]):
        n = f"pf{i}"
        f = add(hand, "body", name=n, gravcomp="1")
        add(
            f,
            "joint",
            name=n,
            type="slide",
            axis=vec([0, s, 0]),
            range="0 .04",
            solreflimit=".003 1",
        )
        if peer_fingers == "usd":
            # Franka.usd /panda/panda_hand/panda_finger_joint{1,2} localPos0.
            side = "right" if s < 0 else "left"
            add(
                root.find("asset"),
                "mesh",
                name=n,
                vertex=finger_vertices(side),
                inertia="convex",
            )
            shape = {"type": "mesh", "mesh": n, "pos": "0 0 .0584"}
        else:
            shape = {
                "type": "box",
                "pos": vec([0, s * 0.006, 0.082]),
                "size": ".006 .006 .025",
            }
        add(
            f,
            "geom",
            **shape,
            mass=".05",
            priority="2",
            solref=".004 1",
            friction="1 .005 .0001",
            rgba=".22 .24 .27 1",
        )
        servo(n, 2000, 100, 200)


def start(e, key):
    q, e.order = read(e.task, key)
    e.frame = 0
    # The release samples every 4 ms. Supply velocity feedforward to the joint PD.
    e.commands = q.copy()
    lead = 0.2
    if getattr(e, "hardware_control", False):
        from .x5_control import PEER_D, PEER_K

        lead = PEER_D / PEER_K
    e.commands[:, :7] += lead * np.gradient(q[:, :7], 0.004, axis=0)


def reset(e):
    e.data.qpos[16:25] = e.data.ctrl[16:25] = HOME
    e.support_failed = False
    e.commands = []
    e.frame = 0
    e.pending = None
    e.turns = 0
    e.random = np.random.RandomState(e.episode)
    if e.task == "make_kong":
        e.tile = int(e.random.choice(4, replace=False))
        xs = [e.targets[f"mahjong{i}_0"]["default_pos"][0] for i in range(5, 9)]
        start(e, sorted(xs).index(xs[e.tile]))
    elif e.task == "imitate_sorting_sequence":
        start(e, e.episode)


def drive(e):
    if e.frame < 4 * len(e.commands):
        e.data.ctrl[16:25] = e.commands[e.frame // 4]
        e.frame += 1


def board(e, opened):
    b = e.data.body("checkerboard")
    cells = {}
    blocked = set()
    for n in e.targets:
        p = b.xmat.reshape(3, 3).T @ (e.data.body(n).xpos - b.xpos)
        if not 0 < p[2] < 0.02:
            continue
        d = np.linalg.norm(CELLS - p[:2], axis=1)
        blocked.update(np.flatnonzero(d < 0.05))
        if d.min() < 0.015:
            cells[n] = int(d.argmin())
    if e.pending:
        n, cell = e.pending
        if cells.get(n) != cell:
            e.support_failed = True
        e.pending = None
    if e.support_failed:
        return False
    empty = sorted(set(range(9)) - blocked)
    count = len(set(cells.values()))
    if e.turns < 4 and empty and count == 2 * e.turns + 1 and e.home():
        j = int(e.random.choice(empty))
        e.pending = (f"opponent_piece{e.turns}", j)
        start(e, f"{e.turns}_{j}")
        e.turns += 1
    return e.turns == 4 and count == 9 and opened


def outcome(e):
    if e.support_failed or e.frame < 4 * len(e.commands):
        return False
    opened = min(e.data.qpos[[6, 7, 14, 15]]) > 0.8 * 0.044
    if e.task == "play_tic_tac_toe":
        return board(e, opened)

    def rot(n):
        return e.data.body(n).xmat.reshape(3, 3)

    def pt(n):
        return e.data.body(n).xpos

    if e.task == "make_kong":
        if rot(f"mahjong{e.tile + 5}_0")[2, 2] < 0.866:
            e.support_failed = True
            return False
        for i in range(4):
            for j in range(3):
                r = rot(f"mahjong{i}_{j}")
                if r[2, 2] < 0.866 if i == e.tile else r[2, 1] < np.cos(np.deg2rad(7)):
                    return False
        n = "mahjong9_0"
        return abs(e.data.body(n).xquat @ [0, 0.707107, 0.707107, 0]) > np.cos(
            np.deg2rad(3.5)
        ) or (
            rot(n)[2, 1] > np.cos(np.deg2rad(7))
            and np.linalg.norm(pt(n)[:2] - [0.319, -0.15]) < 0.015
        )

    def inside(n, b):
        x, y, z = rot(b).T @ (pt(n) - pt(b))
        return abs(x) < 0.15 and abs(y) < 0.10 and -0.04 < z < 0.08

    if not all(inside(f"aim{i}", "basket1") for i in range(5)):
        e.support_failed = True
        return False
    placed = [inside(n, "basket0") for n in e.order]
    if any(placed[e.stage + 1 :]):
        e.violation = True
    if e.stage < 5 and opened and placed[e.stage] and all(placed[: e.stage]):
        e.stage += 1
    return not e.violation and e.stage == 5 and all(placed) and e.home() and opened
