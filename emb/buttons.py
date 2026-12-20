"""X5 spring buttons and ordered press/release predicates."""

from xml.etree.ElementTree import SubElement as add

import numpy as np

from .x5 import vec

# Pinned USD PrismaticJoint_orangeswitch_up. The source uses an acceleration drive.
LOW, HIGH = -0.00504, 0.005
SEGMENTS = (
    "abcdef",
    "bc",
    "abdeg",
    "abcdg",
    "bcfg",
    "acdfg",
    "acdefg",
    "abc",
    "abcdefg",
    "abcdfg",
)


def scene(world, layout):
    for obj in layout.get("Articulation", {}).get("SpringButton", []):
        n = obj["label"]
        base = add(
            world,
            "body",
            name=n + "_base",
            pos=vec(obj["default_pos"]),
            quat=vec(obj["default_ori"]),
        )
        add(
            base,
            "geom",
            type="cylinder",
            size=".030 .010",
            pos="0 0 .010",
            rgba=".2 .22 .25 1",
        )
        cap = add(base, "body", name=n, pos="0 0 .035672", gravcomp="1")
        mass = float(obj["physics"]["mass"])
        add(
            cap,
            "joint",
            type="slide",
            axis="0 0 1",
            name=n,
            ref=str(HIGH),
            range=vec([LOW, HIGH]),
            stiffness=str(1500 * mass),
            springref=".006",
            damping=str(100 * mass),
            solreflimit=".003 1",
        )
        add(
            cap,
            "geom",
            type="cylinder",
            size=".022 .005",
            rgba=".08 .25 .92 1" if obj["category_idx"] == 3 else ".96 .08 .09 1",
            mass=str(mass),
        )
    for obj in layout.get("Geometry", {}).get("number_card", []):
        b = add(
            world,
            "body",
            name=obj["label"],
            pos=vec(obj["default_pos"]),
            quat=vec(obj["default_ori"]),
        )
        add(b, "geom", type="box", size=".05 .05 .0025", rgba=".95 .95 .90 1")
        for key, (x, y) in zip(
            "abcdefg",
            [(0, 2), (1, 1), (1, -1), (0, -2), (-1, -1), (-1, 1), (0, 0)],
            strict=True,
        ):
            if key in SEGMENTS[obj["category_idx"]]:
                add(
                    b,
                    "geom",
                    type="box",
                    pos=vec([-0.016 * x, -0.016 * y, 0.0028]),
                    size=".016 .003 .0003" if x == 0 else ".003 .016 .0003",
                    contype="0",
                    conaffinity="0",
                    rgba=".04 .05 .1 1",
                )


def init(e):
    e.pressed = set()
    e.stage = 0
    e.first_moved = None
    e.raised = set()
    if e.task == "swap_blocks":
        e.original = [e.targets[f"target{i}"]["relative_plane"] for i in range(2)]
        (e.empty,) = {"mat0", "mat1", "mat2"}.difference(e.original)
        e.expected = [0] * 3
    else:
        a, b = e.card_counts
        e.expected = [0] * a + [2] + [1] * b + [2]


def pads(e):
    def xy(n):
        return e.data.body(n).xpos[:2]

    result = []
    for j in range(2):
        n = f"target{j}"
        if e.data.body(n).xpos[2] - e.initial[n][2] > 0.03:
            e.raised.add(j)
        result.append(
            next(
                (
                    p
                    for p in ("mat0", "mat1", "mat2")
                    if np.linalg.norm(xy(n) - xy(p)) < 0.03
                ),
                None,
            )
        )
    return result


def valid_swap(e, positions):
    if e.stage == 0:
        if e.empty not in positions:
            return False
        e.first_moved = positions.index(e.empty)
    first = e.first_moved
    last = 1 - first
    mover = last if e.stage == 1 else first
    goal = e.original.copy()
    goal[first] = e.empty if e.stage < 2 else e.original[last]
    if e.stage > 0:
        goal[last] = e.original[first]
    return mover in e.raised and positions == goal


def update(e):
    if e.violation:
        return
    swap = e.task == "swap_blocks"
    if swap:
        positions = pads(e)
    for i in range(1 if swap else 3):
        ratio = (e.data.joint(f"button{i}").qpos[0] - LOW) / (HIGH - LOW)
        if i not in e.pressed and ratio < 0.5:
            if (
                e.pressed
                or e.stage >= len(e.expected)
                or i != e.expected[e.stage]
                or (swap and not valid_swap(e, positions))
            ):
                e.violation = True
                return
            e.pressed.add(i)
        if i in e.pressed and ratio > (0.90 if swap else 0.95):
            e.pressed.remove(i)
            e.stage += 1
            e.raised.clear()


def success(e):
    return (
        not e.violation
        and e.stage == len(e.expected)
        and e.home()
        and (e.task != "swap_blocks" or pads(e) == e.original[::-1])
    )
