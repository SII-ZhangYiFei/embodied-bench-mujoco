"""Rebuild the two task rooms from challenge JSON poses and simple local solids."""

import json
import math

from .behavior import CHALLENGE

SCENE = "house_double_floor_lower"
STEM = f"{SCENE}_task_picking_up_trash"
ROOMS = {"kitchen_0", "living_room_0"}

# Local full extents in metres. All dimensions are independent approximations.
SIZES = {
    "sofa": (1.15, 2.52, 0.82),
    "shelf": (0.36, 1.58, 2.24),
    "coffee_table": (1.4, 0.75, 0.41),
    "bottom_cabinet": (0.42, 1.8, 0.43),
    "wood_fireplace": (0.76, 1.39, 1.30),
    "countertop": (0.97, 1.57, 0.09),
    "wall_mounted_tv": (0.079, 1.42, 0.83),
    "breakfast_table": (0.86, 1.33, 0.76),
    "straight_chair": (0.48, 0.45, 0.95),
    "stairs": (0.90, 1.90, 2.35),
    "fridge": (0.78, 0.91, 1.91),
    "microwave": (0.46, 0.55, 0.32),
    "oven": (0.62, 0.63, 0.65),
    "burner": (0.51, 0.60, 0.071),
    "bar": (0.66, 2.11, 0.85),
    "drop_in_sink": (0.48, 0.67, 0.09),
    "dishwasher": (0.66, 0.62, 0.85),
    "top_cabinet": (0.37, 1.19, 0.83),
    "range_hood": (0.32, 0.77, 0.46),
    "door": (0.105, 1.28, 2.35),
    "fixed_window": (0.08, 1.52, 1.89),
}

ELEVATED = {
    "countertop",
    "wall_mounted_tv",
    "microwave",
    "oven",
    "burner",
    "drop_in_sink",
    "top_cabinet",
    "range_hood",
    "fixed_window",
}


def yaw(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _obstacles(template):
    registry = template["state"]["registry"]["object_registry"]
    for name, item in template["objects_info"]["init_info"].items():
        a = item["args"]
        kind = a["category"]
        if kind not in SIZES or not ROOMS.intersection(a["in_rooms"] or []):
            continue
        link = registry[name]["root_link"]
        x, y, z = link["pos"]
        size = SIZES[kind]
        if kind == "bar" and x > 7:
            size = (0.66, 1.23, 0.85)
        if kind == "fixed_window" and x > 7:
            size = (0.08, 1.09, 1.77)
        if kind not in ELEVATED:
            z = size[2] / 2
        yield {
            "name": name,
            "kind": kind,
            "pos": [x, y, z],
            "size": list(size),
            "yaw": yaw(link["ori"]),
        }
    # L-shaped footprint broken up around the two exterior doors and windows.
    for j, (x0, y0, x1, y1, z0, z1) in enumerate(
        [
            (0.79, -1.19, 3.148, -1.01, 0, 2.40),
            (3.148, -1.19, 4.668, -1.01, 0, 0.292),
            (3.148, -1.19, 4.668, -1.01, 2.182, 2.4),
            (4.668, -1.19, 8.63, -1.01, 0, 2.40),
            (8.45, -1.01, 8.63, 1.327, 0, 2.40),
            (8.45, 1.327, 8.63, 2.417, 0, 0.173),
            (8.45, 1.327, 8.63, 2.417, 1.943, 2.40),
            (8.45, 2.417, 8.63, 3.50, 0, 2.40),
            (8.35, 3.32, 8.45, 3.50, 0, 2.40),
            (6.432, 3.32, 7.069, 3.50, 0, 2.40),
            (6.432, 3.50, 6.612, 7.78, 0, 2.4),
            (5.34, 7.604, 6.432, 7.784, 0, 2.4),
            (1.02, 7.604, 4.06, 7.784, 0, 2.4),
            (1.02, 4.50, 1.2, 7.604, 0, 2.40),
            (1.02, 3.51, 1.42, 4.50, 0, 2.40),
            (0.79, -1.01, 1.0, 2.09, 0, 2.40),
            (6.05, 6.0, 6.432, 7.41, 1.391, 2.4),
        ]
    ):
        yield {
            "name": f"wall_{j}",
            "kind": "walls",
            "pos": [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
            "size": [x1 - x0, y1 - y0, z1 - z0],
            "yaw": 0.0,
        }


def layout(episode=0):
    """Read the upstream instance number. Only episode zero has a tested route."""
    if type(episode) is not int or episode < 0:
        raise ValueError("episode must be a non-negative integer")
    directory = CHALLENGE / "scenes" / SCENE / "json"
    template = json.loads((directory / f"{STEM}_0_0_template.json").read_text())
    state = json.loads(
        (
            directory
            / f"{STEM}_instances"
            / f"{STEM}_0_{episode}_template-tro_state.json"
        ).read_text()
    )
    robot = state["robot_poses"]["R1Pro"][0]
    cans = [state[f"can__of__soda.n.01_{j}"]["root_link"] for j in range(1, 4)]
    bin_link = state["ashcan.n.01_1"]["root_link"]
    return {
        "scene": SCENE,
        "episode": episode,
        "base": [*robot["position"][:2], yaw(robot["orientation"])],
        "cans": [[*c["pos"][:2], 0.0612] for c in cans],
        "bin": [*bin_link["pos"][:2], 0.2602],
        "can_yaws": [yaw(c["ori"]) for c in cans],
        "bin_yaw": yaw(bin_link["ori"]),
        "obstacles": list(_obstacles(template)),
    }


def collision_boxes(obstacle):
    """Split open furniture into structural parts in the same world frame."""
    kind = obstacle["kind"]
    d, w, h = obstacle["size"]
    ox, oy, oz = obstacle["pos"]
    angle = obstacle["yaw"]
    c, s = math.cos(angle), math.sin(angle)
    parts = []

    def part(x, y, z, dx, dy, dz):
        parts.append(
            {
                "name": f"{obstacle['name']}_{len(parts)}",
                "kind": kind,
                "pos": [ox + c * x - s * y, oy + s * x + c * y, oz - h / 2 + z],
                "size": [dx, dy, dz],
                "yaw": angle,
            }
        )

    if kind in {"breakfast_table", "coffee_table", "straight_chair"}:
        chair = kind == "straight_chair"
        top = h / 2 if chair else h
        for side in (-1, 1):
            for end in (-1, 1):
                part(
                    side * d * 0.39,
                    end * w * 0.4,
                    (top - 0.068) / 2,
                    0.044,
                    0.044,
                    top - 0.068,
                )
        part(0, 0, top - 0.034, d, w, 0.068)
        if chair:
            part(-0.392 * d, 0, h * 0.75, 0.111, 0.95 * w, h * 0.5)
        else:
            part(0, 0, top - 0.089, d - 0.063, w - 0.063, 0.042)
            if kind == "coffee_table":
                part(0, 0, 0.15, 0.97 * d, 0.98 * w, 0.043)
    elif kind == "sofa":
        for side in (-1, 1):
            for end in (-1, 1):
                part(side * d * 0.38, end * w * 0.43, 0.06, 0.08, 0.08, 0.12)
            part(0, side * (w / 2 - 0.08), h * 0.44, d, 0.16, h * 0.68)
        part(0, 0, h * 0.305, d, w - 0.32, h * 0.44)
        part(-d * 0.37, 0, h * 0.7625, d * 0.26, w - 0.32, h * 0.475)
    elif kind == "stairs":
        for j in range(11):
            high = h * (j + 1) / 11
            part(0, (j + 0.5) * w / 11 - w / 2, high / 2, d, w / 11, high)
    else:
        return [obstacle]
    return parts
