"""Local conversion of pinned RoboDojo USDZ visual meshes. Never package asset data."""

import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from emb.assets import layout_count

from .assets import ROOT, fetch, layout


def folder(group, o):
    return ROOT / "Object/RoboDojo" / group / o["category"] / f"{o['category_idx']:05d}"


@lru_cache(maxsize=512)
def dimensions(path):
    return np.array(
        json.loads((path / "metadata.json").read_text())["geometry"]["aligned_bbox"][
            "extents"
        ]
    )


def convert(path, *, compact=False):
    from pxr import Usd, UsdGeom

    dst = path / ("compact.obj" if compact else "visual.obj")
    if dst.exists():
        return
    stage = Usd.Stage.Open(str(path / "object.usdz"))
    xform = UsdGeom.XformCache()
    points = []
    faces = []
    count = 0
    meshes = [x for x in stage.Traverse() if x.IsA(UsdGeom.Mesh)]
    visuals = [
        x
        for x in meshes
        if "visual" in str(x.GetPath()).split("/") or str(x.GetPath()) == "/Key/mesh"
    ]
    if not visuals:
        visuals = [x for x in meshes if "collision" not in str(x.GetPath()).lower()]
    if not visuals:
        raise ValueError(f"Missing visual mesh for {path.name}")
    for prim in visuals:
        mesh = UsdGeom.Mesh(prim)
        matrix = np.array(xform.GetLocalToWorldTransform(prim))
        v = np.array(mesh.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
        points.append(v * UsdGeom.GetStageMetersPerUnit(stage))
        sizes = np.array(mesh.GetFaceVertexCountsAttr().Get())
        ids = np.array(mesh.GetFaceVertexIndicesAttr().Get()) + count
        start = np.cumsum(sizes) - sizes
        for n in range(1, int(sizes.max()) - 1):
            idx = start[sizes > n + 1]
            faces.append(np.column_stack((ids[idx], ids[idx + n], ids[idx + n + 1])))
        count += len(v)
    v = np.concatenate(points)
    expected = dimensions(path)
    if path.parent.name == "test_tube" and path.name == "00002":
        # Verified USDZ and released JSON disagree; collision is also centred in USD.
        expected = [0.03507, 0.117, 0.03507]
    if path.parent.name == "shovel" and path.name == "00002":
        expected = expected[[0, 2, 1]] * 0.7
    if path.parent.name == "watch" and path.name in ("00000", "00001"):
        expected = expected[[0, 2, 1] if path.name == "00000" else [2, 0, 1]]
    if path.parent.name == "wrench" and path.name == "00001":
        expected = expected[[0, 2, 1]]
    if path.parent.name == "charger" and path.name == "00000":
        expected = expected * 0.9
    if path.parent.name == "electric_toothbrush" and path.name == "00003":
        expected[1] = 0.022
    if path.parent.name == "corkscrew":
        # Layout z=0.77306 and USD agree on a 16 mm thickness, not metadata z=71 mm.
        expected = expected[[0, 2, 1]]
    np.testing.assert_allclose(np.ptp(v, axis=0), expected, atol=0.001)
    if compact or path.parent.name == "matryoshka_dolls":
        # Cluster fine decorative detail at about 1 mm for CPU rasterization.
        v = np.round(v / 0.001) * 0.001
    vertices, inv = np.unique(v, axis=0, return_inverse=True)
    triangles = inv.ravel()[np.concatenate(faces)]
    if compact or path.parent.name == "matryoshka_dolls":
        triangles = triangles[
            np.all(np.diff(np.sort(triangles, axis=1), axis=1) > 0, axis=1)
        ]
    with tempfile.NamedTemporaryFile(dir=path, mode="w", delete=False) as tmp:
        np.savetxt(tmp, vertices, fmt="v %.9g %.9g %.9g")
        np.savetxt(tmp, triangles + 1, fmt="f %d %d %d")
    Path(tmp.name).replace(dst)


def prepare(tasks, count):
    paths = set()
    for name in tasks:
        for i in range(min(count, layout_count(name))):
            scene = json.loads(layout(name, i).read_text())
            for clothes in scene.get("Garment", {}).values():
                for o in clothes:
                    for f in ("metadata.json", "object.usdz"):
                        fetch(folder("Garment", o) / f)
            for group in ("Rigid", "Geometry"):
                for key, objects in scene.get(group, {}).items():
                    if key in ("camera_stand", "cube_cushion"):
                        continue
                    if key == "photo":
                        for obj in objects:
                            fetch(folder(group, obj) / "resource/img/photo.png")
                        continue
                    if name not in (
                        "pour_by_language",
                        "pour_liquid_into_cup",
                        "pour_liquid_into_cup_random",
                        "imitate_sorting_sequence",
                        "make_kong",
                        "play_tic_tac_toe",
                        "match_and_pick_from_conveyor",
                        "pick_from_conveyor_by_image",
                        "fasten_screws",
                        "store_laptop_and_headphones",
                        "store_laptop_and_headphones_random",
                        "make_toast",
                        "make_toast_random",
                        "organize_table",
                        "fill_egg_holder",
                        "pack_objects_into_box",
                        "pack_objects_into_box_random",
                        "store_tools_in_toolbox",
                        "play_Xylophone",
                        "plug_in_charger",
                        "hang_mugs",
                        "hang_mugs_random",
                        "sweep_blocks",
                        "sweep_blocks_random",
                        "build_tower",
                        "general_pickup",
                        "classify_objects",
                        "classify_objects_by_language",
                    ) and key not in (
                        "plus",
                        "minus",
                        "multiplication",
                        "division",
                        "equal",
                        "stack_base",
                        "stackingblocks",
                        "matryoshka_dolls",
                        "key",
                        "test_tube",
                        "key_slot",
                        "test_tube_slot",
                        "coin",
                        "vertical_coin_stand",
                        "piggy_bank",
                        "pen",
                        "oil_pen",
                        "pen_holder",
                        "cup",
                        "sphere",
                        "vase",
                        "number",
                        "bowl",
                        "bottle",
                        "triangular_prism",
                        "dustbin",
                    ):
                        continue
                    for obj in objects:
                        if obj.get("type") != "cluttered":
                            paths.add(folder(group, obj))
    with ThreadPoolExecutor(5) as pool:
        list(
            pool.map(
                fetch,
                [
                    p / f
                    for p in sorted(paths)
                    for f in ("metadata.json", "object.usdz")
                ],
            )
        )
    for path in sorted(paths):
        convert(path)


def asset_geometry(root, body, obj, mass=None):
    """Use a collision proxy for containers so that the interior remains open."""
    from xml.etree.ElementTree import SubElement as add

    from .x5 import vec

    path = folder("Rigid" if mass else "Geometry", obj)
    k = obj["category"]
    key = k + str(obj["category_idx"])
    assets = root.find("asset")
    scale = np.asarray(obj["scale"])
    visual = path / "visual.obj"
    if (
        obj.get("label", "").startswith(("cat", "object", "other", "target"))
        or k
        in (
            "factory_nut",
            "factory_bolt",
            "headset",
            "headset_stand",
            "laptop_stand",
            "vertical_laptop_storage_rack",
            "mug",
            "bread",
            "bread_shelf",
            "drawer",
            "monitor",
            "mousemat",
            "frame",
            "mouse",
            "garage",
            "keyboard",
            "alarm",
            "egg_basket",
            "box",
            "shoe",
            "electric_toothbrush",
            "car",
            "egg",
            "toolbox",
            "xylophone",
            "hammer",
            "wrench",
            "tape_measure",
            "pliers",
            "mallet_stand",
            "cup_holder",
            "broom",
            "broom_shovel",
            "earbuds",
            "paper_ball",
            "brick",
        )
    ) and visual.stat().st_size > 5_000_000:
        convert(path, compact=True)
        visual = path / "compact.obj"
    if assets.find(f'mesh[@name="{key}"]') is None:
        add(
            assets,
            "mesh",
            name=key,
            file=str(visual),
            scale=vec(scale),
            inertia="convex",
        )
    x, y, z = dimensions(path) * scale / 2
    colors = {
        "number": ".95 .6 .16",
        "bottle": ".24 .69 .77",
        "bowl": ".8 .93 .99",
        "dustbin": ".35 .4 .45",
        "triangular_prism": ".9 .65 .3",
    }
    props = {
        "type": "mesh",
        "mesh": key,
        "rgba": colors.get(k, ".22 .58 .74" if mass else ".87 .48 .24") + " 1",
    }
    if k in ("plus", "minus", "multiplication", "division", "equal"):
        symbol(body, k)
    if k in ("factory_nut", "factory_bolt"):
        props["rgba"] = [
            ".96 .17 .12 1",
            ".13 .35 .85 1",
            ".14 .74 .26 1",
            ".9 .72 .1 1",
            ".67 .11 .8 1",
        ][obj["category_idx"]]
    if k == "stackingblocks":
        props["rgba"] = [
            ".92 .2 .1 1",
            ".98 .73 .11 1",
            ".08 .55 .31 1",
            ".1 .3 .95 1",
        ][obj["category_idx"]]
    if k == "matryoshka_dolls":
        props["rgba"] = [
            ".75 .15 .1 1",
            ".08 .32 .75 1",
            ".84 .54 .15 1",
            ".15 .57 .32 1",
            ".55 .17 .61 1",
        ][obj["category_idx"] // 5]
    if k == "basket":
        props["rgba"] = [".81 .32 .19 1", ".18 .48 .30 1", ".19 .41 .8 1"][
            obj["category_idx"] % 3
        ]
    if obj.get("label", "").startswith(
        ("cat", "target", "object", "other")
    ) and k not in (
        "egg",
        "triangular_prism",
        "t",
    ):
        add(body, "geom", mass=str(mass), **props)
        return
    if k in ("chessman", "mahjong", "checkerboard"):
        if k == "chessman":
            props["rgba"] = (
                ".94 .3 .2 1" if obj["category_idx"] == 0 else ".18 .24 .8 1"
            )
        if k == "mahjong":
            import colorsys

            props["rgba"] = vec(
                [*colorsys.hsv_to_rgb(obj["category_idx"] / 42, 0.64, 0.92), 1]
            )
        add(body, "geom", mass="0", contype="0", conaffinity="0", **props)
        if k == "chessman":
            dims = {"type": "cylinder", "size": ".025 .005", "pos": "0 0 .005"}
        elif k == "checkerboard":
            dims = {"type": "box", "size": ".1117 .1117 .008", "pos": "0 0 .008"}
        else:
            dims = {"type": "box", "size": ".0224 .03235 .0164"}
        add(
            body,
            "geom",
            mass=str(mass or 0),
            rgba="0 0 0 0",
            priority="1",
            solref=".004 1",
            **dims,
        )
        if k == "checkerboard":
            for s in [-0.037, 0.037]:
                for a in (0, 1):
                    add(
                        body,
                        "geom",
                        type="box",
                        pos=vec([s * a, s * (1 - a), 0.0162]),
                        size=vec([0.001 if a else 0.11, 0.11 if a else 0.001, 0.0002]),
                        rgba=".08 .08 .08 1",
                        contype="0",
                        conaffinity="0",
                    )
        return
    if obj.get("label", "") in {
        f"{prefix}{i}" for prefix in ("t", "aim") for i in range(5)
    }:
        add(body, "geom", mass=str(mass), **props)
        return
    if k in ("wine_bottle", "wuliangye", "wine_bowl", "goblet") or (
        k == "mug" and obj["label"] == "cup"
    ):
        from .pour import vessel

        vessel(body, obj, props, mass)
        return
    if k == "basket_grasp":
        from .belt import basket

        add(body, "geom", mass="0", contype="0", conaffinity="0", **props)
        basket(body, mass)
        return
    if k in {
        "broom",
        "hammer",
        "pliers",
        "wrench",
        "tape_measure",
        "mallet_stand",
        "shoe",
        "car",
        "electric_toothbrush",
        "bread",
        "mouse",
        "garage",
        "keyboard",
        "alarm",
        "small_cube",
        "earbuds",
        "brick",
        "paper_ball",
        "number",
        "pen",
        "oil_pen",
        "matryoshka_dolls",
        "plus",
        "minus",
        "division",
        "multiplication",
        "equal",
        "block",
    }:
        add(body, "geom", mass=str(mass), **props)
        return
    add(body, "geom", mass="0", contype="0", conaffinity="0", **props)

    def collision(kind, size, pos, weight, **extra):
        add(
            body,
            "geom",
            type=kind,
            rgba="0 0 0 0",
            size=vec(size),
            pos=vec(pos),
            mass=str(weight),
            **extra,
        )

    if k in (
        "factory_nut",
        "factory_bolt",
        "headset",
        "headset_stand",
        "laptop_stand",
        "vertical_laptop_storage_rack",
    ):
        from .devices import hull

        hull(collision, k, mass, path)
    elif k in {
        "key",
        "test_tube",
        "key_slot",
        "test_tube_slot",
        "coin",
        "vertical_coin_stand",
        "piggy_bank",
    }:
        insertion_shape(k, collision, mass)
    elif k == "bread_shelf":
        collision("box", [x, y, 0.004], [0, 0, 0.031], 0)
        for s in (-1, 1):
            collision("box", [0.005, y, 0.035], [s * (x - 0.005), 0, -0.003], 0)
    elif k == "drawer":
        collision("box", [x, y, z], [0.0536, -0.0117, z], 0)
    elif k == "monitor":
        collision("box", [x, 0.014, z * 0.71], [0, 0.022, z * 0.29], 0)
        collision("box", [0.09, 0.06, 0.006], [0, 0, -z + 0.006], 0)
    elif k == "mousemat":
        collision("box", [x, y, z], [0, 0, 0], 0)
    elif k == "frame":
        return
    elif k == "egg":
        collision("ellipsoid", [x, y, z], [0, 0, 0], mass)
    elif k == "egg_basket":
        for i in range(16):
            a = i * np.pi / 8
            collision(
                "box",
                [0.003, 0.021, z],
                [0.103 * np.cos(a), 0.103 * np.sin(a), 0],
                0,
                quat=vec([np.cos(a / 2), 0, 0, np.sin(a / 2)]),
            )
    elif k == "box":
        collision("box", [0.085, 0.1, 0.002], [0, 0, 0.002], mass * 0.4)
        for s in (-1, 1):
            collision("box", [0.002, 0.1, 0.069], [s * 0.083, 0, 0.071], mass * 0.15)
            collision("box", [0.081, 0.002, 0.069], [0, s * 0.098, 0.071], mass * 0.15)
    elif k == "toolbox":
        collision("box", [x, y, 0.003], [0, 0, -z + 0.003], 0)
        for sign in (-1, 1):
            collision("box", [x, 0.002, z], [0, sign * (y - 0.002), 0], 0)
            collision("box", [0.002, y, z], [sign * (x - 0.002), 0, 0], 0)
    elif k == "mallet":
        collision("sphere", [0.0127], [0, 0, 0], 0.7 * mass, name="striker")
        collision("capsule", [0.004, 0.091], [0, 0.105, 0], 0.3 * mass, quat="1 1 0 0")
    elif k == "xylophone":
        collision("box", [0.21, 0.057, 0.006], [0, -0.013, 0.006], 0)
        for i in range(8):
            corners = np.array(functional(path, "passive", f"bbox_{i}"))[:, :3]
            size = (corners.max(0) - corners.min(0)) / 2
            center = corners.mean(0)
            if size[2] == 0:
                # Last two marker planes supply no thickness. Use the first six bars.
                size[2] = 0.0025
                center[2] += 0.0025
            collision("box", size, center, 0, name=f"bar{i}")
    elif k == "charger":
        collision("box", [0.021, 0.024, 0.0135], [0, 0.024, 0], mass * 0.9)
        for sign in (-1, 1):
            collision(
                "box",
                [0.0008, 0.00759, 0.00313],
                [sign * 0.0055, -0.00759, 0],
                mass * 0.05,
            )
    elif k == "socket":
        # An open two-pin channel through each of three socket groups.
        collision("box", [x, y, 0.0015], [0, 0, 0.0023], 0.4 * mass)
        for sign in (-1, 1):
            collision(
                "box",
                [x, (y - 0.005) / 2, 0.0088],
                [0, sign * (y + 0.005) / 2, 0.0126],
                0.12 * mass,
            )
        a = -x
        for i, b in enumerate([-0.043, -0.008, 0.027, x]):
            collision(
                "box",
                [(b - a) / 2, 0.005, 0.0088],
                [(b + a) / 2, 0, 0.0126],
                0.09 * mass,
            )
            a = b + 0.016
    elif k == "cup_holder":
        collision("cylinder", [0.085, 0.006], [0, 0, -z + 0.006], 0)
        collision("cylinder", [0.011, z], [0, 0, 0], 0)
        for frame in functional(path, "passive", "handle_support_point"):
            p = np.array(frame[:3])
            axis = rotation(frame[3:])[:, 0]
            add(
                body,
                "geom",
                type="capsule",
                size=".005",
                fromto=vec(np.r_[p - 0.05 * axis, p + 0.031 * axis]),
                mass="0",
                rgba="0 0 0 0",
            )
    elif k == "mug":
        # Keep the handle loop open. The solid cup body is not a liquid vessel.
        cx = -x + y
        collision("cylinder", [y, z], [cx, 0, 0], mass * 0.86)
        edge = cx + y - 0.003
        for sign in (-1, 1):
            collision(
                "box",
                [(x - edge) / 2, 0.004, 0.003],
                [0.5 * (x + edge), 0, sign * 0.56 * z],
                mass * 0.04,
            )
        collision("box", [0.003, 0.004, 0.56 * z], [x - 0.003, 0, 0], mass * 0.06)
    elif k == "broom_shovel":
        # Front is the open edge at negative y, handle extends toward +y.
        collision("box", [0.091, 0.086, 0.001], [0, -0.053, -0.023], mass * 0.40)
        for sign in (-1, 1):
            collision(
                "box",
                [0.002, 0.084, 0.021],
                [sign * 0.089, -0.052, -0.001],
                mass * 0.12,
            )
        collision("box", [0.087, 0.002, 0.021], [0, 0.031, -0.001], mass * 0.12)
        collision("box", [0.015, 0.054, 0.009], [0, 0.086, 0.01], mass * 0.24)
    elif k == "basket":
        collision("box", [x, y, 0.002], [0, 0, -z + 0.002], 0)
        for sign in (-1, 1):
            collision("box", [x, 0.002, z], [0, sign * (y - 0.002), 0], 0)
            collision("box", [0.002, y, z], [sign * (x - 0.002), 0, 0], 0)
    elif k == "stack_base":
        collision("box", [x, y, 0.0051], [0.0011, 0, 0.0051], 0)
        for cx, height in poles():
            collision("cylinder", [0.0049, height / 2], [cx, 0, height / 2], 0)
    elif k == "stackingblocks":
        # Ring of convex wedges. A single convex hull seals the central hole.
        idx = obj["category_idx"]
        hole = [0.00523, 0.00555, 0.00555, 0.00544][idx]
        center = z if idx == 0 else 0.0
        parts = 24
        segments = []
        for i in range(parts):
            pts = []
            for j in (i, i + 1):
                a = j * 2 * np.pi / parts
                dx, dy = np.cos(a), np.sin(a)
                outer = (
                    min(x / max(abs(dx), 1e-8), y / max(abs(dy), 1e-8))
                    if idx in (1, 2)
                    else min(x, y)
                )
                pts.extend(
                    [
                        [dx * r, dy * r, center + h]
                        for r in (hole, outer)
                        for h in (-z, z)
                    ]
                )
            v = np.array(pts)
            area = abs(np.linalg.det(v[[2, 6], :2])) - abs(np.linalg.det(v[[0, 4], :2]))
            segments.append((v, area))
        total = sum(a for _, a in segments)
        for i, (v, area) in enumerate(segments):
            part = key + f"_wedge_{i}"
            if assets.find(f'mesh[@name="{part}"]') is None:
                add(assets, "mesh", name=part, vertex=vec(v.ravel()), inertia="convex")
            add(
                body,
                "geom",
                type="mesh",
                mesh=part,
                mass=str(mass * area / total),
                rgba="0 0 0 0",
            )
    elif k == "sphere":
        collision("sphere", [x], [0, 0, 0], mass)
    elif k == "triangular_prism":
        collision("box", [x, y, z], [0, 0, 0], mass)
    elif k == "bottle":
        collision("cylinder", [min(x, y), 0.8 * z], [0, 0, -0.2 * z], 0.9 * mass)
        collision("cylinder", [0.52 * min(x, y), 0.2 * z], [0, 0, 0.8 * z], 0.1 * mass)
    else:
        r = min(x, y)
        total = mass or 0
        thickness = 0.004 if mass else 0.012
        inner = 0.61 * r if mass else 0.88 * r
        center = 0
        if k == "vase":
            thickness = 0.004
            inner = r - thickness
        if k in {"pen_holder", "cup"}:
            inner = r - thickness
            if k == "pen_holder":
                center = z
        collision(
            "cylinder",
            [inner, thickness / 2],
            [0, 0, center - z + thickness / 2],
            total * 0.3,
        )
        tilt = np.arctan2(r - inner - thickness, 2 * z - thickness)
        for i in range(16):
            a = i * np.pi / 8
            q = [
                np.cos(a / 2) * np.cos(tilt / 2),
                -np.sin(a / 2) * np.sin(tilt / 2),
                np.cos(a / 2) * np.sin(tilt / 2),
                np.sin(a / 2) * np.cos(tilt / 2),
            ]
            dist = (r + inner - thickness) / 2
            collision(
                "box",
                [thickness / 2, r * 0.20, (z - thickness / 2) / np.cos(tilt)],
                [dist * np.cos(a), dist * np.sin(a), center],
                total * 0.7 / 16,
                quat=vec(q),
            )


def cutout(collision, outer, opening, z, h, offset=(0, 0), angle=0.0):
    from .x5 import vec

    """Four frame pieces around an open, oriented rectangular slot."""
    x, y = outer
    w, d = opening
    for sign in (-1, 1):
        for u, v, dx, dy in [
            (sign * (x + w) / 2, 0, (x - w) / 2, y),
            (0, sign * (y + d) / 2, w, (y - d) / 2),
        ]:
            c, s = np.cos(angle), np.sin(angle)
            collision(
                "box",
                [dx, dy, h],
                [u * c - v * s + offset[0], u * s + v * c + offset[1], z],
                0,
                euler=vec([0, 0, angle]),
            )


def insertion_shape(k, collision, mass):
    if k == "key":
        collision("box", [0.00245, 0.0024, 0.0215], [0, 0, -0.031], mass * 0.35)
        collision("box", [0.0097, 0.00474, 0.00933], [0, 0, 0], mass * 0.65)
    elif k == "key_slot":
        cutout(
            collision,
            (0.036, 0.036),
            (0.0045, 0.0037),
            0.0275,
            0.0275,
            angle=-np.pi / 3,
        )
    elif k == "test_tube_slot":
        for x in np.arange(-2, 3) * 0.036:
            for y in [-0.018, 0.018]:
                cutout(
                    collision, (0.018, 0.018), (0.0157, 0.0157), 0.026, 0.004, (x, y)
                )
        for x in [-0.096, 0.096]:
            collision("box", [0.006, 0.048, 0.03], [x, 0, 0], 0)
        collision("box", [0.09, 0.048, 0.002], [0, 0, -0.028], 0)
    elif k == "test_tube":
        collision(
            "cylinder", [0.0145, 0.052], [0, -0.0065, 0], mass * 0.85, quat="1 1 0 0"
        )
        collision(
            "cylinder", [0.0175, 0.0065], [0, 0.052, 0], mass * 0.15, quat="1 1 0 0"
        )
    elif k == "coin":
        collision("cylinder", [0.01425, 0.00095], [0, 0, 0], mass)
    elif k == "vertical_coin_stand":
        for y in [-0.0038, 0.0038]:
            collision("box", [0.016, 0.002, 0.0085], [0, y, 0], 0)
    elif k == "piggy_bank":
        cutout(
            collision, (0.063, 0.082), (0.018, 0.0035), 0.109, 0.003, offset=(0, -0.004)
        )
        cutout(
            collision, (0.063, 0.082), (0.059, 0.078), 0.057, 0.049, offset=(0, -0.004)
        )
        collision("box", [0.063, 0.082, 0.004], [0, -0.004, 0.004], 0)
    else:
        raise KeyError(k)


@lru_cache(maxsize=1)
def poles():
    base = ROOT / "Object/RoboDojo/Geometry/stack_base/00000/metadata.json"
    source = json.loads(base.read_text())["passive"]["support"]
    return [
        (s["center"][0][0], s["center"][0][2])
        for s in (source[f"pole/{j}"] for j in range(4))
    ]


def symbol(body, op):
    """Untextured USDZ discs need a readable mark. Decorative strokes have zero mass."""
    from xml.etree.ElementTree import SubElement as add

    props = {"mass": "0", "contype": "0", "conaffinity": "0", "rgba": ".98 .98 .96 1"}
    angles = {
        "plus": [0, np.pi / 2],
        "minus": [0],
        "multiplication": [np.pi / 4, -np.pi / 4],
        "division": [0],
        "equal": [0, 0],
    }
    for i, a in enumerate(angles[op]):
        y = (2 * i - 1) * 0.006 if op == "equal" else 0
        add(
            body,
            "geom",
            type="box",
            size=".017 .0025 .00025",
            pos=f"0 {y} .0043",
            quat=f"{np.cos(a / 2)} 0 0 {np.sin(a / 2)}",
            **props,
        )
    if op == "division":
        for y in (-0.011, 0.011):
            add(
                body,
                "geom",
                type="cylinder",
                size=".003 .00025",
                pos=f"0 {y} .0043",
                **props,
            )


@lru_cache(maxsize=128)
def functional(path, kind, tag):
    return json.loads((path / "metadata.json").read_text())[kind]["functional"][tag][
        "frame"
    ]


def rotation(quat):
    import mujoco as mj

    r = np.zeros(9)
    q = np.asarray(quat, dtype=float)
    mj.mju_quat2Mat(r, q / np.linalg.norm(q))
    return r.reshape(3, 3)
