"""Blender worker for house_double_floor_lower. All prop positions come from the layout."""

import importlib.util
import json
import sys
from functools import cache
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

spec = importlib.util.spec_from_file_location(
    "props", Path(__file__).with_name("_trash_cycles.py")
)
props = importlib.util.module_from_spec(spec)
spec.loader.exec_module(props)
studio = props.studio
paint = props.paint


@cache
def material(name):
    if name.startswith(("wood", "fabric")):
        mode, code = name.split()
        return studio.surface(tuple(c / 255 for c in bytes.fromhex(code)) + (1,), mode)
    if name == "metal":
        return paint("aec0c8", 0.78, 0.29)
    if name == "glass":
        return paint("1d2630", 0.43, 0.19)
    if name == "brass":
        return paint("cca564", 0.75, 0.35)
    if name == "sky":
        mat = paint("dbf6ff")
        shader = mat.node_tree.nodes["Principled BSDF"]
        shader.inputs["Emission Color"].default_value = (0.73, 0.9, 1, 1)
        shader.inputs["Emission Strength"].default_value = 1.85
        return mat
    return paint(name)


def box(at, size, color, r=0, parent=None):
    x, y, z = [s / 2 for s in size]
    if min(x, y, z) <= 0:
        raise ValueError((size, color))
    obj = studio.object_mesh(
        "Panel",
        [
            (a * x, b * y, c * z)
            for c in (-1, 1)
            for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        ],
        [
            (3, 2, 1, 0),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ],
    )
    obj.location = at
    obj.parent = parent
    obj.data.materials.append(material(color))
    if r:
        mod = obj.modifiers.new("Edge", "BEVEL")
        mod.width = min(r, x * 0.94, y * 0.94, z * 0.94)
        mod.segments = 5 if r > 0.025 else 2
        mod.harden_normals = True
        obj.modifiers.new("Weighted", "WEIGHTED_NORMAL")
    return obj


def prop(item):
    kind = item["kind"]
    d, w, h = item["size"]
    x, y, z = item["pos"]
    group = bpy.data.objects.new(kind, None)
    bpy.context.scene.collection.objects.link(group)
    group.location = (x, y, z - h / 2)
    group.rotation_euler.z = item["yaw"]

    # Local front is +x. All dimensions are metres.
    def piece(x, y, z, sx, sy, sz, mat, r=0.004):
        return box((x, y, z), (sx, sy, sz), mat, r, group)

    oak = "wood b48355"
    dark = "wood 714b38"
    porcelain = "f4f0e6"
    black = "30343a"
    if kind in {"wall", "walls"}:
        piece(0, 0, h / 2, d, w, h, "deded5", 0.001)
        if z - h / 2 < 0.05:
            piece(0, 0, 0.050, d + 0.027, w + 0.027, 0.1, porcelain)
    elif kind == "sofa":
        for i in (-1, 1):
            for j in (-1, 1):
                piece(i * d * 0.38, j * w * 0.43, 0.06, 0.08, 0.08, 0.12, dark)
            piece(
                0,
                i * (w / 2 - 0.08),
                h * 0.44,
                d,
                0.16,
                h * 0.68,
                "fabric 577877",
                0.06,
            )
        piece(0, 0, h * 0.22, d * 0.97, w * 0.94, h * 0.27, "fabric 577877", 0.05)
        span = (w - 0.32) / 3
        for i in (-1, 0, 1):
            piece(
                d * 0.12,
                i * span,
                h * 0.42,
                d * 0.76,
                span - 0.01,
                h * 0.21,
                "fabric 74958e",
                0.066,
            )
            piece(
                -d * 0.37,
                i * span,
                h * 0.66,
                d * 0.26,
                span - 0.009,
                h * 0.66,
                "fabric 648984",
                0.076,
            ).rotation_euler.y = -0.10
            if i:
                p = piece(
                    -0.11,
                    i * span * 1.08,
                    h * 0.7,
                    0.15,
                    0.39,
                    0.38,
                    "fabric e6b371" if i < 0 else "fabric e5dac3",
                    0.07,
                )
                p.rotation_euler = (0.16 * i, -0.25, 0.2 * i)
    elif kind in {"coffee_table", "breakfast_table", "straight_chair"}:
        chair = kind == "straight_chair"
        top = h * 0.5 if chair else h
        for a in (-1, 1):
            for b in (-1, 1):
                piece(d * 0.39 * a, w * 0.4 * b, top / 2, 0.044, 0.044, top, dark)
        piece(0, 0, top - 0.034, d, w, 0.068, "fabric b48b62" if chair else oak, 0.024)
        if chair:
            piece(-d * 0.41, 0, 0.74 * h, 0.066, w * 0.95, h * 0.51, dark, 0.027)
            piece(
                -d * 0.32,
                0,
                0.77 * h,
                0.052,
                w * 0.87,
                h * 0.41,
                "fabric b48b62",
                0.025,
            )
        else:
            piece(0, 0, top - 0.080, d - 0.063, w - 0.063, 0.06, dark)
            if kind == "coffee_table":
                piece(0, 0, 0.15, d * 0.97, w * 0.98, 0.043, oak)
                for j, c in enumerate(("a15535", "ffe4ae", "30536c")):
                    piece(
                        0, 0.07, h + 0.022 + j * 0.041, 0.29, 0.21, 0.042, c
                    ).rotation_euler.z = 0.2 * j
    elif kind == "stairs":
        n = 11
        for j in range(n):
            yy = (j + 0.5) * w / n - w / 2
            high = h * (j + 1) / n
            piece(0, yy, high / 2, d, w / n, high, "eee5d6")
            piece(0, yy, high, d, w / n, 0.026, oak)
    elif kind == "shelf":
        piece(-d * 0.48, 0, h / 2, d * 0.04, w, h, dark)
        for s in (-1, 1):
            piece(0, s * (w / 2 - 0.018), h / 2, d, 0.036, h, oak)
        for j in range(7):
            z = 0.032 + (h - 0.06) * j / 6
            piece(0, 0, z, d, w, 0.044, oak)
            if j == 6:
                break
            for l in range(min(10, int(w / 0.047) - 1)):
                a = 0.19 + ((l * j) % 5) * 0.017
                b = (0.07 - w / 2 + l * 0.047) * (-1 if j % 2 else 1)
                piece(
                    0,
                    b,
                    z + 0.022 + a / 2,
                    0.18,
                    0.044,
                    a,
                    ["b6834e", "ededce", "31565c", "69817e", "985d41"][(l + 2 * j) % 5],
                )
    elif kind in {"top_cabinet", "bottom_cabinet", "bar"}:
        mat = (
            "dde1d5" if kind == "top_cabinet" else ("52716c" if kind == "bar" else oak)
        )
        piece(-0.018, 0, h / 2, d - 0.036, w, h, "464848")
        piece(0, 0, h - 0.018, d, w, 0.036, porcelain)
        n = max(1, round(w / 0.52))
        for i in range(n):
            yy = (i + 0.5) * w / n - w / 2
            piece(d / 2 - 0.036, yy, h / 2, 0.023, w / n - 0.009, h - 0.078, mat, 0.005)
            piece(
                d / 2 - 0.012,
                yy,
                h * (0.18 if kind == "top_cabinet" else 0.76),
                0.024,
                0.128,
                0.016,
                "brass",
            )
    elif kind in {"dishwasher", "microwave", "oven", "fridge"}:
        piece(-0.03, 0, h / 2, d - 0.06, w, h, black)
        if kind == "fridge":
            for a, b in [(0, 0.32), (0.32, 1)]:
                piece(
                    d / 2 - 0.044,
                    0,
                    h * (a + b) / 2,
                    0.04,
                    w - 0.004,
                    h * (b - a) - 0.009,
                    "metal",
                    0.015,
                )
                piece(
                    d / 2 - 0.011,
                    -0.43 * w,
                    h * (a + b) / 2,
                    0.022,
                    0.032,
                    h * (b - a) * 0.62,
                    black,
                )
        else:
            piece(d / 2 - 0.048, 0, h / 2, 0.06, w, h, "metal", 0.01)
            piece(
                d / 2 - 0.015,
                0,
                h * 0.44,
                0.006,
                w * 0.87,
                h * 0.68,
                "metal" if kind == "dishwasher" else "glass",
            )
            piece(d / 2 - 0.007, 0, h * 0.74, 0.018, w * 0.83, 0.022, black)
            piece(d / 2 - 0.014, 0, h * 0.89, 0.012, w * 0.29, h * 0.071, "glass")
    elif kind in {"wall_mounted_tv", "wood_fireplace"}:
        tv = kind == "wall_mounted_tv"
        piece(-0.008, 0, h / 2, d - 0.016, w, h, black if tv else "988776")
        piece(
            d / 2 - 0.008,
            0,
            h / 2,
            0.016,
            w * (0.97 if tv else 0.8),
            h * (0.96 if tv else 0.74),
            "glass",
        )
        if not tv:
            for i in range(3):
                piece(
                    d / 2,
                    0.03 * i,
                    h * (0.25 + i * 0.07),
                    0.022,
                    w * (0.57 - i * 0.09),
                    0.05,
                    dark,
                )
    elif kind in {"door", "fixed_window"}:
        # A daylight panel on both sides so it stays visible against wall proxies.
        piece(0, 0, h / 2, d, w, h, "sky")
        for i in (-1, 1):
            piece(0, i * (w / 2 - 0.033), h / 2, d + 0.05, 0.066, h, "465158")
            piece(0, 0, h / 2 + i * (h / 2 - 0.036), d + 0.05, w, 0.072, "465158")
        piece(0, 0, h / 2, d + 0.04, w, 0.041, "465158")
        piece(0, 0, h / 2, d + 0.04, 0.036, h, "465158")
    else:
        piece(
            0,
            0,
            h / 2,
            d,
            w,
            h,
            {
                "range_hood": "metal",
                "burner": "glass",
                "drop_in_sink": "metal",
                "countertop": oak,
            }.get(kind, porcelain),
        )


def furnish(layout):
    # Open ceilings for the overhead view. The planks and tiles meet at floor level.
    box((4.71, 1.12, -0.09), (7.84, 4.56, 0.17), "988779")
    box((3.82, 5.57, -0.09), (5.57, 4.33, 0.17), "63513d")
    for j in range(8):
        for i in range(13):
            box(
                (1.096 + i * 0.602, -0.875 + j * 0.57, -0.006),
                (0.598, 0.566, 0.012),
                ["d6cdbd", "d9d1c4", "d4cbbd"][(i + 2 * j) % 3],
                0.001,
            )
    wood = ["wood c49b72", "wood c6996e", "wood b98f66", "wood caa47b", "wood b9906b"]
    for i in range(22):
        edge = 1.03
        for j in range(4):
            right = min(6.61, edge + 1.82 - (0.384 * (i % 4) if not j else 0))
            if right > edge + 0.002:
                box(
                    ((edge + right) / 2, 3.50 + i * 0.199, -0.006),
                    (right - edge - 0.001, 0.198, 0.012),
                    wood[(i * 13 + j * 11) % 5],
                    0.0008,
                )
            edge = right
    for item in layout["obstacles"]:
        prop(item)
    # Collapse static models once so the Cycles worker need only update the robot.
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.join()
    studio.light(
        "Kitchen", (4.22, 1.12, 3.32), (4.2, 1.4, 0.5), 395, 3.2, (1, 0.92, 0.78)
    )
    studio.light(
        "Living", (3.25, 5.59, 3.4), (4.6, 5.6, 0.4), 460, 3.1, (1, 0.91, 0.78)
    )
    studio.light(
        "Door", (4.7, 7.52, 1.66), (4.3, 5.4, 0.5), 160, 1.5, (0.84, 0.91, 1.0)
    )
    studio.light("Window", (8.3, 1.95, 2.2), (5.5, 1.7, 0.8), 290, 2.1, (0.87, 0.94, 1))
    studio.light(
        "Stair", (1.54, 2.63, 2.04), (3.8, 3.6, 0.6), 160, 1.4, (0.97, 0.91, 0.86)
    )


def render(path, start, stride):
    root = Path(path)
    cfg = json.loads((root / "scene.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = cfg["samples"]
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 1
    scene.render.use_persistent_data = True
    scene.render.image_settings.compression = 5
    scene.render.image_settings.color_mode = "RGB"
    if cfg["optix"]:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.refresh_devices()
        if not any(d.type == "OPTIX" for d in prefs.devices):
            raise RuntimeError("OptiX unavailable")
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
        scene.cycles.device = "GPU"
        scene.cycles.denoiser = "OPTIX"
    scene.render.resolution_percentage = 100
    scene.view_settings.exposure = -0.42
    if scene.view_settings.view_transform == "AgX":
        scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Daylight")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.69, 0.80, 1, 1)
    bg.inputs["Strength"].default_value = 0.56
    furnish(cfg["layout"])
    objects = {}
    with np.load(root / "geometry.npz") as geo:
        for g in cfg["objects"]:
            if g["kind"] == "MESH":
                obj = studio.shape(g, geo)
                studio.assign(obj, g, geo)
                objects[g["name"]] = obj
    for n, color in zip(
        [*cfg["cans"], cfg["bin"]], ["ed4326", "2282d3", "efa016", None], strict=True
    ):
        obj = bpy.data.objects.new(n, None)
        scene.collection.objects.link(obj)
        objects[n] = obj
        if color:
            props.can(obj, color)
        else:
            props.container(obj)
    data = bpy.data.cameras.new("Camera")
    data.sensor_fit = "VERTICAL"
    data.sensor_height = 24
    data.clip_start = 0.012
    scene.camera = cam = bpy.data.objects.new("Camera", data)
    scene.collection.objects.link(cam)
    with np.load(root / "motion.npz") as t:
        cols = [objects[name] for name in t["names"]]
        poses = t["poses"]
        shots = t["shots"]
    # Fixed resolution per group lets Cycles reuse the film and denoiser.
    for k, profile in enumerate(cfg["profiles"]):
        scene.render.resolution_x, scene.render.resolution_y = cfg["panels"][k][2:]
        for i in range(int(start), poses.shape[1], int(stride)):
            for obj, pose in zip(cols, poses[k, i], strict=True):
                obj.matrix_world = Matrix(pose.tolist())
            shot = shots[k, i]
            target, offset = map(Vector, (shot[:3], shot[3:6]))
            cam.location = target + offset
            cam.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()
            data.lens = 24 * offset.length / shot[6]
            scene.render.filepath = str(root / f"{profile}-{i:05d}.png")
            bpy.ops.render.render(write_still=True)
    (root / f"worker-{start}.json").write_text(
        json.dumps({"blender": bpy.app.version_string, "device": scene.cycles.device})
    )


if __name__ == "__main__":
    render(*sys.argv[-3:])
