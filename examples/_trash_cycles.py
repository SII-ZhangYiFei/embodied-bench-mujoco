"""Blender worker for a rigid R1 Pro trajectory, with visual-only room dressing."""

import importlib.util
import json
import math
import sys
from functools import cache
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

spec = importlib.util.spec_from_file_location(
    "studio", Path(__file__).resolve().parents[1] / "emb/_cycles.py"
)
studio = importlib.util.module_from_spec(spec)
spec.loader.exec_module(studio)


@cache
def paint(hexcode, metallic=0.0, roughness=0.45):
    rgba = tuple(v / 255 for v in bytes.fromhex(hexcode)) + (1,)
    return studio.surface(rgba, "coating", (roughness, metallic))


def put(obj, material, parent=None):
    obj.data.materials.append(material)
    obj.parent = parent
    return obj


def box(at, size, mat, bevel=0, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    obj = bpy.context.object
    obj.data.transform(Matrix.Diagonal((*size, 1)))
    if bevel:
        mod = obj.modifiers.new("Rounded edge", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        mod.harden_normals = True
        obj.modifiers.new("Normals", "WEIGHTED_NORMAL")
    return put(obj, mat, parent)


def disc(at, r, h, mat, parent=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=r, depth=h, location=at)
    obj = bpy.context.object
    for p in obj.data.polygons:
        p.use_smooth = len(p.vertices) == 4
    return put(obj, mat, parent)


def can(parent, color):
    metal = paint("dbe2e4", 0.85, 0.29)
    coat = paint(color, 0.27, 0.32)
    disc((0, 0, 0), 0.033, 0.102, coat, parent)
    for sign in (-1, 1):
        r1, r2 = (0.033, 0.028) if sign == 1 else (0.028, 0.033)
        bpy.ops.mesh.primitive_cone_add(
            vertices=64,
            radius1=r1,
            radius2=r2,
            depth=0.008,
            location=(0, 0, sign * 0.055),
        )
        put(bpy.context.object, coat, parent)
        disc((0, 0, 0.059 * sign), 0.028, 0.0012, metal, parent)
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.0275, minor_radius=0.001, location=(0, 0, 0.06 * sign)
        )
        put(bpy.context.object, metal, parent)
    for offset, h in [(-0.035, 0.004), (-0.028, 0.002), (0.029, 0.001)]:
        disc((0, 0, offset), 0.03304, h, paint("fff4d9"), parent)
    opening = disc((0.013, 0, 0.0597), 0.009, 0.0003, paint("313438"), parent)
    opening.scale.y = 0.75
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.006, minor_radius=0.0016, location=(-0.006, 0, 0.060)
    )
    put(bpy.context.object, metal, parent).scale = (1.31, 0.78, 0.5)
    disc((0, 0, 0.060), 0.0025, 0.001, metal, parent)
    for k in range(3):
        a = k * math.tau / 3
        for j in range(3):
            b = a + (0.21 if j == 1 else 0)
            mark = disc(
                (0.032 * math.cos(b), 0.032 * math.sin(b), 0.006 + 0.011 * (j - 1)),
                0.005,
                0.0023,
                paint("fff4d9"),
                parent,
            )
            mark.rotation_euler = (0, math.pi / 2, b)


def container(parent):
    # Wall, floor thickness and clear aperture match the proxy.
    mat = paint("306571", 0.12, 0.37)
    rim = paint("8bbeb5", 0.15, 0.3)
    box((0, 0, -0.2555), (0.38, 0.38, 0.009), mat, 0.002, parent)
    for k in range(4):
        a = k * math.pi / 2
        x, y = math.sin(a), -math.cos(a)
        for z, h, surface in [
            (0.0045, 0.511, mat),
            (0.241, 0.032, rim),
            (-0.235, 0.012, rim),
        ]:
            obj = box(
                (x * 0.1855, y * 0.1855, z),
                (0.38 if k % 2 == 0 else 0.362, 0.009 if surface == mat else 0.0094, h),
                surface,
                0.002,
                parent,
            )
            obj.rotation_euler.z = a
        # Three arrows, drawn in the plane of the bin wall.
        verts = []
        faces = []
        for j in range(3):
            t = math.tau * j / 3
            start = len(verts)
            for u, v in [
                (-0.044, 0.032),
                (0.012, 0.032),
                (0.012, 0.017),
                (0.043, 0.043),
                (0.012, 0.068),
                (0.012, 0.054),
                (-0.031, 0.054),
            ]:
                xx = u * math.cos(t) - v * math.sin(t)
                zz = u * math.sin(t) + v * math.cos(t)
                verts.append(
                    (
                        x * 0.1902 + xx * math.cos(a),
                        y * 0.1902 + xx * math.sin(a),
                        0.024 + zz,
                    )
                )
            faces.append(tuple(range(start, len(verts))))
        put(studio.object_mesh("Arrows", verts, faces), paint("effce4"), parent)


def plant(x, y, z, s):
    bpy.ops.mesh.primitive_cone_add(
        vertices=48,
        radius1=0.14 * s,
        radius2=0.18 * s,
        depth=0.32 * s,
        location=(x, y, z + 0.16 * s),
    )
    put(bpy.context.object, paint("ce754d"))
    disc((x, y, z + 0.318 * s), 0.17 * s, 0.012 * s, paint("463828"))
    for i in range(26):
        a = i * 2.39996
        r = (0.13 + 0.24 * (i % 7) / 6) * s
        h = (0.45 + 0.48 * (i % 5) / 4) * s
        v = Vector((r * math.cos(a), r * math.sin(a), h))
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=12,
            ring_count=8,
            radius=1,
            location=Vector((x, y, z + 0.32 * s)) + 0.45 * v,
        )
        obj = put(bpy.context.object, paint(["52764b", "648956", "2f5844"][i % 3]))
        obj.rotation_euler = v.to_track_quat("Z", "Y").to_euler()
        obj.scale = (0.054 * s, 0.015 * s, 0.52 * v.length)


def room():
    # All decorative props are outside the working area.
    mat = paint("d9bb94")
    tree = mat.node_tree
    shader = tree.nodes.get("Principled BSDF")
    coord = tree.nodes.new("ShaderNodeTexCoord")
    vec = tree.nodes.new("ShaderNodeVectorMath")
    vec.operation = "MULTIPLY"
    vec.inputs[1].default_value = (0.9, 15, 3)
    tree.links.new(coord.outputs["Object"], vec.inputs[0])
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.3
    noise.inputs["Detail"].default_value = 3
    tree.links.new(vec.outputs[0], noise.inputs["Vector"])
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.41, 0.246, 0.14, 1)
    ramp.color_ramp.elements[1].color = (0.76, 0.58, 0.41, 1)
    tree.links.new(noise.outputs["Fac"], ramp.inputs[0])
    tree.links.new(ramp.outputs[0], shader.inputs["Base Color"])
    box((0, 0, -0.012), (28, 28, 0.024), mat)
    for k in range(-23, 20):
        y = k * 0.22
        box((0, y, 0.00001), (22, 0.001, 0.00002), paint("ac926f"))
        for j in range(-3, 4):
            box(
                (j * 1.8 + (k % 3) * 0.6, y + 0.11, 0.00001),
                (0.001, 0.22, 0.00002),
                paint("ac926f"),
            )
    box((0, 3.35, 2), (28, 0.1, 4.1), paint("e3e4d9"))
    box((0, 3.27, 0.055), (28, 0.08, 0.11), paint("fff8e7"))
    box((-1, 3.01, 0.42), (3.6, 0.50, 0.72), paint("41645f"), 0.022)
    box((-1, 3.01, 0.79), (3.65, 0.53, 0.04), paint("b88457"), 0.01)
    for j in range(6):
        x = -2.5 + 0.60 * j
        box((x, 2.756, 0.42), (0.59, 0.018, 0.69), paint("57827d"), 0.006)
        box((x, 2.736, 0.69), (0.11, 0.03, 0.018), paint("b69a68", 0.55), 0.005)
    for j in range(4):
        box(
            (-1.82 + 0.05 * j, 2.96, 0.836 + 0.05 * j),
            (0.48, 0.27, 0.049),
            paint(["9f5944", "ebe7c8", "384f62", "d9a53c"][j]),
            0.003,
        )
    for j in range(3):
        x = -2.12 + 1.12 * j
        box((x, 3.26, 1.65), (0.90, 0.05, 1.16), paint("8e5d42"), 0.006)
        box((x, 3.23, 1.65), (0.86, 0.02, 1.12), paint("fdf2dd"))
        o = disc(
            (x, 3.21, 1.79), 0.262, 0.012, paint(["c2673b", "d9a53c", "5a8d83"][j])
        )
        o.rotation_euler.x = math.pi / 2
        for i in range(3):
            box(
                (x, 3.20, 1.46 - 0.070 * i),
                (0.64 - 0.12 * i, 0.01, 0.04),
                paint("36526a"),
            )
    plant(0.32, 2.99, 0.81, 0.67)
    plant(2.57, 2.25, 0, 1.48)
    plant(-4.13, 2.36, 0, 1.19)
    for i in range(40):
        box((1.52 + 0.088 * i, 3.21, 1.65), (0.065, 0.08, 3.29), paint("bb8c61"), 0.003)


def render(path, start, stride, preview):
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
    scene.render.resolution_x = cfg["width"]
    scene.render.resolution_y = cfg["height"]
    scene.view_settings.exposure = -0.26
    if scene.view_settings.view_transform == "AgX":
        scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Daylight")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.70, 0.80, 1, 1)
    bg.inputs["Strength"].default_value = 0.44
    studio.light("Window", (-1, -3.8, 4.2), (0, 0, 0.5), 730, 3.0, (1, 0.88, 0.73))
    studio.light("Fill", (3.4, -1.4, 3.2), (0, 0, 0.75), 260, 2.5, (0.74, 0.85, 1))
    studio.light("Edge", (-0.4, 2.5, 3.6), (-1, 0, 0.8), 390, 2.4, (1, 0.94, 0.86))
    room()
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
            can(obj, color)
        else:
            container(obj)
    data = bpy.data.cameras.new("Follow")
    data.sensor_fit = "VERTICAL"
    data.sensor_height = 24
    data.clip_start = 0.015
    scene.camera = cam = bpy.data.objects.new("Follow", data)
    scene.collection.objects.link(cam)
    with np.load(root / "motion.npz") as t:
        cols = [objects[name] for name in t["names"]]
        poses = t["poses"]
        shot = t["shot"]
    frames = (
        map(int, preview.split(","))
        if preview
        else range(int(start), len(poses), int(stride))
    )
    for i in frames:
        for obj, pose in zip(cols, poses[i], strict=True):
            obj.matrix_world = Matrix(pose.tolist())
        target, offset = map(Vector, (shot[i, :3], shot[i, 3:6]))
        cam.location = target + offset
        cam.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()
        data.lens = 24 * offset.length / shot[i, 6]
        scene.render.filepath = str(root / f"{i:05d}.png")
        bpy.ops.render.render(write_still=True)
    (root / f"worker-{start}.json").write_text(
        json.dumps({"blender": bpy.app.version_string, "device": scene.cycles.device})
    )


if __name__ == "__main__":
    render(*sys.argv[-4:])
