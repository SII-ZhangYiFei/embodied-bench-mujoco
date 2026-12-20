"""Blender-side worker. All geometry has already been simulated by MuJoCo."""

import json
import math
import sys
from functools import cache
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def object_mesh(name, vertices, faces):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def capsule(name, r, h):
    # Revolve two hemispheres about the local Z axis. h excludes both caps.
    n = 48
    rings = []
    for sign in (-1, 1):
        for j in range(12):
            angle = sign * (11 - j if sign < 0 else j) * math.pi / 24
            rings.append((r * math.cos(angle), sign * h + r * math.sin(angle)))
    verts = [(0, 0, -h - r)]
    faces = []
    for j, (rad, z) in enumerate(rings):
        for k in range(n):
            a = math.tau * k / n
            verts.append((rad * math.cos(a), rad * math.sin(a), z))
            i = j * n + 1 + k
            after = j * n + 1 + (k + 1) % n
            faces.append((0, after, i) if j == 0 else (i - n, after - n, after, i))
            if j == len(rings) - 1:
                faces.append((i, after, 1 + n * len(rings)))
    verts.append((0, 0, h + r))
    return object_mesh(name, verts, faces)


def shape(g, arrays):
    kind, name = g["kind"], g["name"]
    x, y, z = g["size"]
    scale = (1, 1, 1)
    if kind == "MESH":
        idx = g["mesh"]
        obj = object_mesh(name, arrays[f"v{idx}"].tolist(), arrays[f"f{idx}"].tolist())
        if "maps" in g or g.get("uv"):
            uv = obj.data.uv_layers.new(name="UVMap")
            uv.data.foreach_set("uv", arrays[f"uv{idx}"].ravel())
    elif kind == "CAPSULE":
        obj = capsule(name, x, z)
    else:
        if kind == "BOX":
            bpy.ops.mesh.primitive_cube_add(size=2)
            scale = (x, y, z)
        elif kind == "PLANE":
            bpy.ops.mesh.primitive_plane_add(size=2)
            scale = (x or 100, y or 100, 1)
        elif kind == "CYLINDER":
            bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=x, depth=2 * z)
        elif kind in {"SPHERE", "ELLIPSOID"}:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1)
            scale = (x, x, x) if kind == "SPHERE" else (x, y, z)
        else:
            raise ValueError(f"Unsupported BDDL geometry {kind}")
        obj = bpy.context.object
    if kind not in ("PLANE", "BOX"):
        if kind == "CYLINDER":
            for p in obj.data.polygons:
                p.use_smooth = len(p.vertices) == 4
        else:
            obj.data.polygons.foreach_set(
                "use_smooth", np.ones(len(obj.data.polygons), dtype=bool)
            )
            if hasattr(obj.data, "use_auto_smooth"):
                obj.data.use_auto_smooth = True
                obj.data.auto_smooth_angle = math.radians(40)
    if g.get("mode") == "textile":
        # Keep the measured mesh editable. Modifiers only affect the renderer.
        hem = obj.data.attributes.new("hem_m", "FLOAT", "POINT")
        hem.data.foreach_set("value", arrays[f"hem{idx}"])
        if f"seam{idx}" in arrays:
            # A gentle crease prevents Catmull-Clark from rounding away
            # the sewn edge. No geometry connects the open cuffs or neck.
            joins = set(map(tuple, arrays[f"seam{idx}"]))
            crease = obj.data.attributes.new("crease_edge", "FLOAT", "EDGE")
            for edge in obj.data.edges:
                if edge.key in joins:
                    crease.data[edge.index].value = 0.65
        smooth = obj.modifiers.new("Cloth surface", "SUBSURF")
        smooth.uv_smooth = "PRESERVE_CORNERS"
        smooth.levels = 1
        smooth.render_levels = 2
        smooth.boundary_smooth = "PRESERVE_CORNERS"
        smooth.use_limit_surface = False
        shell = obj.modifiers.new("Cloth thickness", "SOLIDIFY")
        shell.thickness = g["thickness"]
        shell.offset = 0
        # Prevent the narrow rim's normals bleeding into the fabric surface.
        rim = obj.modifiers.new("Hem normals", "EDGE_SPLIT")
        rim.split_angle = math.radians(65)
    elif kind == "MESH" and f"normal{idx}" in arrays:
        obj.data.normals_split_custom_set(arrays[f"normal{idx}"].tolist())
    elif kind == "MESH" and hasattr(obj.data, "set_sharp_from_angle"):
        obj.data.set_sharp_from_angle(angle=math.radians(38))
    obj.name = name
    obj.matrix_world = (
        Matrix.Translation(g["pos"])
        @ Matrix(g["rot"]).to_4x4()
        @ Matrix.Diagonal((*scale, 1))
    )
    return obj


@cache
def robot_surface(maps, profile, part):
    mat = bpy.data.materials.new("R1 Pro " + part)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    shader = nodes.get("Principled BSDF")
    for j, (slot, path) in enumerate(
        zip(("Base Color", "Roughness", "Metallic"), maps, strict=True)
    ):
        tex = nodes.new("ShaderNodeTexImage")
        tex.location = (-720, 280 - 310 * j)
        label = "R1 Pro " + slot + (" " + part if j == 0 else "")
        im = bpy.data.images.get(label)
        if im is None:
            im = bpy.data.images.load(path)
            im.name = label
        im.colorspace_settings.name = "sRGB" if j == 0 else "Non-Color"
        if not im.packed_file:
            im.pack()
            im.filepath = "//" + label + Path(path).suffix
        tex.image = im
        value = tex.outputs["Color"]
        if profile == "hardware" and j:
            # The original binary maps have a perfect mirror on every silver
            # face. Bound their response for a satin finish under area lights.
            node = nodes.new("ShaderNodeMapRange")
            node.location = (-360, 280 - 310 * j)
            low, high = (0.38, 0.63) if j == 1 else (0.03, 0.56)
            node.inputs["To Min"].default_value = low
            node.inputs["To Max"].default_value = high
            links.new(value, node.inputs["Value"])
            value = node.outputs["Result"]
        links.new(value, shader.inputs[slot])
    return mat


def finish(g):
    name = g["name"]
    if g["kind"] == "MESH":
        return "robot"
    if "table." in name or "shelf." in name or name.startswith("bench."):
        return "wood"
    if g["kind"] == "CYLINDER" and "lamp." in name and g["rgba"][0] > 0.6:
        return "brass"
    if "bulb." in name:
        return "brass" if g["kind"] == "CYLINDER" else "glass"
    if any(
        word in name
        for word in (
            "blouse.",
            "trouser.",
            "undergarment.",
            "tank_top.",
            "towel.",
            "curtain.",
        )
    ):
        return "fabric"
    return "matte"


@cache
def jersey():
    """Seamless 120 mm tile. The V-shaped yarn loops follow the rest UVs."""
    n = 768
    rng = np.random.default_rng(23)
    u, v = np.meshgrid(np.arange(n) / n, np.arange(n) / n)

    def grain(cols, rows):
        # Bilinear interpolation over a periodically tiled field of yarn dye.
        x, y = u * cols, v * rows
        i, j = x.astype(int), y.astype(int)
        fx, fy = x - i, y - j
        table = rng.standard_normal((rows, cols))

        def row(k):
            return (1 - fx) * table[k, i] + fx * table[k, (i + 1) % cols]

        return (1 - fy) * row(j) + fy * row((j + 1) % rows)

    x = 90 * u + 0.085 * grain(16, 11)
    y = 105 * v + 0.10 * grain(12, 18)
    wale = np.cos(math.tau * x)
    loop = np.cos(math.tau * (y + 0.65 * np.abs((x % 1) - 0.5)))
    fuzz = rng.standard_normal(u.shape)
    value = (
        0.50
        + 0.105 * wale
        + 0.10 * loop
        + 0.082 * grain(145, 22)
        + 0.052 * grain(42, 157)
        + 0.042 * grain(7, 8)
        + 0.105 * fuzz
    )
    image = bpy.data.images.new("Jersey yarn", width=n, height=n, alpha=False)
    image.colorspace_settings.name = "Non-Color"
    pixels = np.ones((n, n, 4), dtype=np.float32)
    pixels[:, :, :3] = np.clip(value[:, :, None], 0, 1)
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    return image


def cotton(nodes, links, shader, color):
    """Washed cotton jersey with a folded edge and parallel seam relief."""
    shader.inputs["Specular IOR Level"].default_value = 0.10
    shader.inputs["Sheen Weight"].default_value = 0.12
    shader.inputs["Sheen Roughness"].default_value = 0.94

    def node(kind, x, y):
        obj = nodes.new("ShaderNode" + kind)
        obj.location = (x, y)
        return obj

    coord = node("TexCoord", -1490, 420)
    scale = node("VectorMath", -1300, 420)
    scale.operation = "SCALE"
    scale.inputs["Scale"].default_value = 1 / 0.12
    links.new(coord.outputs["UV"], scale.inputs[0])
    tex = node("TexImage", -1100, 420)
    tex.image = jersey()
    links.new(scale.outputs[0], tex.inputs["Vector"])
    hem = node("Attribute", -1240, 30)
    hem.attribute_name = "hem_m"
    edge = node("ValToRGB", -790, 30)
    # Scale 10 mm into a full color-ramp interval so narrow seam lines
    # survive the lookup-table resolution of the renderer.
    width = node("Math", -1020, 30)
    width.operation = "MULTIPLY"
    width.inputs[1].default_value = 100
    links.new(hem.outputs["Fac"], width.inputs[0])
    links.new(width.outputs[0], edge.inputs["Fac"])
    ramp = edge.color_ramp
    ramp.elements[0].color = (0.37, 0.37, 0.37, 1)
    ramp.elements[1].color = (0.5, 0.5, 0.5, 1)
    for distance, height in (
        (0.001, 0.75),
        (0.0035, 0.64),
        (0.0049, 0.22),
        (0.0058, 0.61),
        (0.0062, 0.61),
        (0.0073, 0.19),
        (0.0084, 0.61),
        (0.0095, 0.50),
    ):
        ramp.elements.new(distance * 100).color = (height, height, height, 1)
    mix = node("Math", -460, 420)
    mix.operation = "ADD"
    links.new(tex.outputs["Color"], mix.inputs[0])
    links.new(edge.outputs["Color"], mix.inputs[1])
    tint = node("VectorMath", -245, 420)
    tint.operation = "SCALE"
    tint.inputs[0].default_value = color[:3]
    links.new(mix.outputs[0], tint.inputs["Scale"])
    links.new(tint.outputs[0], shader.inputs["Base Color"])
    bump = node("Bump", -245, 80)
    bump.inputs["Distance"].default_value = 0.00036
    bump.inputs["Strength"].default_value = 0.65
    links.new(mix.outputs[0], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], shader.inputs["Normal"])


@cache
def surface(rgba, mode, properties=None):
    mat = bpy.data.materials.new(mode)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    shader = nodes.get("Principled BSDF")
    color = tuple(max(0, v) ** 2.2 for v in rgba[:3]) + (1,)
    mat.diffuse_color = color
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Alpha"].default_value = rgba[3]
    shader.inputs["Roughness"].default_value = {
        "robot": 0.31,
        "brass": 0.26,
        "glass": 0.2,
        "fabric": 0.85,
        "textile": 0.95,
        "wood": 0.46,
    }.get(mode, 0.6)
    shader.inputs["Metallic"].default_value = {"robot": 0.24, "brass": 0.8}.get(mode, 0)
    if properties:
        (
            shader.inputs["Roughness"].default_value,
            shader.inputs["Metallic"].default_value,
        ) = properties
    if mode == "textile":
        cotton(nodes, links, shader, color)
    elif mode in ("wood", "fabric"):
        coord = nodes.new("ShaderNodeTexCoord")
        stretch = nodes.new("ShaderNodeVectorMath")
        stretch.operation = "MULTIPLY"
        stretch.inputs[1].default_value = (
            (3, 50, 25) if mode == "wood" else (160, 160, 160)
        )
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 1
        noise.inputs["Detail"].default_value = 3
        links.new(
            coord.outputs["Generated"],
            stretch.inputs[0],
        )
        links.new(stretch.outputs[0], noise.inputs["Vector"])
        ramp = nodes.new("ShaderNodeValToRGB")
        for pt, gain in zip(
            ramp.color_ramp.elements,
            (0.55, 1.42) if mode == "wood" else (0.78, 1.15),
            strict=True,
        ):
            pt.color = tuple(v * gain for v in color[:3]) + (1,)
        links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.0004
        bump.inputs["Strength"].default_value = 0.18
        links.new(noise.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return mat


@cache
def textured(path, repeat, use_uv, rgba):
    mat = surface(rgba, "scene").copy()
    mat.name = Path(path).stem
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    shader = nodes.get("Principled BSDF")
    tex = nodes.new("ShaderNodeTexImage")
    tex.location = (-530, 220)
    image = bpy.data.images.load(path, check_existing=True)
    if not image.packed_file:
        image.pack()
        image.filepath = "//" + Path(path).name
    tex.image = image
    coord = nodes.new("ShaderNodeTexCoord")
    coord.location = (-1040, 220)
    scale = nodes.new("ShaderNodeVectorMath")
    scale.location = (-790, 220)
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = (*repeat, 1)
    if not use_uv:
        tex.projection = "BOX"
    links.new(coord.outputs["UV" if use_uv else "Generated"], scale.inputs[0])
    links.new(scale.outputs[0], tex.inputs["Vector"])
    links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    return mat


def assign(obj, g, arrays):
    slots = obj.data.materials
    if "palette" in g:
        for r, green, b, rough, metal in g["palette"]:
            slots.append(surface((r, green, b, 1.0), "coating", (rough, metal)))
        idx = arrays["palette" + str(g["mesh"])]
        if (
            len(idx) != len(obj.data.polygons)
            or idx.min() < 0
            or idx.max() >= len(slots)
        ):
            raise ValueError("Invalid face material indices for " + g["name"])
        obj.data.polygons.foreach_set(
            "material_index", np.ascontiguousarray(idx, dtype=np.int32)
        )
    elif "maps" in g:
        slots.append(robot_surface(tuple(g["maps"]), g["finish"], g["part"]))
    elif "albedo" in g:
        slots.append(
            textured(
                g["albedo"], tuple(g["repeat"]), g.get("uv", False), tuple(g["rgba"])
            )
        )
    else:
        slots.append(
            surface(
                tuple(g["rgba"]), g.get("mode", finish(g)), tuple(g.get("surface", ()))
            )
        )


def light(name, at, focus, energy, size, color):
    data = bpy.data.lights.new(name, "AREA")
    data.shape = "DISK"
    data.energy = energy
    data.size = size
    data.color = color
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = at
    obj.rotation_euler = (
        (Vector(focus) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    )


def main(root):
    cfg = json.loads((root / "scene.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = cfg["task"]
    scene["simulation_seconds"] = cfg["time"]
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    if cfg.get("optix"):
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.refresh_devices()
        if not any(d.type == "OPTIX" for d in prefs.devices):
            raise RuntimeError("No OptiX device found. Omit --optix for CPU.")
        for dev in prefs.devices:
            dev.use = dev.type == "OPTIX"
        scene.cycles.device = "GPU"
        scene.cycles.denoiser = "OPTIX"
    scene.cycles.samples = cfg["samples"]
    scene.cycles.use_denoising = True
    scene.view_settings.exposure = -0.48
    if scene.view_settings.view_transform == "AgX":
        scene.view_settings.look = "AgX - Medium High Contrast"
    scene.cycles.max_bounces = 4
    if cfg["studio"] == "libero":
        scene.cycles.diffuse_bounces = 2
        scene.view_settings.exposure = -0.98
    scene.cycles.seed = 0
    scene.render.resolution_x = cfg["width"]
    scene.render.resolution_y = cfg["height"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.64, 0.74, 0.9, 1)
    bg.inputs["Strength"].default_value = 0.55
    objects = []
    with np.load(root / "geometry.npz", allow_pickle=False) as arrays:
        for g in cfg["objects"]:
            obj = shape(g, arrays)
            assign(obj, g, arrays)
            objects.append(obj)
    if cfg["studio"] == "libero":
        light("Key", (1.25, -1.6, 3.2), (-0.3, 0, 0.9), 270, 1.45, (1, 0.94, 0.89))
        light("Edge", (-1.25, 1.2, 2.8), (-0.3, 0, 1.0), 210, 1.25, (0.75, 0.86, 1))
    else:
        studio_lights()
    render_cameras(scene, cfg, root, objects)


def studio_lights():
    light("Window", (1.5, -3.5, 5.4), (0, 0, 0.5), 650, 3.8, (1, 0.87, 0.72))
    light("Softbox", (-3, 1.4, 3.7), (0, 0, 0.8), 430, 3, (0.73, 0.87, 1))
    light("Rim", (0.5, 3.4, 3.8), (-0.8, 0, 0.7), 350, 2.4, (1, 0.95, 0.85))


def render_cameras(scene, cfg, root, objects):
    cameras = []
    for c in cfg["views"]:
        data = bpy.data.cameras.new(c["name"])
        data.sensor_fit = "VERTICAL"
        data.sensor_height = 24
        data.lens = 12 / c["tan_half_y"]
        data.clip_start = c["near"]
        data.clip_end = c["far"]
        cam = bpy.data.objects.new(c["name"], data)
        scene.collection.objects.link(cam)
        fwd = Vector(c["forward"]).normalized()
        right = fwd.cross(Vector(c["up"])).normalized()
        up = right.cross(fwd)
        cam.matrix_world = (
            Matrix.Translation(c["pos"])
            @ Matrix((right, up, -fwd)).transposed().to_4x4()
        )
        cameras.append(cam)
    scene.camera = cameras[0]
    if cfg.get("motion"):
        sys.path.insert(0, str(Path(__file__).parent))
        from _motion import sequence

        return sequence(scene, cfg, root, objects, cameras)
    for i, cam in enumerate(cameras):
        scene.camera = cam
        scene.render.filepath = str(root / f"{i}.png")
        try:
            bpy.ops.render.render(write_still=True)
        except RuntimeError as err:
            if "Build without OpenImageDenoiser" not in str(err):
                raise
            scene.cycles.use_denoising = False
            bpy.ops.render.render(write_still=True)
    if cfg["save"]:
        scene.camera = cameras[0]
        scene.render.filepath = "//render.png"
        bpy.ops.wm.save_as_mainfile(filepath=str(root / "scene.blend"), compress=True)
    report = {
        "version": bpy.app.version_string,
        "engine": "Cycles",
        "device": scene.cycles.device,
        "denoised": scene.cycles.use_denoising,
        "samples": cfg["samples"],
        "objects": len(cfg["objects"]),
        "views": cfg["views"],
        "time": cfg["time"],
    }
    (root / "done.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main(Path(sys.argv[-1]))
