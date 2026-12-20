"""Export one MuJoCo visual state to a separate, headless Blender process."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from emb.adult import SIZED


def camera_spec(c):
    """MuJoCo's cyclopean camera in world coordinates (metres, Z up)."""
    if (
        c.orthographic
        or abs(c.frustum_center) > 1e-6
        or abs(c.frustum_top + c.frustum_bottom) > 1e-6
    ):
        raise ValueError("Expected a centered perspective camera")
    return {
        "pos": c.pos.tolist(),
        "up": c.up.tolist(),
        "forward": c.forward.tolist(),
        "near": c.frustum_near,
        "far": c.frustum_far,
        "tan_half_y": c.frustum_top / c.frustum_near,
    }


def scene_texture(m, g, item, meshes, folder):
    """Read the compiled scene, including Plus substitutions. Preserve OBJ UV seams."""
    material = m.geom_matid[g.objid]
    if material < 0:
        return
    tex = int(m.mat_texid[material, mj.mjtTextureRole.mjTEXROLE_RGB])
    if tex < 0:
        return
    height, width, channels = map(
        int, (m.tex_height[tex], m.tex_width[tex], m.tex_nchannel[tex])
    )
    path = folder / f"albedo{tex}.png"
    if not path.exists():
        start = m.tex_adr[tex]
        if m.tex_type[tex] == mj.mjtTexture.mjTEXTURE_CUBE and height == 6 * width:
            height = width
        data = m.tex_data[start : start + height * width * channels].reshape(
            height, width, channels
        )
        image = Image.fromarray(data if channels > 1 else data[:, :, 0])
        image.thumbnail((1536, 1536))
        image.save(path, compress_level=1)
    item["albedo"] = str(path)
    item["repeat"] = m.mat_texrepeat[material].tolist()
    if "mesh" in item and g.texcoord:
        i = item["mesh"]
        f = m.mesh_faceadr[i]
        idx = m.mesh_facetexcoord[f : f + m.mesh_facenum[i]]
        start = m.mesh_texcoordadr[i]
        uv = m.mesh_texcoord[start : start + m.mesh_texcoordnum[i]]
        if start >= 0 and idx.min() >= 0 and idx.max() < len(uv):
            corners = uv[idx].reshape(-1, 2).copy()
            corners[:, 1] = 1 - corners[:, 1]
            meshes[f"uv{i}"] = corners
            item["uv"] = True


def textile_coordinates(m, i, rest, faces):
    """Metres on the undeformed cut pattern. Faces can fold over themselves later."""
    a, b, c = rest[faces].transpose(1, 0, 2)
    # Choose the plane with largest rest area, also handling vertical curtains.
    normal = np.abs(np.cross(b - a, c - a)).sum(axis=0)
    uv = np.delete(rest - rest.min(axis=0), np.argmax(normal), axis=1)
    # Distance to the nearest boundary segment is interpolated by Blender
    # after subdivision. This gives a narrow hem on internal cut-outs too.
    k = m.flex_shelldataadr[i]
    edges = m.flex_shell[k : k + 2 * m.flex_shellnum[i]].reshape(-1, 2)
    distance = edge_distance(rest, edges)
    return uv[faces].reshape(-1, 2).astype(np.float32), distance.astype(np.float32)


def edge_distance(rest, edges):
    """Rest-space distance to a collection of local mesh segments."""
    distance = np.full(len(rest), 0.1)
    for u, v in edges:
        delta = rest[v] - rest[u]
        rel = rest - rest[u]
        t = np.clip((rel @ delta) / max(delta @ delta, 1e-16), 0, 1)
        distance = np.minimum(
            distance, np.linalg.norm(rel - t[:, None] * delta, axis=1)
        )
    return distance


def panel_finish(rest, faces):
    """Compute sewing lines on each panel of a flat, oppositely wound garment."""
    a, b, c = rest[faces].transpose(1, 0, 2)
    up = np.cross(b - a, c - a)[:, 2] > 0
    hem = np.full(len(rest), 0.1, dtype=np.float32)
    edges = []
    for panel in (faces[up], faces[~up]):
        sides = np.stack((panel, np.roll(panel, -1, axis=1)), axis=2).reshape(-1, 2)
        pairs, counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
        border = pairs[counts == 1]
        # Collar profiles can differ. The other panel must not imprint
        # its edge on this one even when only a millimetre away.
        idx = np.unique(panel)
        distance = edge_distance(rest, border)
        hem[idx] = np.minimum(hem[idx], distance[idx])
        edges.append(set(map(tuple, border)))
    joined = sorted(edges[0] & edges[1])
    if not joined:
        raise ValueError("Expected joined panels for the sewn garment")
    return hem, np.asarray(joined)


def cloth_surface(m, d, g, meshes, rest, sewn=False):
    """Export each deformable surface once. Indices are local, positions already world-space."""
    i = g.objid
    if m.flex_dim[i] not in (2, 3):
        raise ValueError("Blender export supports 2D and 3D flex bodies")
    key = f"flex{i}"
    if f"v{key}" in meshes:
        return None
    v, f = m.flex_vertadr[i], m.flex_elemdataadr[i]
    meshes[f"v{key}"] = d.flexvert_xpos[v : v + m.flex_vertnum[i]]
    item = {
        "kind": "MESH",
        "mesh": key,
        "name": mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, i) or key,
        "size": [1, 1, 1],
        "pos": [0, 0, 0],
        "rot": np.eye(3).tolist(),
        "rgba": g.rgba.tolist(),
    }
    if m.flex_dim[i] == 3:
        # Only the exterior triangles of a tetrahedral volume are visible.
        k = m.flex_shelldataadr[i]
        meshes[f"f{key}"] = m.flex_shell[k : k + 3 * m.flex_shellnum[i]].reshape(-1, 3)
        item["mode"] = "fabric"
    else:
        meshes[f"f{key}"] = m.flex_elem[f : f + 3 * m.flex_elemnum[i]].reshape(-1, 3)
        meshes[f"uv{key}"], meshes[f"hem{key}"] = textile_coordinates(
            m, i, rest[v : v + m.flex_vertnum[i]], meshes[f"f{key}"]
        )
        # Visual shell only. The flex radius is a collision margin.
        item.update(
            mode="textile", uv=True, thickness=min(0.0014, 2 * float(m.flex_radius[i]))
        )
        if sewn:
            meshes[f"hem{key}"], meshes[f"seam{key}"] = panel_finish(
                rest[v : v + m.flex_vertnum[i]], meshes[f"f{key}"]
            )
            item["thickness"] = 0.00055
    return item


def snapshot(env, cameras, folder):
    """Use the same groups, sites, stereo midpoint and compiled transforms as mjv."""
    m, d = env.model, env.data
    opt = mj.MjvOption()
    if getattr(env, "cloth", None) in ("sewn_strain", "sewn_panel", *SIZED):
        opt.flags[mj.mjtVisFlag.mjVIS_TENDON] = False
    if getattr(env, "hide_collision", True):
        opt.geomgroup[0] = 0
    from .dojo import RoboDojo
    from .libero import Libero

    dojo = isinstance(env, RoboDojo)
    libero = isinstance(env, Libero)
    hardware = (dojo or libero) and env.appearance == "hardware"
    if hardware:
        from . import panda_appearance

        if dojo:
            from . import x5_appearance
    sc = mj.MjvScene(m, maxgeom=m.ngeom + m.nsite + 2 * m.ntendon + 1024)
    views = []
    for name, camera in cameras.items():
        if isinstance(camera, str):
            c = mj.MjvCamera()
            c.type = mj.mjtCamera.mjCAMERA_FIXED
            c.fixedcamid = m.camera(camera).id
        else:
            c = camera
        mj.mjv_updateScene(m, d, opt, None, c, mj.mjtCatBit.mjCAT_ALL.value, sc)
        views.append({"name": name, **camera_spec(mj.mjv_averageCamera(*sc.camera))})
    objects = []
    meshes = {}
    if m.nflex:
        # Read qpos0 independently of the live trajectory and start keyframe.
        rest = mj.MjData(m)
        mj.mj_kinematics(m, rest)
        mj.mj_comPos(m, rest)
        mj.mj_flex(m, rest)
    for g in sc.geoms[: sc.ngeom]:
        if g.rgba[3] <= 0:
            continue
        if g.objtype == mj.mjtObj.mjOBJ_FLEX:
            item = cloth_surface(
                m,
                d,
                g,
                meshes,
                rest.flexvert_xpos,
                sewn=getattr(env, "cloth", None)
                in (
                    "sewn",
                    "sewn_contact",
                    "sewn_guard",
                    "sewn_recovery",
                    "sewn_strain",
                    "sewn_panel",
                    *SIZED,
                ),
            )
            if item is not None:
                from .adult import fabric

                if getattr(env, "cloth", None) in SIZED:
                    item["thickness"] = fabric(env.cloth).THICKNESS
                objects.append(item)
            continue
        if g.objtype == mj.mjtObj.mjOBJ_GEOM:
            body = m.body(m.geom_bodyid[g.objid]).name
        elif g.objtype == mj.mjtObj.mjOBJ_SITE:
            body = m.site(g.objid).name
        else:
            raise ValueError(f"Unknown visual object type {g.objtype}")
        kind = mj.mjtGeom(g.type).name.removeprefix("mjGEOM_")
        item = {
            "kind": kind,
            "name": body,
            "size": g.size.tolist(),
            "pos": g.pos.tolist(),
            "rot": g.mat.reshape(3, 3).tolist(),
            "rgba": g.rgba.tolist(),
        }
        if kind == "MESH":
            i = int(m.geom_dataid[g.objid])
            item["mesh"] = i
            f = m.mesh_faceadr[i]
            if f"v{i}" not in meshes:
                v = m.mesh_vertadr[i]
                meshes[f"v{i}"] = m.mesh_vert[v : v + m.mesh_vertnum[i]]
                meshes[f"f{i}"] = m.mesh_face[f : f + m.mesh_facenum[i]]
            material = m.geom_matid[g.objid]
            if material >= 0 and m.material(material).name.startswith("r1_"):
                from .behavior import R1
                from .r1_appearance import ATLAS, texture_png

                folder_assets = R1 / "urdf/meshes"
                _, profile, part = m.material(material).name.split("_")
                item["finish"] = profile
                item["part"] = part
                item["maps"] = [
                    str(texture_png(folder_assets / ATLAS[part], profile)),
                    str(folder_assets / "output_roughness.jpg"),
                    str(folder_assets / "output_metalness.jpg"),
                ]
                start = m.mesh_texcoordadr[i]
                uv = m.mesh_texcoord[start : start + m.mesh_texcoordnum[i]]
                indices = m.mesh_facetexcoord[f : f + m.mesh_facenum[i]]
                if start < 0 or indices.min() < 0 or indices.max() >= len(uv):
                    raise ValueError(f"Missing UVs on {body}")
                # Face corners, not vertex indices. MuJoCo loads OBJ v upside down.
                corners = uv[indices].reshape(-1, 2).copy()
                corners[:, 1] = 1 - corners[:, 1]
                meshes[f"uv{i}"] = corners
                # Discontinuities at housing edges require the OBJ split normals.
                normal = m.mesh_normaladr[i]
                normals = m.mesh_normal[normal : normal + m.mesh_normalnum[i]]
                nid = m.mesh_facenormal[f : f + m.mesh_facenum[i]]
                if normal >= 0 and nid.min() >= 0 and nid.max() < len(normals):
                    meshes[f"normal{i}"] = normals[nid].reshape(-1, 3)
        if dojo and kind == "PLANE":
            # Extend just the rendered floor to the horizon.
            item["size"][:2] = [100, 100]
        if (libero or dojo) and g.objtype == mj.mjtObj.mjOBJ_GEOM:
            if hardware and libero:
                panda_appearance.decorate(m, d, item, g.objid, meshes)
            if hardware and dojo:
                x5_appearance.decorate(m, d, item, g.objid, meshes)
            if dojo and m.geom(g.objid).name == "table":
                item["mode"] = "wood"
            if libero and not body.startswith(("robot0_", "gripper0_", "mount0_")):
                scene_texture(m, g, item, meshes, folder)
        if (
            type(env).__module__
            in ("emb.gym_tasks", "emb.suite_tasks", "emb.metaworld")
            and g.objtype == mj.mjtObj.mjOBJ_GEOM
        ):
            scene_texture(m, g, item, meshes, folder)
        objects.append(item)
    if hardware and dojo and mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "support") >= 0:
        panda_appearance.add_peer(m, d, objects, meshes)
    np.savez(folder / "geometry.npz", **meshes)
    return {
        "objects": objects,
        "views": views,
        "time": d.time,
        "studio": ("libero" if libero else "dojo" if dojo else "bddl"),
        "task": getattr(env.task, "name", env.task),
    }


def render_views(env, cameras, width=512, height=512, *, samples=16, save_blend=None):
    """Return {view: uint8 RGB}. One Cycles startup per snapshot, no physics step."""
    if not cameras or min(width, height) < 4 or samples < 1:
        raise ValueError("Need cameras, at least 4x4 pixels and positive samples")
    local = Path(__file__).resolve().parents[1] / ".cache/blender"
    executable = shutil.which(
        os.environ.get("BLENDER_BIN", str(local) if local.is_file() else "blender")
    )
    if executable is None:
        raise FileNotFoundError(
            "Blender not found. Install Blender or set BLENDER_BIN to its executable."
        )
    with tempfile.TemporaryDirectory(prefix="bddl-") as tmp:
        folder = Path(tmp)
        config = snapshot(env, cameras, folder)
        config.update(
            width=width, height=height, samples=samples, save=bool(save_blend)
        )
        (folder / "scene.json").write_text(json.dumps(config, allow_nan=False))
        worker = Path(__file__).with_name("_cycles.py")
        command = [
            executable,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            str(worker),
            "--",
            str(folder),
        ]
        proc_env = os.environ.copy()
        for k in ("PYTHONPATH", "PYTHONHOME", "PYOPENGL_PLATFORM", "MUJOCO_GL"):
            proc_env.pop(k, None)
        if "LD_LIBRARY_PATH" in proc_env:
            proc_env["LD_LIBRARY_PATH"] = os.pathsep.join(
                s
                for s in proc_env["LD_LIBRARY_PATH"].split(os.pathsep)
                if s and "/.cache/mesa/" not in s
            )
        proc = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            env=proc_env,
        )
        if proc.returncode or not (folder / "done.json").is_file():
            raise RuntimeError(
                f"Blender failed ({proc.returncode})\n{proc.stdout[-2600:]}"
            )
        frames = {}
        for i, name in enumerate(cameras):
            with Image.open(folder / f"{i}.png") as im:
                if im.size != (width, height):
                    raise ValueError("Unexpected Cycles resolution")
                frames[name] = np.array(im.convert("RGB"))
        if save_blend:
            path = Path(save_blend)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / "scene.blend", path)
        return frames, json.loads((folder / "done.json").read_text())
