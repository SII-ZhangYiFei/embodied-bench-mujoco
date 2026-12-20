"""Blender worker for exact sampled rigid poses and flexible surface vertices."""

import bpy
import numpy as np
from mathutils import Matrix


def sequence(scene, cfg, root, objects, cameras):
    with np.load(root / "motion.npz", allow_pickle=False) as data:
        poses, vertices = data["poses"], data["vertices"]
    scene.render.use_persistent_data = True
    scene.cycles.use_adaptive_sampling = False
    scene.render.image_settings.compression = 10
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    for idx in cfg["frames"]:
        scene.camera = cameras[cfg["view"]]
        for j, obj in enumerate(objects):
            if cfg["objects"][j].get("mode") == "textile":
                obj.data.vertices.foreach_set("co", vertices[idx].ravel())
                obj.data.update()
            else:
                obj.matrix_world = Matrix(poses[idx, j].tolist()) @ Matrix.Diagonal(
                    (*obj.scale, 1)
                )
        scene.render.filepath = str(root / f"{idx:04}.png")
        bpy.ops.render.render(write_still=True)
