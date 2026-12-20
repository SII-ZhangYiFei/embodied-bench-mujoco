"""Sample matching MuJoCo and Blender views from two live BDDL rollouts."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from emb.bddl_scene import BDDLScene
from emb.blender import render_views
from emb.r1_appearance import PROFILES

# Seed-zero camera framing. Each tuple gives the target xyz, distance, azimuth, elevation.
POSES = {
    "changing_bulbs": [
        (-0.52, 0, 0.72, 4.82, 115, -28),
        (-0.055, 0, 0.971, 1.10, 65, -24),
    ],
    "taking_clothes_off_the_line": [
        (-0.46, 0, 0.69, 5.35, 127, -28),
        (-0.72, -0.125, 1.015, 1.55, 143, -20),
    ],
}


def state_digest(e):
    sig = mj.mjtState.mjSTATE_INTEGRATION
    buffer = np.empty(mj.mj_stateSize(e.model, sig))
    mj.mj_getState(e.model, e.data, buffer, sig)
    return hashlib.sha256(buffer.tobytes()).hexdigest()


def capture(
    task, folder, width, height, renderer, samples, appearance="hardware", cloth="auto"
):
    path = folder / task
    path.mkdir(parents=True, exist_ok=True)
    with BDDLScene(
        task, physics="reference", r1_appearance=appearance, cloth=cloth
    ) as e:
        e.reset(0)
        for _ in range(10):
            *_, info = e.step(e.neutral)
        if e.data.warning.number.any() or not info["scored"]:
            raise RuntimeError(task)
        cameras = {}
        for name, (x, y, z, dist, az, el) in zip(
            ("scene", "detail"), POSES[task], strict=True
        ):
            c = mj.MjvCamera()
            c.distance = dist
            c.lookat[:] = [x, y, z]
            c.azimuth = az
            c.elevation = el
            cameras[name] = c
        robot = mj.MjvCamera()
        robot.lookat[:] = [*e.start, 1.21]
        robot.distance = 2.22
        robot.azimuth = 149 if task == "changing_bulbs" else -116
        robot.elevation = -20
        cameras["robot"] = robot
        cameras.update({c: c for c in e.cameras})
        e.model.vis.global_.fovy = 31
        before = state_digest(e)
        report = {
            "task": task,
            "physics": e.physics,
            "cloth": e.cloth,
            "seed": 0,
            "r1_appearance": appearance,
            "steps": e.steps,
            "time": e.data.time,
            "success": info["success"],
            "scored": info["scored"],
            "warnings": int(e.data.warning.number.sum()),
            "state_sha256": before,
            "width": width,
            "height": height,
            "mujoco": mj.__version__,
        }
        if renderer in ("mujoco", "both"):
            opt = mj.MjvOption()
            opt.geomgroup[0] = 0
            e.model.vis.global_.offwidth = width
            e.model.vis.global_.offheight = height
            with mj.Renderer(e.model, height, width) as native:
                for n, camera in cameras.items():
                    native.update_scene(e.data, camera=camera, scene_option=opt)
                    Image.fromarray(native.render()).save(path / f"mujoco-{n}.png")
        if renderer in ("blender", "both"):
            frames, report["blender"] = render_views(
                e,
                cameras,
                width,
                height,
                samples=samples,
                save_blend=path / f"{task}.blend",
            )
            for n, frame in frames.items():
                Image.fromarray(frame).save(path / f"blender-{n}.png")
        if before != state_digest(e):
            raise RuntimeError("Rendering altered the simulation")
        (path / "capture.json").write_text(json.dumps(report, indent=2) + "\n")
        print(task, before, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/behavior-views"))
    parser.add_argument(
        "--renderer", choices=["mujoco", "blender", "both"], default="both"
    )
    parser.add_argument("--task", choices=POSES)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--r1-appearance", choices=PROFILES, default="hardware")
    parser.add_argument("--cloth", choices=["auto", "panels", "flex"], default="auto")
    a = parser.parse_args()
    if a.cloth == "flex" and a.task != "taking_clothes_off_the_line":
        parser.error("Use --cloth flex with --task taking_clothes_off_the_line")
    for name in [a.task] if a.task else POSES:
        capture(
            name,
            a.out,
            a.width,
            a.height,
            a.renderer,
            a.samples,
            a.r1_appearance,
            a.cloth,
        )
