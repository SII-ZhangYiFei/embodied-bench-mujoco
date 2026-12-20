"""Render an X5 cloth-grasp recording with Cycles, at the source sampling rate."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np

from emb import blender
from emb.adult import SIZED
from emb.dojo import RoboDojo


def prepare(trace, root, *, camera=None):
    with (
        np.load(trace, allow_pickle=False) as states,
        RoboDojo(
            str(states["task"]) if "task" in states else "fold_clothes",
            physics="reference",
            cloth=str(states["cloth"]) if "cloth" in states else "flex",
        ) as env,
    ):
        env.reset(int(states["episode"]) if "episode" in states else 0)
        m, d = env.model, env.data
        cameras = {}
        m.vis.global_.fovy = 34
        for name, target, distance, az, el in [
            ("wide", [-0.036, -0.115, 1.005], 1.365, 102, -26),
            ("detail", [-0.046, -0.18, 0.992], 0.96, 120, -24),
            ("overhead", [0.023, -0.174, 0.842], 1.31, 90, -74),
            ("front", [0.03, -0.147, 0.824], 1.07, 270, -56),
            ("neck", [-0.027, -0.010, 0.768], 0.194, 287, -34),
            ("cuff", [0.276, -0.143, 0.768], 0.157, 149, -18),
            ("pattern", [0.012, -0.136, 0.768], 0.79, 104, -88),
        ]:
            if camera is not None and name == "overhead":
                target, distance, az, el = camera[:3], *camera[3:]
            c = mj.MjvCamera()
            c.lookat[:] = target
            c.distance = distance
            c.azimuth = az
            c.elevation = el
            cameras[name] = c
        cfg = blender.snapshot(env, cameras, root)
        objs = cfg["objects"]
        assert (
            m.nflex
            == (
                2
                if env.cloth
                in (
                    "sewn_contact",
                    "sewn_guard",
                    "sewn_recovery",
                    "sewn_strain",
                    "sewn_panel",
                    *SIZED,
                )
                else 1
            )
            and sum(g.get("mode") == "textile" for g in objs) == 1
        )
        ids = np.array(
            [m.body(g["name"]).id if g.get("mode") != "textile" else 0 for g in objs]
        )

        def transforms():
            mats = np.tile(np.eye(4), (len(ids), 1, 1))
            mats[:, :3, 3] = d.xpos[ids]
            mats[:, :3, :3] = d.xmat[ids].reshape(-1, 3, 3)
            return mats

        local = transforms()
        for mat, g in zip(local, objs, strict=True):
            mat[:3, 3] = mat[:3, :3].T @ (g["pos"] - mat[:3, 3])
            mat[:3, :3] = mat[:3, :3].T @ g["rot"]
        poses = []
        vertices = []
        times = states["time"]
        np.testing.assert_allclose(np.diff(times), 0.04, atol=1e-6)
        for q in states["qpos"]:
            d.qpos[:] = q
            # Poses and flex coordinates need only forward kinematics. Re-solving
            # contacts for a recorded state would add considerable time here.
            mj.mj_kinematics(m, d)
            mj.mj_flex(m, d)
            poses.append(transforms() @ local)
            vertices.append(d.flexvert_xpos[: m.flex_vertnum[0]].copy())
        np.savez(
            root / "motion.npz",
            poses=poses,
            vertices=np.array(vertices, dtype=np.float32),
        )
        return cfg, len(poses)


def render(a):
    root = a.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    camera = getattr(a, "camera", None)
    cfg, n = prepare(a.trace, root, camera=camera)
    view = 3 if a.front else 2 if a.overhead else int(a.detail)
    if getattr(a, "closeup", None):
        view = 4 + ("neck", "cuff", "pattern").index(a.closeup)
    if camera is not None:
        view = 2
    cfg.update(
        width=a.width,
        height=a.height,
        samples=a.samples,
        save=False,
        motion=True,
        optix=getattr(a, "optix", False),
        view=view,
        frames=a.frames or list(range(n)),
    )
    (root / "scene.json").write_text(json.dumps(cfg, allow_nan=False))
    env = os.environ.copy()
    for key in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        s
        for s in env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
        if s and "/.cache/mesa/" not in s
    )
    binary = Path(__file__).resolve().parents[1] / ".cache/blender"
    with (root / "cycles.log").open("w") as log:
        subprocess.run(
            [
                os.environ.get(
                    "BLENDER_BIN", str(binary) if binary.exists() else "blender"
                ),
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "-P",
                Path(blender.__file__).with_name("_cycles.py"),
                "--",
                root,
            ],
            env=env,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if not a.frames:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                "25",
                "-i",
                root / "%04d.png",
                "-frames:v",
                str(n),
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                root / "grasp.mp4",
            ],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, default=Path("artifacts/grip/trace.npz"))
    p.add_argument("--out", type=Path, default=Path("artifacts/grip/video"))
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--detail", action="store_true")
    p.add_argument("--overhead", action="store_true")
    p.add_argument("--front", action="store_true")
    p.add_argument(
        "--closeup",
        choices=("neck", "cuff", "pattern"),
        help="Inspect the garment at the initial layout",
    )
    p.add_argument(
        "--camera",
        nargs=6,
        type=float,
        metavar=("X", "Y", "Z", "DIST", "AZ", "EL"),
        help="Override the preset with a MuJoCo look-at camera (metres and degrees)",
    )
    p.add_argument("--frames", nargs="+", type=int)
    p.add_argument(
        "--optix",
        action="store_true",
        help="Use OptiX for rendering only (default CPU)",
    )
    render(p.parse_args())
