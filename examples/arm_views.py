"""Reproduce close-ups of the Panda and X5 on live MuJoCo states."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from emb.blender import render_views
from emb.dojo import RoboDojo
from emb.libero import Libero

# Free cameras are defined in metres with respect to the base plane.
LIBERO = {"libero": "libero_spatial", "pro": "pro_goal_task", "plus": "plus_object"}
DEMO = {"x5": ("stack_blocks", 2900, 80), "peer": ("play_tic_tac_toe", 2100, 80)}
POSES = {
    "libero": [
        (-0.29, 0, 0.32, 1.95, -58, -21),
        (-0.43, 0, 0.52, 1.11, 63, -19),
        (-0.206, -0.01, 0.32, 0.54, 38, -16),
    ],
    "pro": [
        (-0.31, 0, 0.31, 1.98, 61, -19),
        (-0.44, 0, 0.51, 1.16, -80, -24),
        (-0.208, -0.01, 0.32, 0.60, 36, -16),
    ],
    "plus": [
        (-0.28, 0, 0.28, 2.05, -51, -26),
        (-0.41, 0, 0.52, 1.09, 90, -25),
        (-0.15, 0, 0.32, 0.58, 55, -12),
    ],
    "x5": [
        (0, -0.37, 0.135, 1.53, -108, -25),
        (0.155, -0.31, 0.192, 0.94, -150, -20),
        (0.008, -0.16, 0.12, 0.52, -52, -21),
    ],
    "peer": [
        (0, -0.02, 0.24, 2.25, 17, -27),
        (0, 0.33, 0.36, 1.72, 10, -22),
        (-0.17, -0.27, 0.20, 0.92, -40, -20),
    ],
}

FRAMES = {"libero": 55, "plus": 63}


def simulate(which, appearance, demos, lib_demos):
    kwargs = {"physics": "reference", "appearance": appearance}
    if which in LIBERO:
        e = Libero(LIBERO[which], 0, **kwargs)
        actions = [e.neutral] * 10
    else:
        task, index, n = DEMO[which]
        e = RoboDojo(task, **kwargs)
        if demos:
            from physics.dojo_demo import metadata, read

            if metadata(demos)[0][index // 100] != task:
                raise ValueError("Incompatible demonstration")
            actions = read(demos, index)[1][:n]
        else:
            actions = [e.neutral] * 10
    if which in FRAMES and lib_demos:
        from physics.libero_demo import destination, manifest, restore, task_map

        paths = task_map(which, True)
        row = next(
            r for r in manifest(lib_demos) if (LIBERO[which], 0) in paths[r["path"]]
        )
        with np.load(destination(lib_demos, row, 0), allow_pickle=False) as trace:
            restore(e, trace["model"].item(), trace["states"][0], 0)
            actions = trace["actions"][: FRAMES[which]]
            e.demo_source = row["path"]
    else:
        e.reset(0)
    sig = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(e.model, sig))
    history = hashlib.sha256()
    for action in actions:
        e.step(action)
        mj.mj_getState(e.model, e.data, state, sig)
        history.update(state.tobytes())
    return e, history.hexdigest()


def capture(args):
    which = args.robot
    dst = args.out / which
    dst.mkdir(exist_ok=True, parents=True)
    prev = None
    if args.check:
        old, prev = simulate(which, "legacy", args.demos, args.lib_demos)
        old.close()
    env, digest = simulate(which, "hardware", args.demos, args.lib_demos)
    with env as e:
        if prev and prev != digest:
            raise RuntimeError("Appearance changed dynamics")
        base = e.data.body("robot0_link0" if which in LIBERO else "left_base").xpos[2]
        views = {}
        poses = POSES[which]
        if which in DEMO and not args.demos:
            poses = [
                poses[0],
                (-0.3, -0.45, 0.12, 0.83, -136, -22),
                (-0.3, -0.29, 0.15, 0.42, -58, -24),
            ]
        if args.lib_demos and which in FRAMES:
            poses = {
                "libero": [
                    (-0.30, 0.056, 0.26, 1.72, 73, -17),
                    (-0.36, 0.054, 0.343, 1.45, -77, -27),
                    (-0.045, 0.17, 0.146, 0.68, 54, -17),
                ],
                "plus": [
                    (-0.32, -0.05, 0.285, 1.82, -68, -24),
                    (-0.39, -0.09, 0.375, 1.44, 68, -32),
                    (-0.141, -0.214, 0.196, 0.71, 135, -15),
                ],
            }[which]
        for name, (x, y, z, dist, az, el) in zip(
            ("scene", "arm", "hand"), poses, strict=True
        ):
            c = mj.MjvCamera()
            c.lookat[:] = [x, y, z + base]
            c.distance = dist
            c.azimuth = az
            c.elevation = el
            views[name] = c
        e.model.vis.global_.fovy = 32
        frames, report = render_views(
            e,
            views,
            args.width,
            args.height,
            samples=args.samples,
            save_blend=dst / "scene.blend" if args.blend else None,
        )
        for name, img in frames.items():
            Image.fromarray(img).save(dst / f"{name}.png")
        report.update(
            steps=e.steps,
            instruction=e.instruction,
            physics=e.physics,
            appearance=e.appearance,
            trajectory_sha256=digest,
            legacy_sha256=prev,
            demo=DEMO[which][1]
            if which in DEMO and args.demos
            else getattr(e, "demo_source", None),
        )
        (dst / "capture.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("robot", choices=[*LIBERO, *DEMO])
    p.add_argument("--demos", type=Path)
    p.add_argument("--lib-demos", type=Path)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--samples", type=int, default=40)
    p.add_argument("--out", type=Path, default=Path("artifacts/arm-views"))
    p.add_argument("--check", action="store_true")
    p.add_argument("--blend", action="store_true")
    capture(p.parse_args())
