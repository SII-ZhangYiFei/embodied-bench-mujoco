"""Side-by-side replay of an estimated reset. Only renders the local MuJoCo scene."""

import argparse
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from emb.dojo import RoboDojo

from .dojo_demo import CACHE, PROFILES, read, require
from .dojo_demo_cross import methods, object_resets, setup


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=CACHE)
    ap.add_argument("--estimates", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--episode", type=int, default=2900)
    ap.add_argument(
        "--method",
        choices=["local_rgb", "first_rgb", "grasp_fk", "independent_rgb"],
        default="local_rgb",
    )
    args = ap.parse_args()
    rec = next(
        r
        for r in map(json.loads, args.estimates.read_text().splitlines())
        if r["episode"] == args.episode
    )
    require(
        (args.method, None) in methods(rec),
        "insufficient visual evidence or invalid method",
    )
    task, template, poses = object_resets(rec, args.method)
    _, actions = read(args.root, args.episode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    require(not args.output.exists(), "output exists")
    cmd = [
        "ffmpeg",
        "-n",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x576",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "2",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    title = ImageFont.load_default(size=23)
    body = ImageFont.load_default(size=19)
    views = []
    with ExitStack() as stack:
        for profile in PROFILES:
            env = stack.enter_context(RoboDojo(task, physics=profile))
            setup(env, template, poses)
            env.model.cam("cam_head").fovy[0] = np.degrees(
                2 * np.arctan(240 / 288.13254097)
            )
            renderer = stack.enter_context(mujoco.Renderer(env.model, 480, 640))
            views.append((profile, env, renderer))
        proc = stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE))
        for step, action in enumerate(actions, 1):
            frame = Image.new("RGB", (1280, 576), (21, 28, 42))
            draw = ImageDraw.Draw(frame)
            draw.text(
                (18, 540),
                f"RoboDojo   /   {task}   /   episode {args.episode}      ·      Estimated reset ({args.method})      ·      MuJoCo {mujoco.__version__}",
                font=body,
                fill="#d4deeb",
            )
            draw.text(
                (1120, 540), f"{step:03} / {len(actions)}", font=body, fill="#f6f8fb"
            )
            for i, (profile, env, renderer) in enumerate(views):
                _, _, success, _, info = env.step(action)
                renderer.update_scene(env.data, camera="cam_head")
                frame.paste(Image.fromarray(renderer.render()), (i * 640, 48))
                draw.text(
                    (18 + i * 640, 11),
                    profile.upper(),
                    font=title,
                    fill=["#a3d6ff", "#ffc691"][i],
                )
                status = "Success" if success else "Unmet"
                draw.text(
                    (355 + i * 640, 13),
                    f"Goal   {status}      Score   {info['score']}",
                    font=body,
                    fill="#7effaa" if success else "#e1e7f1",
                )
            draw.line([(640, 0), (640, 527)], fill="#1d2537", width=2)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("video encoding failed")
        for p, e, _ in views:
            print(p, e.steps, e.score, e.evaluate())


if __name__ == "__main__":
    main()
