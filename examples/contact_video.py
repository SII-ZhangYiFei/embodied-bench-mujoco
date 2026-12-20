"""Side-by-side diagnostic views of physical contacts under identical commands."""

import subprocess
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from emb.diagnostics import deepest
from emb.dojo import RoboDojo
from physics.dojo_reset import repaired


def aim(env, eye, at, angle):
    camera = env.model.camera("agentview")
    z = np.subtract(eye, at)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    camera.pos[:] = eye
    camera.fovy[0] = angle
    mj.mju_mat2Quat(camera.quat, np.stack([x, np.cross(z, x), z], axis=1).ravel())
    mj.mj_forward(env.model, env.data)


def render(shelf):
    task = "make_toast" if shelf else "make_kong"
    episode = 36 if shelf else 4
    dst = Path("artifacts") / (task + "-contacts.mp4")
    dst.parent.mkdir(exist_ok=True)
    names = (
        ("Original collision shelf", "Open-slot collision shelf")
        if shelf
        else ("Box fingertips", "USD convex fingertips")
    )
    with ExitStack() as stack:
        a = stack.enter_context(RoboDojo(task))
        a.reset(episode)
        if shelf:
            b, _ = stack.enter_context(repaired(task, episode))
        else:
            b = stack.enter_context(RoboDojo(task, peer_fingers="usd"))
            b.reset(episode)
        if shelf:
            p = a.pose("bread_shelf")[:3]
            view = (p + [0.26, -0.43, 0.25], p + [0, 0, 0.04], 36)
        else:
            view = ([0.22, -0.36, 1.14], [-0.04, 0.03, 0.816], 34)
        for e in (a, b):
            aim(e, *view)
        ffmpeg = stack.enter_context(
            subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "800x490",
                    "-r",
                    "12.5",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(dst),
                ],
                stdin=subprocess.PIPE,
            )
        )
        font = ImageFont.load_default(size=18)
        for i in range(36 if shelf else 72):
            img = Image.new("RGB", (800, 490), "#122831")
            pen = ImageDraw.Draw(img)
            for j, e in enumerate((a, b)):
                if i:
                    e.step(e.neutral)
                img.paste(Image.fromarray(e.render("agentview", 400)), (j * 400, 44))
                color = "#f7f7ec" if not j else "#6ce5cb"
                pen.text((j * 400 + 16, 12), names[j], fill=color, font=font)
                if shelf:
                    value = deepest(e).get("depth_mm", 0)
                    label = f"Max overlap  {value:.2f} mm"
                else:
                    up = e.data.body(f"mahjong{e.tile + 5}_0").xmat[-1]
                    label = f"Tile normal z  {up:+.2f}"
                pen.text((j * 400 + 16, 456), label, fill=color, font=font)
                pen.text(
                    (j * 400 + 306, 456), f"{i * 0.04:.2f} s", fill="#bdc9ce", font=font
                )
            for _ in range(9 if i in (0, 35 if shelf else 71) else 1):
                ffmpeg.stdin.write(img.tobytes())
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError("encoding failed")
    print(dst)


if __name__ == "__main__":
    render(True)
    render(False)
