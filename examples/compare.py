"""Paired offscreen replays. Both simulations receive identical recorded actions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from emb.dojo import RoboDojo
from emb.libero import Libero


def compare(key):
    dojo = key == "stack_blocks"

    def make(mode):
        if dojo:
            return RoboDojo("stack_blocks", physics=mode)
        suite, task = key.rsplit("_", 1)
        return Libero(suite, int(task), physics=mode)

    rate = 25 if dojo else 20
    src = "stack_blocks" if dojo else "libero_goal_6"
    actions = np.load(f"examples/{src}.npy", allow_pickle=False)
    cam = "cam_head" if dojo else "agentview"
    dst = Path("artifacts") / (key + "-comparison.mp4")
    dst.parent.mkdir(exist_ok=True)
    first = [None, None]
    font = ImageFont.load_default(size=16)
    small = ImageFont.load_default(size=13)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "640x400",
        "-r",
        str(rate),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    with (
        make("baseline") as left,
        make("reference") as right,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc,
    ):
        left.reset()
        right.reset()
        # Verify the second constructor did not modify the first MjModel.
        if left.model is right.model:
            raise RuntimeError("shared model")
        for i, action in enumerate(actions, 1):
            frame = Image.new("RGB", (640, 400), "#101c28")
            draw = ImageDraw.Draw(frame)
            for j, e in enumerate([left, right]):
                _, _, done, _, _ = e.step(action)
                if done and first[j] is None:
                    first[j] = i
                frame.paste(Image.fromarray(e.render(cam, 320)), (320 * j, 40))
                x = 320 * j + 12
                draw.text(
                    (x, 11),
                    e.physics.upper(),
                    fill="#f4faf7" if not j else "#70e6c6",
                    font=font,
                )
                if first[j]:
                    draw.text(
                        (x + 195, 12), f"PASS @ {first[j]}", fill="#70e6c6", font=small
                    )
            draw.text((12, 371), key, fill="#f4faf7", font=font)
            draw.text(
                (626, 380),
                f"{i} / {len(actions)}     {i / rate:.2f} s",
                anchor="rm",
                fill="#ccd8e0",
                font=small,
            )
            proc.stdin.write(frame.tobytes())
    if proc.returncode:
        raise RuntimeError("video encoding failed")
    print(json.dumps({"task": key, "first_success": first, "frames": len(actions)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "task",
        choices=["libero_goal_6", "plus_goal_151", "pro_goal_02_6", "stack_blocks"],
    )
    compare(p.parse_args().task)
