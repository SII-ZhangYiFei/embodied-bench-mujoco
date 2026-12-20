"""Render the complete recorded command sequence, including the return motion."""

import subprocess
import sys
from pathlib import Path

import numpy as np

from emb.dojo import RoboDojo
from emb.libero import Libero


def record(name):
    if name == "stack_blocks":
        env = RoboDojo("stack_blocks")
        fps = 25
        views = ["cam_head", "cam_right_wrist"]
    elif name == "libero_goal_6":
        env = Libero("libero_goal", 6)
        fps = 20
        views = env.cameras
    else:
        raise ValueError(name)
    Path("artifacts").mkdir(exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "768x384",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        f"artifacts/{name}.mp4",
    ]
    with env, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        env.reset()
        for action in np.load(f"examples/{name}.npy", allow_pickle=False):
            _, _, success, _, info = env.step(action)
            frame = np.hstack([env.render(cam, 384) for cam in views])
            proc.stdin.write(frame.tobytes())
        print(name, env.steps, info)
    if proc.returncode or not success:
        raise RuntimeError("failed recording or replay")


if __name__ == "__main__":
    record(sys.argv[1])
