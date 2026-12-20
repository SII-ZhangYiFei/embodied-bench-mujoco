"""Hold the multiview estimator fixed and remove wrist evidence before scoring."""

import argparse
import json
from pathlib import Path

import numpy as np

from .dojo_demo import CACHE
from .dojo_demo_extra import VIEWS, background, features, picture, push, stack
from .dojo_demo_poses import PUSH, STACK, Camera


def head_only(cam, image, bg, is_stack):
    cams = dict.fromkeys(VIEWS, cam)
    if is_stack:
        blank = np.zeros(image.shape[:2], dtype=np.float32)
        views = dict.fromkeys(VIEWS, (blank, blank))
        views["head"] = features(image, bg)
        return stack(views, cams)
    views = dict.fromkeys(VIEWS, bg)
    views["head"] = image
    # Uniform dark wrist planes remove both red and gray silhouettes.
    blank = np.zeros_like(bg)
    for side in ("left", "right"):
        views[side] = blank
    return push(views, cams, dict.fromkeys(VIEWS, bg))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=CACHE)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    cam = Camera(json.loads(args.calibration.read_text()))
    with args.output.open("x") as f:
        for i in [*STACK, *PUSH]:
            rgb = picture(args.root, i, "head").astype(np.float32)
            r = head_only(
                cam, rgb, background(args.root, "head", i in STACK), i in STACK
            )
            print(
                json.dumps({"episode": i, **r}, separators=(",", ":"), allow_nan=False),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    main()
