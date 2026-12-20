"""Fetch first-frame wrist views and read calibration without accessing robot data."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .dojo_demo import CACHE, LEROBOT, require, sha
from .dojo_demo_fetch import fetch, first_frame
from .dojo_demo_poses import PUSH, STACK

SIDES = ("left", "right")


def image_path(root, i, side):
    return root / f"{i:06d}.{side}.png"


def download(root, i, side):
    url = f"{LEROBOT}/videos/chunk-002/observation.images.cam_{side}_wrist/episode_{i:06d}.mp4"
    f = fetch(url, root / f"{i:06d}.{side}.head", True)
    out = image_path(root, i, side)
    if not out.is_file():
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-threads",
                "1",
                "-loglevel",
                "error",
                "-f",
                "obu",
                "-i",
                "-",
                "-frames:v",
                "1",
                "-threads",
                "1",
                str(out),
            ],
            input=first_frame(f.read_bytes()),
            check=True,
        )
    return i, side


def check_first_frames(root, cal):
    from io import BytesIO

    import h5py
    from PIL import Image

    for name, i in [("stack", 2900), ("push", 2602)]:
        with h5py.File(root / f"{name}.h5") as f:
            for side in SIDES:
                d = f["vision/cam_" + side + "_wrist"]
                jpeg = np.array(
                    Image.open(BytesIO(bytes(d["colors"][0]))).convert("RGB")
                )
                with Image.open(image_path(root, i, side)) as img:
                    err = float(
                        np.mean(abs(np.array(img.convert("RGB"), dtype=float) - jpeg))
                    )
                require(err < 10, "camera image mismatch")
                cal[f"{name}_{side}_mae"] = err
    return cal


def calibration(root):
    import h5py

    cal = {}
    for name in ["stack", "push"]:
        raw = root / f"{name}.h5"
        with h5py.File(raw) as f:
            cal[name + "_sha256"] = sha(raw)
            for side in SIDES:
                d = f["vision/cam_" + side + "_wrist"]
                for k, v in {
                    "K": d["intrinsic_matrix"][:],
                    "pose": d["extrinsic_matrix"][0],
                }.items():
                    if side in cal and k in cal[side]:
                        require(
                            np.allclose(cal[side][k], v, rtol=0, atol=1e-6),
                            "wrist calibration disagreement",
                        )
                    else:
                        cal.setdefault(side, {})[k] = v.tolist()
    return cal


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=CACHE)
    ap.add_argument("--workers", type=int, choices=range(1, 4), default=2)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cal = calibration(args.root)
    jobs = [
        (i, side)
        for pair in zip(STACK, PUSH, strict=True)
        for i in pair
        for side in SIDES
    ]
    with ThreadPoolExecutor(args.workers) as pool:
        for result in pool.map(lambda j: download(args.root, *j), jobs):
            print(*result, flush=True)
    args.output.write_text(
        json.dumps(check_first_frames(args.root, cal), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
