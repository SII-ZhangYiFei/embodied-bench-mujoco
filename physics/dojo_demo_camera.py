"""Known-pose, idealized pixel-grid check of the T silhouette estimator."""

import argparse
import json
from pathlib import Path

import numpy as np

from .dojo_demo_poses import Camera, push_pose


def render_top(cam, objects):
    """Rasterise the two top planes at the recorded camera resolution."""
    bg = np.full((480, 640, 3), [134, 75, 53], dtype=np.uint8)
    img = bg.copy()
    for name, (x, y, yaw) in objects.items():
        top = name == "t"
        # Compute a conservative ROI from projected corners.
        pts = cam.project(
            np.array(
                [
                    [x + dx, y + dy, 780 if top else 765]
                    for dx in (-65, 65)
                    for dy in (-65, 65)
                ]
            )
        )
        left, up = np.maximum([0, 0], np.floor(pts.min(axis=0)).astype(int))
        right, down = np.minimum([640, 480], np.ceil(pts.max(axis=0)).astype(int))
        uv = (
            np.array(np.meshgrid(np.arange(left, right), np.arange(up, down)))
            .reshape(2, -1)
            .T
        )
        xyz = cam.plane(uv + 0.5, 780 if top else 765)
        co, si = np.cos(yaw), np.sin(yaw)
        u, v = ((xyz[:, :2] - [x, y]) @ np.array([[co, -si], [si, co]])).T
        inside = ((u >= -40) & (u <= -20) & (abs(v) <= 30)) | (
            (u >= -20) & (u <= 40) & (abs(v) <= 10)
        )
        if not top:
            inside = ((u >= -42) & (u <= -22) & (abs(v) <= 34)) | (
                (u >= -22) & (u <= 42) & (abs(v) <= 10)
            )
        img[uv[inside, 1], uv[inside, 0]] = [246, 76, 96] if top else [99, 98, 97]
    return img, bg


def experiment(cam, n=100, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        poses = {
            name: np.array(
                [
                    sign * rng.uniform(80, 430),
                    rng.uniform(-245, -105),
                    rng.uniform(-np.pi, np.pi),
                ]
            )
            for sign, name in ((-1, "t"), (1, "target_t"))
        }
        if i % 2:
            for p in poses.values():
                p[0] *= -1
        fit = push_pose(cam, *render_top(cam, poses))
        for name, (x, y, yaw) in poses.items():
            pred = fit[name]
            result = {
                "trial": i,
                "body": name,
                "true_pose_mm_rad": [x, y, yaw],
                "fit": pred,
            }
            if pred:
                result["xy_mm"] = float(
                    np.linalg.norm([pred["x_mm"] - x, pred["y_mm"] - y])
                )
                result["yaw_deg"] = float(
                    abs(np.rad2deg(np.angle(np.exp(1j * (pred["yaw_rad"] - yaw)))))
                )
            yield result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    cam = Camera(json.loads(args.calibration.read_text()))
    with args.output.open("x") as f:
        for row in experiment(cam):
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)


if __name__ == "__main__":
    main()
