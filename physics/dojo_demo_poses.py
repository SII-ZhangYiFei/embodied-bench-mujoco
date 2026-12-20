"""Offline estimates only. Never substitute these resets into benchmark scores."""

import argparse
import json
from itertools import permutations
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .dojo_demo import CACHE, RoboDojo, path, read, require, sha, vector

# Millimetres in camera calculations, metres in MuJoCo.
TABLE = 765.0
STACK = range(2900, 3000)
PUSH = range(2600, 2700)
RAW_SHA = "b5a7bca9b023ba6c65b3b81b52fbb2c0e87764cd8711be7f9a661fffd33a8cfc"


def rgb(root, i):
    with Image.open(root / f"{i:06d}.png") as img:
        return np.array(img.convert("RGB"))


def calibration(root):
    from io import BytesIO

    import h5py

    state, actions = read(root, 2900)
    raw = root / "stack.h5"
    require(sha(raw) == RAW_SHA, "HDF5 checksum")
    result = {}
    with h5py.File(raw) as f:
        for k, stream in (("state", state), ("action", actions)):
            v = np.concatenate(
                [
                    f[k][side + "_" + col][:]
                    for side in ["left", "right"]
                    for col in ["arm_joint_states", "ee_joint_states"]
                ],
                axis=1,
            )
            require(v.shape == stream.shape, "raw length")
            result[k + "_max_abs"] = float(abs(v - stream).max())
            require(result[k + "_max_abs"] < 1e-6, "channel order")
        d = f["vision/cam_head"]
        first = np.array(Image.open(BytesIO(bytes(d["colors"][0]))).convert("RGB"))
        result.update(
            raw_sha256=RAW_SHA,
            frames=len(actions),
            fps=int(f["additional_info/frequency"][()]),
            av1_jpeg_mae=float(abs(first.astype(float) - rgb(root, 2900)).mean()),
            K=d["intrinsic_matrix"][:].tolist(),
            pose=d["extrinsic_matrix"][0].tolist(),
        )
        require(
            result["fps"] == 25 and result["av1_jpeg_mae"] < 10, "head camera stream"
        )
    return result


class Camera:
    def __init__(self, cal):
        self.k = np.array(cal["K"])
        self.pose = np.array(cal["pose"])
        self.origin = self.pose[:3, 3] * 1000
        self.rot = self.pose[:3, :3] * [1, -1, -1]

    def project(self, xyz):
        v = (xyz - self.origin) @ self.rot @ self.k.T
        return v[..., :2] / v[..., 2:]

    def plane(self, uv, z):
        rays = (
            np.column_stack((uv, np.ones(len(uv))))
            @ np.linalg.inv(self.k).T
            @ self.rot.T
        )
        return self.origin + rays * ((z - self.origin[2]) / rays[:, 2:])


def fk_grasps(env, a):
    # Offline FK readout in a separate MjData. No simulator steps or state injection into the replay.
    d = mujoco.MjData(env.model)
    grasps = []
    for side, offset in [("left", 0), ("right", 7)]:
        pads = []
        for link in (7, 8):
            body = env.model.body(f"{side}_link{link}")
            ids = np.flatnonzero(
                (env.model.geom_bodyid == body.id) & (env.model.geom_priority == 1)
            )
            require(len(ids) == 1, "finger pad")
            pads.append(ids[0])
        q = a[:, offset + 6]
        for frame in np.flatnonzero((q[:-1] > 0.6) & (q[1:] <= 0.6)) + 1:
            joints = a[frame].reshape(2, 7)
            d.qpos[:16] = np.column_stack(
                [joints[:, :6], joints[:, 6] * 0.044, joints[:, 6] * 0.044]
            ).ravel()
            mujoco.mj_forward(env.model, d)
            grasps.append((int(frame), d.geom_xpos[pads].mean(axis=0) * 1000))
    require(len(grasps) == 3, "grasp count")
    return np.array([p for _, p in sorted(grasps)])


def stack_pose(cam, env, a, img, bg):
    from scipy.ndimage import map_coordinates

    hands = fk_grasps(env, a)
    g = float(a[:, [6, 13]].min())
    # Three well separated observed clusters. The mapping is a hypothesis checked against projected edges.
    size = (30, 35, 40)[int(np.argmin(abs(np.array([0.253, 0.299, 0.345]) - g)))]
    z = TABLE + size
    measured = []
    for xy in hands[:, :2]:
        # Register top face to local colour gradients in the rectified image.
        offsets = np.stack(np.meshgrid(np.arange(-38, 39), np.arange(-38, 39)), axis=-1)
        uv = cam.project(np.dstack([xy + offsets, np.full(offsets.shape[:2], z)])) - 0.5

        def warp(im, uv=uv):
            return np.dstack(
                [
                    map_coordinates(c, uv[..., ::-1].transpose(2, 0, 1), order=1)
                    for c in im.transpose(2, 0, 1)
                ]
            )

        square = warp(img.astype(float))
        diff = np.max(abs(square - warp(bg)), axis=-1)
        dx, dy = [np.linalg.norm(t, axis=2) for t in np.gradient(square, axis=(1, 0))]
        cx, cy = np.meshgrid(np.arange(24, 53), np.arange(24, 53))
        h = size // 2
        samples = np.arange(-h + 3, h - 2)
        score = np.zeros_like(cx, dtype=float)
        for sign in [-1, 1]:
            score += np.minimum(
                dx[(cy[..., None] + samples), (cx + sign * h)[..., None]], 35
            ).mean(axis=-1)
            score += np.minimum(
                dy[(cy + sign * h)[..., None], cx[..., None] + samples], 35
            ).mean(axis=-1)
        row, col = np.unravel_index(np.argmax(score), score.shape)
        x, y = int(cx[row, col]), int(cy[row, col])
        offset = np.array([x - 38, y - 38])
        visible = float(
            (diff[y - h + 3 : y + h - 2, x - h + 3 : x + h - 2] > 24).mean()
        )
        measured.append(
            {
                "top_xy_mm": vector(xy + offset),
                "edge": float(score.max()),
                "coverage": visible,
                "offset_mm": float(np.linalg.norm(offset)),
            }
        )
    anchor = np.array([env.initial[f"block_{k}"][:2] * 1000 for k in range(3)])
    mismatch = min(
        np.linalg.norm(anchor[list(order)] - hands[:, :2], axis=1).mean()
        for order in permutations(range(3))
    )
    return {
        "fk_mm": vector(hands),
        "size_mm": size,
        "grip_min": g,
        "checks": measured,
        "layout0_mean_xy_mm": float(mismatch),
    }


def fit_t(points, *, cushion=False):
    # USD geometry uses an 84 x 68 mm gray target and an 80 x 60 mm red T.
    from scipy.optimize import minimize

    c = points.mean(axis=0)
    axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    a = np.arctan2(axis[1], axis[0])
    # Include background samples, otherwise an occluded sliver can fit as well as a full outline.
    grid = (
        np.array(np.meshgrid(np.arange(-64, 65, 2), np.arange(-64, 65, 2)))
        .reshape(2, -1)
        .T
        + points[0]
        + 2 * np.round((c - points[0]) / 2)
    )

    def inside(p, u, v, ang):
        x, y = (p - [u, v]).T
        co, si = np.cos(ang), np.sin(ang)
        dx, dy = x * co + y * si, y * co - x * si
        if cushion:
            return np.minimum(
                np.maximum(abs(dx + 32) - 10, abs(dy) - 34),
                np.maximum(abs(dx - 10) - 32, abs(dy) - 10),
            )
        return np.minimum(
            np.maximum(abs(dx + 30) - 10, abs(dy) - 30),
            np.maximum(abs(dx - 10) - 30, abs(dy) - 10),
        )

    def loss(v):
        # Smooth coverage, fixed area.
        return -np.clip(0.5 - inside(points, *v) / 3, 0, 1).sum()

    starts = [np.r_[c + 10 * sign * axis, a + (sign < 0) * np.pi] for sign in (-1, 1)]
    best = min(
        [
            minimize(
                loss,
                s,
                method="Powell",
                options={"xtol": 0.02, "ftol": 1e-5, "maxiter": 30},
            )
            for s in starts
        ],
        key=lambda r: r.fun,
    )
    x, y, th = best.x
    th = np.arctan2(np.sin(th), np.cos(th))
    area = 4 * np.count_nonzero(inside(grid, x, y, th) <= 0)
    # Symmetric coverage measured on the 2 mm grid.
    matched = np.count_nonzero(inside(points, x, y, th) <= 0) * 4
    return {
        "x_mm": float(x),
        "y_mm": float(y),
        "yaw_rad": float(th),
        "iou": float(matched / max(1, area + len(points) * 4 - matched)),
        "area_mm2": len(points) * 4,
    }


def push_pose(cam, img, bg):
    from scipy.ndimage import label, map_coordinates

    result = {}
    for name, z in [("t", 780), ("target_t", 765)]:
        xy = np.stack(
            np.meshgrid(np.arange(-506, 507, 2), np.arange(-310, -39, 2)), axis=-1
        )
        uv = cam.project(np.dstack([xy, np.full(xy.shape[:2], z)])) - 0.5

        def warp(im, uv=uv):
            return np.array(
                [
                    map_coordinates(c, uv[..., ::-1].transpose(2, 0, 1), order=1)
                    for c in im.transpose(2, 0, 1)
                ]
            )

        raw = warp(img.astype(float))
        delta = np.max(abs(raw - warp(bg)), axis=0)
        r, g, b = raw
        if name == "t":
            mask = (r > 180) & (r - g > 70) & (r - b > 70)
        else:
            mask = (
                (np.max(raw, axis=0) - np.min(raw, axis=0) < 35)
                & (delta > 20)
                & (g > 50)
            )
        labels, n = label(mask)
        if not n:
            result[name] = None
            continue
        idx = np.bincount(labels.ravel())[1:].argmax() + 1
        component = xy[labels == idx]
        result[name] = (
            None
            if len(component) < 100
            else fit_t(component, cushion=name == "target_t")
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=CACHE)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    cal = calibration(root)
    cam = Camera(cal)
    bg = np.median(
        np.stack([rgb(root, i) for i in list(STACK)[:20] + list(PUSH)[:20]]), axis=0
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out, RoboDojo("stack_blocks") as env:
        env.reset(0)
        for i in [*STACK, *PUSH]:
            img = rgb(root, i)
            _, a = read(root, i)
            estimate = (
                stack_pose(cam, env, a, img, bg)
                if i in STACK
                else push_pose(cam, img, bg)
            )
            r = dict(
                episode=i,
                head_sha256=sha(root / f"{i:06d}.head"),
                source_sha256=sha(path(root, i)),
                **estimate,
            )
            print(
                json.dumps(r, allow_nan=False, separators=(",", ":")),
                file=out,
                flush=True,
            )
    args.output.with_suffix(".calibration.json").write_text(
        json.dumps(cal, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
