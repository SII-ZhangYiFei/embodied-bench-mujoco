"""Stack estimates using head RGB only. No source action or terminal outcome is an input."""

import argparse
import json
from pathlib import Path

import numpy as np

from .dojo_demo import CACHE, sha, vector
from .dojo_demo_poses import PUSH, STACK, TABLE, Camera, rgb


def segments(img, bg):
    from scipy.ndimage import label

    mask = np.max(abs(img - bg), axis=2) > 24
    mask[:160] = False
    mask[335:] = False
    components, _n = label(mask)
    starts = []
    for k in np.flatnonzero(np.bincount(components.ravel())[1:] >= 165) + 1:
        y, x = np.nonzero(components == k)
        top = y.min()
        starts.append([float(np.median(x[y < top + 9]) + 0.5), float(top + 7)])
    return mask, starts


def cube(cam, uv, grad, mask, size):
    from scipy.ndimage import map_coordinates

    z = TABLE + size
    center = cam.plane(np.array([uv]), z)[0, :2]
    # Three orthogonal visible faces. Use outer edges and top face ridges.
    # The flat top of the pinned visual mesh spans ~72.4% of the width.
    # Approximate the rounded edge by its 45 degree tangent.
    inset = 0.138 * size * (1 - 1 / np.sqrt(2))
    h = size / 2 - inset
    z -= inset
    floor = TABLE + inset
    near = -np.sign(center[0])
    far = -near
    edges = np.array(
        [
            [[-h, h, z], [h, h, z]],
            [[-h, -h, z], [h, -h, z]],
            [[far * h, h, z], [far * h, -h, z]],
            [[near * h, h, z], [near * h, -h, z]],
            [[far * h, -h, z], [far * h, -h, floor]],
            [[near * h, h, z], [near * h, h, floor]],
            [[near * h, -h, floor], [far * h, -h, floor]],
            [[near * h, h, floor], [near * h, -h, floor]],
        ]
    )
    # Search starts come from foreground components, independent of robot movement.
    offsets = np.stack(
        np.meshgrid(np.arange(-18, 19, 2), np.arange(-18, 19, 2)), axis=-1
    ).reshape(-1, 2)
    xy = offsets + center
    uv1 = cam.project(np.pad(xy, ((0, 0), (0, 1)))[:, None, None, :] + edges)

    def samples(uv, mat):
        return map_coordinates(
            mat, uv[..., ::-1].transpose(uv.ndim - 1, *range(uv.ndim - 1)), order=1
        )

    alpha = np.linspace(0.12, 0.88, 7)
    points = (
        uv1[:, :, 0, None, :]
        + alpha[None, None, :, None] * (uv1[:, :, 1, None, :] - uv1[:, :, 0, None, :])
        - 0.5
    )
    edge = samples(points, grad).mean(axis=-1)
    score = np.average(edge, axis=1, weights=[2, 1, 2, 1, 0.7, 0.7, 1.5, 1.5])
    j = np.argmax(score)
    inside = (
        np.array(np.meshgrid(*[np.linspace(-h + 3, h - 3, 8)] * 2)).reshape(2, -1).T
    )
    top = cam.project(np.column_stack([xy[j] + inside, np.full(len(inside), z)])) - 0.5
    coverage = samples(top, mask.astype(float)).mean()
    return {
        "top_xy_mm": vector(xy[j]),
        "edge": float(score[j]),
        "coverage": float(coverage),
    }


def estimate(cam, img, bg):
    mask, starts = segments(img, bg)
    if len(starts) != 3:
        return {
            "skip_reason": "foreground_component_count",
            "component_count": len(starts),
        }
    grad = np.hypot(*np.gradient(img.astype(float), axis=(0, 1)))
    grad = np.minimum(np.max(grad, axis=-1), 48)
    fits = {s: [cube(cam, uv, grad, mask, s) for uv in starts] for s in (30, 35, 40)}
    scores = {s: float(np.mean([x["edge"] for x in fits[s]])) for s in fits}
    size = max(scores, key=scores.get)
    checks = fits[size]
    valid = all(x["coverage"] >= 0.6 and x["edge"] >= 12 for x in checks)
    return {
        "checks": checks,
        "skip_reason": None if valid else "weak_outline_or_occlusion",
        "size_mm": size,
        "score_by_size": scores,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=CACHE)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    cam = Camera(json.loads(args.calibration.read_text()))
    bg = np.median(np.stack([rgb(args.root, i) for i in list(PUSH)[:20]]), axis=0)
    with args.output.open("x") as f:
        for i in STACK:
            r = estimate(cam, rgb(args.root, i), bg)
            r.update(
                episode=i, head_sha256=sha(args.root / f"{i:06d}.head"), rgb_only=True
            )
            print(
                json.dumps(r, allow_nan=False, separators=(",", ":")),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    main()
