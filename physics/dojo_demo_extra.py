"""Independent multiview reset estimates. No robot vectors or rollout logs are inputs."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .dojo_demo import CACHE, require, sha, vector
from .dojo_demo_poses import PUSH, STACK, TABLE, Camera, fit_t, push_pose
from .dojo_demo_wrist import SIDES, image_path

VIEWS = ("head", *SIDES)


def picture(root, i, v):
    p = root / f"{i:06d}.png" if v == "head" else image_path(root, i, v)
    with Image.open(p) as im:
        return np.array(im.convert("RGB"))


@lru_cache(maxsize=6)
def background(root, v, stack):
    # Use the other task so none of the target sequence's actions or later frames enter the fit.
    samples = [picture(root, i, v) for i in list(PUSH if stack else STACK)[:20]]
    return np.median(np.stack(samples), axis=0).astype(np.float32)


def sample(a, uv):
    from scipy.ndimage import map_coordinates

    return map_coordinates(
        a, np.moveaxis(uv[..., ::-1], -1, 0), order=1, mode="constant", cval=0.0
    )


def top(cam, xy, z):
    return (
        cam.project(np.concatenate((xy, np.full((*xy.shape[:-1], 1), z)), axis=-1))
        - 0.5
    )


def features(image, bg):
    delta = image - bg
    dy, dx = np.gradient(delta, axis=(0, 1))
    gradient = np.clip(np.hypot(dx, dy).max(axis=2), 0, 48)
    coverage = np.clip((np.max(abs(delta), axis=2) - 10) / 18, 0, 1)
    # A darkened patch of tabletop is often a shadow, not another top face.
    coverage[image.sum(axis=2) < 0.65 * bg.sum(axis=2)] = 0
    return coverage, gradient


def edge_scores(cam, xy, side, view):
    mask, grad = view
    # Inset the template for the curved visual edges of the published blocks.
    inset = 0.138 * side * (1 - 1 / np.sqrt(2))
    h = side / 2 - inset
    bottom, z = TABLE + inset, TABLE + side - inset
    pts = np.array(
        [
            [-h, h, z],
            [h, h, z],
            [h, -h, z],
            [-h, -h, z],
            [-h, h, bottom],
            [-h, -h, bottom],
            [h, -h, bottom],
        ]
    )
    corners = np.broadcast_to(pts, (len(xy), *pts.shape)).copy()
    corners[:, :, 0] *= np.where(xy[:, 0] > cam.origin[0], 1, -1)[:, None]
    corners[:, :, :2] += xy[:, None, :]
    u = cam.project(corners) - 0.5
    a, b = u[:, [0, 3, 1, 0, 2, 0, 5, 4]], u[:, [1, 2, 2, 3, 6, 4, 6, 5]]
    rays = (
        a[:, :, None, :]
        + (b - a)[:, :, None, :] * np.linspace(0.12, 0.88, 7)[None, None, :, None]
    )
    strength = sample(grad, rays).mean(axis=2)
    score = np.average(strength, axis=1, weights=[2, 1, 2, 1, 0.7, 0.7, 1.5, 1.5])
    interior = np.array(np.meshgrid(*[np.linspace(-h + 3, h - 3, 5)] * 2)).reshape(
        1, -1, 2
    )
    area = sample(mask, top(cam, xy[:, None, :] + interior, z)).mean(axis=1)
    return score, area


def combine(xy, views, cams, side):
    edge, coverage = np.array(
        [edge_scores(cams[k], xy, side, views[k]) for k in VIEWS]
    ).transpose(1, 2, 0)
    # Keep partly occluded views from suppressing a strong observation in another camera.
    per_view = edge * np.sqrt(coverage)
    score = 0.7 * per_view.max(axis=1) + 0.3 * per_view.sum(axis=1)
    return score, edge, coverage


def select_peaks(xy, score, side):
    keep = []
    for j in np.argsort(-score):
        if score[j] <= 0:
            break
        # Require a 10 mm visual gap between footprints so the side or
        # shadow of one cube cannot count as the next candidate.
        if all(np.max(abs(xy[j] - xy[k])) >= side + 10 for k in keep):
            keep.append(j)
            if len(keep) == 4:
                break
    return keep


def stack(views, cams):
    grid = (
        np.array(np.meshgrid(np.arange(-450, 451, 4), np.arange(-250, 1, 4)))
        .reshape(2, -1)
        .T
    )
    mask = (
        np.max(
            [sample(views[v][0], top(cams[v], grid, TABLE + 35)) for v in VIEWS], axis=0
        )
        > 0.3
    )
    rough = grid[mask]
    fits = {}
    if len(rough) < 3:
        return {"skip_reason": "no_foreground", "rgb_only": True}
    for side in (30, 35, 40):
        score, *_ = combine(rough, views, cams, side)
        ids = select_peaks(rough, score, side)
        if len(ids) < 3:
            continue
        offsets = np.array(np.meshgrid(*[np.arange(-4, 5)] * 2)).reshape(2, -1).T
        fine = (rough[ids, None, :] + offsets).reshape(-1, 2)
        ok = (abs(fine[:, 0]) <= 450) & (fine[:, 1] >= -250) & (fine[:, 1] <= 0)
        fine = fine[ok]
        score, edge, coverage = combine(fine, views, cams, side)
        keep = select_peaks(fine, score, side)
        if len(keep) < 3:
            continue
        checks = []
        for j in keep[:3]:
            best = np.argmax(edge[j] * np.sqrt(coverage[j]))
            checks.append(
                {
                    "top_xy_mm": fine[j].tolist(),
                    "edge_by_view": vector(edge[j]),
                    "coverage_by_view": vector(coverage[j]),
                    "best_view": VIEWS[best],
                    "score": float(score[j]),
                    "visible": bool(edge[j, best] >= 12 and coverage[j, best] >= 0.6),
                }
            )
        ratio = float(score[keep[3]] / score[keep[2]]) if len(keep) > 3 else 0.0
        fits[side] = {
            "checks": checks,
            "size_mm": side,
            "competitor_ratio": ratio,
            "visual_score": float(score[keep[:3]].mean()),
        }
    if not fits:
        return {"skip_reason": "fewer_than_three_peaks", "rgb_only": True}
    best = max(fits.values(), key=lambda f: f["visual_score"])
    reason = None
    if not all(c["visible"] for c in best["checks"]):
        reason = "weak_outline_or_occlusion"
    elif any(
        f["visual_score"] >= 0.95 * best["visual_score"]
        for f in fits.values()
        if f is not best
    ):
        reason = "ambiguous_size"
    elif best["competitor_ratio"] > 0.85:
        reason = "ambiguous_fourth_peak"
    return {
        **best,
        "rgb_only": True,
        "skip_reason": reason,
        "score_by_size": {k: f["visual_score"] for k, f in fits.items()},
    }


def push(views, cams, bgs):
    from scipy.ndimage import label

    xy = np.stack(
        np.meshgrid(np.arange(-506, 507, 2), np.arange(-310, -39, 2)), axis=-1
    )
    out = {}
    for name, z in [("t", 780), ("target_t", 765)]:
        masks = {}
        for k in VIEWS:
            uv = top(cams[k], xy, z)
            rgb = np.array([sample(c, uv) for c in views[k].transpose(2, 0, 1)])
            bg = np.array([sample(c, uv) for c in bgs[k].transpose(2, 0, 1)])
            r, g, b = rgb
            if name == "t":
                m = (r > 180) & (r - g > 70) & (r - b > 70)
            else:
                m = (
                    (np.ptp(rgb, axis=0) < 35)
                    & (np.max(abs(rgb - bg), axis=0) > 20)
                    & (g > 50)
                )
            masks[k] = m
        masks["union"] = np.logical_or.reduce(list(masks.values()))
        best = None
        for k, mask in masks.items():
            labels, n = label(mask)
            if not n:
                continue
            idx = np.bincount(labels.ravel())[1:].argmax() + 1
            pts = xy[labels == idx]
            if len(pts) < 300:
                continue
            fit = fit_t(pts, cushion=name == "target_t")
            if best is None or fit["iou"] > best["iou"]:
                best = {**fit, "view": k}
        out[name] = best
    return out


@lru_cache(maxsize=1)
def mixed_background(root):
    return np.median(
        np.stack(
            [picture(root, i, "head") for i in list(STACK)[:20] + list(PUSH)[:20]]
        ),
        axis=0,
    )


def estimate(root, cams, i):
    is_stack = i in STACK
    bgs = {k: background(root, k, is_stack) for k in VIEWS}
    views = {k: picture(root, i, k).astype(np.float32) for k in VIEWS}
    digests = {
        k: sha(root / (f"{i:06d}.head" if k == "head" else f"{i:06d}.{k}.head"))
        for k in VIEWS
    }
    if is_stack:
        r = stack({k: features(views[k], bgs[k]) for k in VIEWS}, cams)
    else:
        r = push(views, cams, bgs)
    # Compute the original head-only acceptance on pixels, never on scores.
    if is_stack:
        from .dojo_demo_rgb import estimate as head_stack

        old = head_stack(cams["head"], views["head"], bgs["head"])
        accepted = old["skip_reason"] is None
    else:
        old = push_pose(cams["head"], views["head"], mixed_background(root))
        accepted = all(old[k] and old[k]["iou"] >= 0.75 for k in ("t", "target_t"))
    return {"episode": i, "camera_sha256": digests, "head_eligible": accepted, **r}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=CACHE)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--wrists", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--count", type=int, default=100)
    args = ap.parse_args()
    require(1 <= args.count <= 100, "count")
    wrists = json.loads(args.wrists.read_text())
    cams = {
        "head": Camera(json.loads(args.calibration.read_text())),
        **{k: Camera(wrists[k]) for k in SIDES},
    }
    with args.output.open("x") as out:
        for j in range(args.count):
            for i in (STACK[j], PUSH[j]):
                r = estimate(args.root, cams, i)
                print(
                    json.dumps(r, separators=(",", ":"), allow_nan=False),
                    file=out,
                    flush=True,
                )


if __name__ == "__main__":
    main()
