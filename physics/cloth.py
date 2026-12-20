"""Pull a small patch with bounded spring forces, release, and check the free fall."""

import argparse
import json
import subprocess
from contextlib import contextmanager, nullcontext
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.bddl_cloth import TASKS, vertices
from emb.bddl_scene import BDDLScene


def ramp(t):
    x = np.clip(t, 0, 1)
    return x * x * (3 - 2 * x)


@contextmanager
def record(path, m, d, p, grab):
    width, height = 800, 600
    c = mj.MjvCamera()
    c.lookat[:] = [-0.04, 0, 0.80]
    c.distance = 3.34
    c.azimuth = 116 if m.nflex == 5 else 64
    c.elevation = -31
    detail = mj.MjvCamera()
    detail.azimuth = 145
    m.vis.global_.fovy = 36
    m.vis.global_.offwidth = width
    m.vis.global_.offheight = height
    opt = mj.MjvOption()
    opt.geomgroup[0] = 0
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{2 * width}x{height}",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "3",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        "-y",
        str(path),
    ]
    with (
        mj.Renderer(m, height, width) as r,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc,
    ):

        def frame(t):
            detail.lookat[:] = p.mean(0)
            tilt = ramp((t - 2.1) / 1.15)
            detail.elevation = -18 - 68 * tilt
            detail.distance = (0.88 if m.nflex == 2 else 0.68) + 0.29 * tilt
            frames = []
            for cam in (c, detail):
                r.update_scene(d, camera=cam, scene_option=opt)
                if 0.45 <= t < 3.15:
                    # A visual cue for the externally pulled patch.
                    scene = r.scene
                    mark = scene.geoms[scene.ngeom]
                    mj.mjv_initGeom(
                        mark,
                        mj.mjtGeom.mjGEOM_SPHERE,
                        np.full(3, 0.014),
                        p[grab].mean(0) + [0, 0, 0.014],
                        np.eye(3).ravel(),
                        np.array([1, 0.77, 0.08, 1], dtype=np.float32),
                    )
                    scene.ngeom += 1
                frames.append(r.render())
            proc.stdin.write(np.hstack(frames).tobytes())

        yield frame
    if proc.returncode:
        raise RuntimeError("ffmpeg failed")


def probe(e, video=None, *, coarse=False):
    e.reset(0)
    m, d = e.model, e.data
    if coarse:
        # Recreate the first flex settings for the timestep/contact comparison.
        m.opt.timestep = 0.002
        m.flex_priority[:] = 0
        m.flex_solref[:, 0] = 0.004
        edge = m.eq_type == mj.mjtEq.mjEQ_FLEX
        m.eq_solref[edge, 0] = 0.004
        m.eq_solimp[edge, :2] = [0.96, 0.995]
        mj.mj_forward(m, d)
    name = "undergarment.n.01_1" if e.task == TASKS[0] else "tank_top.n.01_1"
    i = mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, name)
    rail = next(k for k, v in e.specs.items() if v.get("rail"))
    basket = "hamper.n.02_1"
    b = d.body(basket).xpos.copy()
    p = vertices(m, d, i)
    grab = np.argsort(np.linalg.norm(p - [*p.mean(0)[:2], p[:, 2].max()], axis=1))[:8]
    ids = m.flex_vertbodyid[m.flex_vertadr[i] + grab]
    dofs = m.body_dofadr[ids, None] + np.arange(3)
    start = p[grab].copy()
    dt = m.opt.timestep
    n = round(4 / dt)
    assert n % 100 == 0

    def path(t):
        travel = ramp((t - 0.95) / 1.3)
        lift = 0.38 * ramp((t - 0.45) / 0.5)
        lower = (0.38 + start[:, 2].mean() - 0.54) * ramp((t - 2.25) / 0.85)
        return start + (b - start.mean(0)) * [travel, travel, 0] + [0, 0, lift - lower]

    peak_depth = stretch = peak_force = 0.0
    settled = detached = None
    hanging = [a for a in e.positive if a[0] == "draped"]
    with record(video, m, d, p, grab) if video else nullcontext() as frame:
        for k in range(n + 1):
            t = k * dt
            # mj_step leaves derived quantities at the pre-integration pose.
            mj.mj_fwdPosition(m, d)
            if k == round(0.45 / dt):
                settled = sum(e.test(*a) for a in hanging)
            if (
                t >= 0.45
                and k % round(0.02 / dt) == 0
                and detached is None
                and not e.test("draped", name, rail)
            ):
                detached = round(t, 3)
            if 0.45 <= t < 3.15:
                force = 85 * (path(t) - p[grab]) + 0.24 * (
                    (path(t + dt) - path(t)) / dt - d.qvel[dofs]
                )
                d.xfrc_applied[ids, :3] = np.clip(force, -1, 1)
                peak_force = max(
                    peak_force, np.linalg.norm(d.xfrc_applied[ids, :3].sum(0))
                )
            else:
                d.xfrc_applied[ids, :3] = 0
            active = (d.contact.efc_address >= 0) & (d.contact.flex >= 0).any(axis=1)
            peak_depth = max(peak_depth, -1000 * d.contact.dist[active].min(initial=0))
            stretch = max(
                stretch, 100 * (np.max(d.flexedge_length / m.flexedge_length0) - 1)
            )
            if k == n:
                break
            if frame and k % (n // 100) == 0:
                frame(t)
            mj.mj_step(m, d)
    mj.mj_forward(m, d)
    if not np.isfinite(d.qacc).all():
        raise RuntimeError("Non-finite acceleration")
    return {
        "task": e.task,
        "physics": e.physics,
        "seed": 0,
        "mujoco": mj.__version__,
        "timestep_s": dt,
        "pulled": name,
        "vertices": m.nflexvert,
        "triangles": m.nflexelem,
        "garments": m.nflex,
        "draped_before_pull": settled,
        "first_undraped_s": detached,
        "inside_at_4s": e.test("inside", name, basket),
        "others_draped_at_4s": sum(e.test(*a) for a in hanging if a[1] != name),
        "peak_flex_depth_mm": round(peak_depth, 4),
        "peak_edge_extension_pct": round(stretch, 4),
        "peak_resultant_N": round(peak_force, 4),
        "warnings": int(d.warning.number.sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument(
        "--physics", choices=["baseline", "reference"], default="reference"
    )
    parser.add_argument("--video", type=Path)
    parser.add_argument(
        "--coarse",
        action="store_true",
        help="Use the initial 2 ms flex settings for comparison",
    )
    args = parser.parse_args()
    with BDDLScene(args.task, physics=args.physics) as e:
        print(json.dumps(probe(e, args.video, coarse=args.coarse), indent=2))
