"""Inspect source-camera alignment, contact history and one-factor push_T perturbations."""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from emb.dojo import RoboDojo, angle

from .dojo_demo import CACHE, LEROBOT, SOURCE, read, require, sha, vector
from .dojo_demo_cross import methods, object_resets, setup
from .dojo_demo_fetch import fetch
from .dojo_demo_poses import PUSH, STACK, Camera, push_pose, rgb

CASES = [2602, 2605, 2606]


def raw_check(root, cal):
    import h5py

    p = fetch(
        SOURCE + "/RoboDojo/push_T/arx_x5/data/episode_0000002.hdf5", root / "push.h5"
    )
    state, action = read(root, 2602)
    with h5py.File(p) as f:
        d = f["vision/cam_head"]
        out = {
            "raw_sha256": sha(p),
            "frames": len(action),
            "intrinsics_max_abs": float(
                np.max(abs(d["intrinsic_matrix"][:] - cal["K"]))
            ),
            "pose_max_abs": float(np.max(abs(d["extrinsic_matrix"][0] - cal["pose"]))),
        }
        for k, a in (("state", state), ("action", action)):
            x = np.column_stack(
                [
                    f[k][side + "_" + col][:]
                    for side in ["left", "right"]
                    for col in ["arm_joint_states", "ee_joint_states"]
                ]
            )
            out[k + "_max_abs"] = float(abs(x - a).max())
            require(out[k + "_max_abs"] < 1e-6, "raw alignment")
    return out


def source_trace(root, i, n, cam, bg):
    p = fetch(
        f"{LEROBOT}/videos/chunk-002/observation.images.cam_high/episode_{i:06d}.mp4",
        root / f"{i:06d}.mp4",
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(p),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    frames = {}
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for j in range(n):
            frame = proc.stdout.read(480 * 640 * 3)
            if j % 10 == 0 or j == n - 1:
                img = np.frombuffer(frame, dtype=np.uint8).reshape(480, 640, 3)
                frames[j] = push_pose(cam, img, bg)["t"]
        require(not proc.stdout.read() and not proc.wait(), "video length or ffmpeg")
    return frames, sha(p)


def pose_xy_yaw(env):
    x, y = env.pose("t")[:2] * 1000
    w, a, b, c = env.pose("t")[3:]
    return vector(
        np.array([x, y, np.arctan2(2 * (w * c + a * b), 1 - 2 * (b * b + c * c))])
    )


def trace(rec, a, mode, frames):
    task, template, poses = object_resets(rec, "first_rgb")
    with RoboDojo(
        task, physics="reference" if mode == "reference" else "baseline"
    ) as e:
        setup(e, template, poses)
        m = e.model
        target = m.body("t").id
        if mode == "table_mu":
            m.geom("table").friction[0] = 0.3
            m.geom_friction[m.geom_bodyid == target, 0] = 0.3
        elif mode == "pad_mu":
            m.geom_friction[m.geom_priority == 1, 0] = 0.5
        elif mode == "mass":
            ratio = 0.02592 / m.body_mass[target]
            m.body_mass[target] *= ratio
            m.body_inertia[target] *= ratio
            mujoco.mj_setConst(m, mujoco.MjData(m))
            e.reset(template)
        out = {
            "physics": mode,
            "initial": pose_xy_yaw(e),
            "mass_kg": float(m.body_mass[target]),
            "contact_steps": [],
            "trace": {},
            "peak_contact_n": 0.0,
            "peak_object_depth_mm": 0.0,
            "first_pad_mu": None,
            "first_table_mu": None,
        }
        for step, cmd in enumerate(a, 1):
            _, _, success, _, info = e.step(cmd)
            touched = False
            if e.data.ncon:
                for index, contact in enumerate(e.data.contact):
                    pair = contact.geom
                    if target not in m.geom_bodyid[pair]:
                        continue
                    out["peak_object_depth_mm"] = max(
                        out["peak_object_depth_mm"], -1000 * float(contact.dist)
                    )
                    if m.geom("table").id in pair and out["first_table_mu"] is None:
                        out["first_table_mu"] = float(contact.friction[0])
                    if 1 in m.geom_priority[pair]:
                        if out["first_pad_mu"] is None:
                            out["first_pad_mu"] = float(contact.friction[0])
                        touched = True
                        force = np.zeros(6)
                        mujoco.mj_contactForce(m, e.data, index, force)
                        out["peak_contact_n"] = max(
                            out["peak_contact_n"], float(force[0])
                        )
            if touched:
                out["contact_steps"].append(step)
            if step in frames or step == len(a):
                out["trace"][step] = pose_xy_yaw(e)
        out.update(
            final=pose_xy_yaw(e),
            success=success,
            lifted=info["lifted"],
            home=e.home(),
            xy_mm=float(1000 * np.linalg.norm(e.pose("t")[:2] - poses["target_t"][:2])),
            angle_deg=float(angle(e.pose("t")[3:], poses["target_t"][3:])),
        )
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=CACHE)
    ap.add_argument("--estimates", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    cal = json.loads(args.estimates.with_suffix(".calibration.json").read_text())
    entries = {
        r["episode"]: r
        for r in map(json.loads, args.estimates.read_text().splitlines())
    }
    cam = Camera(cal)
    bg = np.median(
        np.stack([rgb(args.root, i) for i in list(STACK)[:20] + list(PUSH)[:20]]),
        axis=0,
    )
    with args.output.open("x") as out:
        for i in CASES:
            rec = entries[i]
            require(("first_rgb", None) in methods(rec), "poor visual alignment")
            _, a = read(args.root, i)
            frames, digest = source_trace(args.root, i, len(a), cam, bg)
            r = {
                "episode": i,
                "video_sha256": digest,
                "source_frames": len(a),
                "target": rec["target_t"],
                "source_red": frames,
                "trials": [
                    trace(rec, a, mode, frames)
                    for mode in ("baseline", "reference", "table_mu", "pad_mu", "mass")
                ],
            }
            if i == 2602:
                r["calibration_check"] = raw_check(args.root, cal)
            print(
                json.dumps(r, separators=(",", ":"), allow_nan=False),
                file=out,
                flush=True,
            )


if __name__ == "__main__":
    main()
