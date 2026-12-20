"""Render a complete picking_up_trash trace in Blender Cycles, then label at 20 Hz."""

import argparse
import hashlib
import itertools
import json
import os
import subprocess
from functools import cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from emb.bddl_scene import BDDLScene
from emb.blender import snapshot

FPS = 20
ROOT = Path(__file__).resolve().parents[1]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cameras(phase, base, cans, bin_xyz):
    """Shot boundaries follow actions, preserving every sampled world pose."""
    shots = np.empty((len(phase), 7))
    for i in range(3):
        begin, grasp, lift, carry, release = [
            np.flatnonzero(phase == f"{p}_{i + 1}")[0]
            for p in ["approach", "grasp", "lift", "carry", "release"]
        ]
        end = np.flatnonzero(phase == ("stand" if i == 2 else f"return_{i + 2}"))[0]
        entry = 0 if not i else np.flatnonzero(phase == f"return_{i + 1}")[0]
        side = -1 if i < 2 else 1
        x, y = cans[grasp, i, :2]
        for j in range(entry, end):
            bx, by = base[j, :2]
            shot = (bx + 0.36, by * 0.76, 0.72, 1.9, -3.5, 1.6, 2.02)
            wide = (-0.65, -0.09, 0.52, 0.81, -5.8, 4.6, 3.48)
            if i == 0 and j < 54:
                shot = wide
            if j < begin:
                # Record the return across both floor regions in its entirety.
                shot = (
                    wide
                    if j - entry < 145
                    else (bx + 0.28, by * 0.82, 0.79, -1.5, -3.4, 2.0, 2.32)
                )
            if grasp - 26 <= j < lift + 27:
                z = cans[j, i, 2]
                shot = (x, y, z + 0.092, 0.83, -0.61, 0.31, 0.47)
            elif lift + 27 <= j < carry:
                shot = (x - 0.33, y + 0.12 * side, 0.745, 2.25, -2.8, 1.18, 1.99)
            elif carry <= j < release - 48:
                # Vary the angle on long carries so the held can is visible.
                if 85 <= j - carry < 175:
                    shot = (bx + 0.49, by - 0.16 * side, 0.76, 2.5, -1.82, 0.79, 1.02)
                elif i == 2 and j - carry > 175:
                    shot = wide
                else:
                    shot = (bx + 0.32, by, 0.79, 1.32, -3.44, 0.87, 2.10)
            elif j >= release - 48:
                shot = (*bin_xyz[j, :2], 0.421, 0.41, -0.62, 1.78, 1.05)
            shots[j] = shot
    shots[end:] = (1.14, 0, 0.79, 2.26, -3.18, 1.72, 2.12)
    shots[phase == "settle"] = (1.5835, 0, 0.32, 0.09, -0.14, 1.82, 0.76)
    return shots


def prepare(root, out, optix, samples):
    out.mkdir(parents=True, exist_ok=True)
    src = root / "trace.npz"
    with (
        np.load(src, allow_pickle=False) as tr,
        BDDLScene("picking_up_trash", physics="reference", r1_fingers="split") as e,
    ):
        e.reset(int(tr["episode"]))
        m, d = e.model, e.data
        n = len(tr["time"])
        if int(tr["episode"]) != 0 or tr["qpos"].shape != (n, m.nq):
            raise ValueError("Camera framing requires the episode-zero trash replay")
        if not np.all(np.isfinite(tr["qpos"])):
            raise ValueError("Non-finite position")
        np.testing.assert_allclose(tr["time"], np.arange(n) / FPS, atol=1e-7, rtol=0)
        cans = [k for k in e.specs if k.startswith("can__")]
        bin_name = next(k for k in e.specs if k.startswith("ashcan."))
        cfg = snapshot(e, {"overview": "overview"}, out)
        cfg.update(
            width=1600,
            height=760,
            optix=optix,
            samples=samples,
            cans=cans,
            bin=bin_name,
            trace=digest(src),
            frames=n,
        )
        bodies = [g["name"] for g in cfg["objects"] if g["kind"] == "MESH"]
        names = bodies + cans + [bin_name]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate render body")
        ids = [m.body(k).id for k in names]

        # Static local transforms include MuJoCo's mesh recentering.
        def world():
            x = np.tile(np.eye(4), (len(ids), 1, 1))
            x[:, :3, :3] = d.xmat[ids].reshape(-1, 3, 3)
            x[:, :3, 3] = d.xpos[ids]
            return x

        local = np.tile(np.eye(4), (len(ids), 1, 1))
        initial = world()
        for g in cfg["objects"]:
            if g["kind"] != "MESH":
                continue
            j = names.index(g["name"])
            geom = np.eye(4)
            geom[:3, :3] = g["rot"]
            geom[:3, 3] = g["pos"]
            local[j] = np.linalg.solve(initial[j], geom)
        poses = np.empty((n, len(ids), 4, 4))
        inside = []
        for i, q in enumerate(tr["qpos"]):
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            poses[i] = world() @ local
            inside.append([e.test("inside", key, bin_name) for key in cans])
        np.testing.assert_array_equal(inside, tr["inside"])
        np.testing.assert_array_equal(np.all(inside, axis=1), tr["success"])
        shot = cameras(
            tr["phase"],
            poses[:, names.index("base_link"), :3, 3],
            poses[:, -4:-1, :3, 3],
            poses[:, -1, :3, 3],
        )
        np.savez(out / "motion.npz", names=names, poses=poses, shot=shot)
        (out / "scene.json").write_text(json.dumps(cfg, allow_nan=False))


def render(out, workers, preview, devices):
    binary = os.getenv(
        "BLENDER_BIN",
        str(ROOT / ".cache/blender")
        if (ROOT / ".cache/blender").is_file()
        else "blender",
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "PYTHONPATH",
            "PYTHONHOME",
            "PYOPENGL_PLATFORM",
            "MUJOCO_GL",
            "LD_LIBRARY_PATH",
        )
    }
    jobs = []
    for j in range(workers):
        if devices:
            env["CUDA_VISIBLE_DEVICES"] = devices[j % len(devices)]
        cmd = [
            binary,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--threads",
            "5",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).with_name("_trash_cycles.py")),
            "--",
            str(out.resolve()),
            str(j),
            str(workers),
            preview,
        ]
        with (out / f"render-{j}.log").open("w") as log:
            jobs.append(
                subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            )
    status = [job.wait() for job in jobs]
    if any(status):
        raise RuntimeError(f"Blender failed. Inspect {out}/render-*.log")


BG = "#10232e"
TEXT = "#f8fcfb"
FAINT = "#aec4ce"
MINT = "#75e5c6"
COLORS = ("#ff7758", "#53b2ff", "#ffc34c")
PHASES = {
    "approach": "靠近易拉罐",
    "grasp": "闭合夹爪",
    "lift": "提起易拉罐",
    "carry": "运往回收桶",
    "release": "松开夹爪",
    "return": "返回拾取区",
    "stand": "机械臂回位",
    "settle": "末帧检查",
}


@cache
def font(size, bold=False):
    name = "NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc"
    return ImageFont.truetype(
        str(Path("/usr/share/fonts/opentype/noto") / name), size, index=2
    )


def label(image, phase, t, end, inside, success):
    frame = Image.new("RGB", (1920, 1080), BG)
    frame.paste(image.resize((1920, 912), Image.Resampling.BILINEAR), (0, 78))
    draw = ImageDraw.Draw(frame)

    def write(x, y, txt, size=28, fill=TEXT, bold=False, anchor="lm"):
        draw.text((x, y), txt, font=font(size, bold), fill=fill, anchor=anchor)

    write(38, 36, "BEHAVIOR-1K", 31, MINT, True)
    draw.line((290, 22, 290, 57), fill="#567181", width=2)
    write(319, 36, "拾取并回收三个易拉罐", 31, TEXT, True)
    write(712, 37, "R1 Pro    /    MuJoCo 独立场景    /    Blender Cycles", 23, FAINT)
    write(1510, 37, "1 ×", 23, FAINT)
    write(1880, 36, f"{t:06.2f}  /  {end:06.2f} s", 27, TEXT, True, "rm")
    draw.rectangle((0, 990, 1919, 994), fill="#345160")
    draw.rectangle((0, 990, round(1919 * t / end), 994), fill=MINT)
    action, _, idx = phase.partition("_")
    if idx:
        col = COLORS[int(idx) - 1]
        draw.rounded_rectangle((38, 1016, 104, 1060), radius=8, fill=col)
        write(71, 1035, "0" + idx, 25, BG, True, "mm")
        write(125, 1035, PHASES[action], 30, TEXT, True)
    else:
        write(38, 1035, PHASES[action], 30, TEXT, True)
    count = int(np.sum(inside))
    for j, ok in enumerate(inside):
        x = 840 + j * 197
        color = COLORS[j]
        draw.rounded_rectangle((x, 1022, x + 23, 1051), radius=4, fill=color)
        for y in (1019, 1054):
            draw.line((x + 3, y, x + 20, y), fill=color, width=2)
        write(
            x + 38,
            1035,
            f"0{j + 1}  " + ("已入桶" if ok else "桶外"),
            24,
            MINT if ok else FAINT,
        )
    draw.line((1445, 1019, 1445, 1057), fill="#567181", width=2)
    status = "任务通过" if success else "任务未通过" if t == end else "任务进行中"
    write(
        1880,
        1035,
        f"{count} / 3      {status}",
        30,
        MINT if success else TEXT,
        True,
        "rm",
    )
    return frame


def encode(root, out):
    manifest = json.loads((out / "scene.json").read_text())
    src = root / "trace.npz"
    if digest(src) != manifest["trace"]:
        raise ValueError("Trace changed since rendering")
    with np.load(src, allow_pickle=False) as tr:
        episode = int(tr["episode"])
        t, phase, inside, success = (
            tr[k] for k in ("time", "phase", "inside", "success")
        )
    if len(phase) != manifest["frames"]:
        raise ValueError("Unexpected number of frames")
    # Chapter times correspond to recorded actions, including the two returns.
    marks = [
        (0, "红罐"),
        (int(np.flatnonzero(phase == "return_2")[0]), "蓝罐"),
        (int(np.flatnonzero(phase == "return_3")[0]), "黄罐"),
        (int(np.flatnonzero(phase == "stand")[0]), "任务复核"),
        (len(t), ""),
    ]
    chapters = out / "chapters.txt"
    body = [";FFMETADATA1"]
    for (start, name), (end, _) in itertools.pairwise(marks):
        body += [
            "[CHAPTER]",
            f"TIMEBASE=1/{FPS}",
            f"START={start}",
            f"END={end}",
            f"title={name}",
        ]
    chapters.write_text("\n".join(body) + "\n")
    movie = root / "picking_up_trash.mp4"
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        "1920x1080",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-f",
        "ffmetadata",
        "-i",
        str(chapters),
        "-map",
        "0:v:0",
        "-map_chapters",
        "1",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(movie),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, seconds in enumerate(t):
            p = out / f"{i:05d}.png"
            with Image.open(p) as im:
                f = label(im, phase[i], seconds, t[-1], inside[i], success[i])
                proc.stdin.write(f.tobytes())
            if i % 200 == 0:
                print(i, flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoding failed")
    meta = {
        k: manifest[k]
        for k in ["trace", "frames", "width", "height", "samples", "optix"]
    }
    meta.update(
        fps=FPS,
        video_sha256=digest(movie),
        success=bool(success[-1]),
        episode=episode,
        video_width=1920,
        video_height=1080,
        seconds=t[-1],
    )
    (root / "video.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/trash"))
    parser.add_argument("--optix", action="store_true")
    parser.add_argument(
        "--devices", help="GPU IDs assigned round-robin to Blender workers, e.g. 0,1"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--preview", default="")
    parser.add_argument("--encode-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.samples < 1:
        parser.error("Workers and samples must be positive")
    if args.devices and not args.optix:
        parser.error("Selecting GPUs requires --optix")
    if args.preview and args.encode_only:
        parser.error("Preview and encode-only cannot be combined")
    out = args.root / ("preview" if args.preview else "frames")
    if not args.encode_only:
        prepare(args.root, out, args.optix, args.samples)
        render(
            out,
            1 if args.preview else args.workers,
            args.preview,
            args.devices.split(",") if args.devices else None,
        )
    if not args.preview:
        encode(args.root, out)


if __name__ == "__main__":
    main()
