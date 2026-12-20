"""Render a synchronized five-panel movie of the reconstructed house trials."""

import argparse
import itertools
import json
import os
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from examples.house_trash import PROFILES, cylinder_inside, make_env
from examples.trash_video import BG, COLORS, FAINT, FPS, MINT, ROOT, TEXT, digest, font

PANELS = [
    (1280, 0, 640, 360),
    (1280, 360, 640, 360),
    (0, 0, 1280, 720),
    (0, 720, 640, 360),
    (640, 720, 640, 360),
]


def cuts(phase):
    def find(name):
        return int(np.flatnonzero(phase == name)[0])

    return [
        [find(f"{p}_{i}") for p in ("approach", "grasp", "lift", "carry", "release")]
        for i in range(1, 4)
    ]


def timeline(phase):
    # Use the original control rate around release and 2× for grasp detail.
    speeds = np.full(len(phase), 8)
    speeds[:60] = 3
    for _, grasp, _, carry, release in cuts(phase):
        speeds[grasp - 106 : grasp - 20] = 4
        speeds[grasp - 20 : carry - 25] = 2
        speeds[release - 40 : release - 8] = 3
        speeds[release - 8 : release + 23] = 1
    frames = [0]
    while frames[-1] < len(phase) - 1:
        i = frames[-1]
        frames.append(min(i + int(speeds[i]), len(phase) - 1))
    return frames


def cameras(phase, frames, base, objects):
    # Framing is specific to instance 0. The camera follows each measured base.
    markers = cuts(phase)
    shot = []
    for i in frames:
        n = max(j for j, row in enumerate(markers) if row[0] <= i)
        start, grasp, lift, carry, release = markers[n]
        bx, by, yaw = base[i]
        cup = objects[i, n, :3, 3]
        bin_xy = objects[i, -1, :2, 3]
        if i < 65:
            view = (4.75, 3.28, 0.49, 5.6, -0.62, 14.0, 9.2)
        elif n == 0 and i < 213:
            view = (bx, by, 0.82, 4.44 - bx, 3.68 - by, 1.46, 2.42)
        elif i < grasp - 101:
            if n == 0:
                view = (bx, by, 0.82, 2.25 - bx, 6.11 - by, 1.38, 2.78)
            elif i < start + 120:
                view = (3.94, 2.43, 0.69, 0.98, 1.97, 3.45, 4.36)
            else:
                view = (bx, by, 0.85, 2.84 - bx, 6.39 - by, 1.52, 2.94)
        elif i < grasp - 26:
            view = (bx + 0.18, by + 0.32, 0.72, -1.78, 0.72, 0.64, 2.10)
        elif i < lift + 26:
            a = yaw + 1.03
            view = (
                *cup[:2],
                cup[2] + 0.078,
                0.64 * np.cos(a),
                0.64 * np.sin(a),
                0.226,
                0.396,
            )
        elif i < carry + 22:
            view = (bx + 0.14, by + 0.39, 0.704, -1.52, 0.92, 0.69, 2.08)
        elif i < release - 310:
            view = (bx + 0.28, by + 0.14, 0.81, -1.81, 0.52, 1.39, 2.25)
        elif i < release - 147:
            view = (bx + 0.34, by - 0.05, 0.70, 0.5, 1.68, 0.51, 1.87)
        elif i < release - 32:
            view = (bx, by - 0.3, 0.65, -1.25, 1.04, 1.42, 1.97)
        elif i < release + 38:
            view = (*bin_xy, 0.403, -0.26, -0.28, 1.64, 0.878)
        else:
            view = (
                (*bin_xy, 0.21, 0.07, -0.105, 1.78, 0.65)
                if phase[i] == "settle"
                else (bx, by - 0.29, 0.71, -1.01, 1.24, 1.89, 2.17)
            )
        shot.append(view)
    return shot


def sample(env, cfg, qpos):
    m, d = env.model, env.data
    meshes = [g for g in cfg["objects"] if g["kind"] == "MESH"]
    names = [g["name"] for g in meshes] + cfg["cans"] + [cfg["bin"]]
    ids = [m.body(k).id for k in names]

    def world():
        x = np.tile(np.eye(4), (len(ids), 1, 1))
        x[:, :3, :3] = d.xmat[ids].reshape(-1, 3, 3)
        x[:, :3, 3] = d.xpos[ids]
        return x

    local = np.tile(np.eye(4), (len(ids), 1, 1))
    initial = world()
    for j, g in enumerate(meshes):
        geom = np.eye(4)
        geom[:3, :3] = g["rot"]
        geom[:3, 3] = g["pos"]
        local[j] = np.linalg.solve(initial[j], geom)
    poses = []
    inside = []
    contained = []
    for q in qpos:
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        poses.append(world() @ local)
        inside.append([env.test("inside", key, cfg["bin"]) for key in cfg["cans"]])
        contained.append([cylinder_inside(env, key) for key in cfg["cans"]])
    return names, np.asarray(poses), inside, contained


def prepare(root, out, optix, samples, preview):
    from emb.blender import snapshot

    out.mkdir(exist_ok=True, parents=True)
    layout = json.loads((root / "layout.json").read_text())
    motion = []
    shots = []
    traces = []
    for k, profile in enumerate(PROFILES):
        src = root / profile / "trace.npz"
        traces.append(digest(src))
        with np.load(src, allow_pickle=False) as tr, make_env(profile) as env:
            env.reset(int(tr["episode"]))
            q = tr["qpos"]
            if (
                q.shape[1] != env.model.nq
                or not np.isfinite(q).all()
                or int(tr["episode"]) != 0
            ):
                raise ValueError("Expected finite episode zero trajectory")
            np.testing.assert_allclose(
                tr["time"], np.arange(len(q)) / FPS, atol=1e-7, rtol=0
            )
            if k == 0:
                cfg = snapshot(env, {"overview": "overview"}, out)
                cfg.update(
                    layout=layout,
                    optix=optix,
                    samples=samples,
                    panels=PANELS,
                    profiles=PROFILES,
                    cans=[n for n in env.specs if n.startswith("can__")],
                    bin=next(n for n in env.specs if n.startswith("ashcan.")),
                )
                phase = tr["phase"]
                frames = (
                    [int(i) for i in preview.split(",")] if preview else timeline(phase)
                )
                total = tr["time"][-1]
            np.testing.assert_array_equal(phase, tr["phase"])
            names, poses, inside, contained = sample(env, cfg, q)
            np.testing.assert_array_equal(contained, tr["contained"])
            np.testing.assert_array_equal(inside, tr["inside"])
            np.testing.assert_array_equal(np.all(inside, axis=1), tr["success"])
            shots.append(cameras(phase, frames, q[:, :3], poses[:, -4:]))
            motion.append(poses[frames])
    cfg.update(frames=frames, traces=traces, total=total)
    np.savez(out / "motion.npz", names=names, poses=motion, shots=shots)
    (out / "scene.json").write_text(json.dumps(cfg, allow_nan=False))


def render(out, workers, devices):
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
            str(Path(__file__).with_name("_house_cycles.py")),
            "--",
            str(out.resolve()),
            str(j),
            str(workers),
        ]
        with (out / f"render-{j}.log").open("w") as log:
            jobs.append(
                subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            )
    status = [job.wait() for job in jobs]
    if any(status):
        raise RuntimeError(f"Blender failed. Inspect {out}/render-*.log")


LABELS = [
    "空罐    13 g",
    "10 mL    23 g",
    "50 mL    63 g",
    "165 mL    178 g",
    "基线    353 g",
]
PHASES = {
    "approach": "前往拾取点",
    "grasp": "闭合夹爪",
    "lift": "提起",
    "carry": "返回厨房",
    "release": "松开夹爪",
    "return": "机械臂回位",
    "settle": "末帧复核",
    "stand": "机械臂回位",
}
GOLD = "#ffc766"


def text(draw, xy, label, size, color=TEXT, bold=False, anchor="lm"):
    draw.text(xy, label, font=font(size, bold), fill=color, anchor=anchor)


def plan(xy):
    return tuple(np.rint([1607 + xy[0] * 33.4, 1010 - xy[1] * 33.4]).astype(int))


def map_image(layout):
    image = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(image)
    for x0, y0, x1, y1 in [(0.8, 3.5, 8.63, -1.19), (1.03, 7.79, 6.52, 3.4)]:
        d.rectangle((*plan((x0, y0)), *plan((x1, y1))), fill="#27424e")
    for ob in layout["obstacles"]:
        a = ob["yaw"]
        c, s = np.cos(a), np.sin(a)
        x, y = ob["pos"][:2]
        u, v = np.array(ob["size"][:2]) * 0.5
        polygon = [
            plan((x + i * c - j * s, y + i * s + j * c))
            for i, j in [(-u, -v), (-u, v), (u, v), (u, -v)]
        ]
        d.polygon(polygon, fill="#77929c" if ob["kind"] == "walls" else "#415f6b")
    text(d, (1306, 756), "BEHAVIOR-1K", 24, MINT, True)
    text(d, (1306, 803), "拾取与回收易拉罐", 32, TEXT, True)
    text(d, (1306, 852), "R1 Pro   /   两室重建", 21, FAINT)
    text(d, (1306, 1042), "MuJoCo    ×    Blender Cycles", 18, FAINT)
    text(d, (1838, 792), "客厅", 19, TEXT, True)
    text(d, (1834, 919), "厨房", 19, TEXT, True)
    return image


def panel(frame, img, rect, k, box, cylinder):
    x, y, w, h = rect
    if img.size != (w, h):
        raise ValueError("Unexpected frame resolution")
    frame.paste(img, (x, y))
    draw = ImageDraw.Draw(frame, "RGBA")
    draw.rectangle((x, y, x + w - 1, y + h - 1), outline=BG, width=2)
    # Keep the full image area and show the unmodified predicate next to
    # the separate geometric diagnostic even when the two disagree.
    bar_h = 52 if w > 640 else 40
    left = x + 22 if w > 640 else x + 15
    size = 27 if w > 640 else 20
    draw.rectangle((x + 1, y + h - bar_h, x + w - 2, y + h - 2), fill=(8, 25, 34, 228))
    mid = y + h - bar_h // 2 - 2
    text(draw, (left, mid), LABELS[k], size, TEXT, True)
    a = int(box.sum())
    b = int(cylinder.sum())
    text(draw, (x + w - 16, mid), f"圆柱   {b}/3", size, MINT, True, "rm")
    text(
        draw,
        (x + w - 16 - size * 6, mid),
        f"包围盒   {a}/3",
        size,
        GOLD if a != b else TEXT,
        True,
        "rm",
    )


def compose(out, j, i, rate, table, history, points, background):
    frame = background.copy()
    main = table[2]
    for k, p in enumerate(PROFILES):
        with Image.open(out / f"{p}-{j:05d}.png") as im:
            panel(
                frame, im, PANELS[k], k, table[k]["inside"][i], table[k]["contained"][i]
            )
    draw = ImageDraw.Draw(frame)
    t, end = main["time"][i], main["time"][-1]
    act, _, idx = main["phase"][i].partition("_")
    phase = PHASES[act]
    if idx:
        color = COLORS[int(idx) - 1]
        draw.rounded_rectangle((1306, 888, 1360, 926), 7, fill=color)
        text(draw, (1333, 905), "0" + idx, 22, BG, True, "mm")
        text(draw, (1373, 905), phase, 24, TEXT, True)
    else:
        text(draw, (1306, 905), phase, 24, TEXT, True)
    draw.rectangle((1307, 948, 1592, 951), fill="#41616c")
    draw.rectangle((1307, 948, 1307 + int(t / end * 285), 951), fill=MINT)
    text(draw, (1306, 981), f"{t:06.2f} / {end:.2f} s", 21, TEXT, True)
    text(draw, (1592, 981), f"{rate} ×" if rate else "结束", 20, FAINT, True, "rm")
    if i:
        draw.line(history[: i + 1], fill="#6fb3b2", width=2)
    for xy, color in zip(points[:3], COLORS, strict=True):
        x, y = plan(xy)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    x, y = plan(points[-1])
    draw.rectangle((x - 7, y - 7, x + 7, y + 7), outline=TEXT, width=2)
    x, y = history[i]
    draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=MINT, outline=TEXT, width=2)
    text(draw, (1628, 1060), "50 mL 组轨迹", 15, FAINT)
    return frame


def title(image):
    frame = Image.new("RGB", (1920, 1080), BG)
    frame.paste(image, (0, 180))
    d = ImageDraw.Draw(frame)
    # Fixed callouts for the episode-zero opening camera. No geometry is changed.
    for x, y, lx, ly, word, color in (
        (520, 417, 444, 353, "回收桶", MINT),
        (413, 697, 554, 753, "起点", MINT),
        (851, 556, 981, 488, "01", COLORS[0]),
        (662, 528, 650, 450, "02", COLORS[1]),
        (812, 600, 886, 685, "03", COLORS[2]),
    ):
        d.line((x, y, lx, ly), fill=BG, width=3)
        d.ellipse((x - 11, y - 11, x + 11, y + 11), outline=BG, width=3, fill=color)
        margin = 14 + len(word) * 13
        d.rounded_rectangle(
            (lx - margin, ly - 22, lx + margin, ly + 22), radius=8, fill=BG
        )
        text(d, (lx, ly - 2), word, 23, color, True, "mm")
    text(d, (64, 89), "BEHAVIOR-1K", 39, MINT, True)
    text(d, (411, 90), "PICKING UP TRASH     /     R1 PRO", 29, FAINT)
    text(d, (1850, 90), "MuJoCo     ×     Blender Cycles", 29, TEXT, True, "rm")
    text(d, (1328, 246), "易拉罐残液对照", 47, TEXT, True)
    text(d, (1330, 330), "厨房出发，三次往返客厅", 31, FAINT)
    text(d, (1330, 385), "同一布局，五组同步回放", 31, FAINT)
    d.line((1330, 446, 1840, 446), fill="#48646c", width=2)
    for i, (a, b) in enumerate(
        [("薄壁空罐", "13 g"), ("残液量", "10 / 50 / 165 mL"), ("质量基线", "353 g")]
    ):
        text(d, (1330, 505 + 72 * i), a, 29, FAINT)
        text(d, (1840, 505 + 72 * i), b, 32, TEXT, True, "rm")
    text(d, (1330, 774), "包围盒   /   本地任务判定", 27, GOLD, True)
    text(d, (1330, 832), "圆柱       /   罐体入桶复核", 27, MINT, True)
    text(d, (64, 988), "house_double_floor_lower     /     00", 27, FAINT)
    text(
        d,
        (1850, 988),
        "按实例位姿重建两室    ·    残液采用等效振子",
        26,
        FAINT,
        False,
        "rm",
    )
    return frame


def encode(root, out, preview=False):
    cfg = json.loads((out / "scene.json").read_text())
    traces = []
    table = []
    for name in PROFILES:
        src = root / name / "trace.npz"
        traces.append(digest(src))
        with np.load(src, allow_pickle=False) as tr:
            table.append(
                {k: tr[k] for k in ("phase", "qpos", "time", "inside", "contained")}
            )
    if cfg["traces"] != traces or cfg["layout"] != json.loads(
        (root / "layout.json").read_text()
    ):
        raise ValueError("Inputs changed since rendering")
    with np.load(out / "motion.npz") as data:
        points = data["poses"][2, :, -4:, :2, 3]
    frames = cfg["frames"]
    history = [plan(q) for q in table[2]["qpos"]]
    bg = map_image(cfg["layout"])

    def movie_frame(j):
        t = frames[j]
        rate = frames[j + 1] - t if j + 1 < len(frames) else 0
        return compose(out, j, t, rate, table, history, points[j], bg)

    if preview:
        for j in range(len(frames)):
            movie_frame(j).save(out / f"compare-{j:05d}.jpg", quality=92)
        return
    intro = FPS * 3
    outro = FPS * 3
    count = intro + len(frames) + outro
    marks = [(0, "两室布局")]
    for k, row in enumerate(cuts(table[2]["phase"])):
        marks.append(
            (intro + int(np.searchsorted(frames, row[0])), ["红罐", "蓝罐", "黄罐"][k])
        )
    marks.extend([(count - outro - 1, "末帧复核"), (count, "")])
    metadata = [";FFMETADATA1"]
    for (a, name), (b, _) in itertools.pairwise(marks):
        metadata.extend(
            [
                "[CHAPTER]",
                f"TIMEBASE=1/{FPS}",
                f"START={a}",
                f"END={b}",
                f"title={name}",
            ]
        )
    chapters = out / "chapters.txt"
    chapters.write_text("\n".join(metadata) + "\n")
    movie = root / "house-comparison.mp4"
    command = [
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
        "10",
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
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        with Image.open(out / "50-00000.png") as im:
            slide = title(im).tobytes()
        for _ in range(intro):
            proc.stdin.write(slide)
        for j in range(len(frames)):
            state = movie_frame(j).tobytes()
            proc.stdin.write(state)
        for _ in range(outro):
            proc.stdin.write(state)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoding failed")
    meta = {
        k: cfg[k]
        for k in ("profiles", "panels", "optix", "samples", "traces", "frames")
    }
    meta.update(
        blender=json.loads((out / "worker-0.json").read_text()),
        video_sha256=digest(movie),
        fps=FPS,
        video_width=1920,
        video_height=1080,
        video_frames=count,
        intro_frames=intro,
        hold_frames=outro,
        seconds=count / FPS,
        simulation_seconds=round(cfg["total"], 3),
    )
    (root / "video.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/house"))
    parser.add_argument("--optix", action="store_true")
    parser.add_argument("--devices", help="Round-robin OptiX device IDs, e.g. 1,0")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument(
        "--preview", default="", help="Comma-separated control indices, e.g. 0,510,1080"
    )
    parser.add_argument("--encode-only", action="store_true")
    args = parser.parse_args()
    if args.devices and not args.optix:
        parser.error("Selecting GPUs requires --optix")
    if args.workers < 1 or args.samples < 1:
        parser.error("Expected positive workers and samples")
    out = args.root / ("preview" if args.preview else "frames")
    if not args.encode_only:
        prepare(args.root, out, args.optix, args.samples, args.preview)
        render(out, args.workers, args.devices.split(",") if args.devices else None)
    encode(args.root, out, bool(args.preview))


if __name__ == "__main__":
    main()
