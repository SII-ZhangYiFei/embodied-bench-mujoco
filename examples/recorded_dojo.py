"""RoboDojo diagnostic replay on independent first-image cube estimates.

Run ./run examples.recorded_dojo --root DATA --estimates EST --cross CROSS
with the outputs of physics.dojo_demo_rgb and physics.dojo_demo_cross.
Requires PyArrow, FFmpeg, ffprobe and Noto Sans CJK. Each control step gets
one frame. The last frame and a summary are held after the simulated sequence.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from emb.dojo import RoboDojo
from examples.recorded_libero import ACCENT, HEIGHT, LIGHT, MUTED, PROFILES, WIDTH, font
from physics.dojo_demo import CACHE, path, read, replay, require, sha, vector
from physics.dojo_demo_cross import methods, monitor, object_resets, setup
from physics.factorial_report import load

METHOD = "independent_rgb"
HZ = 25
HOLD = 30
CARD = 100


def camera(xyz, distance, elevation):
    cam = mj.MjvCamera()
    cam.lookat[:] = xyz
    cam.distance = distance
    cam.azimuth = 90
    cam.elevation = elevation
    return cam


def image(renderer, data, cam):
    renderer.update_scene(data, camera=cam)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    view = renderer.render().copy()
    require(np.ptp(view) > 0, "blank camera")
    return view


def record(root, estimates, episode, work):
    rec = next(r for r in load(estimates) if r["episode"] == episode)
    require(
        (METHOD, None) in methods(rec),
        "requires valid independent first-frame estimate",
    )
    require(
        sha(root / f"{episode:06d}.head") == rec["head_sha256"], "source video checksum"
    )
    task, template, poses = object_resets(rec, METHOD)
    require(task == "stack_blocks", "stack_blocks only")
    state, actions = read(root, episode)
    work.mkdir(exist_ok=True, parents=True)
    meta = {
        "episode": episode,
        "method": METHOD,
        "task": task,
        "source_sha256": sha(path(root, episode)),
        "size_mm": rec["size_mm"],
        "head_sha256": rec["head_sha256"],
        "estimated_xyz_m": {n: p[:3].tolist() for n, p in poses.items()},
        "frames": len(actions),
        "hz": HZ,
    }
    front = camera([0, -0.16, 0.82], 1.04, -24)
    overhead = camera([0, -0.15, 0.80], 0.54, -90)
    for key, profile in PROFILES.items():
        with RoboDojo(task, physics=profile, control=profile) as env:
            setup(env, template, poses)
            m = env.model
            # The cameras and light are presentation settings only.
            m.vis.quality.offsamples = 1
            m.vis.headlight.ambient[:] = 0.35
            m.vis.headlight.diffuse[:] = 0.57
            m.vis.global_.fovy = 38
            measurements = []
            result = {
                "peak_lift_m": dict.fromkeys(poses, 0.0),
                "pad_contact_frames": dict.fromkeys(poses, 0),
            }
            masses = [float(m.body(n).mass[0] * 1000) for n in poses]
            require(np.allclose(masses, masses[0]), "mixed block masses")
            with (
                mj.Renderer(m, 314, 480) as main,
                mj.Renderer(m, 154, 480) as top,
                mj.Renderer(m, 192, 192) as wrist,
            ):

                def capture(e, obs, step, summary, key=key, measurements=measurements):
                    monitor(e, obs, step, summary)
                    views = [
                        image(main, e.data, front),
                        image(top, e.data, overhead),
                        image(wrist, e.data, "cam_left_wrist"),
                        image(wrist, e.data, "cam_right_wrist"),
                    ]
                    pts = np.array([obs["objects"][n][:3] for n in poses])
                    delta = np.diff(pts[pts[:, 2].argsort(), :2], axis=0)
                    measurements.append(
                        {
                            "gap_mm": float(1000 * np.linalg.norm(delta, axis=1).max()),
                            "span_mm": float(1000 * np.ptp(pts[:, 2])),
                            "score": e.score,
                            "success": e.evaluate(),
                            "home": e.home(),
                        }
                    )
                    np.savez(work / f"{key}-{step}.npz", *views)
                    if step % 50 == 0:
                        print(key, step, flush=True)

                replay(env, state, actions, result, template=template, monitor=capture)
            result["template"] = result.pop("layout")
            result["template_sha256"] = result.pop("layout_sha256")
            result["object_final"] = {k: vector(env.pose(k)) for k in poses}
            require(
                result["steps"] == len(actions) and not result["warnings"],
                "incomplete replay",
            )
            require(
                abs(result["elapsed_s"] - len(actions) / HZ) < 1e-6, "unexpected rate"
            )
            meta[key] = {
                "measurements": measurements,
                "report": result,
                "mass_g": masses[0],
            }
            print(
                key,
                result["success_final"],
                result["max_xy_gap_m"],
                result["height_span_m"],
                flush=True,
            )
    (work / "replay.json").write_text(json.dumps(meta, allow_nan=False))


def verify(meta, cross):
    rows = [
        r
        for r in load(cross)
        if r["episode"] == meta["episode"] and r["method"] == METHOD
    ]
    require(len(rows) == 4, "expected four complete independent RGB replays")
    factorial = {}
    for row in rows:
        key = row["physics"][0] + row["control"][0]
        require(row["source_sha256"] == meta["source_sha256"], "action source mismatch")
        require(
            row["steps"] == meta["frames"] and not row["warnings"],
            "incomplete cross-run",
        )
        if key in PROFILES:
            report = meta[key]["report"]
            expected = {
                k: v
                for k, v in row.items()
                if k
                not in {
                    "episode",
                    "method",
                    "task",
                    "physics",
                    "control",
                    "source_sha256",
                    "mujoco",
                }
            }
            require(row["mujoco"] == mj.__version__, "MuJoCo version mismatch")
            mismatches = [
                k
                for k in report.keys() | expected.keys()
                if k not in report or k not in expected or report[k] != expected[k]
            ]
            require(
                not mismatches, f"{key} replay differs from {cross} in {mismatches}"
            )
            last = meta[key]["measurements"][-1]
            require(
                last["success"] == row["success_final"]
                and last["score"] == row["score"],
                "last frame",
            )
            require(abs(last["gap_mm"] - row["max_xy_gap_m"] * 1000) < 1e-7, "gap")
            require(abs(last["span_mm"] - row["height_span_m"] * 1000) < 1e-7, "span")
        factorial[key] = {
            "success": row["success_final"],
            "score": row["score"],
            "home": row["home"],
            "gap_mm": row["max_xy_gap_m"] * 1000,
            "span_mm": row["height_span_m"] * 1000,
        }
    require(factorial.keys() == {"bb", "br", "rb", "rr"}, "missing profile")
    meta["factorial"] = factorial


def background():
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#0c1724")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, s, size=19, color=LIGHT, bold=False, right=False):
        draw.text(
            (x, y), s, font=font(size, bold), fill=color, anchor="rm" if right else "lm"
        )

    return canvas, draw, label


def graph(draw, text, meta, k):
    total = meta["frames"]
    text(24, 693, "中心高度差", 21, bold=True)
    text(24, 730, "最高与最低方块", 16, MUTED)
    cap = max(
        50,
        int(
            np.ceil(
                max(r["span_mm"] for key in PROFILES for r in meta[key]["measurements"])
                / 50
            )
        )
        * 50,
    )
    left, right = 222, 1184

    def point(step, span):
        return round(left + (right - left) * step / total), round(774 - span * 99 / cap)

    for y, value in [(675, cap), (774, 0)]:
        text(left - 13, y, f"{value} mm", 16, MUTED, right=True)
        draw.line((left, y, right, y), fill="#314458")
    cursor = point(k, 0)[0]
    draw.line((cursor, 675, cursor, 774), fill="#9cb1c7")
    for key in PROFILES:
        line = [point(0, 0)] + [
            point(i, r["span_mm"])
            for i, r in enumerate(meta[key]["measurements"][:k], 1)
        ]
        draw.line(line, fill=ACCENT[key], width=3)
        x, y = line[-1]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=ACCENT[key])
    text(1416, 697, f"{k:03d} / {total} 步", 23, bold=True, right=True)
    text(1416, 738, f"{k / HZ:.2f} / {total / HZ:.2f} 秒", 19, MUTED, right=True)
    draw.rectangle((1224, 767, 1415, 772), fill="#344b62")
    draw.rectangle((1224, 767, 1224 + round(191 * k / total), 772), fill=LIGHT)


def frame(meta, work, k):
    canvas, draw, text = background()
    final = k == meta["frames"]
    text(24, 32, "叠起三块积木，松开夹爪并让双臂归位", 32, bold=True)
    text(
        24,
        70,
        "用首帧 RGB 估计方块位置与尺寸，未用动作拟合初态。两组回放相同的原版动作。",
        18,
        MUTED,
    )
    text(
        1416,
        33,
        f"RoboDojo   /   STACK BLOCKS     ·     {meta['episode']}",
        23,
        bold=True,
        right=True,
    )
    text(
        1416,
        70,
        "回放结束   ·   最后一帧" if final else "估计初态的诊断回放   ·   25 Hz",
        18,
        MUTED,
        right=True,
    )
    for col, key in enumerate(PROFILES):
        x = 24 + 708 * col
        now = meta[key]["measurements"][k - 1]
        accent = ACCENT[key]
        draw.rounded_rectangle((x, 100, x + 683, 151), 8, fill="#192b3e")
        draw.rounded_rectangle((x + 11, 112, x + 17, 139), 3, fill=accent)
        text(
            x + 30,
            124,
            ["基线组   BASELINE", "参考组   REFERENCE"][col],
            21,
            accent,
            True,
        )
        text(
            x + 267,
            124,
            f"{meta['size_mm']} mm   ·   每块 {meta[key]['mass_g']:.1f} g",
            19,
        )
        ok = now["success"]
        status = (
            ("最终成功" if ok else "最终失败")
            if final
            else ("目标已满足" if ok else "目标未满足")
        )
        text(
            x + 666,
            124,
            status,
            21,
            "#85edac" if ok else "#ff867d" if final else MUTED,
            True,
            True,
        )
        with np.load(work / f"{key}-{k}.npz", allow_pickle=False) as z:
            for j, (dx, y, tag) in enumerate(
                (
                    (0, 162, "正面"),
                    (0, 488, "俯视"),
                    (492, 162, "左腕"),
                    (492, 366, "右腕"),
                )
            ):
                canvas.paste(Image.fromarray(z[f"arr_{j}"]), (x + dx, y))
                draw.rounded_rectangle(
                    (x + dx + 8, y + 8, x + dx + 58, y + 36), 4, fill="#0c1724"
                )
                text(x + dx + 17, y + 21, tag, 16, bold=True)
        draw.rounded_rectangle((x + 492, 570, x + 683, 641), 8, fill="#16273a")
        text(x + 503, 588, "最大水平偏差", 16, MUTED)
        text(x + 503, 618, f"{now['gap_mm']:.1f} mm", 23, accent, True)
        text(x + 671, 618, f"{now['score']} 分", 17, right=True)
    graph(draw, text, meta, k)
    return canvas


def endcard(meta):
    canvas, draw, text = background()
    text(72, 80, "三块积木的最终位置", 41, bold=True)
    text(
        72,
        145,
        "按方块中心高度排序，比较相邻两块的最大水平偏差，以及最高和最低中心的高度差。",
        23,
        MUTED,
    )
    text(1368, 82, f"RoboDojo   /   {meta['episode']}", 22, MUTED, True, True)
    columns = [100, 293, 483, 688, 885, 1155]
    for x, name in zip(
        columns,
        ["物理参数", "控制参数", "最终结果", "累计得分", "最大水平偏差", "中心高度差"],
        strict=True,
    ):
        text(x, 225, name, 23, MUTED)
    for j, key in enumerate(("bb", "br", "rb", "rr")):
        r = meta["factorial"][key]
        y = 300 + j * 88
        draw.rounded_rectangle(
            (72, y - 36, 1368, y + 36),
            10,
            fill="#192b3e" if key in PROFILES else "#122131",
        )
        if key in PROFILES:
            draw.rounded_rectangle((72, y - 36, 80, y + 36), 4, fill=ACCENT[key])
        for x, mode in zip(columns[:2], key, strict=True):
            text(x, y, "基线" if mode == "b" else "参考", 27, ACCENT[mode * 2], True)
        text(
            columns[2],
            y,
            "成功" if r["success"] else "失败",
            27,
            "#85edac" if r["success"] else "#ff867d",
            True,
        )
        text(columns[3], y, f"{r['score']} 分", 27, bold=True)
        text(columns[4], y, f"{r['gap_mm']:.1f} mm", 27, bold=True)
        text(columns[5], y, f"{r['span_mm']:.1f} mm", 27, bold=True)
    text(
        72,
        670,
        f"本例允许的最大水平偏差为 {meta['size_mm'] / 2:g} mm。15 分表示途中曾满足两块叠放且夹爪松开的条件。",
        25,
        bold=True,
    )
    text(
        72,
        740,
        "首尾两行为视频回放，中间两行来自交叉试验记录。方块初态由首帧估计，结果仅供诊断。",
        20,
        MUTED,
    )
    return canvas


def encode(work, cross, dst):
    meta = json.loads((work / "replay.json").read_text())
    verify(meta, cross)
    dst.mkdir(exist_ok=True, parents=True)
    target = dst / f"robodojo-stack-{meta['episode']}-rgb"
    temp = target.with_suffix(".part.mp4")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(HZ),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for k in range(1, meta["frames"] + 1):
            canvas = frame(meta, work, k)
            data = canvas.tobytes()
            proc.stdin.write(data)
        for _ in range(HOLD):
            proc.stdin.write(data)
        card = endcard(meta).tobytes()
        for _ in range(CARD):
            proc.stdin.write(card)
    require(proc.returncode == 0, "ffmpeg encoding")
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_frames",
                "-of",
                "json",
                str(temp),
            ]
        )
    )["streams"][0]
    require(
        (
            int(stream["nb_frames"]),
            stream["avg_frame_rate"],
            stream["width"],
            stream["height"],
        )
        == (meta["frames"] + HOLD + CARD, f"{HZ}/1", WIDTH, HEIGHT),
        "unexpected encoded stream",
    )
    meta.update(held_final_frames=HOLD, summary_frames=CARD, mp4_sha256=sha(temp))
    temp.replace(target.with_suffix(".mp4"))
    target.with_suffix(".json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    canvas.save(target.with_suffix(".png"))
    print(target, stream, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode", type=int, default=2904)
    p.add_argument("--root", type=Path, default=CACHE)
    p.add_argument("--out", type=Path, default=Path("artifacts/recorded"))
    measurements = Path(__file__).resolve().parents[1] / "docs/physics/dojo-demo"
    p.add_argument("--estimates", type=Path, default=measurements / "rgb.jsonl")
    p.add_argument("--cross", type=Path, default=measurements / "cross.jsonl.gz")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        record(a.root, a.estimates, a.episode, Path(tmp))
        encode(Path(tmp), a.cross, a.out)


if __name__ == "__main__":
    main()
