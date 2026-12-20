"""Real-time side-by-side video from recorded LIBERO XML, initial state and actions.

Run ./run examples.recorded_libero after preparing the replay traces.
The default reference table is included. Pass --factorial and --traces for other locations.
Uses FFmpeg, ffprobe and Noto Sans CJK. Only the original action frames are
simulated. The final frame and experiment summary are held for readability.
"""

import argparse
import hashlib
import json
import subprocess
from functools import cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from physics.factorial_report import load
from physics.libero_demo import Libero, restore

CASES = {
    "white": ("libero_90", 43, "把白碗放到柜顶", "白碗"),
    "black": ("libero_90", 10, "把黑碗放到柜顶", "黑碗"),
    "dressing": ("libero_object", 2, "把沙拉酱瓶放进篮子", "沙拉酱瓶"),
}
PROFILES = {"bb": "baseline", "rr": "reference"}
EXTERNAL, WRIST = 480, 192
HZ = 20


def record(case, trace_dir, factorial, work):
    suite, index, *_ = CASES[case]
    row = next(
        r
        for r in load(factorial)
        if (r["suite"], r["index"], r["episode"]) == (suite, index, 0)
    )
    src = trace_dir / suite / Path(row["source"]).name / "0.npz"
    with np.load(src, allow_pickle=False) as z:
        trace = dict(z)
    actions = trace["actions"]
    if hashlib.sha256(actions.tobytes()).hexdigest() != row["action_sha256"]:
        raise ValueError("Recording does not match the factorial experiment")
    work.mkdir(parents=True, exist_ok=True)
    result = {
        "suite": suite,
        "index": index,
        "source": src.parent.name,
        "episode": 0,
        "action_sha256": row["action_sha256"],
        "frames": len(actions),
        "hz": HZ,
    }
    for key, profile in PROFILES.items():
        with Libero(suite, index, physics=profile, control=profile) as e:
            x = trace["states"][0]
            restore(e, trace["model"].item(), x, 0)
            m, d = e.model, e.data
            expected = row[key]
            [body] = expected["objects"]
            b = m.body(body).id
            i = m.jnt_qposadr[m.body_jntadr[b]]
            mass = float(m.body_mass[b] * 1000)
            first = None
            measurements = []
            names = (
                "gripper0_leftfinger",
                "gripper0_rightfinger",
                "gripper0_finger_joint1_tip",
                "gripper0_finger_joint2_tip",
            )
            fingers = {m.body(n).id: j % 2 for j, n in enumerate(names)}
            opt = mj.MjvOption()
            opt.geomgroup[0] = 0
            # Reduce only offscreen renderer cost, leaving simulation inputs unchanged.
            m.vis.quality.offsamples = 1
            with (
                mj.Renderer(m, EXTERNAL, EXTERNAL) as ext,
                mj.Renderer(m, WRIST, WRIST) as hand,
            ):
                for k, action in enumerate(actions, 1):
                    success = e.step(action)[2]
                    if success and first is None:
                        first = k
                    if d.warning.number.any() or not np.isfinite(d.qacc).all():
                        raise RuntimeError(f"solver error at {k}")
                    xyz = (d.qpos[i : i + 3] - x[i + 1 : i + 4]) * 1000
                    touches = set()
                    for c in d.contact:
                        if c.efc_address < 0:
                            continue
                        l, r = m.geom_bodyid[c.geom]
                        for f, obj in ((l, r), (r, l)):
                            if f in fingers and m.body_rootid[obj] == b:
                                touches.add(fingers[f])
                    measurements.append(
                        {
                            "z_mm": float(xyz[2]),
                            "xy_mm": float(np.linalg.norm(xyz[:2])),
                            "both": len(touches) == 2,
                            "success": bool(success),
                        }
                    )
                    for renderer, camera in (
                        (ext, "agentview"),
                        (hand, "robot0_eye_in_hand"),
                    ):
                        renderer.update_scene(d, camera=camera, scene_option=opt)
                        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                        renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
                        image = renderer.render()
                        if np.ptp(image) == 0:
                            raise RuntimeError(f"blank {camera} step {k}")
                        np.save(
                            work / f"{key}-{camera}-{k}.npy", image, allow_pickle=False
                        )
                    if k % 40 == 0:
                        print(case, key, k, flush=True)
            summary = {
                "mass_g": round(mass, 2),
                "both_fingers": sum(r["both"] for r in measurements),
                "replay_lift_mm": round(
                    max(0.0, max(r["z_mm"] for r in measurements)), 2
                ),
            }
            observed = {
                "first_success": first,
                "final_success": bool(success),
                "steps": k,
            }
            if any(expected[n] != v for n, v in observed.items()) or any(
                expected["objects"][body][n] != v for n, v in summary.items()
            ):
                raise RuntimeError((expected, observed, summary))
            print(case, key, observed, summary, flush=True)
            result[key] = {
                **observed,
                **summary,
                "body": body,
                "measurements": measurements,
            }
    (work / "verified.json").write_text(json.dumps(result))


WIDTH, HEIGHT = 1440, 810
ACCENT = {"bb": "#ffbb68", "rr": "#57ddd2"}
LIGHT, MUTED = "#f5f8fc", "#a7bacb"
RESULT_HOLD = 24
CARD_HOLD = 72


@cache
def font(size, bold=False):
    path = Path("/usr/share/fonts/opentype/noto") / (
        "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"
    )
    if not path.is_file():
        raise FileNotFoundError(f"{path} (install fonts-noto-cjk)")
    return ImageFont.truetype(path, size, index=2)


def frame(case, work, meta, k):
    suite, index, title, noun = CASES[case]
    total = meta["frames"]
    final = k == total
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#0c1724")
    draw = ImageDraw.Draw(canvas)

    def text(x, y, s, size=19, color=LIGHT, bold=False, right=False):
        draw.text(
            (x, y), s, font=font(size, bold), fill=color, anchor="rm" if right else "lm"
        )

    text(24, 32, title, 32, bold=True)
    text(24, 70, "初始状态和原版动作相同，参考组同时调整物理参数和控制参数", 18, MUTED)
    text(
        1416,
        33,
        f"{suite.upper()}   /   {index:02d}     ·     DEMO 0",
        23,
        bold=True,
        right=True,
    )
    text(
        1416,
        70,
        "回放结束   ·   最后一帧" if final else "原速开环回放   ·   20 Hz",
        18,
        MUTED,
        right=True,
    )

    for column, key in enumerate(PROFILES):
        x = 24 + 708 * column
        accent = ACCENT[key]
        values = meta[key]["measurements"][:k]
        now = values[-1]
        draw.rounded_rectangle((x, 100, x + 683, 151), 8, fill="#192b3e")
        draw.rounded_rectangle((x + 11, 112, x + 17, 139), 3, fill=accent)
        text(
            x + 30,
            124,
            ["基线组   BASELINE", "参考组   REFERENCE"][column],
            21,
            accent,
            True,
        )
        text(x + 281, 124, f"{noun}   {meta[key]['mass_g']:.1f} g", 19)
        state = now["success"]
        if final:
            label = "最终成功" if state else "最终失败"
        else:
            label = "目标已满足" if state else "目标未满足"
        color = "#85edac" if state else ("#ff867d" if final else MUTED)
        text(x + 666, 124, label, 21, color, True, True)

        for camera, dx, width, tag in (
            ("agentview", 0, EXTERNAL, "外部"),
            ("robot0_eye_in_hand", 492, WRIST, "腕部"),
        ):
            image = np.load(work / f"{key}-{camera}-{k}.npy", allow_pickle=False)
            if image.shape != (width, width, 3):
                raise ValueError(image.shape)
            canvas.paste(Image.fromarray(image), (x + dx, 162))
            draw.rounded_rectangle(
                (x + dx + 8, 170, x + dx + 58, 198), 4, fill="#0c1724"
            )
            text(x + dx + 17, 183, tag, 16, bold=True)
        left = x + 492
        draw.rounded_rectangle((left, 366, left + 191, 641), 8, fill="#16273a")
        peak = max(0.0, max(t["z_mm"] for t in values))
        for i, (label, value) in enumerate(
            (
                ("垂直位移", now["z_mm"]),
                ("最大举升", peak),
                ("水平位移", now["xy_mm"]),
            )
        ):
            y = 387 + i * 68
            text(left + 14, y, label, 17, MUTED)
            text(
                left + 14, y + 30, f"{value:.1f}", 26, accent if i == 1 else LIGHT, True
            )
            text(left + 176, y + 32, "mm", 16, MUTED, right=True)
        draw.line((left + 13, 570, left + 178, 570), fill="#344b62", width=1)
        text(left + 14, 589, "双指同时接触", 16, MUTED)
        count = sum(r["both"] for r in values)
        draw.ellipse(
            (left + 14, 611, left + 26, 623), fill=accent if now["both"] else "#486079"
        )
        text(left + 36, 616, f"累计 {count} 步", 18, bold=True)

    # A shared scale avoids exaggerating motion in a failed grasp.
    text(24, 693, "垂直位移", 21, bold=True)
    text(24, 730, "相对初始高度", 16, MUTED)
    x0, x1 = 222, 1184
    top, bottom = 675, 774
    measures = [t["z_mm"] for key in PROFILES for t in meta[key]["measurements"]]
    cap = max(50, int(np.ceil(max(measures) / 50)) * 50)
    low = min(0, int(np.floor(min(measures) / 50)) * 50)

    def point(step, value):
        return round(x0 + (x1 - x0) * step / total), round(
            bottom - (value - low) * (bottom - top) / (cap - low)
        )

    for y, label in ((top, cap), (bottom, low)):
        text(x0 - 13, y, f"{label} mm", 16, MUTED, right=True)
        draw.line((x0, y, x1, y), fill="#314458", width=1)
    if low:
        y0 = point(0, 0)[1]
        draw.line((x0, y0, x1, y0), fill="#597088", width=1)
    cursor = point(k, 0)[0]
    draw.line((cursor, top, cursor, bottom), fill="#9cb1c7", width=1)
    for key in PROFILES:
        line = [point(0, 0)] + [
            point(i, t["z_mm"]) for i, t in enumerate(meta[key]["measurements"][:k], 1)
        ]
        draw.line(line, fill=ACCENT[key], width=3)
        px, py = line[-1]
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=ACCENT[key])
    text(1416, 697, f"{k:03d} / {total} 步", 23, bold=True, right=True)
    text(1416, 738, f"{k / HZ:.2f} / {total / HZ:.2f} 秒", 19, MUTED, right=True)
    draw.rectangle((1224, 767, 1415, 772), fill="#344b62")
    draw.rectangle((1224, 767, 1224 + round(191 * k / total), 772), fill=LIGHT)
    return canvas


def summary(meta, factorial):
    """Combine our two verified replays with the two previously recorded cross-runs."""
    row = next(
        r
        for r in load(factorial)
        if (r["suite"], r["index"], r["episode"], r["action_sha256"])
        == (meta["suite"], meta["index"], meta["episode"], meta["action_sha256"])
    )
    values = {}
    for key in ("bb", "br", "rb", "rr"):
        r = row[key]
        obj = r["objects"][meta["bb"]["body"]]
        if r["steps"] != meta["frames"] or not isinstance(r["final_success"], bool):
            raise ValueError("Incomplete factorial replay")
        values[key] = {
            "success": r["final_success"],
            "peak_mm": obj["replay_lift_mm"],
            "contact_steps": obj["both_fingers"],
        }
    return values


def endcard(case, meta):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#0c1724")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size, color=LIGHT, bold=False):
        draw.text((x, y), text, font=font(size, bold), fill=color, anchor="lm")

    _, _, title, _ = CASES[case]
    label(72, 80, title, 41, bold=True)
    label(72, 145, "同一演示的四组交叉试验", 27, MUTED)
    label(1120, 82, "LIBERO   /   DEMO 0", 22, MUTED, True)
    columns = [102, 342, 585, 822, 1115]
    for x, name in zip(
        columns,
        ["物理参数", "控制参数", "最终结果", "最大举升", "双指接触"],
        strict=True,
    ):
        label(x, 225, name, 23, MUTED)
    verdicts = []
    for j, (key, r) in enumerate(meta["factorial"].items()):
        y = 300 + j * 88
        draw.rounded_rectangle(
            (72, y - 36, 1368, y + 36),
            10,
            fill="#192b3e" if key in PROFILES else "#122131",
        )
        if key in PROFILES:
            draw.rounded_rectangle((72, y - 36, 80, y + 36), 4, fill=ACCENT[key])
        for x, mode in zip(columns[:2], key, strict=True):
            label(x, y, "基线" if mode == "b" else "参考", 27, ACCENT[mode * 2], True)
        verdicts.append(r["success"])
        label(
            columns[2],
            y,
            "成功" if r["success"] else "失败",
            27,
            "#85edac" if r["success"] else "#ff867d",
            True,
        )
        label(columns[3], y, f"{r['peak_mm']:.1f} mm", 27, bold=True)
        label(columns[4], y, f"{r['contact_steps']} 步", 27, bold=True)
    interpretation = {
        (
            "white",
            (True, False, True, True),
        ): "两组都放好了白碗。只切换控制参数时，白碗没能到达柜顶。",
        (
            "black",
            (True, True, True, False),
        ): "单独切换物理或控制参数都成功。两者同时切换时，黑碗没能到达柜顶。",
        (
            "dressing",
            (False, True, False, True),
        ): "这条演示中，两次采用参考控制的回放都成功把沙拉酱瓶放进篮子。",
    }.get((case, tuple(verdicts)), "四组均使用相同的原始状态和动作序列。")
    label(72, 680, interpretation, 29, bold=True)
    label(
        72,
        747,
        "首尾两行为视频中的回放，中间两行来自同一演示的交叉试验记录。结果仅对应本条演示。",
        20,
        MUTED,
    )
    return canvas


def encode(case, work, dst, factorial):
    meta = json.loads((work / "verified.json").read_text())
    if (meta["suite"], meta["index"]) != CASES[case][:2]:
        raise ValueError("case mismatch")
    meta["factorial"] = summary(meta, factorial)
    dst.mkdir(parents=True, exist_ok=True)
    target = dst / f"{meta['suite']}-{meta['index']}-demo0"
    video = target.with_suffix(".mp4")
    temporary = target.with_suffix(".part.mp4")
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
        str(temporary),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for k in range(1, meta["frames"] + 1):
            canvas = frame(case, work, meta, k)
            data = canvas.tobytes()
            proc.stdin.write(data)
        for _ in range(RESULT_HOLD):
            proc.stdin.write(data)
        card = endcard(case, meta).tobytes()
        for _ in range(CARD_HOLD):
            proc.stdin.write(card)
    if proc.returncode:
        raise RuntimeError("ffmpeg encoding failed")
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,avg_frame_rate",
                "-of",
                "json",
                str(temporary),
            ]
        )
    )["streams"][0]
    if (
        int(info["nb_frames"]),
        info["width"],
        info["height"],
        info["avg_frame_rate"],
    ) != (meta["frames"] + RESULT_HOLD + CARD_HOLD, WIDTH, HEIGHT, f"{HZ}/1"):
        raise RuntimeError(info)
    temporary.replace(video)
    meta["held_final_frames"] = RESULT_HOLD
    meta["summary_frames"] = CARD_HOLD
    meta["mp4_sha256"] = hashlib.sha256(video.read_bytes()).hexdigest()
    target.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    canvas.save(target.with_suffix(".png"))
    print(video, info, flush=True)


def main():
    import tempfile

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=CASES, action="append")
    p.add_argument(
        "--traces", type=Path, default=Path.home() / "nvme1/libexp-replay/traces"
    )
    p.add_argument(
        "--factorial",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "docs/physics/factorial/cells.jsonl.gz",
    )
    p.add_argument("--out", type=Path, default=Path("artifacts/recorded"))
    options = p.parse_args()
    for case in options.case or CASES:
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            record(case, options.traces, options.factorial, work)
            encode(case, work, options.out, options.factorial)


if __name__ == "__main__":
    main()
