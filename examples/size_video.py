"""Compare two X5 cloth trials in Chinese, using only sampled Cycles frames.

Use --render small and --render adult once each, then omit --render to encode.
Requires FFmpeg with libx264 and Noto Sans CJK on the encoding machine.
"""

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from emb.adult import ADULT
from emb.dojo import RoboDojo
from examples.dual_fold import audit_digest
from examples.grasp_video import render

FPS = 25
SKY, GOLD = "#80d9fc", "#ffca84"
WHITE, MUTED = "#f7f9fb", "#b7c8d1"
PASS, FAIL = "#7de7c8", "#ffa080"
PANEL = (912, 608)
SCALE = ((0.02, -0.136, 0.768), (0, 0, 0.768))
OVERHEAD = ((0.023, -0.174, 0.842, 1.31, 90, -74), (0, -0.025, 0.85, 1.695, 90, -74))
DETAIL = ((-0.022, -0.018, 0.824, 0.480, 292, -26), (0, 0.0, 0.86, 1.134, 292, -28))


def folder(args, trial, counter):
    pair = ("plan", "counter") if trial == 0 else args.adult_trials
    return args.inputs[trial] / pair[int(counter)]


def draw_views(args, trial):
    for suffix, camera, counter in [
        ("-scale", (*SCALE[trial], 1.66, 90, -89.99), False),
        ("", OVERHEAD[trial], False),
        ("-snag", OVERHEAD[trial], True),
        ("-side", DETAIL[trial], True),
    ]:
        trace = folder(args, trial, counter) / "trace.npz"
        with np.load(trace) as tr:
            n = len(tr["time"])
        frames = (
            [0]
            if suffix == "-scale"
            else list(range(args.cut[trial] if suffix == "-side" else 0, n))
        )
        render(
            argparse.Namespace(
                out=args.frames / (("small", "adult")[trial] + suffix),
                trace=trace,
                camera=camera,
                frames=frames,
                samples=48 if suffix in ("-side", "-scale") else 32,
                width=1248,
                height=832,
                optix=args.optix,
                front=False,
                overhead=True,
            )
        )


@dataclass
class Trial:
    name: str
    dimensions: str
    setup: str
    frames: Path
    detail: Path
    cut: int
    times: np.ndarray
    stages: np.ndarray
    qpos: np.ndarray
    loads: np.ndarray
    verdict: dict
    size: dict

    @classmethod
    def read(cls, args, j, counter):
        src = folder(args, j, counter)
        root = args.frames / ("small", "adult")[j]
        tag = "-side" if counter else "-scale"
        detail = root.with_name(root.name + tag)
        if counter:
            root = root.with_name(root.name + "-snag")
        report = json.loads((src / "judge.json").read_text())
        verdict = json.loads((src / "verification.json").read_text())
        size = json.loads((src / "size.json").read_text())
        replay = report["replay"]
        metrics = src / "metrics.npz"
        with np.load(src / "trace.npz") as tr, np.load(metrics) as raw:
            times, stages, qpos = (tr[k] for k in ("time", "stage", "qpos"))
            n = len(times)
            cloth = str(tr["cloth"])
            if not (
                cloth in (ADULT if j else ("sewn_panel",))
                and cloth == verdict["cloth"] == report["cloth"] == size["cloth"]
                and str(tr["task"]) == "fold_clothes"
                and int(tr["episode"]) == 0
                and size["evidence_binding"] == "bound"
                and size["events"] == replay["snag_events"]
                and size["guard_held"] == replay["snag_hold"]
                and size["actions_sha256"] == replay["actions_sha256"]
                and size["verified_success"] == verdict["verified_success"]
                and size["physical_failures"] == verdict["physical_failures"]
                and verdict["frames"] == replay["steps"] == size["steps"] == n
                and verdict["upstream_score"] == report["score"] == size["score"]
                and verdict["upstream_success"] == report["success"] == size["success"]
                and size["final_state_sha256"]
                == verdict["final_state_sha256"]
                == replay["final_state_sha256"]
                == hashlib.sha256(qpos[-1].tobytes()).hexdigest()
                and str(tr["metrics_sha256"])
                == hashlib.sha256(metrics.read_bytes()).hexdigest()
                and str(tr["audit_sha256"]) == audit_digest(replay, report["metrics"])
            ):
                raise ValueError(f"Evidence mismatch in {src}")
            np.testing.assert_allclose(
                times, np.arange(1, n + 1) / FPS, atol=1e-7, rtol=0
            )
            t = raw["time_s"]
            np.testing.assert_allclose(
                t, np.arange(len(t)) * (t[1] - t[0]), atol=1e-7, rtol=0
            )
            np.testing.assert_allclose(
                t.reshape(n, -1)[:, -1] + t[1], times, atol=1e-7, rtol=0
            )
            loads = np.stack(
                [
                    raw[h + "_fingers_N"].reshape(n, -1).mean(1)
                    for h in ("left", "right")
                ]
            )
        with RoboDojo("fold_clothes", physics="reference", cloth=cloth) as env:
            env.reset(0)
            m, d = env.model, env.data
            ids = m.flex_vertbodyid[: m.flex_vertnum[0]]
            mass = 1000 * m.body_mass[ids].sum()
            effort = m.actuator_forcerange[6, 1]
            np.testing.assert_allclose(
                [mass, effort], [size["mass_g"], size["per_slide_limit_N"]], atol=1e-6
            )
            p = d.flexvert_xpos[: len(ids)]
            # First row of each 11x13 front bodice grid is the hem.
            w, h = (100 * np.linalg.norm(p[0] - p[i]) for i in (10, 132))
            for view in (root, detail):
                with np.load(view / "motion.npz") as motion:
                    v = motion["vertices"]
                    count = 1 if view == detail and not counter else n
                    # X5's 16 joint coordinates precede the 3-D cloth displacements.
                    offsets = qpos[:count, 16:].reshape(count, len(p), 3)
                    np.testing.assert_allclose(
                        v[:count], p[None] + offsets, atol=2e-7, rtol=0
                    )
        return cls(
            ("小尺寸基线", "成人 S 码")[j],
            f"衣身宽 {w:.1f} cm    衣长 {h:.1f} cm",
            f"{mass:.1f} g     /     单指驱动上限 {effort:g} N",
            root,
            detail,
            args.cut[j] if counter else n,
            times,
            stages,
            qpos,
            loads,
            verdict,
            size,
        )

    def status(self, i):
        t = self.times[i] + 1e-7
        # Show the latest controller transition briefly, then resume phase labels.
        # A release during active recovery can precede an abort or a clearance.
        events = [e for e in self.size["events"] if e["time_s"] <= t]
        if events:
            e = events[-1]
            hand = "左手" if e["side"] == "left" else "右手"
            release = e.get("released_s", np.inf)
            abort = e.get("aborted_s", np.inf)
            clear = e.get("cleared_s", np.inf)
            if abort <= t:
                if release < abort or release > t:
                    return "解套中止"
                if t < release + 0.56:
                    return "中止后卸载"
            elif clear <= t:
                if t < clear + 0.56:
                    return "双手已撤离"
            elif e.get("recovery_s", np.inf) <= t:
                return "卸载后抬升" if release <= t else "自动解套中"
            elif release > t:
                return hand + "触发保护"
            elif t < release + 0.56:
                return "保护已解除"
        phase = self.stages[i].split("_")[0]
        return {
            "left": "折左袖",
            "right": "折右袖",
            "lower": "翻折下摆",
            "withdraw": "撤手",
            "home": "双臂回位",
            "rest": "静置",
        }.get(phase, self.stages[i])

    def outcome(self):
        s = self.size
        if s["active_aborted"]:
            return "主动解套中止" + ("，仍在保护" if s["guard_held"] else "")
        if s["guard_held"]:
            return "仍在保护，未撤离"
        if s["active_attempted"]:
            return (
                "主动解套验证通过"
                if s["active_recovery_verified"]
                else "主动解套验证未通过"
            )
        if s["guard_triggered"]:
            return (
                "仅触发保护，已卸载"
                if s["unloaded_after_guard"]
                else "仅触发保护，卸载未确认"
            )
        return "未触发保护"


@cache
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"NotoSansCJK-{weight}.ttc", size, index=2)


@lru_cache(maxsize=6)
def picture(path):
    with Image.open(path) as frame:
        if 2 * frame.width != 3 * frame.height:
            raise ValueError(f"Expected 3:2 camera at {path}")
        return frame.convert("RGB").resize(PANEL, Image.Resampling.LANCZOS)


def compose(clips, part, i, peak, freeze=False):
    page = Image.new("RGB", (1920, 1080), "#101e29")
    ink = ImageDraw.Draw(page)

    def write(x, y, text, size=28, color=WHITE, bold=False, right=False):
        ink.text(
            (x, y),
            text,
            font=font(size, bold),
            fill=color,
            anchor="rm" if right else "lm",
        )

    def rule(y):
        ink.line((36, y, 1884, y), fill="#3c5365", width=2)

    intro = part == 0
    title = ["同尺度平铺", "双臂叠衣", "撤手与自动解套"][part]
    rate = (
        "首帧定格"
        if intro
        else "末帧定格"
        if freeze
        else "实时  1×"
        if part == 1
        else "半速  0.5×"
    )
    write(36, 55, f"0{part + 1}", 39, PASS, True)
    write(111, 55, title, 42, WHITE, True)
    write(765, 55, rate, 28, MUTED, False, True)
    write(
        1884,
        55,
        "RoboDojo   /   X5      ·      MuJoCo   +   Blender Cycles",
        29,
        MUTED,
        False,
        True,
    )
    rule(102)
    for x, trial in zip((36, 972), clips, strict=True):
        k = min(i, len(trial.times) - 1)
        still = i > k or freeze
        write(x, 151, trial.name, 34, WHITE, True)
        write(x + 216, 151, trial.setup, 27, MUTED)
        label = "定格   " if still and not freeze else ""
        if intro:
            label = f"{trial.size['gsm']} g/m²"
        else:
            label += f"{trial.times[k]:05.2f} s"
        write(x + 912, 151, label, 28, PASS, True, True)
        source = trial.detail if intro or k >= trial.cut else trial.frames
        page.paste(picture(source / f"{k:04}.png"), (x, 194))
        if intro:
            write(x, 870, trial.dimensions, 33, WHITE, True)
            write(x, 956, "双层缝合棉布", 31, MUTED)
            # A 20 cm segment on the horizontal reference plane, 34° vertical FOV.
            span = round(0.2 * PANEL[1] / (2 * 1.66 * np.tan(np.deg2rad(17))))
            ink.line(
                (x + 912 - span, 856, x + 912 - span, 883, x + 912, 883, x + 912, 856),
                fill=PASS,
                width=4,
            )
            write(x + 912, 950, "20 cm", 29, PASS, True, True)
        elif still:
            v = trial.verdict
            write(x, 860, f"得分   {trial.size['score']:g} 分", 31, WHITE, True)
            write(x + 912, 860, trial.outcome(), 29, MUTED, False, True)
            for j, (what, key) in enumerate(
                [
                    ("原判据", "upstream_success"),
                    ("网格与接触", "mesh_and_contact_pass"),
                    ("综合复核", "verified_success"),
                ]
            ):
                ok = v[key]
                write(
                    x + j * 318,
                    950,
                    what + ("  通过" if ok else "  未通过"),
                    28,
                    PASS if ok else FAIL,
                    True,
                )
        else:
            write(x, 855, trial.status(k), 32, WHITE, True)
            if k >= trial.cut:
                write(x, 932, "侧面近景", 25, MUTED)
            for j, (hand, color) in enumerate([("左手", SKY), ("右手", GOLD)]):
                z = x + 250 + j * 342
                values = trial.loads[j, : k + 1]
                write(z, 852, hand, 27, color, True)
                write(z + 320, 852, f"{values[-1]:.2f} N", 29, color, True, True)
                # Last five seconds, from a common zero and at a shared scale.
                ink.line((z, 966, z + 320, 966), fill="#405767", width=2)
                pts = [
                    (z + 320 - round(n * 320 / 125), 966 - round(72 * y / peak))
                    for n, y in enumerate(values[:-127:-1])
                ]
                if len(pts) > 1:
                    ink.line(pts, fill=color, width=3, joint="curve")
                u, v = pts[0]
                ink.ellipse((u - 5, v - 5, u + 5, v + 5), fill=color)
    rule(1003)
    if intro:
        note = "俯视镜头等比例展示尺寸。随后分别取景，按各自的动作轨迹回放。"
    elif freeze:
        note = "综合复核包含原判据、松手后稳定性、网格穿透与接触检查。"
    else:
        note = f"每手双指对衣物的法向力之和，按 40 ms 取平均。曲线显示近 5 s，量程 0–{peak:g} N。"
    write(36, 1040, note, 24, MUTED)
    write(1884, 1040, "成人版沿用原判据，属于扩展实验。", 24, MUTED, False, True)
    return page


def encode(args):
    normal, snag = (
        [Trial.read(args, j, counter) for j in (0, 1)] for counter in (False, True)
    )
    # Skip only an identical prefix of simulated positions in the second trial.
    start = min(
        min(len(a.times), len(b.times)) for a, b in zip(normal, snag, strict=True)
    )
    for a, b in zip(normal, snag, strict=True):
        if not 0 <= b.cut < len(b.times):
            raise ValueError("Detail cut outside withdrawal trial")
        same = np.all(a.qpos[:start] == b.qpos[:start], axis=1)
        start = int(np.flatnonzero(np.r_[~same, True])[0])
    start = max(0, start - FPS)
    peak = max(2, 2 * np.ceil(max(t.loads.max() for t in normal + snag) / 2))
    dest = args.frames / "size-comparison.mp4"
    sequence = {"fps": FPS, "peak_N": float(peak), "shots": []}
    with subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-threads",
            "8",
            "-crf",
            "16",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            dest,
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        cursor = 0

        def shot(part, clips, indices, repeat, freeze=False):
            nonlocal cursor
            sequence["shots"].append(
                {
                    "part": part,
                    "video_frame": cursor,
                    "source_start": indices.start,
                    "source_end": indices.stop - 1,
                    "repeat": repeat,
                    "freeze": freeze,
                }
            )
            for i in indices:
                image = compose(clips, part, i, peak, freeze)
                if i == indices.start:
                    image.save(args.frames / f"{cursor:04}.jpg", quality=95)
                data = image.tobytes()
                for _ in range(repeat):
                    proc.stdin.write(data)
                cursor += repeat

        shot(0, normal, range(1), 80)
        for part, clips, begin in [(1, normal, 0), (2, snag, start)]:
            n = max(len(t.times) for t in clips)
            shot(part, clips, range(begin, n), part)
            shot(part, clips, range(n - 1, n), 65, True)
    if proc.returncode:
        raise RuntimeError("FFmpeg failed")
    sequence["frames"] = cursor
    dest.with_suffix(".json").write_text(json.dumps(sequence, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--inputs",
        nargs=2,
        type=Path,
        default=[Path("artifacts/panel"), Path("artifacts/adult/adult_fine")],
    )
    p.add_argument("--adult-trials", nargs=2, default=["fold", "stress"])
    p.add_argument("--frames", type=Path, default=Path("artifacts/adult-video"))
    p.add_argument(
        "--cut",
        nargs=2,
        type=int,
        default=[358, 382],
        help="First close-up frame, zero based",
    )
    p.add_argument("--render", choices=("small", "adult"))
    p.add_argument("--optix", action="store_true")
    args = p.parse_args()
    if args.render:
        draw_views(args, int(args.render == "adult"))
    else:
        encode(args)
