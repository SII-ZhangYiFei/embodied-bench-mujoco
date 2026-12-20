"""Side-by-side Cycles replays of paired 220 g/m² adult X5 trials.

For each selected episode run --render old and --render new, then omit
--render to encode the full pair. Use --assemble fold-4 fold-1 lift-1 stress-0
for a chaptered cut with aggregate results.
Requires Noto Sans CJK, FFmpeg with libx264 and ffprobe.
"""

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from emb.adult import layout_bytes, pattern, pose, weights
from emb.sewn_guard import JerseyRecovery
from emb.sewn_strain import EASE, JERSEY_BINDING_EASE, JERSEY_EASE, PANEL_EASE
from examples.dual_fold import audit_digest
from examples.grasp_video import render
from examples.size_video import (
    FAIL,
    GOLD,
    MUTED,
    PANEL,
    PASS,
    SKY,
    WHITE,
    Trial,
    font,
    picture,
)
from physics.fold_verify import HOLD_S, ROBOT_N, SUPPORT_TOL, check_series, decide
from physics.random_fold import outcomes
from physics.sewn_audit import edges_of

CAMERAS = {
    "fold": (0, -0.025, 0.85, 1.715, 90, -74),
    "lift": (0, -0.064, 0.87, 1.135, 288, -32),
    "stress": (0, 0, 0.85, 1.725, 288, -48),
}
MODES = {"old": "adult_fine_220", "new": "adult_ref"}
FPS = 25


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_trial(source, view, test, optix):
    with np.load(source / "trace.npz") as tr:
        count = len(tr["time"])
    render(
        argparse.Namespace(
            out=view,
            trace=source / "trace.npz",
            camera=CAMERAS[test],
            frames=list(range(count)),
            width=1248,
            height=832,
            samples=32,
            optix=optix,
            front=False,
            overhead=True,
        )
    )


def project(points, camera):
    """Project mesh positions with the same vertical field of view as Cycles."""
    f = np.array(camera["forward"])
    f /= np.linalg.norm(f)
    r = np.cross(f, camera["up"])
    r /= np.linalg.norm(r)
    delta = points - camera["pos"]
    depth = delta @ f
    if not (depth > 0).all():
        raise ValueError("Marker behind camera")
    plane = delta @ np.stack([r, -np.cross(r, f)]).T
    return np.array(PANEL) / 2 + plane * (
        PANEL[1] / (2 * camera["tan_half_y"] * depth[:, None])
    )


def check_release(raw, stride, size, verdict):
    """Recheck conditional recovery and residual load from the substep channels."""
    width = round(HOLD_S / size["dt_s"])
    contact = sum(
        raw[k + "_N"][-width:]
        for k in ("left_fingers", "right_fingers", "left_wrist", "right_wrist")
    )
    support = raw["table_N"][-width:].reshape(-1, stride).mean(axis=1)
    error = np.abs(support / (size["mass_g"] * 0.001 * 9.81) - 1).max()
    np.testing.assert_allclose(
        [contact.max(), error],
        [size["terminal_load_N"], size["terminal_support_error"]],
    )
    end = size["steps"] / FPS
    settled = bool(
        end >= HOLD_S
        and contact.max() <= ROBOT_N
        and error <= SUPPORT_TOL
        and verdict["sampled_tail_gap_mm"] > 0
    )
    expected = outcomes(
        size["events"],
        size["guard_held"],
        settled,
        verdict["mesh_and_contact_pass"],
        end - HOLD_S,
    )
    if any(value != size[key] for key, value in expected.items()):
        raise ValueError("Inconsistent recovery result")


def measurements(source, view, episode, mode, test):
    report = json.loads((source / "judge.json").read_text())
    verdict = json.loads((source / "verification.json").read_text())
    size = json.loads((source / "size.json").read_text())
    peak = json.loads((source / "strain.json").read_text())
    replay = report["replay"]
    scene = json.loads((view / "scene.json").read_text())
    camera = scene["views"][scene["view"]]
    with (
        np.load(source / "trace.npz") as tr,
        np.load(source / "metrics.npz") as raw,
        np.load(view / "motion.npz") as motion,
    ):
        actions, times, stages, qpos = (
            tr[k] for k in ("actions", "time", "stage", "qpos")
        )
        n = len(times)
        if not (
            str(tr["task"]) == "fold_clothes"
            and int(tr["episode"]) == episode == size["episode"] == report["episode"]
            and str(tr["layout_sha256"])
            == hashlib.sha256(layout_bytes("fold_clothes", episode, mode)).hexdigest()
            and size["plan"] == test
            and size["gsm"] == 220
            and peak["dt_s"] == 0.0005
            and size["per_slide_limit_N"] == 4
            and str(tr["cloth"])
            == report["cloth"]
            == verdict["cloth"]
            == size["cloth"]
            == mode
            and scene["frames"] == list(range(n))
            and n == size["steps"] == verdict["frames"] == replay["steps"]
            and size["score"] == report["score"] == verdict["upstream_score"]
            and size["success"] == report["success"] == verdict["upstream_success"]
            and size["verified_success"] == verdict["verified_success"]
            and size["physical_failures"] == verdict["physical_failures"]
            and all(verdict[key] == v for key, v in decide(verdict).items())
            and size["events"] == replay["snag_events"]
            and size["guard_held"] == replay["snag_hold"]
            and size["evidence_binding"] == "bound"
            and size["actions_sha256"] == replay["actions_sha256"]
            and size["final_state_sha256"]
            == verdict["final_state_sha256"]
            == replay["final_state_sha256"]
            == hashlib.sha256(qpos[-1].tobytes()).hexdigest()
            and str(tr["metrics_sha256"]) == digest(source / "metrics.npz")
            and str(tr["audit_sha256"]) == audit_digest(replay, report["metrics"])
            and str(tr["strain_sha256"]) == digest(source / "strain.json")
            and size["integration_strain"] == peak
        ):
            raise ValueError(f"Mismatch in replay evidence for {source}")
        np.testing.assert_allclose(times, np.arange(1, n + 1) / FPS, atol=1e-7, rtol=0)
        stride = check_series(raw, n, peak["dt_s"])
        if peak["geometry_samples"] != 1 + n * stride:
            raise ValueError(f"Incomplete peak samples in {source}")
        loads = np.stack(
            [
                raw[side + "_fingers_N"].reshape(n, stride).mean(1)
                for side in ("left", "right")
            ]
        )
        check_release(raw, stride, size, verdict)
        p, faces, *_ = pattern(mode, episode)
        xy, angle = pose(episode)
        np.testing.assert_allclose(size["xy_m"], xy)
        np.testing.assert_allclose(size["yaw_deg"], np.rad2deg(angle))
        np.testing.assert_allclose(weights(p, faces, mode).sum() * 1000, size["mass_g"])
        if hashlib.sha256(p.tobytes()).hexdigest() != size["initial_vertices_sha256"]:
            raise ValueError("Initial mesh mismatch")
        vertices = p[None] + qpos[:, 16:].reshape(n, len(p), 3)
        np.testing.assert_allclose(vertices, motion["vertices"], atol=2e-7, rtol=0)
        edges = edges_of(faces)
        u, v = edges.T
        rest = np.linalg.norm(p[u] - p[v], axis=1)
        ext = np.linalg.norm(vertices[:, u] - vertices[:, v], axis=2) / rest - 1
        length_change = ext.max(axis=1)
        np.testing.assert_allclose(
            length_change.max(), size["max_extension_at_25hz"], atol=1e-6
        )
        edge = edges[peak["edge_id"]]
        np.testing.assert_array_equal(edge, peak["vertices"])
        np.testing.assert_allclose(rest[peak["edge_id"]], peak["rest_m"])
        marker = project(vertices[:, edge].mean(axis=1), camera)
        cleared = [
            event["cleared_s"] for event in size["events"] if "cleared_s" in event
        ]
        recontact = None
        if cleared:
            normal = sum(
                raw[k + "_N"]
                for k in ("left_fingers", "right_fingers", "left_wrist", "right_wrist")
            )
            normal[raw["time_s"] < min(cleared)] = 0
            recontact = normal.reshape(n, stride).max(axis=1)

        return Clip(
            view,
            actions,
            p,
            times,
            stages,
            loads,
            length_change * 100,
            marker,
            size,
            verdict,
            camera,
            recontact,
        )


@dataclass
class Clip:
    view: Path
    actions: np.ndarray
    rest: np.ndarray
    times: np.ndarray
    stages: np.ndarray
    loads: np.ndarray
    strain: np.ndarray
    marker: np.ndarray
    size: dict
    verdict: dict
    camera: dict
    recontact: np.ndarray | None

    def feed(self, i):
        t = self.times[i] + 1e-7
        for event in reversed(self.size["events"]):
            start = event.get("recovery_s", np.inf)
            if (
                start
                <= t
                < min(event.get(k, np.inf) for k in ("cleared_s", "aborted_s"))
            ):
                mm = event.get("inward_feed_mm")
                if mm in (30, 42):
                    duration = (
                        JerseyRecovery.NARROW_LIFT_S
                        if mm == 30
                        else JerseyRecovery.LIFT_S
                    )
                    return mm, duration, t - start
        return None

    def status(self, i):
        if (
            self.size["plan"] in ("fold", "stress")
            and len(self.times) == 481
            and 113 <= i < 138
            and not any(
                e["time_s"] <= self.times[i] + 1e-7 for e in self.size["events"]
            )
        ):
            return "左袖收尾 · 右臂接近"
        if self.size["plan"] == "lift" and not any(
            e["time_s"] <= self.times[i] + 1e-7 for e in self.size["events"]
        ):
            return {
                "lower_approach": "接近下摆",
                "lower_close": "闭合夹爪",
                "lower_hem_lift": "向上提起",
                "lower_raise": "搬运下摆",
                "lower_release": "张开夹爪",
            }.get(self.stages[i]) or Trial.status(self, i)
        if self.recontact is not None and self.recontact[i] > ROBOT_N:
            return "恢复后复触"
        if feed := self.feed(i):
            _, duration, elapsed = feed
            if elapsed < JerseyRecovery.INWARD_S:
                return "缩爪 · 内收下沉"
            if elapsed < JerseyRecovery.INWARD_S + duration:
                return "垂直抬升"
            return "高位保持"
        return Trial.status(self, i).replace("双手已撤离", "恢复原轨迹")

    def verdicts(self):
        s, v = self.size, self.verdict
        physical = v["mesh_and_contact_pass"]
        if s["plan"] in ("lift", "stress"):
            result = Trial.outcome(self).replace("主动解套", "").replace("验证", "")
            verified = s["active_recovery_verified"]
            if s["guard_held"] and not s["active_attempted"]:
                result = "仅触发保护，未撤离"

            if s["carry_finger_loads"]["hem"]["paired_height_mm"] < 100:
                result = "未同时提起 10 cm"
                verified = False if s["active_attempted"] else None
            return [
                (
                    "主动解套 · 末段复核",
                    result,
                    verified,
                ),
                ("末段载荷峰值", f"{s['terminal_load_N']:.3f} N", None),
                ("网格与接触", "通过" if physical else "未通过", physical),
            ]
        return [
            (
                f"原判据   ·   {s['score']:.0f} 分",
                "通过" if s["success"] else "未通过",
                s["success"],
            ),
            ("网格与接触", "通过" if physical else "未通过", physical),
            (
                "综合复核",
                "通过" if s["verified_success"] else "未通过",
                s["verified_success"],
            ),
        ]


def repeat(test, i):
    return 2 if test == "lift" or (test == "stress" and i >= 342) else 1


def page(clips, i, test, episode, force_range, strain_range, *, final=False):
    """Juxtapose matched poses with measured loads and verified outcomes."""
    image = Image.new("RGB", (1920, 1080), "#0c1523")
    d = ImageDraw.Draw(image)

    def label(x, y, s, n=25, color=WHITE, *, bold=False, right=False):
        d.text(
            (x, y), s, font=font(n, bold), fill=color, anchor="rm" if right else "lm"
        )

    title = {
        "fold": "双臂折叠",
        "lift": "下摆提起与自动解套",
        "stress": "折袖后的宽距解套",
    }[test]
    label(36, 55, title, 43, bold=True)
    tag = f"随机布局  {episode:02d}" if episode else "固定布局"
    shift = np.array(clips[0].size["xy_m"]) * 1000
    yaw = clips[0].size["yaw_deg"]
    label(563, 56, tag, 28, SKY, bold=True)
    label(
        775,
        56,
        f"平移 ({shift[0]:+.1f}, {shift[1]:+.1f}) mm    ·    转角 {yaw:+.2f}°",
        24,
        MUTED,
    )
    tag = "末帧复核" if final else "实时 1×" if repeat(test, i) == 1 else "慢放 0.5×"
    label(
        1884,
        56,
        f"{tag}      {clips[0].times[i]:05.2f} / {clips[0].times[-1]:.2f} s",
        26,
        right=True,
    )
    d.line((36, 101, 1884, 101), fill="#36455a", width=2)
    for j, c in enumerate(clips):
        x = 36 + j * 936
        accent = (SKY, GOLD)[j]
        peak = c.size["integration_strain"]
        peak_t = peak["time_s"]
        label(x, 142, ("前版", "新配置")[j], 32, accent, bold=True)
        label(
            x + 188,
            142,
            f"220 g/m²     {c.size['mass_g']:.1f} g     单指驱动限力 4 N",
            24,
            MUTED,
        )
        phase = (
            f"局部峰值  {100 * peak['max_extension']:.2f}%" if final else c.status(i)
        )
        label(x + 912, 142, phase, 28, accent, right=True, bold=True)
        image.paste(picture(c.view / f"{i:04}.png"), (x, 186))
        if not final and abs(c.times[i] - peak_t) < 0.48:
            px, py = c.marker[i] + [x, 186]
            if x + 30 <= px < x + 882 and 216 <= py <= 764:
                d.ellipse(
                    (px - 24, py - 24, px + 24, py + 24), outline="#1c1c26", width=6
                )
                d.ellipse(
                    (px - 23, py - 23, px + 23, py + 23), outline="#ffe576", width=4
                )
            d.rounded_rectangle((x + 14, 201, x + 438, 251), radius=9, fill="#172132")
            label(
                x + 30,
                225,
                f"峰值位置     {100 * peak['max_extension']:.2f}%   ·   {peak_t:.4f} s",
                24,
                "#ffe576",
                bold=True,
            )
        if not final and i * repeat(test, i) < 3 * FPS:
            rim, panel = ((EASE, PANEL_EASE), (JERSEY_BINDING_EASE, JERSEY_EASE))[j]
            policy = ("仅保护", "主动解套")[j]
            text = f"拉伸约束起点    包边 {rim:.0%}    ·    衣片 {panel:.0%}    /    {policy}"
            d.rounded_rectangle((x + 14, 724, x + 654, 778), radius=9, fill="#172132")
            label(x + 30, 750, text, 24, accent, bold=True)
        if c.recontact is not None and (final or c.recontact[i] > ROBOT_N):
            value = c.recontact.max() if final else c.recontact[i]
            warning = value > ROBOT_N
            text = (
                "恢复后复触" if warning else "恢复后无超阈值接触"
            ) + f"   ·   峰值 {value:.3f} N"
            d.rounded_rectangle((x + 14, 724, x + 490, 778), radius=9, fill="#172132")
            label(x + 30, 750, text, 24, FAIL if warning else PASS, bold=True)
        elif not final and (feed := c.feed(i)):
            mm, duration, _ = feed
            text = f"目标    每臂内收 {mm} mm    ·    下沉 6 mm    ·    抬升 {duration:.2f} s"
            d.rounded_rectangle((x + 14, 724, x + 686, 778), radius=9, fill="#172132")
            label(x + 30, 750, text, 24, GOLD, bold=True)
        if final:
            for k, (name, value, ok) in enumerate(c.verdicts()):
                a = x + 308 * k
                label(a, 849, name, 24, MUTED)
                label(
                    a,
                    918,
                    value,
                    min(35, int(285 / max(len(value), 1))),
                    WHITE if ok is None else PASS if ok else FAIL,
                    bold=True,
                )
        else:
            for k in range(3):
                a = x + 308 * k
                values = c.loads[k] if k < 2 else c.strain
                limit = force_range if k < 2 else strain_range
                label(
                    a,
                    845,
                    (
                        "左手 · 画面右" if test in ("lift", "stress") else "左手",
                        "右手 · 画面左" if test in ("lift", "stress") else "右手",
                        "最大边伸长",
                    )[k],
                    23,
                    MUTED,
                )
                unit = " N" if k < 2 else "%"
                label(
                    a + 285,
                    845,
                    f"{values[i]:.2f}{unit}",
                    27,
                    accent,
                    right=True,
                    bold=True,
                )
                d.rounded_rectangle((a, 879, a + 285, 967), radius=8, fill="#1b293c")
                start = max(0, i - 124)
                xx = np.linspace(a + 6, a + 279, 125)[-(i - start + 1) :]
                yy = 959 - np.maximum(0, values[start : i + 1]) * 72 / limit
                if len(xx) > 1:
                    d.line(list(zip(xx, yy, strict=True)), fill=accent, width=3)
                d.ellipse((xx[-1] - 4, yy[-1] - 4, xx[-1] + 4, yy[-1] + 4), fill=WHITE)
    d.line((36, 995, 1884, 995), fill="#36455a", width=2)
    if not final:
        note = f"近 5 秒    ·    双指法向力合计，40 ms 均值，0–{force_range} N    ·    边伸长按 25 Hz 显示，0–{strain_range}%    ·    黄圈标出 2 kHz 峰值边的投影"
    elif test == "fold":
        note = "成人 S 码扩展实验    ·    综合复核包括原判据、松手后稳定性、网格相交和接触检查。"
    else:
        note = "双手和腕部法向力之和超过 0.01 N 计为复触。末段峰值统计最后 0.4 秒，主动解套结果单列。"
    label(36, 1034, note, 22, MUTED)
    label(1884, 1034, "MuJoCo   /   Blender Cycles", 23, WHITE, right=True)
    return image


def encode(clips, test, episode, out):
    a, b = clips
    np.testing.assert_array_equal(a.actions, b.actions)
    np.testing.assert_allclose(a.rest, b.rest, atol=1e-12, rtol=0)
    if a.camera != b.camera:
        raise ValueError("Both sides require identical cameras")
    force_range = max(2, int(2 * np.ceil(max(c.loads.max() for c in clips) / 2)))
    strain_range = max(5, int(5 * np.ceil(max(c.strain.max() for c in clips) / 5)))
    metadata = {
        "episode": episode,
        "plan": test,
        "motion_repeat": [repeat(test, i) for i in range(len(a.times))],
        "fps": FPS,
        "force_range_N": force_range,
        "strain_range_pct": strain_range,
        "records": [c.size for c in clips],
    }
    n = len(a.times)
    frames = 0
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
            "6",
            "-crf",
            "16",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            out,
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for frame in range(n + 1):
            final = frame == n
            shot = page(
                clips,
                min(frame, n - 1),
                test,
                episode,
                force_range,
                strain_range,
                final=final,
            )
            if frame in {
                0,
                n,
                *(
                    np.argmin(np.abs(c.times - c.size["integration_strain"]["time_s"]))
                    for c in clips
                ),
            }:
                shot.save(out.with_name(f"{out.stem}-{frame:04d}.jpg"), quality=95)
            data = shot.tobytes()
            for _ in range(80 if final else metadata["motion_repeat"][frame]):
                proc.stdin.write(data)
                frames += 1
    if proc.returncode:
        raise RuntimeError("FFmpeg failed")
    metadata["sha256"] = digest(out)
    out.with_suffix(".json").write_text(
        json.dumps({**metadata, "frames": frames}, indent=2, allow_nan=False) + "\n"
    )


def summary_card(report, out):
    """Draw only matched, positive seeds and recompute their denominators."""
    from physics.jersey import summarize

    bundle = json.loads(report.read_text())
    rows = [r for r in bundle["trials"] if r["episode"] > 0]
    if summarize(rows) != bundle["random"]:
        raise ValueError("Summary disagrees with trial records")
    seeds = sorted({r["episode"] for r in rows})
    records = {(r["episode"], r["cloth"], r["plan"]): r for r in rows}
    image = Image.new("RGB", (1920, 1080), "#0c1523")
    d = ImageDraw.Draw(image)

    def write(x, y, text, size=30, color=WHITE, *, bold=False):
        d.text((x, y), text, font=font(size, bold), fill=color, anchor="lm")

    write(74, 89, f"{len(seeds)} 个随机布局   /   双臂折叠与自动解套", 53, bold=True)
    write(
        76,
        171,
        "同一初态与关节目标     ·     成人 S 码     ·     220 g/m²     ·     单指驱动限力 4 N     ·     固定布局单独展示",
        31,
        MUTED,
    )
    d.line((76, 238, 1844, 238), fill="#39465b", width=2)
    for n, title in enumerate(
        [
            "折叠通过综合复核",
            "折叠局部伸长峰值中位数",
            "双手提起下摆并完成撤离",
            "主动解套通过末段复核",
            "主动解套通过且未复触",
        ]
    ):
        y = 386 + n * 110
        write(76, y, title, 35)
        d.line((76, y + 55, 1844, y + 55), fill="#344258", width=2)
    for x, mode, title, color in [
        (730, MODES["old"], "前版", SKY),
        (1315, MODES["new"], "新配置", GOLD),
    ]:
        write(x, 301, title, 36, color, bold=True)
        stats = bundle["random"][mode]
        fold, lift = stats["fold"], stats["lift"]
        active = lift["active_attempted"]
        values = [
            f"{fold['verified_fold']} / {fold['trials']}",
            f"{fold['median_peak_pct']:.2f}%",
            f"{lift['lift_and_clear']} / {lift['trials']}",
            f"{lift['active_verified']} / {active}" if active else "未触发",
            f"{lift['active_without_recontact']} / {active}" if active else "未触发",
        ]
        for n, value in enumerate(values):
            write(x, 386 + n * 110, value, 43, color, bold=True)
        if len(seeds) <= 8:
            for k, seed in enumerate(seeds):
                cx = x + 225 + 39 * k
                write(cx - 7, 301, str(seed), 21, MUTED)
                release = records[seed, mode, "lift"]
                for n, flag in enumerate(
                    [
                        records[seed, mode, "fold"]["verified_success"],
                        None,
                        release["lift_and_clear"],
                        release["lift_and_active_recovery"]
                        if release["active_attempted"]
                        else None,
                        release["no_recontact"]
                        if release["active_attempted"]
                        else None,
                    ]
                ):
                    if n == 1:
                        continue
                    y = 386 + n * 110
                    d.ellipse(
                        (cx - 10, y - 10, cx + 10, y + 10),
                        fill=MUTED if flag is None else PASS if flag else FAIL,
                    )
    write(
        76,
        951,
        "主动解套仅统计实际触发的试验。圆点依次对应各布局，绿为通过，橙为未通过，灰为未触发。"
        if len(seeds) <= 8
        else "主动解套仅统计实际触发的试验。",
        28,
        MUTED,
    )
    heldout = report.with_name("heldout.json")
    if heldout.exists() and heldout != report:
        extra = json.loads(heldout.read_text())
        additional = extra["trials"]
        ids = sorted({r["episode"] for r in additional})
        if (
            not ids
            or ids != list(range(ids[0], ids[-1] + 1))
            or ids[0] <= max(seeds)
            or any(r["plan"] != "lift" for r in additional)
            or summarize(additional) != extra["random"]
        ):
            raise ValueError("Expected separate, consecutive held-out lift trials")
        pooled = summarize([r for r in rows if r["plan"] == "lift"] + additional)
        write(
            76, 1018, f"提起并撤离    /    追加布局 {ids[0]}–{ids[-1]}", 32, bold=True
        )
        for x, mode, color in [(730, MODES["old"], SKY), (1315, MODES["new"], GOLD)]:
            part = extra["random"][mode]["lift"]
            total = pooled[mode]["lift"]
            write(
                x,
                1018,
                f"追加 {part['lift_and_clear']}/{part['trials']}     ·     合计 {total['lift_and_clear']}/{total['trials']}",
                33,
                color,
                bold=True,
            )
    else:
        write(76, 1020, "MuJoCo    /    RoboDojo 成人尺寸扩展实验", 25, MUTED)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)


def frame_count(path):
    data = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames,codec_name,width,height,r_frame_rate",
            "-of",
            "json",
            path,
        ]
    )
    (video,) = json.loads(data)["streams"]
    if (
        video["codec_name"],
        video["width"],
        video["height"],
        video["r_frame_rate"],
    ) != ("h264", 1920, 1080, f"{FPS}/1"):
        raise ValueError(f"Incompatible video at {path}")
    return int(video["nb_frames"])


def validate_cut(root, name):
    """Reject stale or mismatched pairs before assembling verified clips."""
    test, seed = name.split("-")
    index = int(seed)
    if test not in CAMERAS or index < 0 or name != f"{test}-{index}":
        raise ValueError(f"Expected plan-seed, got {name}")
    folder = root / "video"
    clip = folder / f"{name}.mp4"
    info = json.loads(clip.with_suffix(".json").read_text())
    report = root / ("wide.json" if test == "stress" else "results.json")
    rows = json.loads(report.read_text())["trials"]
    if info["sha256"] != digest(clip) or frame_count(clip) != info["frames"]:
        raise ValueError(f"Edited or truncated video at {clip}")
    for (side, mode), stored in zip(MODES.items(), info["records"], strict=True):
        (row,) = (
            r
            for r in rows
            if (r["episode"], r["plan"], r["cloth"]) == (index, test, mode)
        )
        trial = measurements(
            root / mode / seed / test, folder / f"{name}-{side}", index, mode, test
        )
        measured = float(trial.recontact.max()) if trial.recontact is not None else None
        if measured != row["post_clear_peak_N"]:
            raise ValueError("Unexpected contact after recovery")
        if trial.size != stored or any(row[key] != v for key, v in stored.items()):
            raise ValueError(f"Recorded measurements differ from {report}")
    layout = f"随机布局 {index:02}" if index else "固定布局"
    title = {
        "fold": "双臂折叠",
        "lift": "下摆提起与自动解套",
        "stress": "折袖后的宽距解套",
    }[test]
    return clip, info["frames"], layout + " · " + title


def assemble(root, names):
    folder = root / "video"
    parts = [validate_cut(root, name) for name in names]
    card = folder / "random-summary.png"
    summary_card(root / "results.json", card)
    summary = folder / "summary.mp4"
    command = ["ffmpeg", "-v", "error", "-y", "-nostdin"]
    subprocess.run(
        [
            *command,
            "-loop",
            "1",
            "-framerate",
            str(FPS),
            "-i",
            card,
            "-frames:v",
            str(FPS * 7),
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-crf",
            "16",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            summary,
        ],
        check=True,
    )
    parts.append((summary, frame_count(summary), "随机布局统计"))
    playlist, chapters = folder / "concat.txt", folder / "chapters.txt"
    playlist.write_text("".join(f"file '{path.name}'\n" for path, _, _ in parts))
    meta = [";FFMETADATA1", "title=成人长袖 · 双臂折叠与自动解套"]
    frames = 0
    for _, n, title in parts:
        meta.extend(
            [
                "[CHAPTER]",
                f"TIMEBASE=1/{FPS}",
                f"START={frames}",
                f"END={frames + n}",
                f"title={title}",
            ]
        )
        frames += n
    chapters.write_text("\n".join(meta) + "\n")
    out = folder / "jersey-comparison.mp4"
    subprocess.run(
        [
            *command,
            "-f",
            "concat",
            "-i",
            playlist,
            "-f",
            "ffmetadata",
            "-i",
            chapters,
            "-map",
            "0:v:0",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            out,
        ],
        check=True,
    )
    if frame_count(out) != frames:
        raise ValueError("Incomplete chaptered video")
    subprocess.run(
        [*command, "-xerror", "-threads", "6", "-i", out, "-f", "null", "-"], check=True
    )
    print(out, frames, frames / FPS, digest(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/jersey/v2"))
    parser.add_argument("--episode", type=int)
    parser.add_argument(
        "--assemble",
        nargs="+",
        metavar="PLAN-SEED",
        help="Join already encoded pairs and append verified random results",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        help="Render a results card from a physics.jersey report",
    )
    parser.add_argument("--test", choices=CAMERAS)
    parser.add_argument("--render", choices=MODES)
    parser.add_argument("--optix", action="store_true")
    args = parser.parse_args()
    if args.assemble:
        assemble(args.root, args.assemble)
        return
    if args.summary:
        summary_card(args.summary, args.root / "video" / "random-summary.png")
        return
    if args.episode is None or args.test is None:
        parser.error("Supply both --episode and --test to render a replay")
    clips = []
    name = f"{args.test}-{args.episode}"
    dst = args.root / "video"
    for side, mode in MODES.items():
        src = args.root / mode / str(args.episode) / args.test
        view = dst / (name + "-" + side)
        if args.render == side:
            render_trial(src, view, args.test, args.optix)
            return
        if not args.render:
            clips.append(measurements(src, view, args.episode, mode, args.test))
    encode(clips, args.test, args.episode, dst / (name + ".mp4"))


if __name__ == "__main__":
    main()
