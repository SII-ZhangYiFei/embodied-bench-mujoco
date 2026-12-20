"""Side-by-side adult shirt material and release trials from measured Cycles replays."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from examples.dual_fold import audit_digest
from examples.size_video import FAIL, GOLD, MUTED, PASS, SKY, WHITE, font


def read(root, frames, mode, test):
    path = root / mode / test
    row = json.loads((path / "size.json").read_text())
    view = frames / (mode + ("-win" if test == "fold" else "-hem"))
    with (
        np.load(path / "trace.npz") as tr,
        np.load(path / "metrics.npz") as data,
        np.load(view / "motion.npz") as motion,
    ):
        if str(tr["cloth"]) != mode or row["cloth"] != mode or row["plan"] != test:
            raise ValueError("Unexpected replay")
        report = json.loads((path / "judge.json").read_text())
        replay = report["replay"]
        verified = json.loads((path / "verification.json").read_text())
        if not (
            len(tr["actions"]) == verified["frames"] == row["steps"] == replay["steps"]
            and row["evidence_binding"] == "bound"
            and row["events"] == replay["snag_events"]
            and row["guard_held"] == replay["snag_hold"]
            and row["actions_sha256"] == replay["actions_sha256"]
            and row["verified_success"] == verified["verified_success"]
            and row["score"] == verified["upstream_score"] == report["score"]
            and row["physical_failures"] == verified["physical_failures"]
            and row["final_state_sha256"]
            == verified["final_state_sha256"]
            == replay["final_state_sha256"]
            == hashlib.sha256(tr["qpos"][-1].tobytes()).hexdigest()
            and str(tr["metrics_sha256"])
            == hashlib.sha256((path / "metrics.npz").read_bytes()).hexdigest()
            and str(tr["audit_sha256"]) == audit_digest(replay, report["metrics"])
        ):
            raise ValueError(f"Inconsistent evidence in {path}")
        from emb.adult import pattern

        p = pattern(mode)[0]
        np.testing.assert_allclose(
            motion["vertices"],
            p[None] + tr["qpos"][:, 16:].reshape(-1, len(p), 3),
            atol=2e-7,
            rtol=0,
        )
        load = np.stack(
            [
                data[s + "_fingers_N"].reshape(len(tr["time"]), -1).mean(axis=1)
                for s in ("left", "right")
            ]
        )
        return view, row, tr["actions"], load


def compose(args, test, modes):
    pair = [read(args.root, args.frames, mode, test) for mode in modes]
    np.testing.assert_array_equal(pair[0][2], pair[1][2])
    count = len(pair[0][2])
    fold = test == "fold"
    dest = args.frames / ("adult-success.mp4" if fold else "adult-unhook.mp4")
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
            "25",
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
            dest,
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for i in range(count):
            page = Image.new("RGB", (1920, 1080), "#0e1a27")
            d = ImageDraw.Draw(page)

            def text(x, y, s, n=26, color=WHITE, *, bold=False, right=False, d=d):
                d.text(
                    (x, y),
                    s,
                    font=font(n, bold),
                    fill=color,
                    anchor="rm" if right else "lm",
                )

            t = (i + 1) / 25
            text(
                36,
                60,
                "成人 S 码    /    双臂折叠"
                if fold
                else "成人 S 码    /    下摆挂衣与自动解套",
                43,
                bold=True,
            )
            text(
                1884,
                60,
                f"MuJoCo   +   Blender Cycles       {t:05.2f}  /  {count / 25:.2f} s",
                29,
                MUTED,
                right=True,
            )
            for j, (folder, row, _, forces) in enumerate(pair):
                x = 36 + j * 936
                accent = (SKY, GOLD)[j]
                header = (
                    f"{row['gsm']} g/m²     ·     成衣 {row['mass_g']:.1f} g"
                    if fold
                    else ("整件衣重触发", "双手持续负载触发")[j]
                )
                text(x, 145, header, 34, accent, bold=True)
                text(
                    x + 912,
                    145,
                    f"单指限力 {row['per_slide_limit_N']:g} N",
                    28,
                    right=True,
                )
                with Image.open(folder / f"{i:04d}.png") as im:
                    page.paste(
                        im.resize((912, 608), Image.Resampling.LANCZOS), (x, 193)
                    )
                for hand, tag in enumerate(["左手", "右手"]):
                    pos = x + hand * 469
                    value = forces[hand, i]
                    text(pos, 853, tag, 25, MUTED)
                    d.rounded_rectangle(
                        (pos + 80, 845, pos + 297, 861), radius=8, fill="#314459"
                    )
                    if value > 0.01:
                        d.rounded_rectangle(
                            (
                                pos + 80,
                                845,
                                pos + 80 + min(1, value / (18 if fold else 12)) * 217,
                                861,
                            ),
                            radius=6,
                            fill=accent,
                        )
                    text(pos + 430, 853, f"{value:.2f} N", 26, right=True)
                if fold:
                    status = (
                        "折左袖"
                        if i < 138
                        else "折右袖"
                        if i < 273
                        else "双手翻下摆"
                        if i < 404
                        else "松手回位"
                    )
                else:
                    status = (
                        "接近下摆"
                        if i < 67
                        else "双手捏起下摆"
                        if i < 136
                        else "张开夹爪"
                    )
                    for ev in row["events"]:
                        if t >= ev["time_s"]:
                            status = "主动解套" if "recovery_s" in ev else "保护暂停"
                            if ev.get("aborted_s", 1e6) <= t:
                                status = "主动解套中止"
                            if ev.get("cleared_s", 1e6) <= t:
                                status = "退出挂衣区域"
                if i + 1 == count:
                    ok = (
                        row["verified_success"]
                        if fold
                        else row["active_recovery_verified"]
                    )
                    if fold:
                        status = f"原判据 {row['score']:.0f} / 100     ·     " + (
                            "物理复核通过" if ok else "复核未通过"
                        )
                    else:
                        status = (
                            "主动解套通过复核"
                            if ok
                            else "主动解套中止，仍有挂衣"
                            if row["active_aborted"] and row["guard_held"]
                            else "未触发主动解套，仍有挂衣"
                            if row["guard_held"]
                            else "未验证主动解套"
                        )
                    text(x, 942, status, 34, PASS if ok else FAIL, bold=True)
                else:
                    text(x, 942, status, 34, bold=True)
                d.line((x, 992, x + 912, 992), fill="#3c536a", width=2)
            text(
                36,
                1034,
                f"同一组关节目标     /     每手两指对布料的法向力之和，按 40 ms 取平均，量程 0–{18 if fold else 12} N。",
                24,
                MUTED,
            )
            text(
                1884,
                1034,
                "固定布局扩展试验" if fold else "下摆单测    ·    半速回放",
                24,
                MUTED,
                right=True,
            )
            payload = page.tobytes()
            for _ in range(65 if i == count - 1 else 1 if fold else 2):
                proc.stdin.write(payload)
    if proc.returncode:
        raise RuntimeError("FFmpeg failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/adult"))
    p.add_argument("--frames", type=Path, default=Path("artifacts/adult-video"))
    p.add_argument("--test", choices=("fold", "lift"), required=True)
    args = p.parse_args()
    compose(
        args,
        args.test,
        ("adult_fine_8n", "adult_fine_220")
        if args.test == "fold"
        else ("adult_fine", "adult_release"),
    )
