"""Pair two 25 Hz RoboDojo fold replays, frame for frame, using FFmpeg and libass."""

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples.grasp_replay import stamp

# Two full 3:2 Cycles views, with labels outside the camera images.
HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 832
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Main,Noto Sans CJK SC,40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
# ASS stores colors as BGR.
WHITE = "FBF8F4"
MUTED = "D6C6B6"
GREEN = "BDEFA6"
AMBER = "94C4FF"
GARMENTS = {
    "legacy": "旧版粗网格",
    "flex": "原参数",
    "cotton": "等效单片棉布",
    "sewn": "双层缝合棉布",
    "sewn_contact": "双层接触修正",
    "sewn_guard": "双层撤手保护",
    "sewn_recovery": "双层自动解套",
    "sewn_strain": "收边限伸",
    "sewn_panel": "收边与衣身限伸",
}
PHASES = {
    "left": "折左袖",
    "right": "折右袖",
    "lower": "翻下摆",
    "home": "双臂回位",
    "withdraw": "收回夹爪",
    "rest": "静置",
}


@dataclass
class Clip:
    frames: Path
    actions: np.ndarray
    stage: np.ndarray
    pads: np.ndarray
    report: dict

    @classmethod
    def read(cls, folder, frames):
        report = json.loads((folder / "judge.json").read_text())
        with np.load(folder / "trace.npz", allow_pickle=False) as tr:
            cloth = str(tr["cloth"]) if "cloth" in tr else "flex"
            if report.get("cloth", cloth) != cloth or cloth not in GARMENTS:
                raise ValueError(f"Inconsistent garment in {folder}")
            report["cloth"] = cloth
            times, actions, stage, contacts = (
                tr[k] for k in ("time", "actions", "stage", "contacts")
            )
        n = len(times)
        if (
            not n
            or actions.shape != (n, 14)
            or contacts.shape != (n, 4)
            or stage.shape != (n,)
        ):
            raise ValueError(f"Incomplete X5 trace in {folder}")
        if report["evaluated_steps"] + report["ignored_tail_steps"] != n:
            raise ValueError(f"Judge and trace lengths differ in {folder}")
        np.testing.assert_allclose(times, np.arange(1, n + 1) / 25, atol=1e-6, rtol=0)
        for i in range(n):
            file = frames / f"{i:04}.png"
            if not file.is_file():
                raise FileNotFoundError(file)
        return cls(frames.resolve(), actions, stage, (contacts > 0).sum(axis=1), report)

    def loads(self, folder):
        with np.load(folder / "metrics.npz", allow_pickle=False) as raw:
            t = raw["time_s"]
            idx = np.searchsorted(t, np.arange(1, len(self.stage) + 1) / 25 - 1e-8) - 1
            if np.any(idx < 0) or not np.allclose(
                t[idx] + t[1] - t[0],
                np.arange(1, len(self.stage) + 1) / 25,
                atol=1e-7,
                rtol=0,
            ):
                raise ValueError("Incomplete contact audit")
            return [
                f"手指 {finger:.2f} N    腕部 {wrist:.2f} N"
                for finger, wrist in zip(
                    raw["left_fingers_N"][idx] + raw["right_fingers_N"][idx],
                    raw["left_wrist_N"][idx] + raw["right_wrist_N"][idx],
                    strict=True,
                )
            ]

    def captions(self, side, total, same_plan, loads=None, *, guarded=False):
        x = 960 * side
        accent = ("FFD2A1", "D2E977")[side]
        name = ("A", "B")[side] + "    " + GARMENTS[self.report["cloth"]]
        shared = "同一组输入" if guarded else "同一组指令"
        plan = shared if same_plan else ("原动作", "调整后动作")[side]
        if loads is not None and not (guarded and same_plan):
            plan = "撤手检查"
        guard = self.report.get("replay", {})
        triggers = guard.get("snag_events", [])
        n = len(self.stage)
        events = {e["step"]: e["score"] for e in self.report["events"]}
        score = 0
        for i in range(total):
            line = f"Dialogue: 0,{stamp(i)},{stamp(i + 1)},Main,,0,0,0,,"
            step = min(i + 1, n)
            score = events.get(step, score)
            status = "原版判定"
            color = WHITE
            if step >= self.report["evaluated_steps"]:
                if self.report["success"]:
                    status, color = "原版通过", GREEN
                else:
                    status, color = "原版未通过", AMBER
                score = self.report["score"]
            phase = PHASES.get(self.stage[step - 1].split("_")[0], "执行动作")
            for event in triggers:
                t = step / 25
                if event["time_s"] > t:
                    break
                if event.get("aborted_s", np.inf) <= t:
                    phase = "解套中止"
                elif event.get("cleared_s", np.inf) <= t:
                    phase = "撤离完成"
                elif event.get("released_s", np.inf) <= t:
                    if "recovery_s" in event:
                        phase = "卸载后撤离"
                elif event.get("recovery_s", np.inf) <= t:
                    phase = "双臂解套中"
                else:
                    phase = "受力保护暂停"
            if i >= n:
                phase = "末帧定格"
            for pos, y, align, txt, size, ink in (
                (34, 47, 4, name, 41, accent),
                (327, 47, 4, plan, 31, MUTED),
                (720, 47, 6, status, 33, color),
                (926, 47, 6, f"{score:.0f} / 100", 42, color),
                (34, 785, 4, phase, 36, WHITE),
                (
                    480,
                    785,
                    5,
                    loads[step - 1]
                    if loads is not None
                    else f"手指接触布料    {self.pads[step - 1]} / 4",
                    31,
                    MUTED,
                ),
                (926, 785, 6, f"{step / 25:05.2f}  s", 34, WHITE),
            ):
                yield (
                    line
                    + rf"{{\pos({x + pos},{y})\an{align}\fs{size}\c&H{ink}&\b1}}{txt}"
                )
            w = round(960 * step / n)
            yield (
                line + rf"{{\an7\pos({x},736)\p1\c&H{accent}&}}m 0 0 l {w} 0 {w} 5 0 5"
            )


def encode(args):
    left = Clip.read(args.left, args.left_frames)
    right = Clip.read(args.right, args.right_frames)
    same_plan = np.array_equal(left.actions, right.actions)
    if args.same_plan and not same_plan:
        raise ValueError("--same-plan needs identical command streams")
    clips = (left, right)
    total = max(len(c.stage) for c in clips)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    inputs = []
    filters = []
    for k, clip in enumerate(clips):
        n = len(clip.stage)
        inputs.extend(
            ["-framerate", "25", "-start_number", "0", "-i", clip.frames / "%04d.png"]
        )
        filters.append(
            f"[{k}:v]trim=end_frame={n},scale=960:640:flags=lanczos,setsar=1,tpad=stop_mode=clone:stop={total - n}[v{k}]"
        )
    filters.append(
        "[v0][v1]hstack,pad=1920:832:0:96:0x101D2A,drawbox=x=958:y=0:w=4:h=832:color=0x304253:t=fill,ass=compare.ass"
    )
    with TemporaryDirectory() as tmp:
        lines = [HEADER]
        guarded = any(
            c.report["cloth"]
            in ("sewn_guard", "sewn_recovery", "sewn_strain", "sewn_panel")
            for c in clips
        )
        for k, c in enumerate(clips):
            loads = c.loads((args.left, args.right)[k]) if args.loads else None
            lines.extend(c.captions(k, total, same_plan, loads, guarded=guarded))
        (Path(tmp) / "compare.ass").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                *inputs,
                "-filter_complex",
                ";".join(filters),
                "-frames:v",
                str(total),
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                args.out.resolve(),
            ],
            cwd=tmp,
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left", type=Path, default=Path("artifacts/dual-fold"))
    p.add_argument("--left-frames", type=Path, default=Path("artifacts/fold/complete"))
    p.add_argument("--right", type=Path, required=True)
    p.add_argument("--right-frames", type=Path, required=True)
    p.add_argument(
        "--same-plan",
        action="store_true",
        help="Check both joint target sequences for exact equality.",
    )
    p.add_argument(
        "--loads",
        action="store_true",
        help="Show finger and wrist contact forces on the last substep of each frame",
    )
    p.add_argument("--out", type=Path, required=True)
    encode(p.parse_args())
