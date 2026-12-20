"""Label the 1080x720 Cycles sequence with the recorded upstream scoring events."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from examples.grasp_replay import stamp

HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 812
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Main,Noto Sans CJK SC,31,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""


def labels(phases, report):
    events = {row["step"]: row for row in report["events"]}
    score = 0
    ok = False
    for i, phase in enumerate(phases):
        if i + 1 in events:
            score = events[i + 1]["score"]
        if report["success"] and i + 1 >= report["evaluated_steps"]:
            ok = True
        name = phase.split("_")[0]
        title = {
            "left": "01    折入左袖",
            "right": "02    折入右袖",
            "lower": "03    上翻下摆",
        }.get(name, "04    双臂回位")
        if ok:
            title = "04    判定通过"
        yield title, score, ok


def encode(root):
    report = json.loads((root / "judge.json").read_text())
    with np.load(root / "trace.npz") as tr:
        phases = tr["stage"]
    frames = len(phases)
    captions = []
    for i, (title, score, ok) in enumerate(labels(phases, report)):
        begin, end = stamp(i), stamp(i + 1)
        line = f"Dialogue: 0,{begin},{end},Main,,0,0,0,,"
        accent = "&HBAF6A7&" if ok else "&HFFE5A0&"
        for x, txt, size, color in [
            (28, "RoboDojo    /    X5", 31, "&HFFFFFF&"),
            (305, title, 32, accent),
            (605, f"{(i + 1) / 25:05.2f}  s", 29, "&HE6D7C5&"),
            (817, f"原版评分    {score:.0f} / 100", 31, accent),
        ]:
            captions.append(line + rf"{{\pos({x},767)\fs{size}\c{color}\b1}}" + txt)
        n = round(1080 * (i + 1) / frames)
        captions.append(
            line + r"{\an7\pos(0,720)\p1\c&HFFE5A0&}" + f"m 0 0 l {n} 0 {n} 4 0 4"
        )
    root = root.resolve()
    (root / "fold.ass").write_text(HEADER + "\n".join(captions) + "\n")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-framerate",
            "25",
            "-i",
            "video/%04d.png",
            "-vf",
            "pad=1080:812:0:0:0x111F2C,ass=fold.ass",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "dual-fold.mp4",
        ],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("artifacts/dual-fold"))
    encode(p.parse_args().out)
