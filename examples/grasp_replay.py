"""Combine wide and half-speed Cycles views with frame-aligned contact measurements."""

import argparse
import json
import subprocess
from pathlib import Path


def stamp(frame):
    minutes, cs = divmod(frame * 4, 6000)
    return f"0:{minutes:02}:{cs // 100:02}.{cs % 100:02}"


def encode(root):
    metrics = json.loads((root / "grasp.json").read_text())
    assert metrics["hz"] == 25
    rows = metrics["samples"]
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 804
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Main,Noto Sans CJK SC,31,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
    labels = []
    frame = 0

    # Stream PNGs directly, preserving timing without interpolation.
    def shots():
        for name, start, repeat in [("full", 0, 1), ("detail", 28, 2)]:
            for i in range(start, len(rows)):
                yield name, i, repeat

    for name, i, repeat in shots():
        sample = rows[i]
        pads = sum(x > 0 for x in sample["finger_contacts"])
        lift = sample["min_clearance_mm"]
        highlight = r"{\c&H00BDFFD0&}" if pads == 2 else ""
        mode = "全景   1×" if name == "full" else "近景回放   0.5×"
        for x, text in [
            (29, r"{\b1}RoboDojo   /   X5"),
            (255, mode),
            (485, highlight + f"指垫接触   {pads} / 2"),
            (739, f"最低点离桌   {max(0, lift):.1f} mm"),
        ]:
            labels.append(
                f"Dialogue: 0,{stamp(frame)},{stamp(frame + repeat)},Main,,0,0,0,,{{\\pos({x},760)}}{text}"
            )
        frame += repeat
    (root / "grasp.ass").write_text(header + "\n".join(labels) + "\n")
    with subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-framerate",
            "25",
            "-vcodec",
            "png",
            "-i",
            "-",
            "-vf",
            "scale=1080:720,pad=1080:804:0:0:color=0x13272f,ass=grasp.ass",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-threads",
            "8",
            "-movflags",
            "+faststart",
            "grasp-replay.mp4",
        ],
        cwd=root,
        stdin=subprocess.PIPE,
    ) as p:
        for name, i, repeat in shots():
            p.stdin.write((root / name / f"{i:04}.png").read_bytes() * repeat)
    if p.returncode:
        raise RuntimeError("FFmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/grip"))
    encode(parser.parse_args().root)
