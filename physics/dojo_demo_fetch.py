"""Fetch only explicitly selected official X5 data. No assets are redistributed."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

from .dojo_demo import CACHE, LEROBOT, REV, SOURCE, TASKS, metadata, path, require


def fetch(url, p, partial=False):
    if not p.exists():
        with NamedTemporaryFile(dir=p.parent, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            cmd = ["curl", "-fsSL", "--retry", "3", "--max-time", "300"]
            if partial:
                cmd.extend(["--range", "0-131071"])
            subprocess.run(cmd + [url, "-o", str(temp)], check=True)
            temp.replace(p)
        finally:
            temp.unlink(missing_ok=True)
    return p


def first_frame(data):
    # Pinned MP4s start with an AV1 sequence header and one frame OBU in mdat.
    start = i = data.index(b"mdat") + 4
    for expected in (1, 6):
        require(data[i] == (expected << 3) | 2, "unexpected AV1 OBU")
        i += 1
        length = 0
        for k in range(8):
            length |= (data[i] & 127) << (7 * k)
            i += 1
            if data[i - 1] < 128:
                break
        i += length
        require(i <= len(data), "truncated frame")
    td = b"\x12\x00"
    return td + data[start:i] + td


def frame(root, i):
    url = f"{LEROBOT}/videos/chunk-{i // 1000:03d}/observation.images.cam_high/episode_{i:06d}.mp4"
    p = fetch(url, root / f"{i:06d}.head", True)
    out = root / f"{i:06d}.png"
    if not out.exists():
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-threads",
                "1",
                "-loglevel",
                "error",
                "-f",
                "obu",
                "-i",
                "-",
                "-frames:v",
                "1",
                "-threads",
                "1",
                str(out),
            ],
            input=first_frame(p.read_bytes()),
            check=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=CACHE)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", nargs="+", choices=sorted(TASKS))
    ap.add_argument(
        "--frames",
        action="store_true",
        help="also download the first head-camera frame for push_T / stack_blocks",
    )
    ap.add_argument(
        "--raw",
        action="store_true",
        help="also download stack_blocks 0000000 HDF5 (~221 MB) to check calibration and actions",
    )
    ap.add_argument("--count", type=int, default=3)
    args = ap.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    require(
        1 <= args.workers <= 18 and 1 <= args.count <= 100, "worker or episode count"
    )
    fetch(
        "https://huggingface.co/api/datasets/RoboDojo-Benchmark/RoboDojo/revision/"
        + REV,
        root / "manifest.json",
    )
    for f in ["info.json", "episodes.jsonl", "tasks.jsonl"]:
        fetch(f"{LEROBOT}/meta/{f}", root / f)
    names = metadata(root)[0]
    selection = set(args.tasks or set(names) & TASKS.keys())
    require(selection <= set(names), "no published episode")
    if args.raw:
        fetch(
            SOURCE + "/RoboDojo/stack_blocks/arx_x5/data/episode_0000000.hdf5",
            root / "stack.h5",
        )

    def download(i):
        f = path(root, i)
        fetch(f"{LEROBOT}/data/chunk-{i // 1000:03d}/{f.name}", f)
        if args.frames and i // 100 in (26, 29):
            frame(root, i)
        print(i, flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(
            pool.map(
                download,
                (
                    j * 100 + k
                    for k in range(args.count)
                    for j, name in enumerate(names)
                    if name in selection
                ),
            )
        )


if __name__ == "__main__":
    main()
