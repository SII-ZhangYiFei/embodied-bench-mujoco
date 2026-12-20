"""Read only the low-dimensional fields of official LIBERO recordings."""

import argparse
import concurrent.futures
import hashlib
import io
import json
import subprocess
from pathlib import Path

import h5py
import numpy as np

REV = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
SOURCE = "yifengzhu-hf/LIBERO-datasets"


def manifest(cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "manifest.json"
    if not path.is_file():
        data = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                f"https://huggingface.co/api/datasets/{SOURCE}/tree/{REV}?recursive=true",
            ]
        )
        json.loads(data)
        path.write_bytes(data)
    return [r for r in json.loads(path.read_text()) if r["path"].endswith("_demo.hdf5")]


class Sparse(io.RawIOBase):
    def __init__(self, cache, row):
        self.row = row
        self.size = row["size"]
        self.off = 0
        self.cache = cache / "ranges" / row["lfs"]["oid"]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.buffers = []

    def seek(self, offset, whence=0):
        self.off = (0, self.off, self.size)[whence] + offset
        return self.off

    def tell(self):
        return self.off

    def readinto(self, b):
        p = self.off
        size = min(len(b), self.size - p)
        if size <= 0:
            return 0
        for left, buf in self.buffers:
            if left <= p and left + len(buf) >= p + size:
                break
        else:
            left = max(0, p - 384 * 1024)
            right = min(self.size - 1, p + max(size, 256 * 1024) - 1)
            data = self.cache / f"{left}-{right}"
            if not data.is_file():
                url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/{self.row['path']}"
                tmp = data.with_suffix(".part")
                result = subprocess.check_output(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "3",
                        "--max-time",
                        "75",
                        "--max-filesize",
                        str(right - left + 1),
                        "--range",
                        f"{left}-{right}",
                        url,
                        "-o",
                        tmp,
                        "-w",
                        "%{http_code}",
                    ]
                )
                if result != b"206" or tmp.stat().st_size != right - left + 1:
                    raise ValueError("invalid HTTP range")
                tmp.replace(data)
            buf = data.read_bytes()
            self.buffers.append((left, buf))
        b[:size] = buf[p - left : p - left + size]
        self.off += size
        return size


def read_demo(group, ep):
    g = group[f"demo_{ep}"]
    a, x = g["actions"][()], g["states"][()]
    init = g.attrs["init_state"]
    if (
        len(a) == 0
        or x.ndim != 2
        or x.shape[1] < 10
        or len(a) != len(x)
        or a.shape != (len(x), 7)
        or not np.isfinite(x).all()
        or not np.isfinite(a).all()
    ):
        raise ValueError("state/action mismatch")
    if not np.allclose(init, x[0], rtol=0, atol=1e-10):
        raise ValueError("init_state differs from states[0]")
    if not np.allclose(np.diff(x[:, 0]), 0.05, atol=1e-9, rtol=0):
        raise ValueError("expected chronological pre-action states at 20 Hz")
    args = json.loads(group.attrs["env_args"])
    controller = args["env_kwargs"]["controller_configs"]
    expected = {
        "type": "OSC_POSE",
        "kp": 150,
        "damping_ratio": 1,
        "control_delta": True,
        "output_max": [0.05] * 3 + [0.5] * 3,
        "output_min": [-0.05] * 3 + [-0.5] * 3,
        "input_min": -1,
        "input_max": 1,
        "interpolation": None,
        "impedance_mode": "fixed",
        "uncouple_pos_ori": True,
    }
    if (
        any(k not in controller or controller[k] != v for k, v in expected.items())
        or args["env_kwargs"]["control_freq"] != 20
    ):
        raise ValueError("unexpected OSC controller")
    model = g.attrs["model_file"]
    return {
        "actions": a,
        "states": x,
        "model": model,
        "bddl": args["bddl_file"],
        "env_args": group.attrs["env_args"],
        "terminal_reward": g["rewards"][-1],
        "terminal_done": g["dones"][-1],
    }


def destination(cache, row, ep):
    return cache / "traces" / row["path"] / f"{ep}.npz"


def fetch_one(cache, row):
    try:
        dest = destination(cache, row, 0)
        if dest.exists():
            return
        with h5py.File(Sparse(cache, row), "r") as f:
            data = read_demo(f["data"], 0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        save_trace(dest, data)
        print("ok", row["path"], flush=True)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as e:
        print("error", row["path"], repr(e), flush=True)


FULL = {
    "libero_spatial": (3, 2),
    "libero_object": (2, 0),
    "libero_goal": (7, 6),
    "libero_90": (28, 46),
    "libero_10": (5, 2),
}


def save_trace(dest, data):
    tmp = dest.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(dest)


def expand(cache, row, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/{row['path']}"
        tmp = path.with_suffix(".partial")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "1800",
                "-C",
                "-",
                url,
                "-o",
                tmp,
            ],
            check=True,
        )
        tmp.replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != row["lfs"]["oid"]:
            raise ValueError(f"bad file digest: {path}")
    with h5py.File(path, "r") as f:
        group = f["data"]
        if group.attrs["num_demos"] != 50:
            raise ValueError("unexpected episode count")
        for ep in range(50):
            dest = destination(cache, row, ep)
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = read_demo(group, ep)
            if dest.exists():
                with np.load(dest, allow_pickle=False) as past:
                    for k in data:
                        np.testing.assert_array_equal(past[k], data[k])
            else:
                save_trace(dest, data)


def fetch_full(cache, row):
    path = cache / row["path"]
    if (cache / path.name).exists():
        path = cache / path.name
    try:
        expand(cache, row, path)
        print("verified", row["path"], flush=True)
        return True
    except (
        OSError,
        ValueError,
        KeyError,
        AssertionError,
        subprocess.CalledProcessError,
    ) as e:
        print("error", row["path"], repr(e), flush=True)
        return False


def main():
    from emb.libero import suites

    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=6)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--expand",
        action="store_true",
        help="demo_0 on all tasks and all 50 demos on the ten-task panel",
    )
    mode.add_argument(
        "--all",
        action="store_true",
        help="fetch and verify all 130 HDF5s (about 100 GB)",
    )
    a = p.parse_args()
    rows = manifest(a.cache)
    if a.all:
        rows.sort(key=lambda r: (r["path"].startswith("libero_90/"), r["size"]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            ok = list(pool.map(fetch_full, [a.cache] * len(rows), rows))
        if not all(ok):
            raise RuntimeError(
                f"{ok.count(False)} files failed, inspect logs and rerun"
            )
        return
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(fetch_one, [a.cache] * len(rows), rows))
    if any(not destination(a.cache, r, 0).exists() for r in rows):
        raise ValueError("missing ranges, rerun")
    if a.expand:
        groups = suites()
        for suite, ids in FULL.items():
            for idx in ids:
                name = f"{suite}/{list(groups[suite])[idx]}_demo.hdf5"
                row = next(r for r in rows if r["path"] == name)
                if not fetch_full(a.cache, row):
                    raise RuntimeError(name)


if __name__ == "__main__":
    main()
