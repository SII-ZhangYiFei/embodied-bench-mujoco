"""Produce deterministic, compact, per-replay diagnostics from raw JSONL shards."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.variants import catalogue

from .libero_demo_fetch import REV, SOURCE, destination, manifest


def reason(r):
    if "error" in r:
        return "runtime_error"
    if r["solver_warning"] is not None:
        return "solver_warning"
    if r["steps"] != r["n"]:
        return "truncated"
    if r["final_success"]:
        return None
    return "lost_after_success" if r["ever_success"] else "never_satisfied"


def paired(rows):
    result = defaultdict(dict)
    for r in rows:
        key = (r["suite"], r["index"], r["episode"])
        result[key][r["profile"]] = r
    for key, record in sorted(result.items()):
        if record.keys() != {"baseline", "reference"}:
            raise ValueError(f"incomplete pair {key}")
        a, b = record["baseline"], record["reference"]
        for name in (
            "source",
            "origin",
            "n",
            "action_sha256",
            "model_sha256",
            "state_sha256",
            "restored_sha256",
        ):
            if name in a and name in b and a[name] != b[name]:
                raise ValueError(f"mismatched {name} in {key}")
        yield a, b


def stats(pairs):
    result = {"pairs": len(pairs)}
    matrix = Counter()
    for a, b in pairs:
        x, y = a.get("final_success"), b.get("final_success")
        if x is None or y is None:
            matrix["incomplete"] += 1
        else:
            matrix[
                ("neither", "reference_only", "baseline_only", "both")[
                    2 * int(x) + int(y)
                ]
            ] += 1
    result["final"] = dict(matrix)
    for i, label in enumerate(("baseline", "reference")):
        rows = [pair[i] for pair in pairs]
        profile = {
            "steps": sum(r.get("steps", 0) for r in rows),
            "completed": sum(r.get("final_success") is not None for r in rows),
            "failures": dict(Counter(r["failure"] for r in rows if r["failure"])),
        }
        for k in (
            "initial_success",
            "ever_success",
            "final_success",
            "early_timeout",
            "solver_warning",
        ):
            profile[k] = sum(bool(r.get(k)) for r in rows)
        for k in (
            "initial_mm",
            "peak_control_mm",
            "arm_error_first_rad",
            "arm_error_max_rad",
            "first_success",
        ):
            arr = [r[k] for r in rows if r.get(k) is not None]
            if arr:
                profile[k] = {
                    "median": round(float(np.median(arr)), 7),
                    "max": max(arr),
                }
        result[label] = profile
    return result


def generate(cache, out, logs):
    def records():
        for log in logs:
            with log.open() as f:
                for line in f:
                    if line.endswith("\n"):
                        yield json.loads(line)

    pairs = list(paired(records()))
    if not pairs:
        raise ValueError("no complete records")
    sources = {r["path"]: r for r in manifest(cache)}
    files = {}
    groups = defaultdict(list)
    out.mkdir(exist_ok=True, parents=True)
    with gzip.GzipFile(
        filename=str(out / "episodes.jsonl.gz"), mode="wb", mtime=0
    ) as archive:
        for a, b in pairs:
            suite, index, episode = (a[k] for k in ("suite", "index", "episode"))
            family, key, *_ = suite.split("_")
            path = f"libero_{key}/" + a["source"]
            meta = sources[path]
            if path not in files:
                with np.load(destination(cache, meta, 0), allow_pickle=False) as f:
                    bddl = Path(f["bddl"].item()).name
                files[path] = {
                    "sha256": meta["lfs"]["oid"],
                    "bytes": meta["size"],
                    "recorded_bddl": bddl,
                    "episode_ids": set(),
                }
            files[path]["episode_ids"].add(episode)
            if family == "libero":
                cat = suite
                name = a["source"].removesuffix("_demo.hdf5")
            else:
                task = catalogue(family)[suite][index]
                cat, name = task.category, task.name
            for r in (a, b):
                if family == "libero" and "error" not in r:
                    r.setdefault("origin", "recorded_xml")
                r.update(category=cat, target=name, source_path=path, failure=reason(r))
                archive.write(
                    (
                        json.dumps(
                            r, sort_keys=True, separators=(",", ":"), allow_nan=False
                        )
                        + "\n"
                    ).encode()
                )
            groups[family].append((a, b))
            groups[family + "/" + cat].append((a, b))
            if episode == 0:
                groups[family + "/demo_0"].append((a, b))
    for row in files.values():
        row["episode_ids"] = sorted(row["episode_ids"])
    for file, data in (
        ("sources", {"revision": REV, "dataset": SOURCE, "files": files}),
        (
            "summary",
            {
                "mujoco": mj.__version__,
                "groups": {k: stats(p) for k, p in groups.items()},
            },
        ),
    ):
        (out / (file + ".json")).write_text(
            json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("logs", type=Path, nargs="+")
    args = p.parse_args()
    generate(args.cache, args.out, args.logs)


if __name__ == "__main__":
    main()
