"""Run paired Sawyer contact regression and transfer panels. Preserve all failures."""

import argparse
import json
import multiprocessing
from pathlib import Path

from emb import mw_panel as mw
from emb.scorecard import read
from physics.paired_protocol import contrast


def run(job):
    row = mw.run(job, details=True)
    contacts = row.pop("contacts")
    if row["profile"] == "cushioned":
        row["peaks"] = contacts["peaks"]
        row["entry"] = contacts["entry_contact"]
    return row


def metrics(rows, partition):
    if any(r["policy"] != "upstream" or r["track"] != "state" for r in rows):
        raise ValueError("Expected the privileged-state scripted policy")
    if len(rows) != len(mw.tasks()) * len(mw.SEEDS[partition]) * len(mw.PANEL_PROFILES):
        raise ValueError("Incomplete four-way panel")
    starts = {}
    results = {}
    clean = {}
    success = {}
    for profile in mw.PANEL_PROFILES:
        group = [r for r in rows if r["profile"] == profile]
        if profile == "original":
            starts = {(r["task"], r["seed"]): r["initial_sha256"] for r in group}
        res = mw.evaluate(group, partition, starts)
        res["max_pair_N"] = max(r["pair_N"] for r in group)
        res["max_point_N"] = max(r["point_N"] for r in group)
        res["max_depth_mm"] = max(r["depth_mm"] for r in group)
        results[profile] = res
        success[profile] = {}
        clean[profile] = {}
        for r in group:
            key = (r["task"], r["seed"], r["initial_sha256"])
            ok = r["ever"] and not r["warnings"]
            success[profile][key] = ok
            clean[profile][key] = (
                ok and r["depth_mm"] <= 5 and max(r["point_N"], r["pair_N"]) <= 500
            )
    return {
        "profiles": results,
        "repaired_to_cushioned": {
            k: contrast(x["repaired"], x["cushioned"])
            for k, x in (("ever", success), ("screened_ever", clean))
        },
    }


def verify(rows, partition):
    old = {}
    if partition == "test":
        for label in ("test", "hardware", "repaired"):
            for r in read(mw.DATA / f"mw-{label}.jsonl"):
                old[r["task"], r["seed"], r["profile"]] = r
    for r in rows:
        if r["profile"] == "cushioned":
            if (
                r["peaks"].get("pair_resultant_N", {}).get("value", 0) != r["pair_N"]
                or r["peaks"].get("point_normal_N", {}).get("value", 0) != r["point_N"]
                or max(
                    r["entry"].get("depth_mm", 0),
                    r["peaks"].get("depth_mm", {}).get("value", 0),
                )
                != r["depth_mm"]
            ):
                raise ValueError("Inconsistent contact peaks")
        elif partition == "test" and old.pop((r["task"], r["seed"], r["profile"])) != r:
            raise RuntimeError("Archived result changed")
    if old:
        raise RuntimeError("Missing archived result")
    if partition == "transfer":
        archive = {
            r["initial_sha256"]
            for p in ("train", "validation", "test")
            for r in read(mw.DATA / f"mw-{p}.jsonl")
        }
        if any(r["initial_sha256"] in archive for r in rows):
            raise RuntimeError("Repeated start across panels")
    return metrics(rows, partition)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {}
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for split in ("test", "transfer"):
            jobs = [
                (t, s, "upstream", "state", split, profile)
                for profile in mw.PANEL_PROFILES
                for t in mw.tasks()
                for s in mw.SEEDS[split]
            ]
            rows = []
            file = "mw-cushioned.jsonl" if split == "test" else "mw-transfer.jsonl"
            with (args.out / file).open("x") as dest:
                for r in pool.imap(run, jobs):
                    rows.append(r)
                    if split == "transfer" or r["profile"] == "cushioned":
                        print(json.dumps(r, allow_nan=False), file=dest, flush=True)
            report[split] = verify(rows, split)
            print(
                split,
                {k: v["screened_ever"] for k, v in report[split]["profiles"].items()},
                flush=True,
            )
    (args.out / "mw-results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
